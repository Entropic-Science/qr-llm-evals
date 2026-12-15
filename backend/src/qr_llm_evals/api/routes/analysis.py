"""Start the frozen analysis plan and produce the checked LLM narrative.

A complete run is analysed as the study registered: the tables, the figures and
a narrative. A paused or aborted run gets a partial analysis
(:mod:`qr_llm_evals.analysis.partial`): the same tables and figures from the
replies stored so far, each labelled as not a result, in a folder of its own,
and no narrative. The run keeps its state while that is computed.

An analysis costs CPU for the statistics and, for the summary, a model call
that is charged when it runs on the engine. So the route asks what a start of
generation asks (the owner's account, key and quota), starts a limited number
of analyses per run, and the process computes one analysis at a time.

When an analysis has its summary, the run's provider keys are dropped from
memory: the summary is the last thing that can need one. They are kept when
the model call failed, so that the host can start the analysis again. A later
analysis whose summary model needs a key gets it through
``POST /runs/{id}/keys``.

A study with a decision module (``decision`` in its study file) gets the
module's own report after the statistics, for a complete run and for a partial
analysis alike (:mod:`qr_llm_evals.analysis.study_module`). It is computed in
a process of its own while this one holds the analysis slot, so one report
runs at a time, and it is stored beside the tables under ``study_report/``. A
report that fails is recorded as failed; the tables stand without it. The
summary is written from the harness's tables only and does not read it.
A partial analysis asks the same of the account, but not the quota: it writes no
summary, so nothing of it is charged, and it drops no key.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Literal, get_args

from fastapi import APIRouter

from qr_llm_evals.analysis import partial, study_module
from qr_llm_evals.analysis.narrative import (
    build_prompt,
    load_tables,
    prompt_hash,
    render_narrative,
    verify_numbers,
)
from qr_llm_evals.analysis.run import load_plan
from qr_llm_evals.analysis.run import run as run_analysis
from qr_llm_evals.api.deps import AppState, HostRun, State
from qr_llm_evals.api.errors import ApiError
from qr_llm_evals.api.gates import check_owner_can_analyse
from qr_llm_evals.api.ratelimit import RateLimited
from qr_llm_evals.api.schema import AnalyseResponse
from qr_llm_evals.cards.schedule import registered_plan_hash
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.client.openai_client import OpenAIClient
from qr_llm_evals.client.profiles import target_for
from qr_llm_evals.models.schema import ModelRef
from qr_llm_evals.runner.events import RunEvent, RunEventBus
from qr_llm_evals.runner.group_phase import GroupPhase, card_plans
from qr_llm_evals.store.artifacts import read_json, write_json, write_text

log = logging.getLogger("qr_llm_evals.api.analysis")

router = APIRouter(tags=["analysis"])

NARRATIVE_MAX_TOKENS = 2048
#: The states of a run that did not complete and that nothing is generating for. A run
#: waits in ``needs_keys`` after a restart of the backend, with no runner behind it.
PartialState = Literal["paused", "needs_keys", "aborted"]
PARTIAL_STATES: tuple[PartialState, ...] = get_args(PartialState)


def _partial_state(state: str) -> PartialState | None:
    """``state`` as one of :data:`PARTIAL_STATES`, or ``None`` for any other state."""
    return next((at_rest for at_rest in PARTIAL_STATES if at_rest == state), None)


#: The frozen analysis plan, next to ``study.json`` and shipped in the bundle.
PLAN_FILE = "prereg-plan.json"
#: One analysis computes at a time in the process; the others wait as ``queued``.
#: The statistics take a core, and a run that is generating needs the rest.
_ANALYSIS_SLOT = threading.Lock()


def _emit(live: HostRun, analysis_id: str, stage: str, **extra: Any) -> None:
    live.bus.emit(
        RunEvent(
            "analysis.progress",
            {"analysis_id": analysis_id, "stage": stage, **extra},
        )
    )


def archive_plan(study_path: Path, plan: StatisticalPlan) -> None:
    """Write ``plan`` beside the frozen study, unless a plan is already archived there.

    The archived file is the plan the analysis must equal, so the first one
    written stands: a later launch of the same study, or newer code, never
    replaces it.
    """
    path = study_path / PLAN_FILE
    if not path.is_file():
        path.write_text(plan.canonical_json() + "\n", encoding="utf-8", newline="\n")


def frozen_plan(state: AppState, study_id: str) -> StatisticalPlan:
    """The analysis plan the frozen study ``study_id`` is analysed with.

    A study without a design block is planned at its first analysis: the plan
    is a projection of the frozen config, and writing it beside the study
    makes the downloaded bundle re-analysable on its own.

    A designed study registered its plan. It was archived at launch and its
    hash is printed in the frozen pre-registration, so the archived file is
    checked against that hash, and a missing file is rebuilt only when the
    registry still projects the plan with exactly that hash. Otherwise this
    raises ``ValueError``: a plan built from a registry that has changed since
    the freeze is not the registered plan, and no verdict is read off it.
    """
    study_dir = state.store.study(study_id)
    path = study_dir.path / PLAN_FILE
    designed = (read_json(study_dir.study_json).get("config") or {}).get("design") is not None
    if not designed:
        if path.is_file():
            return load_plan(path)
        plan = StatisticalPlan.from_config(state.store.load_study(study_id), state.cards)
        archive_plan(study_dir.path, plan)
        return plan

    registered = registered_plan_hash(study_dir.prereg_md.read_text(encoding="utf-8"))
    if path.is_file():
        plan = load_plan(path)
        if registered is not None and plan.plan_hash != registered:
            raise ValueError(
                f"{PLAN_FILE} holds plan {plan.plan_hash}, but the frozen pre-registration "
                f"states plan {registered}"
            )
        return plan
    plan = StatisticalPlan.from_config(state.store.load_study(study_id), state.cards)
    if registered is None or plan.plan_hash != registered:
        stated = "states no plan hash" if registered is None else f"states plan {registered}"
        raise ValueError(
            f"{PLAN_FILE} of this designed study is missing and cannot be rebuilt: the "
            f"current eval registry gives plan {plan.plan_hash}, and the frozen "
            f"pre-registration {stated}. Restore the file from a bundle of the study"
        )
    archive_plan(study_dir.path, plan)
    return plan


def _custom_base_url(model: ModelRef) -> str | None:
    if model.provider == "custom" and model.id.startswith("custom:"):
        return model.id.removeprefix("custom:").split("#", 1)[0]
    return None


def _generate_narrative(
    state: AppState,
    live: HostRun,
    model: ModelRef,
    prompt: str,
) -> str:
    target = target_for(
        model.provider,
        _custom_base_url(model),
        vllm_origin=state.settings.vllm_origin,
    )
    api_key = live.secrets.get(target.secret_name or "") if target.needs_key else None
    if target.needs_key and not api_key:
        raise RuntimeError(f"narrative model needs the {target.secret_name!r} provider key")
    client = OpenAIClient(
        target.base_url,
        api_key=api_key,
        extra_headers=target.extra_headers,
        transport=state.analysis_transport,
    )
    completion = client.complete(
        {
            "model": model.served_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": NARRATIVE_MAX_TOKENS,
        }
    )
    state.usage.record_narrative(
        live.run_id, model.served_name, completion.usage, on_engine=model.provider == "qr_server"
    )
    if not completion.text.strip():
        raise RuntimeError("narrative model returned an empty response")
    return completion.text


def _record_narrative_manifest(
    output: Path,
    *,
    model: str,
    prompt_sha256: str,
    published: bool,
    offending_numbers: list[str],
) -> None:
    path = output / "manifest.json"
    manifest = read_json(path)
    manifest["narrative"] = {
        "model": model,
        "prompt_sha256": prompt_sha256,
        "published": published,
        "offending_numbers": offending_numbers,
    }
    write_json(path, manifest)


def _study_report(state: AppState, live: HostRun, analysis_id: str, **extra: Any) -> None:
    """Compute the report of the study's decision module for this analysis, if it has one.

    Called with the analysis slot held, after the tables are written. Never
    raises: the report is an addition to the analysis, and how it went is in
    its own record (``study_report/report.json``) and in the event.
    """
    run_record = live.read()
    decision = state.store.load_study(run_record.study_id).decision
    if decision is None:
        return
    _emit(live, analysis_id, "study_report", status="running", **extra)
    try:
        status = study_module.run_report(
            decision.module,
            live.run_store.run_dir.path,
            live.run_store.run_dir.analysis_dir(analysis_id),
            repo_root=state.repo_root,
            redact=live.secrets.redact,
        )
        outcome = str(status["status"])
        if outcome != "complete":
            log.error(
                "study report failed for %s: %s",
                run_record.run_id,
                status.get("reason"),
                extra={"run_id": run_record.run_id, "analysis_id": analysis_id},
            )
    except Exception:  # noqa: BLE001 - the tables are worth having without the report
        log.exception(
            "study report failed for %s",
            run_record.run_id,
            extra={"run_id": run_record.run_id, "analysis_id": analysis_id},
        )
        outcome = "failed"
    _emit(live, analysis_id, "study_report", status=outcome, **extra)


def _worker(state: AppState, live: HostRun, plan: StatisticalPlan) -> None:
    with _ANALYSIS_SLOT:
        _analyse(state, live, plan)


def _analyse(state: AppState, live: HostRun, plan: StatisticalPlan) -> None:
    run_record = live.read()
    summarised = False
    analysis_id = partial.analysis_id(plan.plan_hash, partial=False)
    try:
        _emit(live, analysis_id, "statistics", status="running")
        _open_groups(state, live)
        actual_id = run_analysis(
            live.run_store.study_dir.path,
            plan,
            run_id=run_record.run_id,
        )
        output = live.run_store.run_dir.analysis_dir(actual_id)
        _emit(live, actual_id, "statistics", status="complete")
        _study_report(state, live, actual_id)

        tables = load_tables(output / "tables")
        prereg_md = live.run_store.study_dir.prereg_md.read_text(encoding="utf-8")
        prompt = build_prompt(tables, prereg_md)
        digest = prompt_hash(prompt)
        _emit(live, actual_id, "narrative", status="running")
        try:
            draft = _generate_narrative(
                state,
                live,
                state.store.load_study(run_record.study_id).narrative_model,
                prompt,
            )
            summarised = True
            offending = verify_numbers(draft, tables)
            rendered = render_narrative(
                draft,
                model=state.store.load_study(run_record.study_id).narrative_model.served_name,
                prompt_sha256=digest,
                offending_numbers=offending,
            )
            published = not offending
        except Exception as err:  # noqa: BLE001 - tables remain public when prose generation fails
            log.exception(
                "narrative generation failed for %s",
                run_record.run_id,
                extra={"run_id": run_record.run_id, "analysis_id": actual_id},
            )
            offending = []
            published = False
            model_name = state.store.load_study(run_record.study_id).narrative_model.served_name
            rendered = (
                f"*LLM-written summary (model {model_name}, prompt hash {digest})*\n\n"
                "# Narrative withheld: generation failed\n\n"
                f"The statistical tables remain available. Reason: {type(err).__name__}.\n"
            )
        write_text(output / "narrative.md", rendered)
        model_name = state.store.load_study(run_record.study_id).narrative_model.served_name
        _record_narrative_manifest(
            output,
            model=model_name,
            prompt_sha256=digest,
            published=published,
            offending_numbers=offending,
        )
        _emit(
            live,
            actual_id,
            "narrative",
            status="complete" if published else "withheld",
            offending_numbers=offending,
        )
        if summarised:
            # The summary model answered, and nothing after it uses a provider
            # key (audit S-08). Dropped before the state is stored, so that
            # the record that says "complete" also says which keys are held.
            live.secrets.clear()
        live.set_state("complete", keys_present=live.secrets.keys_present())
        _emit(live, actual_id, "complete", status="complete")
    except Exception as err:  # noqa: BLE001 - background boundary must restore durable state
        log.exception(
            "analysis failed for %s",
            run_record.run_id,
            extra={"run_id": run_record.run_id, "analysis_id": analysis_id},
        )
        live.set_state("complete")
        _emit(
            live,
            analysis_id,
            "failed",
            status="failed",
            error=type(err).__name__,
        )


def _open_groups(state: AppState, live: HostRun) -> None:
    """Compute the groups that have all their replies and no values yet, before the tables.

    A complete group is never computed again, so this costs nothing on a run
    whose group phase ended; it fills the groups a run left open (a model that
    was missing when it judged, a stop) from the web, with no command on the
    box. A failure is logged: the tables are still worth having without them.
    """
    run_id = live.run_store.run_id
    try:
        study = state.store.load_study(live.read().study_id)
        plans = card_plans(live.run_store, study, state.cards, repo_root=state.repo_root)
        GroupPhase(
            live.run_store, redact=live.secrets.redact, repo_root=state.repo_root, workers=1
        ).run(plans)
    except Exception:  # noqa: BLE001 - the tables are still worth having without the groups
        log.exception(
            "group phase before the analysis failed for %s", run_id, extra={"run_id": run_id}
        )


def _partial_worker(state: AppState, live: HostRun, plan: StatisticalPlan) -> None:
    """Compute the partial analysis of a paused or aborted run; the run keeps its state.

    The groups that already have all their replies are computed first, so the
    tables include them. That writes group rows into the run folder, as the
    end of a run would: a complete group is final, and a group that misses a
    reply stays open for the resume. No narrative is asked of a model.
    """
    run_record = live.read()
    analysis_id = partial.analysis_id(plan.plan_hash, partial=True)
    try:
        _emit(live, analysis_id, "statistics", status="running", partial=True)
        _open_groups(state, live)
        actual_id = run_analysis(live.run_store.study_dir.path, plan, run_id=run_record.run_id)
        _study_report(state, live, actual_id, partial=True)
        _emit(live, actual_id, "complete", status="complete", partial=True)
    except Exception as err:  # noqa: BLE001 - background boundary; the run itself is untouched
        log.exception(
            "partial analysis failed for %s",
            run_record.run_id,
            extra={"run_id": run_record.run_id, "analysis_id": analysis_id},
        )
        _emit(live, analysis_id, "failed", status="failed", error=type(err).__name__, partial=True)
    finally:
        live.end_partial_analysis()


def _partial_slot_worker(state: AppState, live: HostRun, plan: StatisticalPlan) -> None:
    """A partial analysis waits for the one analysis slot of the process, as a full one does."""
    with _ANALYSIS_SLOT:
        _partial_worker(state, live, plan)


def _start_partial(
    state: AppState, live: HostRun, plan: StatisticalPlan, at_rest: PartialState
) -> AnalyseResponse:
    run_record = live.read()
    if not live.begin_partial_analysis():
        raise ApiError(409, "a partial analysis of this run is already running")
    analysis_id = partial.analysis_id(plan.plan_hash, partial=True)
    try:
        if live.bus.closed:
            live.bus = RunEventBus()
        _emit(live, analysis_id, "queued", status="queued", partial=True)
        threading.Thread(
            target=_partial_slot_worker,
            args=(state, live, plan),
            name=f"partial-analysis-{run_record.run_id}",
            daemon=True,
        ).start()
    except BaseException:
        live.end_partial_analysis()
        raise
    return AnalyseResponse(
        run_id=run_record.run_id,
        study_id=run_record.study_id,
        analysis_id=analysis_id,
        state=at_rest,
        partial=True,
    )


@router.post("/runs/{run_id}/analyse", response_model=AnalyseResponse, status_code=202)
async def analyse_run(run_id: str, live: HostRun, state: State) -> AnalyseResponse:
    run_record = live.read()
    if run_record.withdrawn:
        raise ApiError(409, "a withdrawn run cannot be analysed")
    if run_record.state == "analysing":
        raise ApiError(409, "analysis is already running")
    if run_record.state not in ("complete", *PARTIAL_STATES):
        raise ApiError(
            409,
            "run must be complete, or at rest (paused, needs_keys, aborted) for a partial "
            f"analysis (currently {run_record.state})",
        )
    at_rest = _partial_state(run_record.state)
    # A partial analysis writes no summary, so the quota does not hold it back.
    check_owner_can_analyse(
        state,
        run_record.owner_id,
        state.store.load_study(run_record.study_id),
        summarised=at_rest is None,
    )
    try:
        plan = frozen_plan(state, run_record.study_id)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as err:
        raise ApiError(409, f"frozen analysis plan is unavailable: {err}") from err
    try:
        state.analysis_limiter.take(run_id)
    except RateLimited as err:
        retry = max(1, int(err.retry_after_s + 0.999))
        raise ApiError(
            429,
            f"this run was analysed several times just now; retry in {retry}s",
            headers={"Retry-After": str(retry)},
        ) from err
    if at_rest is not None:
        return _start_partial(state, live, plan, at_rest)
    analysis_id = partial.analysis_id(plan.plan_hash, partial=False)
    # Generation closes its event bus. Analysis is a second producer phase and
    # therefore opens a fresh bus before exposing the analysing state.
    if live.bus.closed:
        live.bus = RunEventBus()
    live.set_state("analysing")
    _emit(live, analysis_id, "queued", status="queued")
    threading.Thread(
        target=_worker,
        args=(state, live, plan),
        name=f"analysis-{run_id}",
        daemon=True,
    ).start()
    return AnalyseResponse(
        run_id=run_id,
        study_id=run_record.study_id,
        analysis_id=analysis_id,
    )


__all__ = ["PLAN_FILE", "archive_plan", "frozen_plan", "registered_plan_hash", "router"]
