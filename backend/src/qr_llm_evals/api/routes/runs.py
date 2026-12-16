"""Run lifecycle routes (spec §2.4, §4.7, D-13, D-14).

``POST /runs`` (session or launch key)
    Quota check → the readiness report (one the server made: the report of
    ``POST /readiness`` the request names, or a check made now) → freeze the
    study (config + prereg, and for a designed study its analysis plan) →
    create the run record with the host token's hash and the report → put the
    BYO keys into the run's ``SecretBag``. Returns the host token exactly
    once. A study whose report does not let it start is refused and nothing
    is created. So is a study whose text still holds the mark
    ``TO_BE_CONFIRMED`` (``models.schema.UNCONFIRMED_MARK``), before anything
    else is asked. A study that is already frozen with the same config is not
    frozen again: it keeps its pre-registration and plan and gets the new run.
    A study takes runs only from the launcher who registered it.
``GET /runs/{id}``
    The stored record without its server-only fields (the launcher, the hash
    of the host token, which keys it holds) plus live facts from the
    registry. The record carries the run's ``halts`` (every stop by a result
    check) and its ``checks_version``.
``GET /runs/{id}/health``
    The health summary of the run (``store.health``): counts per arm and card,
    the halts and the cautions. Open, like ``GET /runs/{id}``.
``POST /runs/{id}/control`` (the run's owner, an admin, or the host token)
    ``start`` / ``pause`` / ``resume`` / ``abort``. ``start`` and ``resume`` are
    the only ways into ``running`` (AGENTS.md invariant 6), and both need a
    readiness report of the server's own that lets the study start: a start
    uses the run's report while it is younger than 30 minutes and makes a new
    check otherwise, a resume always makes a new one.
``POST /runs/{id}/keys`` (the run's owner, an admin, or the host token)
    Re-supply provider keys after a restart (``needs_keys`` → ``paused``).
"""

from __future__ import annotations

import logging
import secrets as _secrets
import sqlite3
from collections.abc import Mapping
from typing import Annotated

from fastapi import APIRouter, Header
from starlette.concurrency import run_in_threadpool

from qr_llm_evals.accounts.saved_keys import SavedKeyError
from qr_llm_evals.analysis import study_module
from qr_llm_evals.api.approvals import estimated_tokens, require_approval, spend
from qr_llm_evals.api.deps import (
    ActingOn,
    AppState,
    HostRun,
    LaunchAuth,
    Launcher,
    State,
    launched_by,
    launcher_id,
    new_host_token,
    run_actor,
    sha256_hex,
    take_generation_request,
)
from qr_llm_evals.api.errors import ApiError
from qr_llm_evals.api.gates import check_external_models, check_owner_can_generate, has_charged_arms
from qr_llm_evals.api.registry import Entry, LiveRun
from qr_llm_evals.api.reports import UnknownReport
from qr_llm_evals.api.routes.analysis import archive_plan, frozen_plan
from qr_llm_evals.api.routes.approvals import run_approvals
from qr_llm_evals.api.routes.readiness import make_report, refusal
from qr_llm_evals.api.routes.run_health import run_health
from qr_llm_evals.api.schema import (
    LaunchRequest,
    LaunchResponse,
    NoticeView,
    ProviderKeys,
    RunControlRequest,
    RunControlResponse,
    RunKeysRequest,
    RunKeysResponse,
    RunView,
)
from qr_llm_evals.cards.schema import EvalCard
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.keys.secrets import SecretBag, clean_provider_keys
from qr_llm_evals.models.schema import (
    UNCONFIRMED_MARK,
    StudyConfig,
    config_hash,
    unconfirmed_fields,
)
from qr_llm_evals.readiness import gate
from qr_llm_evals.readiness.check import run_fields
from qr_llm_evals.runner.control import RunControlError
from qr_llm_evals.runner.judge_phase import needs_study_judge
from qr_llm_evals.store.artifacts import read_json, write_text
from qr_llm_evals.store.bundle import derive_study_id, prereg_sha256
from qr_llm_evals.store.health import HealthSummary
from qr_llm_evals.store.paths import StudyDir
from qr_llm_evals.store.schema import Progress, ReadinessReport, Run

log = logging.getLogger("qr_llm_evals.api.runs")

router = APIRouter(tags=["runs"])

QUOTA_RETRY_AFTER_S = 60
RUN_ID_BYTES = 8


def new_run_id() -> str:
    return "run_" + _secrets.token_hex(RUN_ID_BYTES)


def _check_cards(state: AppState, config: StudyConfig) -> None:
    unknown = [c.card_id for c in config.cards if c.card_id not in state.cards]
    if unknown:
        raise ApiError(400, f"unknown cards: {unknown}", param="config.cards")
    unselectable = [c.card_id for c in config.cards if not _launchable(state.cards[c.card_id])]
    if unselectable:
        raise ApiError(
            400, f"cards not selectable in this registry: {unselectable}", param="config.cards"
        )


def _check_confirmed(config: StudyConfig) -> None:
    """Refuse a study that still says part of it is to be confirmed.

    A launch freezes the study and its pre-registration. A template marks what
    nobody has decided yet with ``UNCONFIRMED_MARK``; freezing it would register
    a proposal as the study. The refusal comes first, so nothing is checked,
    created or frozen for such a study.
    """
    left = unconfirmed_fields(config)
    if left:
        raise ApiError(
            400,
            f"this study is not confirmed: {', '.join(left)} still "
            f"{'holds' if len(left) == 1 else 'hold'} the mark {UNCONFIRMED_MARK}. A launch "
            "freezes the study and its pre-registration, so it is refused while the mark is "
            "there. Replace the marked text with what was decided and launch again",
            param="config",
        )


def _check_decision(state: AppState, config: StudyConfig) -> None:
    """Refuse a study whose decision module is not deployed or does not accept it.

    The module's constants are frozen with the study, and its report is
    computed only after the run. So the module is asked now, before anything
    is frozen: a study that names a module this server does not have, or
    constants the module cannot read, would otherwise be found out when its
    replies are paid for. Runs the module in a process of its own
    (:mod:`qr_llm_evals.analysis.study_module`).
    """
    if config.decision is None:
        return
    try:
        module = study_module.find(config.decision.module, state.repo_root)
    except study_module.StudyModuleError as err:
        raise ApiError(400, str(err), param="config.decision.module") from err
    try:
        problems = study_module.check(module, config.model_dump(mode="json"))
    except study_module.StudyModuleError as err:
        log.error("decision module check failed: %s", err, extra={"module": module.name})
        raise ApiError(500, f"the study's decision module could not be asked: {err}") from err
    if problems:
        raise ApiError(
            400,
            f"the decision module {module.name!r} does not accept this study: "
            + "; ".join(problems),
            param="config.decision.settings",
        )


def _write_registration(
    state: AppState, study_dir: StudyDir, config: StudyConfig, plan_hash: str, prereg_hash: str
) -> None:
    """Write the registration text of a study that was just frozen, beside the study.

    The text is the decision module's: the hashes of the frozen study, what
    each one fixes and how anyone recomputes it. It is derived from the frozen
    files, so a failure here refuses nothing: the study is frozen either way,
    and the study's own script writes the same text from the downloaded study.
    """
    if config.decision is None or study_dir.registration_md.is_file():
        return
    hashes = {
        "config_hash": config_hash(config),
        "plan_hash": plan_hash,
        "prereg_hash": prereg_hash,
    }
    try:
        module = study_module.find(config.decision.module, state.repo_root)
        text = study_module.registration(
            module, config.model_dump(mode="json"), hashes, state.commit
        )
        write_text(study_dir.registration_md, text)
    except (study_module.StudyModuleError, OSError) as err:
        log.error(
            "registration text was not written: %s", err, extra={"study_id": study_dir.study_id}
        )


def _launchable(card: EvalCard) -> bool:
    """May a study name this card?

    ``selectable`` says whether a person may tick the card on its own. The
    derived cards (Tier 0 and the stream-deviation windows) are not: they
    generate nothing and are computed from the records of the other cards, so
    they only make sense inside a study that lists them next to those cards.
    Such a study must still be launchable, which is how Study 1 and the thesis
    study are written. A planned card is never launchable.
    """
    if card.selectable:
        return True
    return card.status == "implemented" and card.dataset.scheme == "derived"


def _check_judge_key(state: AppState, config: StudyConfig, keys: Mapping[str, str]) -> None:
    """Refuse a study the shared judge must score when no Anthropic key came with it.

    The judge runs on the launching user's own key. Without this check the
    run would generate everything and only then stop for the key.
    """
    cards = [state.cards[c.card_id] for c in config.cards]
    if needs_study_judge(cards) and not keys.get("anthropic"):
        raise ApiError(
            400,
            "this study has evals scored by an LLM judge, which runs on your own Anthropic "
            "key; add the key (provider_keys.anthropic) and launch again",
            param="provider_keys",
        )


def _check_quota(state: AppState, quota_id: str) -> None:
    active = state.store.index.count_active_runs(quota_id)
    limit = state.settings.max_active_runs_per_key
    if active >= limit:
        raise ApiError(
            429,
            f"this launch key already has {active} active run(s) (limit {limit}); "
            "finish or abort one before launching another",
            headers={"Retry-After": str(QUOTA_RETRY_AFTER_S)},
        )


def _check_token_quota(state: AppState, launcher: Launcher, body: LaunchRequest) -> None:
    """Refuse a full run whose estimate the owner's remaining budget cannot cover.

    :func:`check_owner_can_generate` has already refused a spent budget. Only
    qr-server arms are charged. A pilot is not held to the estimate, so it
    only needs a budget that is not already spent. That is a choice, not a
    saving: the run kind does not shorten a run, and a pilot generates the
    study exactly as it is configured. Any run that outgrows the budget is
    paused when it reaches zero (:mod:`qr_llm_evals.api.usage`); two launches
    at once are not reserved against each other, and that pause is what bounds
    the overshoot.
    """
    if launcher.owner_id is None or body.kind != "full" or not has_charged_arms(body.config):
        return
    quota = state.usage.quota_for(launcher.owner_id)
    if quota is None or quota.limit is None:
        return  # no limit: an account has one only when an admin set it
    needed = estimated_tokens(state, body.config)
    remaining = quota.remaining or 0
    if needed > remaining:
        raise ApiError(
            403,
            f"this study is estimated at {needed:,} qr-server generation tokens but the "
            f"account has {remaining:,} left of {quota.limit:,}; reduce the study or ask an "
            "admin to raise the quota",
        )


def _provider_keys(provider_keys: ProviderKeys) -> dict[str, str]:
    """The keys of a request, checked; nothing is registered or kept yet."""
    try:
        return clean_provider_keys({str(slot): key for slot, key in provider_keys.items()})
    except ValueError as err:
        raise ApiError(400, str(err), param="provider_keys") from err


def _with_saved_key(
    state: AppState, body: LaunchRequest, key: Launcher, keys: dict[str, str]
) -> dict[str, str]:
    """The launch's keys, with the account's saved judge key when the launch asks for it.

    Asked before anything else of the keys, so a launch that cannot have the
    saved key, or cannot save the one it brings, is refused before it costs.
    The plaintext goes into the keys of this launch and from there only into
    the run's ``SecretBag``.
    """
    if not (body.use_saved_key or body.save_key):
        return keys
    if key.owner_id is None:
        raise ApiError(400, "a saved key needs a signed-in account", param="use_saved_key")
    if not state.saved_keys.enabled:
        raise ApiError(400, "this server does not save keys", param="use_saved_key")
    if body.use_saved_key and body.save_key:
        raise ApiError(400, "use the saved key or save a new one, not both", param="save_key")
    if body.save_key:
        if "anthropic" not in keys:
            raise ApiError(400, "there is no anthropic key to save", param="save_key")
        return keys
    if "anthropic" in keys:
        raise ApiError(
            400,
            "an anthropic key came with the launch and the saved one was asked for",
            param="use_saved_key",
        )
    try:
        return {**keys, "anthropic": state.saved_keys.reveal(key.owner_id, "anthropic")}
    except SavedKeyError as err:
        raise ApiError(409, str(err), param="use_saved_key") from err


def _save_key(state: AppState, key: Launcher, keys: Mapping[str, str]) -> None:
    """Save the launch's judge key for the account; the run is created whatever happens here."""
    assert key.owner_id is not None  # _with_saved_key refused a launch without an account
    try:
        saved = state.saved_keys.save(key.owner_id, "anthropic", keys["anthropic"])
    except SavedKeyError as err:
        log.warning(
            "the launch's key was not saved: %s",
            err,
            extra={"event": "auth.saved_key", "user_id": key.owner_id},
        )
        return
    log.info(
        "key saved",
        extra={
            "event": "auth.saved_key",
            "user_id": key.owner_id,
            "provider": "anthropic",
            "fingerprint": saved.fingerprint,
        },
    )


def _frozen_study(state: AppState, config: StudyConfig) -> StudyDir | None:
    """The study already frozen with exactly this config; ``None`` if there is none."""
    try:
        study_dir = state.store.study(derive_study_id(config))
    except FileNotFoundError:
        return None
    recorded = read_json(study_dir.study_json).get("config_hash")
    return study_dir if recorded == config_hash(config) else None


def _check_registered_by(state: AppState, study_dir: StudyDir, launcher: Launcher) -> None:
    """Refuse a new run of a study that somebody else registered.

    A study is identified by its config alone, and a frozen config is public.
    A run added by anybody else would be filed under the study, appear in its
    bundle and its results, and could not be withdrawn by the study's owner;
    in a designed study it could also use up the one confirmatory run, or
    stand before it. A study therefore takes runs only from the launcher of
    the runs it has, whether it has a design block or not.
    """
    ours = launcher_id(launcher)
    for run_id in study_dir.run_ids():
        try:
            run = state.store.run(study_dir.study_id, run_id).read_run()
        except (OSError, ValueError):
            continue  # an unreadable record names no launcher
        if launched_by(run.owner_id, run.key_name) != ours:
            raise ApiError(
                409,
                f"study {study_dir.study_id!r} was registered by another account, and only "
                "that account can add runs to it. To run this design as your own study, "
                "change its title or its creation time (created_at) and launch it again; "
                "it is then registered under your account as a study of its own.",
                param="config",
            )


def _document_is_stale(
    state: AppState, body: LaunchRequest, report: ReadinessReport, frozen_hash: str
) -> bool:
    """Whether the document the host exported belongs to another study than the frozen one.

    The pre-registration prints the readiness report it was rendered with, so
    the same study rendered at another time has other bytes and another hash.
    That is not a stale document: the config is the frozen one, and the frozen
    document is the one the run is recorded under. The host's hash is
    therefore taken as this study's when it is the frozen document's, or that
    of this config rendered with this launch's report, or with no report (a
    host that launches without naming a report cannot know the one the server
    then makes). The flag is raised for any other hash, and when the host
    presented none.
    """
    if body.prereg_hash is None:
        return True
    if body.prereg_hash == frozen_hash:
        return False
    try:
        rendered = {
            prereg_sha256(state.prereg_renderer(body.config, with_report))
            for with_report in (report, None)
        }
    except ValueError:
        return True  # nothing to compare the host's hash with
    return body.prereg_hash not in rendered


async def _launch_report(state: AppState, body: LaunchRequest, key: Launcher) -> ReadinessReport:
    """The readiness report this launch goes by: always one the server made, and one that passes.

    The request names a report of ``POST /readiness`` by its id, or names none
    and the check is made now. Either way the report is the server's own copy.
    A report that does not let the study start refuses the launch.
    """
    if body.readiness_id is None:
        report = await make_report(state, body.config)
    else:
        try:
            report = state.reports.get(
                body.readiness_id,
                config_hash=config_hash(body.config),
                launcher=launcher_id(key),
                now=state.clock(),
            )
        except UnknownReport as err:
            raise ApiError(409, str(err), type_="readiness_error", param="readiness_id") from err
    reasons = gate.blocking(report, body.config)
    if reasons:
        raise refusal(reasons, what="be launched")
    return report


@router.post("/runs", response_model=LaunchResponse, status_code=201)
async def launch_run(body: LaunchRequest, state: State, key: LaunchAuth) -> LaunchResponse:
    _check_confirmed(body.config)
    _check_cards(state, body.config)
    keys = _with_saved_key(state, body, key, _provider_keys(body.provider_keys))
    check_external_models(state, body.config)
    _check_quota(state, key.quota_id)
    check_owner_can_generate(state, key.owner_id, body.config)
    _check_token_quota(state, key, body)
    _check_judge_key(state, body.config, keys)
    take_generation_request(state, key)
    # The study's own decision module runs in a child process: asked last of the
    # checks that need no engine, so a launch the cheap checks refuse starts none.
    await run_in_threadpool(_check_decision, state, body.config)

    study_dir = _frozen_study(state, body.config)
    if study_dir is not None:
        _check_registered_by(state, study_dir, key)
        if body.config.design is not None:
            try:
                # The registered plan, checked against the frozen document. A
                # plan file lost since the first launch is restored only if the
                # registry still gives the registered plan.
                frozen_plan(state, study_dir.study_id)
            except (OSError, ValueError) as err:
                raise ApiError(
                    409, f"frozen analysis plan is unavailable: {err}", param="config"
                ) from err

    # Everything that can refuse without the engine has been asked. The report
    # may be made now, which takes seconds and lets other requests in.
    report = await _launch_report(state, body, key)
    _check_quota(state, key.quota_id)

    if study_dir is not None:
        # A relaunch: a pilot and then the full run, or a run after an aborted
        # one. The study was registered at its first launch and stays as it is.
        # Nothing is frozen or compared with the frozen document here, because
        # a document rendered now carries this launch's readiness report and
        # would never equal it.
        frozen_hash = study_dir.prereg_sha256.read_text(encoding="utf-8").split()[0]
        prereg_stale = _document_is_stale(state, body, report, frozen_hash)
        if body.config.decision is not None and not study_dir.registration_md.is_file():
            # Frozen before its registration text could be written: write it now.
            try:
                registered = frozen_plan(state, study_dir.study_id).plan_hash
            except (OSError, ValueError):
                registered = None
            if registered is not None:
                await run_in_threadpool(
                    _write_registration, state, study_dir, body.config, registered, frozen_hash
                )
    else:
        try:
            prereg_md = state.prereg_renderer(body.config, report)
            # A designed study's verdicts are read off its plan. The plan is built
            # before anything is frozen, so a design the plan refuses leaves no
            # study behind, and it is archived with the study instead of at the
            # first analysis, so code deployed in between cannot change it. So is
            # the plan of a study with a decision module: its registration text
            # states the plan's hash. A study with neither keeps the lazy write.
            plan = (
                StatisticalPlan.from_config(body.config, state.cards)
                if body.config.design is not None or body.config.decision is not None
                else None
            )
        except ValueError as err:
            raise ApiError(400, str(err), param="config") from err
        try:
            study_dir = state.store.freeze_study(body.config, prereg_md)
        except FileExistsError as err:
            raise ApiError(409, str(err), param="config") from err
        if plan is not None:
            archive_plan(study_dir.path, plan)
        # The hash of the prereg frozen with this config; the host's exported
        # hash must be of this config, otherwise the config changed after the
        # prereg was rendered.
        frozen_hash = study_dir.prereg_sha256.read_text(encoding="utf-8").split()[0]
        prereg_stale = _document_is_stale(state, body, report, frozen_hash)
        if plan is not None:
            await run_in_threadpool(
                _write_registration, state, study_dir, body.config, plan.plan_hash, frozen_hash
            )

    host_token = new_host_token()
    # The keys are registered for redaction only now, when nothing can refuse
    # the launch any more, and are let go of again if creating the run fails.
    secrets = SecretBag(keys)
    try:
        run = Run(
            run_id=new_run_id(),
            study_id=study_dir.study_id,
            kind=body.kind,
            state="created",
            created_at=state.clock(),
            key_name=key.quota_id,
            owner_id=key.owner_id,
            host_token_hash=sha256_hex(host_token),
            prereg_hash=frozen_hash,
            config_hash=config_hash(body.config),
            prereg_stale=prereg_stale,
            keys_present=secrets.keys_present(),
            # The server's own report is the run's: the runner reads tier0_source
            # and determinism_tier from the record.
            **run_fields(report),
        )
        live = state.registry.register(state.store.create_run(run), secrets)
        live.note_readiness(report, purpose="launch", blocking=[])
    except BaseException:
        secrets.clear()
        raise
    if body.save_key:
        _save_key(state, key, keys)
    log.info(
        "run launched",
        extra={
            "event": "run.launched",
            "run_id": run.run_id,
            "study_id": run.study_id,
            "kind": run.kind,
            "key_name": run.key_name,
            "owner_id": run.owner_id,
            "keys_present": run.keys_present,
            "prereg_stale": prereg_stale,
        },
    )
    return LaunchResponse(
        run_id=run.run_id,
        study_id=run.study_id,
        host_token=host_token,
        join_code=None,
        prereg_stale=prereg_stale,
    )


@router.get("/runs/{run_id}", response_model=RunView)
async def get_run(
    run_id: str,
    state: State,
    authorization: Annotated[str | None, Header()] = None,
    x_host_token: Annotated[str | None, Header()] = None,
) -> RunView:
    run_store = state.run_store(run_id)
    live = state.registry.get(run_id)
    run = run_store.read_run()
    # The route stays open; the proofs a request brings only decide whether
    # this visitor may act on the run, and a stale one makes a visitor.
    actor = run_actor(state, run, authorization, x_host_token)
    quota = state.usage.quota_for(run.owner_id) if run.owner_id is not None else None
    # The live counters. run.json is written on a state change and every half
    # minute while generating, and a page that opens between two writes should
    # not show older numbers than the events it then receives.
    try:
        counted = run_store.progress()
    except sqlite3.Error:  # the index is a convenience; the file's own numbers stand
        counted = Progress()
    live_progress = {"progress": counted} if counted.by_arm else {}
    return RunView(
        # This route is open: the launcher, the host token's hash and the keys
        # the run holds stay on the server.
        run=run.public().model_copy(update=live_progress),
        owner_quota_exhausted=quota is not None and quota.exhausted,
        can_control=actor is not None,
        approvals=run_approvals(state, actor, run),
        live=live is not None and live.thread_alive,
        control_state=live.control.state if live is not None else None,
        subscribers=live.bus.subscriber_count if live is not None else 0,
        readiness=run_store.read_readiness(),
        notices=[
            NoticeView(
                kind=delivery.kind,  # type: ignore[arg-type]
                state=delivery.state,
                recipients=delivery.recipients,
                attempts=delivery.attempts,
                queued_at=delivery.queued_at,
                sent_at=delivery.sent_at,
                error=delivery.error,
            )
            for delivery in state.notices.deliveries(run_id)
        ],
    )


@router.get("/runs/{run_id}/health", response_model=HealthSummary)
def get_run_health(run_id: str, state: State) -> HealthSummary:
    """What the run folder holds and what a reader should be careful about.

    As open as ``GET /runs/{id}``: the summary holds counts, the halts and
    sentences the harness wrote, and nothing about the launching account. It
    reads every stored row, so the handler runs on a worker thread.
    """
    return run_health(state.run_store(run_id))


async def _enter(state: AppState, live: LiveRun, action: Entry) -> Run:
    """Start or resume a run, under a readiness report of the server's own that lets it.

    A start goes by the report the run was created with while that is younger
    than ``gate.READINESS_MAX_AGE``; otherwise, and for every resume, the
    check is made again now. The new report is kept either way
    (``readiness_log.jsonl``); it becomes the run's report only when it lets
    the study start, and the run is refused when it does not. Nothing is
    generated for a run that could not start anyway, and no check is made
    while a reply of the run is still in flight.

    One run generates at a time on a backend (``RunRegistry.entering``): a
    start or a resume beside a run that generates is refused before anything
    else is looked at, with the id of that run. A readiness check of another
    study that is generating on the engine refuses it too: the run would send
    its first replies beside that check's probes.
    """
    with state.registry.entering(live, action):
        record = live.check(action)
        study = state.store.load_study(record.study_id)
        check_owner_can_generate(state, record.owner_id, study)
        report = record.readiness
        if action == "resume" or report is None or gate.expired(report, state.clock()):
            live.check_at_rest()
            report = await make_report(state, study, for_run=live)
            reasons = gate.blocking(report, study)
            live.note_readiness(report, purpose=action, blocking=reasons)
        else:
            reasons = gate.blocking(report, study)
        if reasons:
            raise refusal(reasons, what=action)
        # Held until the run's thread is alive: a check that takes the lock
        # after this finds the run generating and is refused.
        if not state.reports.engine.acquire(blocking=False):
            raise RunControlError(
                "a readiness check is generating on the engine, and a run is not started "
                f"beside it; {action} this run when the check has ended"
            )
        try:
            if action == "start":
                return live.start(state.orchestrator_factory)
            return live.resume(state.orchestrator_factory)
        finally:
            state.reports.engine.release()


@router.post("/runs/{run_id}/control", response_model=RunControlResponse)
async def control_run(
    run_id: str, body: RunControlRequest, acting: ActingOn, state: State
) -> RunControlResponse:
    live = acting.live
    # Pause is never gated; start, resume and abort may need an admin's approval.
    approval = (
        require_approval(state, acting.actor, live.read(), body.action)
        if body.action != "pause"
        else None
    )
    try:
        if body.action == "start" or body.action == "resume":
            run = await _enter(state, live, body.action)
        elif body.action == "pause":
            run = live.pause()
            for controller in state.sessions.for_run(run_id):
                controller.stop()
        else:
            run = live.abort()
            for controller in state.sessions.for_run(run_id):
                controller.stop()
    except RunControlError as err:
        raise ApiError(409, str(err), param="action") from err
    spend(state, approval)
    log.info(
        "run control",
        extra={
            "event": "run.control",
            "run_id": run_id,
            "action": body.action,
            "by": acting.actor.name,
            "via": acting.actor.via,
            "approval_id": approval.approval_id if approval is not None else None,
        },
    )
    return RunControlResponse(run_id=run_id, action=body.action, state=run.state)


@router.post("/runs/{run_id}/keys", response_model=RunKeysResponse)
async def supply_keys(run_id: str, body: RunKeysRequest, live: HostRun) -> RunKeysResponse:
    keys = _provider_keys(body.provider_keys)
    if not keys:
        raise ApiError(400, "no keys supplied", param="provider_keys")
    try:
        run = live.supply_keys(keys)
    except RunControlError as err:
        raise ApiError(409, str(err), param="provider_keys") from err
    log.info(
        "run keys supplied",
        extra={"event": "run.keys", "run_id": run_id, "keys_present": run.keys_present},
    )
    return RunKeysResponse(
        run_id=run_id, keys_present=run.keys_present, state=run.state, needs_keys=run.needs_keys
    )


__all__ = ["new_run_id", "router"]
