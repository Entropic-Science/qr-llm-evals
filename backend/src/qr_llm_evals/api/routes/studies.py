"""Public study results/downloads and host-authorised withdrawal."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Header, Request
from fastapi.responses import FileResponse

from qr_llm_evals.analysis import study_module
from qr_llm_evals.analysis.endpoints import excluded_refs
from qr_llm_evals.analysis.partial import is_partial_id
from qr_llm_evals.api.approvals import require_approval, spend
from qr_llm_evals.api.deps import State, check_actor, run_actor
from qr_llm_evals.api.errors import ApiError
from qr_llm_evals.api.ratelimit import enforce
from qr_llm_evals.api.routes.run_health import run_counts
from qr_llm_evals.api.schema import (
    RunHealthCounts,
    StudyView,
    WithdrawRequest,
    WithdrawResponse,
)
from qr_llm_evals.runner.events import RunEvent
from qr_llm_evals.store.artifacts import (
    COMPLETED_FINISH_REASONS,
    iter_card_dirs,
    iter_jsonl,
    read_json,
)
from qr_llm_evals.store.paths import StudyDir, safe_segment
from qr_llm_evals.store.schema import Run

router = APIRouter(tags=["studies"])

IMMUTABLE_CACHE = "public, max-age=31536000, immutable"
REVALIDATE_CACHE = "public, max-age=0, must-revalidate"


def _safe(value: str, what: str) -> str:
    try:
        return safe_segment(value, what=what)
    except ValueError as err:
        raise ApiError(404, str(err)) from err


def _study(state: State, study_id: str) -> StudyDir:
    try:
        return state.store.study(_safe(study_id, "study_id"))
    except FileNotFoundError as err:
        raise ApiError(404, f"study {study_id!r} not found", param="study_id") from err


def _file(
    path: Path,
    media_type: str,
    *,
    immutable: bool = True,
    filename: str | None = None,
) -> FileResponse:
    if not path.is_file():
        raise ApiError(404, f"result artifact {path.name!r} not found")
    headers = {"Cache-Control": IMMUTABLE_CACHE if immutable else REVALIDATE_CACHE}
    return FileResponse(path, media_type=media_type, headers=headers, filename=filename)


def _keeps(analysis_id: str) -> bool:
    """Whether the files of an analysis may be cached for good.

    Those of a partial analysis may not: it is computed again when the run has
    more replies, under the same name.
    """
    return not is_partial_id(analysis_id)


def _public_run(run: Run) -> dict[str, object]:
    return run.public().model_dump(mode="json")


def _analysis(study_dir: StudyDir, analysis_id: str, run_id: str | None = None) -> Path:
    aid = _safe(analysis_id, "analysis_id")
    run_ids = [_safe(run_id, "run_id")] if run_id is not None else study_dir.run_ids()
    matches = [study_dir.run(rid).analysis_dir(aid) for rid in run_ids]
    existing = [path for path in matches if path.is_dir()]
    if len(existing) != 1:
        raise ApiError(404, f"analysis {analysis_id!r} not found uniquely")
    return existing[0]


SOURCE_LABELS = frozenset(
    {
        "quantum",
        "seeded_prng",
        "system_prng",
        "seeded_prng_biased",
        "resampled_prng",
        "provider_prng",
        "server_uniform_prng",
        "server_markov_prng",
    }
)


def _provenance(run_dir: Path) -> list[dict[str, object]]:
    """The arm ledger: per arm and source label, how many samples and what became of them.

    Counts and source labels only, never prompts or provider metadata. A sample
    is counted once, however often it was tried, under the label of its
    completed reply, or of its last attempt when none completed.

    * **tainted**: ``taints.jsonl`` names the sample. That is the record the
      health summary counts. The ledger lists only samples that have a
      generation row, so the column adds up to the summary's number except
      for a taint whose sample has no row (taints are written first, and a
      crash between the two appends leaves one): the summary counts that
      sample and the ledger has no line for it. A row that itself reports an
      engine fallback, or a degraded source under the quantum label, counts
      too (a run folder without a taint file).
    * **excluded**: the clean analysis leaves the sample out for a taint. This
      is the analysis's own rule (``excluded_refs``), so a sample whose failed
      attempt was tried again and completed is tainted and not excluded.
    * **failed**: no attempt completed (the store writes ``error`` and ``abort``).

    A sample keeps the quantum label only when its completed row says
    ``quantum`` and it is neither excluded nor reported as a fallback by its
    own row; otherwise it is listed as unverified.
    """
    tainted_refs = {
        row["sample_ref"]
        for row in iter_jsonl(run_dir / "taints.jsonl")
        if isinstance(row.get("sample_ref"), str)
    }
    # (arm, sample) -> (completed, provenance of the row that decides the label)
    samples: dict[tuple[str, str], tuple[bool, dict[str, object]]] = {}
    for arm_id, card_id, card_dir in iter_card_dirs(run_dir):
        for number, row in enumerate(iter_jsonl(card_dir / "generations.jsonl")):
            ref = row.get("sample_ref")
            # A row without a ref (older fixtures) is a sample of its own.
            key = (arm_id, ref if isinstance(ref, str) else f"{card_id}#{number}")
            completed = row.get("finish_reason") in COMPLETED_FINISH_REASONS
            if completed or not samples.get(key, (False, {}))[0]:
                provenance = row.get("provenance")
                samples[key] = (completed, provenance if isinstance(provenance, dict) else {})
    excluded = excluded_refs(
        run_dir, {ref for (_, ref), (completed, _) in samples.items() if completed}
    )
    counts: dict[tuple[str, str], list[int]] = {}
    # What the requests asked of the entropy and which cards or controls served them,
    # from the rows that record it (spec 9.5); rows written before have neither.
    asked: dict[tuple[str, str], dict[str, None]] = {}
    served: dict[tuple[str, str], dict[str, None]] = {}
    for (arm_id, ref), (completed, provenance) in samples.items():
        recorded = provenance.get("source_label")
        label = (
            recorded if isinstance(recorded, str) and recorded in SOURCE_LABELS else "unavailable"
        )
        row_reports_fallback = bool(
            provenance.get("engine_fallback_delta", 0)
            or (label == "quantum" and provenance.get("engine_degraded", False))
        )
        clean = (
            completed
            and ref not in excluded
            and not row_reports_fallback
            and provenance.get("quantum") is True
        )
        if label == "quantum" and not clean:
            label = "unverified"
        values = counts.setdefault((arm_id, label), [0, 0, 0, 0])
        conditioning = provenance.get("conditioning")
        if isinstance(conditioning, str):
            asked.setdefault((arm_id, label), {})[conditioning] = None
        devices = provenance.get("entropy_devices")
        for device in devices if isinstance(devices, list) else ():
            if isinstance(device, str):
                served.setdefault((arm_id, label), {})[device] = None
        values[0] += 1
        values[1] += int(ref in tainted_refs or row_reports_fallback)
        values[2] += int(ref in excluded)
        values[3] += int(not completed)
    return [
        {
            "arm_id": arm_id,
            "source_label": label,
            "quantum": label == "quantum",
            "samples": values[0],
            "tainted_samples": values[1],
            "excluded_samples": values[2],
            "failed_samples": values[3],
            **(
                {"conditioning": sorted(asked[(arm_id, label)])} if (arm_id, label) in asked else {}
            ),
            **(
                {"entropy_devices": sorted(served[(arm_id, label)])}
                if (arm_id, label) in served
                else {}
            ),
        }
        for (arm_id, label), values in sorted(counts.items())
    ]


def _health_counts(state: State, study_id: str, run_id: str) -> RunHealthCounts | None:
    """The run's sample counts from its health summary; nothing when it has no summary."""
    try:
        return run_counts(state.store.run(study_id, run_id))
    except FileNotFoundError:
        return None  # the index lists a run whose folder is not there


@router.get("/studies/{study_id}/analysis/{analysis_id}/index")
def get_analysis_index(
    study_id: str, analysis_id: str, state: State, run_id: str | None = None
) -> dict[str, object]:
    study_dir = _study(state, study_id)
    output = _analysis(study_dir, analysis_id, run_id)
    if not (output / "manifest.json").is_file() or not (output / "plan.json").is_file():
        raise ApiError(404, "analysis artifacts are not ready")
    run_dir = output.parent.parent
    counts = _health_counts(state, study_dir.study_id, run_dir.name)
    return {
        "plan": read_json(output / "plan.json"),
        "manifest": read_json(output / "manifest.json"),
        "tables": sorted(path.stem for path in (output / "tables").glob("*.json")),
        "figures": sorted(path.stem for path in (output / "figures").glob("*.svg")),
        "provenance": _provenance(run_dir),
        # The report of the study's decision module for this analysis: how it
        # went, its files and its figures. ``None`` for a study without one.
        "study_report": study_module.read_status(output),
        # The analysed run's sample counts, from its health summary.
        "health": None if counts is None else counts.model_dump(mode="json"),
    }


@router.get("/studies/{study_id}/analysis/{analysis_id}/plan.json")
def get_analysis_plan(
    study_id: str, analysis_id: str, state: State, run_id: str | None = None
) -> FileResponse:
    return _file(
        _analysis(_study(state, study_id), analysis_id, run_id) / "plan.json", "application/json"
    )


@router.get("/studies/{study_id}/analysis/{analysis_id}/manifest.json")
def get_analysis_manifest(
    study_id: str, analysis_id: str, state: State, run_id: str | None = None
) -> FileResponse:
    return _file(
        _analysis(_study(state, study_id), analysis_id, run_id) / "manifest.json",
        "application/json",
        immutable=False,
    )


@router.get("/studies/{study_id}/LICENSE-data")
def get_data_licence(study_id: str, state: State) -> FileResponse:
    return _file(_study(state, study_id).licence_data, "text/plain", filename="LICENSE-data")


@router.get("/studies/{study_id}", response_model=StudyView)
def get_study(study_id: str, state: State) -> StudyView:
    """The frozen study and its runs. Each run carries its halts and ``checks_version``.

    ``health`` holds each run's sample counts from its health summary, which
    reads the stored rows, so the handler runs on a worker thread.
    """
    study_dir = _study(state, study_id)
    runs = state.store.list_runs(study_id=study_id)
    analyses = {
        run.run_id: (
            sorted(
                path.name
                for path in study_dir.run(run.run_id).analysis_root.iterdir()
                if path.is_dir()
            )
            if study_dir.run(run.run_id).analysis_root.is_dir()
            else []
        )
        for run in runs
    }
    return StudyView(
        study_id=study_id,
        study=read_json(study_dir.study_json),
        runs=[_public_run(run) for run in runs],
        health={
            run.run_id: found
            for run in runs
            if (found := _health_counts(state, study_id, run.run_id)) is not None
        },
        analyses=analyses,
        withdrawn=bool(runs) and all(run.withdrawn for run in runs),
        unreadable=state.store.study_note(study_id),
        registration=study_dir.registration_md.is_file(),
    )


@router.get("/studies/{study_id}/analysis/{analysis_id}/tables/{name}")
def get_table(
    study_id: str, analysis_id: str, name: str, state: State, run_id: str | None = None
) -> FileResponse:
    output = _analysis(_study(state, study_id), analysis_id, run_id)
    table = _safe(name.removesuffix(".json"), "table name") + ".json"
    return _file(output / "tables" / table, "application/json", immutable=_keeps(analysis_id))


@router.get("/studies/{study_id}/analysis/{analysis_id}/figures/{name}.svg")
def get_figure(
    study_id: str, analysis_id: str, name: str, state: State, run_id: str | None = None
) -> FileResponse:
    output = _analysis(_study(state, study_id), analysis_id, run_id)
    figure = _safe(name, "figure name") + ".svg"
    return _file(output / "figures" / figure, "image/svg+xml", immutable=_keeps(analysis_id))


@router.get("/studies/{study_id}/analysis/{analysis_id}/narrative.md")
def get_narrative(
    study_id: str, analysis_id: str, state: State, run_id: str | None = None
) -> FileResponse:
    output = _analysis(_study(state, study_id), analysis_id, run_id)
    return _file(
        output / "narrative.md", "text/markdown; charset=utf-8", immutable=_keeps(analysis_id)
    )


def _report_file(output: Path, listed: str, name: str) -> Path:
    """The file ``name`` of a finished study report, if its record lists it under ``listed``.

    Only what the record of a completed report names is served: a report that
    failed, or one that is being computed, may lie beside files of an earlier one.
    """
    status = study_module.read_status(output)
    if status is None or status.get("status") != "complete" or name not in status.get(listed, ()):
        raise ApiError(404, f"study report artifact {name!r} not found")
    return study_module.report_dir(output)


#: The media type of a study report's file, by its suffix.
_REPORT_MEDIA = {".json": "application/json", ".md": "text/markdown; charset=utf-8"}


@router.get("/studies/{study_id}/analysis/{analysis_id}/study-report/figures/{name}.svg")
def get_study_report_figure(
    study_id: str, analysis_id: str, name: str, state: State, run_id: str | None = None
) -> FileResponse:
    """A figure of the study's own decision report, drawn by the study's script."""
    output = _analysis(_study(state, study_id), analysis_id, run_id)
    figure = _safe(name, "figure name")
    folder = _report_file(output, "figures", figure) / study_module.FIGURES_DIR
    return _file(folder / f"{figure}.svg", "image/svg+xml", immutable=_keeps(analysis_id))


@router.get("/studies/{study_id}/analysis/{analysis_id}/study-report/{name}")
def get_study_report_file(
    study_id: str, analysis_id: str, name: str, state: State, run_id: str | None = None
) -> FileResponse:
    """A file of the study's own decision report (JSON or Markdown), as the script wrote it."""
    output = _analysis(_study(state, study_id), analysis_id, run_id)
    suffix = Path(name).suffix
    if suffix not in _REPORT_MEDIA:
        raise ApiError(404, f"study report artifact {name!r} not found")
    wanted = _safe(name.removesuffix(suffix), "study report file") + suffix
    folder = _report_file(output, "files", wanted)
    return _file(
        folder / wanted, _REPORT_MEDIA[suffix], immutable=_keeps(analysis_id), filename=wanted
    )


@router.get("/studies/{study_id}/registration.md")
def get_registration(study_id: str, state: State) -> FileResponse:
    """The registration text of a study with a decision module: the hashes of the frozen
    study, what each one fixes and how anyone recomputes it. Written when the study was frozen."""
    return _file(
        _study(state, study_id).registration_md,
        "text/markdown; charset=utf-8",
        filename="REGISTRATION.md",
    )


@router.get("/studies/{study_id}/prereg.md")
async def get_prereg(study_id: str, state: State) -> FileResponse:
    study_dir = _study(state, study_id)
    return _file(
        study_dir.prereg_md,
        "text/markdown; charset=utf-8",
        filename=f"{study_id}-prereg.md",
    )


@router.get("/studies/{study_id}/bundle.tar.zst", response_class=FileResponse)
async def get_bundle(
    study_id: str, request: Request, state: State, parts: Literal["all", "slim"] = "all"
) -> FileResponse:
    """The study as an archive. ``parts=slim`` leaves out token records and Inspect logs.

    The archive is built once for each state of the study and then served as
    a file (with ``Content-Length`` and byte ranges). The first download of a
    large study waits for the build; downloads that arrive meanwhile share it.
    """
    enforce(state.limiter, request, scope="bundle")
    study_dir = _study(state, study_id)
    slim = parts == "slim"
    name = f"{study_dir.study_id}-slim.tar.zst" if slim else f"{study_dir.study_id}.tar.zst"
    path = await state.bundle_downloads().path(study_dir.study_id, slim=slim)
    return _file(path, "application/zstd", immutable=False, filename=name)


@router.post("/studies/{study_id}/withdraw", response_model=WithdrawResponse)
async def withdraw_study_run(
    study_id: str,
    body: WithdrawRequest,
    state: State,
    authorization: Annotated[str | None, Header()] = None,
    x_host_token: Annotated[str | None, Header()] = None,
) -> WithdrawResponse:
    """Withdraw a run of the study, by the same proofs as any action on a run
    (:func:`~qr_llm_evals.api.deps.check_actor`): the owner's session, an
    admin's session, or the run's host token."""
    _study(state, study_id)
    runs = state.store.list_runs(study_id=study_id)
    if body.run_id is not None:
        runs = [run for run in runs if run.run_id == body.run_id]
        if not runs:
            raise ApiError(404, f"run {body.run_id!r} is not part of study {study_id!r}")
    acting = [
        (run, actor)
        for run in runs
        if (actor := run_actor(state, run, authorization, x_host_token)) is not None
    ]
    if not acting:
        if not runs:
            raise ApiError(404, f"study {study_id!r} has no run")
        check_actor(state, runs[0], authorization, x_host_token)  # raises: 401 or 403
    if len(acting) > 1:
        raise ApiError(409, "run_id is required because these credentials match several runs")
    target, actor = acting[0]
    approval = require_approval(state, actor, target, "withdraw")
    run = state.store.withdraw(target.run_id, body.reason, now=state.clock())
    spend(state, approval)
    live = state.registry.get(run.run_id)
    if live is not None:
        live.bus.emit(
            RunEvent(
                "run.state",
                {"run_id": run.run_id, "state": run.state, "withdrawn": True},
            )
        )
    return WithdrawResponse(study_id=study_id, run_id=run.run_id)


__all__ = ["router"]
