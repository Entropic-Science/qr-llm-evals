"""``POST /readiness`` (session or launch key): the readiness check (spec §2.7, §4.7).

The check talks to the shared engine and takes seconds to minutes (5× solo
replay, optional throughput probe), so it runs in a worker thread, one check
at a time. The server keeps the report it made and answers with the report
and its id; a launch names the id (``POST /runs``, ``readiness_id``). No
route takes a report from a request, and none writes one onto a run that the
caller does not host: the report of a run is set when the run is created and
by the run's own start and resume (``POST /runs/{id}/control``).

An :class:`EquivalenceError` is a ``409``: the arms do not share one pipeline
and no report is issued.

The check generates on the engine and draws from the entropy server's cards,
as many quantum streams at once as a run of the study has. Beside a run that
generates it would slow that run's replies, could push them onto the fallback
source, and would itself measure a busy engine. So a check is refused with a
``409`` that names the run while a run generates or is being started or
resumed (``RunRegistry.busy``), and nothing is sent to the engine. The check
a start or a resume makes for its own run is not in its own way: that run is
at rest and no other run generates (``RunRegistry.entering``).

:func:`make_report` is the one place the API runs the check; the launch and
the control route call it as well.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter

from qr_llm_evals.api.deps import (
    AppState,
    LaunchAuth,
    State,
    launcher_id,
    take_generation_request,
)
from qr_llm_evals.api.errors import ApiError
from qr_llm_evals.api.gates import check_external_models, check_owner_can_generate
from qr_llm_evals.api.registry import LiveRun
from qr_llm_evals.api.schema import ReadinessRequest, ReadinessResponse
from qr_llm_evals.models.schema import StudyConfig, config_hash
from qr_llm_evals.readiness import gate
from qr_llm_evals.readiness.check import (
    EquivalenceError,
    ReadinessConfig,
    ReadinessError,
    run_readiness,
)
from qr_llm_evals.store.schema import ReadinessReport

router = APIRouter(tags=["readiness"])


class EngineBusy(RuntimeError):
    """A run generates, or is being started: no readiness check generates beside it."""

    def __init__(self, run_ids: list[str]) -> None:
        self.run_ids = list(run_ids)
        super().__init__(engine_busy(self.run_ids))


async def make_report(
    state: AppState,
    study: StudyConfig,
    *,
    throughput_probe: bool = False,
    for_run: LiveRun | None = None,
) -> ReadinessReport:
    """Run the readiness check for ``study`` now and return the report.

    ``for_run`` is the run whose start or resume asks for the check; it is not
    in its own way. Any other run that generates, or is being started or
    resumed, refuses the check before anything is sent to the engine.

    Raises ``ApiError``: 409 when a run is in the way or the arms are not
    equivalent, 502 when the check could not be made.
    """
    config = ReadinessConfig.from_settings(state.settings, throughput_probe=throughput_probe)

    def check() -> ReadinessReport:
        with state.reports.engine:
            # Asked under the lock: a run is not started while a check holds it.
            in_the_way = state.registry.busy(besides=for_run)
            if in_the_way:
                raise EngineBusy(in_the_way)
            if state.readiness_checker is not None:
                return state.readiness_checker(study, config)
            return run_readiness(
                study,
                config,
                transport=state.readiness_transport,
                clock=state.clock,
                cards=state.cards,
            )

    try:
        return await asyncio.to_thread(check)
    except EngineBusy as err:
        raise ApiError(409, str(err), type_="readiness_error", param="engine") from err
    except EquivalenceError as err:
        raise ApiError(409, str(err), type_="readiness_error", param="arms") from err
    except ReadinessError as err:
        raise ApiError(502, f"readiness check failed: {err}", type_="readiness_error") from err


def engine_busy(run_ids: list[str]) -> str:
    """The sentence for a check that was refused because a run is in the way."""
    return (
        f"run {', '.join(run_ids)} is generating on this backend, or is being started. The "
        "readiness check generates on the engine and draws from the entropy server's cards, "
        "so it is not made beside a run: its probes would slow that run's replies and would "
        "measure a busy engine. Make the check when that run is paused or has finished "
        "generating"
    )


def refusal(reasons: list[str], *, what: str) -> ApiError:
    """The 409 for a study its readiness report does not let start."""
    return ApiError(
        409,
        f"the readiness check does not let this study {what}: " + "; ".join(reasons),
        type_="readiness_error",
        param="readiness",
    )


@router.post("/readiness", response_model=ReadinessResponse)
async def post_readiness(
    body: ReadinessRequest, state: State, key: LaunchAuth
) -> ReadinessResponse:
    # Readiness generates on the engine (replays, the throughput probe), so it needs
    # the same standing as a launch.
    check_external_models(state, body.config)
    check_owner_can_generate(state, key.owner_id, body.config)
    take_generation_request(state, key)
    report = await make_report(state, body.config, throughput_probe=body.throughput_probe)
    issued = state.reports.issue(
        report, config_hash=config_hash(body.config), launcher=launcher_id(key)
    )
    return ReadinessResponse(
        report_id=issued.report_id,
        expires_at=issued.expires_at,
        report=report,
        blocking=gate.blocking(report, body.config),
    )


__all__ = ["make_report", "refusal", "router"]
