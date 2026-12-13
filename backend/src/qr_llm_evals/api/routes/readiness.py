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

The check draws from the entropy server's cards, so its probes of a quantum
arm pass the backend's card gate (``AppState.card_gate``) like the replies of
a run. While a run generates, a check stands in that run's line for a card;
when a probe has waited ``AppState.card_wait_s`` seconds
(``readiness.probe.DEFAULT_CARD_WAIT_S``) without getting one, the check ends with a ``409`` that names the run. The
check a start or a resume makes for its own run meets a free gate: the run is
at rest and no other run generates (``RunRegistry.entering``).

:func:`make_report` is the one place the API runs the check; the launch and
the control route call it as well.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace

from fastapi import APIRouter

from qr_llm_evals.api.deps import AppState, LaunchAuth, State, launcher_id
from qr_llm_evals.api.errors import ApiError
from qr_llm_evals.api.gates import check_external_models, check_owner_can_generate
from qr_llm_evals.api.schema import ReadinessRequest, ReadinessResponse
from qr_llm_evals.client.card_gate import CardsBusy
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


async def make_report(
    state: AppState, study: StudyConfig, *, throughput_probe: bool = False
) -> ReadinessReport:
    """Run the readiness check for ``study`` now and return the report.

    Raises ``ApiError``: 409 when the arms are not equivalent, 502 when the
    check could not be made.
    """
    config = replace(
        ReadinessConfig.from_settings(state.settings, throughput_probe=throughput_probe),
        card_wait_s=state.card_wait_s,
    )

    def check() -> ReadinessReport:
        with state.reports.engine:
            if state.readiness_checker is not None:
                return state.readiness_checker(study, config)
            return run_readiness(
                study,
                config,
                transport=state.readiness_transport,
                clock=state.clock,
                card_gate=state.card_gate,
            )

    try:
        return await asyncio.to_thread(check)
    except CardsBusy as err:
        raise ApiError(409, cards_busy(state), type_="readiness_error", param="cards") from err
    except EquivalenceError as err:
        raise ApiError(409, str(err), type_="readiness_error", param="arms") from err
    except ReadinessError as err:
        raise ApiError(502, f"readiness check failed: {err}", type_="readiness_error") from err


def cards_busy(state: AppState) -> str:
    """The sentence for a check that got no card in time, with the run that holds them."""
    generating = state.registry.generating()
    holder = (
        f"run {', '.join(generating)} is generating and holds them"
        if generating
        else "replies that are still being generated hold them"
    )
    return (
        "the readiness check draws from the entropy server's cards, and no card became free "
        f"within {state.card_wait_s:.0f} seconds: {holder}. Make the check when that run is "
        "paused or has finished generating"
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
