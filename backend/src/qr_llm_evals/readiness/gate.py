"""Does a readiness report let a study start? (spec §2.7; audit D-01)

The check (:mod:`~qr_llm_evals.readiness.check`) measures; this module
decides. :func:`blocking` returns the reasons a report does not let a study
generate, as sentences a host can act on, and an empty list when it may.
The API asks it before a launch, a start and a resume. Anything else that
starts an orchestrator can ask it with the report stored on the run
(``Run.readiness``).

The rules:

* the arms share one pipeline (``equivalence_ok``);
* every arm the study runs is in the report and available. An arm the check
  found unavailable is not left out of the run: the study names it as running,
  so the run is refused until the study or the engine changes;
* a study with an arm that draws from the entropy server needs the engine's
  token log (``tier0_source == "engine_log"``). Without it a reply has no
  per-token record of what served each draw, so a fallback cannot be seen;
* a study with a quantum arm needs a healthy entropy source. The runner
  taints every quantum sample generated while the engine reports it degraded;
* this backend's limit on requests in flight is not above the slots the
  engine reported (``ReadinessReport.engine``). Above them the surplus would
  wait inside the engine and the two lines would not have their halves. With
  no report of the engine there is nothing to compare, and the report's
  warnings say so.

A missing prerequisite of an eval does not block: the check reports it and
the host decides (``ReadinessReport.prerequisites``).

Pure functions of a report and a study; no I/O.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Final

from qr_llm_evals.cards.arm_roles import QUANTUM_SOURCE, SERVER_DRAWN
from qr_llm_evals.models.schema import Arm, StudyConfig
from qr_llm_evals.readiness.engine_sharing import context_too_short, inflight_above_slots
from qr_llm_evals.store.schema import ReadinessReport

#: How old the report a run starts under may be. Older than this, the engine
#: or the entropy server may have changed since it was looked at.
READINESS_MAX_AGE: Final[timedelta] = timedelta(minutes=30)


def running_arms(study: StudyConfig) -> list[Arm]:
    """The arms a run of the study generates for."""
    return [arm for arm in study.arms if arm.availability == "available"]


def expired(report: ReadinessReport, now: datetime) -> bool:
    """True when the report is older than :data:`READINESS_MAX_AGE` at ``now``."""
    return now - report.at > READINESS_MAX_AGE


def blocking(report: ReadinessReport, study: StudyConfig) -> list[str]:
    """Why this report does not let the study start; empty when it may."""
    reasons: list[str] = []
    if not report.equivalence_ok:
        reasons.append(
            "the arms do not share one sampling pipeline (they differ in more than the "
            "entropy source, the seed and the epsilon)"
        )
    arms = running_arms(study)
    for arm in arms:
        entry = report.arms.get(arm.id)
        if entry is None:
            reasons.append(f"arm {arm.id!r} was not checked: the report is of another study")
        elif not entry.available:
            reasons.append(f"arm {arm.id!r} is not available: {entry.reason or 'no reason given'}")
    server_arms = [arm.id for arm in arms if arm.source in SERVER_DRAWN]
    if server_arms and report.tier0_source != "engine_log":
        reasons.append(
            f"the engine's token log is not available (tier0_source is "
            f"{report.tier0_source!r}), and the arms that draw from the entropy server "
            f"({', '.join(server_arms)}) need it: without it a reply has no record of what "
            "served each of its tokens"
        )
    if any(arm.source == QUANTUM_SOURCE for arm in arms) and (
        not report.entropy.rpc_ok or report.entropy.currently_degraded
    ):
        reasons.append(
            "the entropy source is not healthy (the engine reports "
            f"rpc_ok={str(report.entropy.rpc_ok).lower()}, "
            f"currently_degraded={str(report.entropy.currently_degraded).lower()}), "
            "so the quantum arm would not be drawn from the quantum device"
        )
    for refusal in (inflight_above_slots(report.engine), context_too_short(report.engine)):
        if refusal is not None:
            reasons.append(refusal)
    return reasons


__all__ = ["READINESS_MAX_AGE", "blocking", "expired", "running_arms"]
