"""Readiness reports for tests that are not about the readiness check.

The API takes no readiness report from a request: a run starts under a report
the server made (``api/reports.py``, ``readiness/gate.py``). A test whose app
has no engine that could pass the real check gives the app a
:class:`StubReadiness` (``create_app(readiness_checker=...)``). A test whose
runs execute keeps the real check and lets the stub engine write token logs.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.readiness.check import ReadinessConfig
from qr_llm_evals.store.schema import ArmReadiness, EntropyHealth, ReadinessReport


def passing_report(study: StudyConfig, *, at: datetime, **fields: Any) -> ReadinessReport:
    """A report that lets ``study`` start; ``fields`` replace fields of it."""
    values: dict[str, Any] = {
        "at": at,
        "entropy": EntropyHealth(rpc_ok=True, currently_degraded=False, fallback_count=0),
        "arms": {arm.id: ArmReadiness(available=True) for arm in study.arms},
        "equivalence_ok": True,
        "determinism_tier": "load_invariant",
        "tier0_source": "engine_log",
        "epsilon_supported": True,
    }
    values.update(fields)
    return ReadinessReport(**values)


class StubReadiness:
    """Stands in for the readiness check on the engine; counts how often it was made."""

    def __init__(self, clock: Callable[[], datetime] | None = None, **fields: Any) -> None:
        self.clock = clock or (lambda: datetime.now(UTC))
        #: Replace fields of the next reports (``tier0_source="api_logprobs"``, ...).
        self.fields: dict[str, Any] = dict(fields)
        #: Arms the next reports mark as not available, with the reason.
        self.unavailable: dict[str, str] = {}
        self.calls = 0

    def __call__(self, study: StudyConfig, config: ReadinessConfig) -> ReadinessReport:
        self.calls += 1
        fields = dict(self.fields)
        if self.unavailable:
            fields["arms"] = {
                arm.id: ArmReadiness(
                    available=arm.id not in self.unavailable, reason=self.unavailable.get(arm.id)
                )
                for arm in study.arms
            }
        return passing_report(study, at=self.clock(), **fields)
