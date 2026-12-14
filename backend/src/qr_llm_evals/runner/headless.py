"""Run a study to the end in this process, with no API around it (tests and scripts).

Cut out of :mod:`qr_llm_evals.runner.orchestrator` (audit P-2).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

from qr_llm_evals.cards.schema import EvalCard
from qr_llm_evals.keys.secrets import SecretBag
from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.runner.config import RunnerConfig
from qr_llm_evals.runner.control import RunControl
from qr_llm_evals.runner.events import NullEventSink
from qr_llm_evals.runner.orchestrator import Orchestrator
from qr_llm_evals.store.schema import (
    Run,
)
from qr_llm_evals.store.store import RunStore


def run_headless(
    study: StudyConfig,
    cards: Mapping[str, EvalCard],
    run_store: RunStore,
    config: RunnerConfig,
    *,
    secrets: SecretBag | None = None,
    transport: httpx.BaseTransport | None = None,
    judge_transport: httpx.BaseTransport | None = None,
    **kwargs: Any,
) -> Run:
    """Convenience: start a fresh control, run generation + judge, no events."""
    control = RunControl()
    control.start()
    orch = Orchestrator(
        study,
        cards,
        run_store,
        config,
        secrets=secrets,
        sink=NullEventSink(),
        control=control,
        transport=transport,
        judge_transport=judge_transport,
        **kwargs,
    )
    return orch.run()
