"""Helpers shared by test files (moved out of test_lines.py, test_runner.py; a test file imports no other test file)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import run_check_helpers as h
from qr_llm_evals.cards import EvalCard, load_cards
from qr_llm_evals.keys.secrets import SecretBag
from qr_llm_evals.models.schema import StudyConfig, config_hash
from qr_llm_evals.runner import (
    NullEventSink,
    Orchestrator,
    RunControl,
    RunnerConfig,
)
from qr_llm_evals.store import Run, RunStore, Store
from stub_engine import StubEngine, StubJudge

QUANTUM = "quantum_grpc"


CONTROL = "qbert_prng_uniform"


MODEL = {"id": "qr-llm", "family": "qr_llm", "provider": "qr_server", "served_name": "qr-llm"}


def designed_study(quantum: int = 3, seeds: tuple[int, ...] = (1, 7, 42)) -> StudyConfig:
    """The study this is built for: ``quantum`` quantum arms and a same-route control per seed."""
    arms: list[dict[str, Any]] = [
        {
            "id": f"qrng_{chr(ord('a') + i)}",
            "model": "qr-llm",
            "sampling": "creative",
            "source": "qrng",
        }
        for i in range(quantum)
    ]
    arms += [
        {
            "id": f"prng_uniform_{seed}",
            "model": "qr-llm",
            "sampling": "creative",
            "source": "prng_uniform",
            "study_seed": seed,
        }
        for seed in seeds
    ]
    return StudyConfig.model_validate(
        {
            "title": "Two lines test study",
            "authors": ["Entropic Science"],
            "contact": "hello@entropic.science",
            "created_at": h.NOW.isoformat(),
            "models": [MODEL],
            "arms": arms,
            "seeds": list(seeds) or [1],
            "cards": [{"card_id": h.CARD}],
            "judge": {"model": "claude-sonnet-4-6"},
            "narrative_model": MODEL,
            "conditioning": {"mode": "aes128"},
        }
    )


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "registry"


NOW = datetime(2026, 9, 14, 12, 0, tzinfo=UTC)


H = "b" * 64


ARMS = ("qrng", "prng_seed_7")


#: 3 items capped to 2 by the card Ã— k 2 Ã— 3 told cells.
PER_ARM_TOTAL = 2 * 2 * 3


def _study() -> StudyConfig:
    model = {"id": "qr-llm", "family": "qr_llm", "provider": "qr_server", "served_name": "qr-llm"}
    return StudyConfig.model_validate(
        {
            "title": "Runner test study",
            "authors": ["Entropic Science"],
            "contact": "hello@entropic.science",
            "created_at": NOW.isoformat(),
            "models": [model],
            "arms": [
                {"id": "qrng", "model": "qr-llm", "sampling": "creative", "source": "qrng"},
                {
                    "id": "prng_seed_7",
                    "model": "qr-llm",
                    "sampling": "creative",
                    "source": "prng_seeded",
                    "study_seed": 7,
                },
            ],
            "cards": [{"card_id": "stub_free"}],
            "judge": {"model": "claude-sonnet-4-6"},
            "narrative_model": model,
        }
    )


def _cards() -> dict[str, EvalCard]:
    return load_cards(FIXTURES / "evals")


def _run_store(root: Path, run_id: str = "run1") -> RunStore:
    store = Store(root)
    study = _study()
    study_dir = store.freeze_study(study, "# prereg\n")
    return store.create_run(
        Run(
            run_id=run_id,
            study_id=study_dir.study_id,
            kind="pilot",
            created_at=NOW,
            key_name="test",
            host_token_hash=H,
            config_hash=config_hash(study),
            # Every study draws from the entropy server and reads the engine's token log.
            tier0_source="engine_log",
        )
    )


def _config(max_inflight: int = 2, token_log_dir: Path | None = None) -> RunnerConfig:
    return RunnerConfig(
        priority=0,
        vllm_origin="http://stub",
        max_inflight=max_inflight,
        repo_root=FIXTURES,
        allow_shared_streams=True,
        token_log_dir=None if token_log_dir is None else str(token_log_dir),
    )


def _secrets() -> SecretBag:
    return SecretBag({"anthropic": "sk-ant-test"})


def _orchestrator(
    run_store: RunStore,
    engine: StubEngine,
    *,
    judge: StubJudge | None = None,
    sink: object | None = None,
    control: RunControl | None = None,
    max_inflight: int = 2,
    started: bool = True,
) -> Orchestrator:
    ctl = control or RunControl()
    if started:
        ctl.start()
    if engine.token_log_dir is None:
        engine.token_log_dir = run_store.run_dir.path.parent / "_engine_logs"
    return Orchestrator(
        _study(),
        _cards(),
        run_store,
        _config(max_inflight, engine.token_log_dir),
        secrets=_secrets(),
        sink=sink or NullEventSink(),  # type: ignore[arg-type]
        control=ctl,
        transport=engine.transport,
        judge_transport=(judge or StubJudge()).transport,
        clock=lambda: NOW,
        perf=lambda: 0.0,
    )
