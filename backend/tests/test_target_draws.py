"""The dedicated one-token quantum draw behind a supervised target (``supervised/targets.py``).

The draw is taken from the engine's token log of a request on the quantum
lane. It was refused on every real engine: the check compared the log's source
name with ``qrng``, the harness's own word for the arm, where the engine names
the lane ``quantum_grpc``. The source is now read from the log's header and
compared with what the request asked for. The request also never asked the
engine for a token log, so on a real engine there was no log to read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from qr_llm_evals.client.openai_client import OpenAIClient
from qr_llm_evals.models.envelope import SOURCE_TYPES
from qr_llm_evals.models.schema import StudyConfig, SupervisedConfig
from qr_llm_evals.store import RunStore
from qr_llm_evals.supervised import targets
from qr_llm_evals.supervised.targets import EngineTier0UniformDrawer, TargetDrawUnavailable
from run_check_helpers import run_store, study
from stub_engine import StubEngine


def _supervised_study() -> StudyConfig:
    config = study()
    quantum = config.arms[0].model_copy(update={"observer_mode": "supervised"})
    return config.model_copy(
        update={"arms": [quantum, *config.arms[1:]], "supervised": SupervisedConfig()}
    )


@pytest.fixture()
def run(tmp_path: Path) -> RunStore:
    return run_store(tmp_path / "data", _supervised_study())


def _drawer(
    run: RunStore, engine: StubEngine, monkeypatch: pytest.MonkeyPatch
) -> EngineTier0UniformDrawer:
    monkeypatch.setattr(
        targets, "OpenAIClient", lambda base_url: OpenAIClient(base_url, transport=engine.transport)
    )
    assert engine.token_log_dir is not None
    return EngineTier0UniformDrawer(run.store, "http://stub", engine.token_log_dir)


def test_a_draw_on_the_quantum_lane_is_taken(
    run: RunStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = StubEngine(n_tokens=1, token_log_dir=tmp_path / "logs")
    u = _drawer(run, engine, monkeypatch)(run.run_id, "session-1")
    assert 0.0 < u < 1.0
    # The request went to the lane the engine calls quantum_grpc, and said so.
    (body,) = engine.requests
    assert body["vllm_xargs"]["qr_entropy_source_type"] == SOURCE_TYPES["qrng"] == "quantum_grpc"
    assert body["vllm_xargs"]["qr_token_log"] is True and body["max_tokens"] == 1
    # The draw is kept as a token record of the run, in its supervised window.
    (row,) = run.iter_tier0_rows("qrng", "target_draws")
    assert row["u"] == u and row["window"] == "supervised" and row["session_id"] == "session-1"
    assert row["is_fallback"] is False and "entropy_source_used" not in row


def test_a_draw_the_engine_routed_to_another_lane_is_refused(
    run: RunStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its rows look healthy; only the header says the number is not quantum."""
    engine = StubEngine(n_tokens=1, token_log_dir=tmp_path / "logs", routed_source="system")
    with pytest.raises(TargetDrawUnavailable, match="routed the request to 'system'"):
        _drawer(run, engine, monkeypatch)(run.run_id, "session-1")
    assert not run.arm_card("qrng", "target_draws").tier0_jsonl.exists()


def test_a_fallback_token_is_no_target_draw(
    run: RunStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = StubEngine(n_tokens=1, token_log_dir=tmp_path / "logs")
    healthy = engine.token_row

    def fell_back(xargs: Any, index: int) -> dict[str, Any]:
        return {**healthy(xargs, index), "entropy_is_fallback": True}

    monkeypatch.setattr(engine, "token_row", fell_back)
    with pytest.raises(TargetDrawUnavailable, match="not a non-fallback QRNG sample"):
        _drawer(run, engine, monkeypatch)(run.run_id, "session-1")
    assert not run.arm_card("qrng", "target_draws").tier0_jsonl.exists()


def test_a_log_from_a_sampler_older_than_the_header_is_refused(
    run: RunStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = StubEngine(n_tokens=1, token_log_dir=tmp_path / "logs", log_version=None)
    with pytest.raises(TargetDrawUnavailable, match="no header row"):
        _drawer(run, engine, monkeypatch)(run.run_id, "session-1")
