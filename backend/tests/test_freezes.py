"""Interactive first: the request class, the freezes and the idle rule (spec 7.2, 7.5, 7.6).

R46: every engine request names its class. R48: a frozen reply is not a failed
one (no taint, no retry, no stop). R51: every freeze is recorded per sample,
counted per arm and set aside only in a sensitivity result.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

import run_check_helpers as h
from qr_llm_evals.analysis import freeze_report
from qr_llm_evals.analysis.endpoints import execute, load_data
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.client.idle import (
    EngineFreezeProbe,
    EngineIdle,
    IdleRule,
    IdleWatch,
    research_frozen_of,
)
from qr_llm_evals.client.openai_client import OpenAIClient
from qr_llm_evals.config import load_settings
from qr_llm_evals.runner import RunnerConfig
from qr_llm_evals.runner.orchestrator import request_class_of, sample_tps
from qr_llm_evals.store.artifacts import iter_jsonl
from qr_llm_evals.store.schema import Freezes, GenerationRow
from qr_llm_evals.tier0.acquire import FreezeSummary, parse_engine_log, read_freezes
from stub_engine import StubEngine

BODY: dict[str, Any] = {
    "model": "qr-llm",
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 6,
    "request_id": "r1",
    "logprobs": True,
}


# ── the idle clock ──────────────────────────────────────────────────────────


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _watch(answers: list[int | None], *, idle_s: float = 10.0, freeze_max_s: float = 0.0):
    clock = Clock()
    asked: list[int | None] = []

    def probe() -> int | None:
        value = answers.pop(0)
        asked.append(value)
        return value

    watch = IdleWatch(IdleRule(probe, idle_s=idle_s, freeze_max_s=freeze_max_s), clock=clock)
    return watch, clock, asked


def test_a_frozen_engine_keeps_the_stream_waiting_and_the_time_is_counted() -> None:
    watch, clock, asked = _watch([2, 1, 1])
    for _ in range(3):
        clock.now += 10
        assert watch.remaining() == 0
        watch.on_silence()  # frozen: no raise, the clock starts again
        assert watch.remaining() == 10
    clock.now += 4
    watch.on_data()
    assert asked == [2, 1, 1]
    assert watch.frozen_s == pytest.approx(34.0)


def test_an_engine_that_is_not_frozen_ends_the_stream() -> None:
    watch, clock, _ = _watch([0])
    clock.now += 10
    with pytest.raises(EngineIdle) as err:
        watch.on_silence()
    assert isinstance(err.value, httpx.ReadTimeout), "still a read timeout: a stream_error"
    assert watch.frozen_s == 0


def test_an_unreachable_health_route_gets_one_more_read_timeout() -> None:
    watch, clock, _ = _watch([None, None])
    clock.now += 10
    watch.on_silence()  # first time unreachable: wait one more read timeout
    assert watch.remaining() == 10
    clock.now += 10
    with pytest.raises(EngineIdle, match="could not be reached"):
        watch.on_silence()


def test_a_route_that_comes_back_starts_the_unreachable_count_again() -> None:
    watch, clock, _ = _watch([None, 1, None, None])
    for _ in range(3):
        clock.now += 10
        watch.on_silence()
    clock.now += 10
    with pytest.raises(EngineIdle):
        watch.on_silence()


def test_freeze_max_limits_the_wait() -> None:
    watch, clock, _ = _watch([1, 1, 1], freeze_max_s=25)
    clock.now += 10
    watch.on_silence()
    clock.now += 10
    watch.on_silence()
    clock.now += 10
    with pytest.raises(EngineIdle, match="QR_EVALS_FREEZE_MAX_S"):
        watch.on_silence()


def test_research_frozen_of_a_health_body() -> None:
    assert research_frozen_of({"research_frozen": 3, "interactive_active": True}) == 3
    # an engine without the field (no YieldingScheduler) freezes nothing
    assert research_frozen_of({"rpc_ok": True}) == 0
    assert research_frozen_of({"research_frozen": None}) == 0
    assert research_frozen_of([1]) is None


def test_the_freeze_probe_reads_the_engine() -> None:
    engine = StubEngine()
    assert EngineFreezeProbe("http://stub", transport=engine.transport)() == 0
    down = StubEngine(health_down=True)
    assert EngineFreezeProbe("http://stub", transport=down.transport)() is None


# ── the client against the stub engine ──────────────────────────────────────


def _client(engine: StubEngine, idle_s: float = 0.15) -> OpenAIClient:
    probe = EngineFreezeProbe("http://stub", transport=engine.transport)
    return OpenAIClient(
        "http://stub",
        timeout=idle_s,
        transport=engine.transport,
        idle_rule=IdleRule(probe, idle_s=idle_s),
    )


def test_a_frozen_stream_finishes_without_a_retry() -> None:
    engine = StubEngine(freezes={"r1": (3, 0.5)})
    completion = _client(engine).generate(BODY)
    assert completion.finish_reason == "length"
    assert len(completion.logprobs) == 6
    assert completion.frozen_s > 0.2
    assert len(engine.requests) == 1, "a frozen reply is never sent again"
    assert engine.health_reads >= 1
    assert engine.frozen_now == 0


def test_a_silent_stream_of_an_engine_that_is_not_frozen_is_an_error() -> None:
    engine = StubEngine(stalls={"r1": (2, 0.6)})
    with pytest.raises(EngineIdle):
        _client(engine).generate(BODY)
    assert len(engine.requests) == 1
    assert "r1" in engine.closed_early


def test_a_silent_stream_with_the_health_route_down_is_an_error() -> None:
    engine = StubEngine(stalls={"r1": (2, 1.0)}, health_down=True)
    with pytest.raises(EngineIdle, match="could not be reached"):
        _client(engine).generate(BODY)
    assert engine.health_reads >= 2


def test_a_short_silence_is_no_concern() -> None:
    engine = StubEngine(stalls={"r1": (2, 0.05)})
    completion = _client(engine, idle_s=0.5).generate(BODY)
    assert completion.finish_reason == "length" and completion.frozen_s == 0
    assert engine.health_reads == 0


def test_an_upstream_error_still_raises_through_the_watched_path() -> None:
    from qr_llm_evals.client.openai_client import UpstreamError

    engine = StubEngine(fail_refs={"r1"})
    with pytest.raises(UpstreamError):
        _client(engine).generate(BODY)


# ── the rate, the class, the setting ────────────────────────────────────────


def test_tps_leaves_out_the_frozen_time() -> None:
    assert sample_tps(100, 10.0) == 10.0
    assert sample_tps(100, 10.0, frozen_s=5.0) == 20.0
    assert sample_tps(100, 10.0, frozen_s=10.0) is None
    assert sample_tps(0, 10.0) is None


def test_the_class_follows_the_window() -> None:
    assert request_class_of("unsupervised") == "research"
    assert request_class_of("supervised") == "interactive"
    assert request_class_of("break") == "interactive"


def test_freeze_max_is_read_from_the_environment() -> None:
    assert load_settings({}).freeze_max_s == 0
    assert load_settings({"QR_EVALS_FREEZE_MAX_S": "900"}).freeze_max_s == 900
    with pytest.raises(SystemExit):
        load_settings({"QR_EVALS_FREEZE_MAX_S": "-1"})


# ── the token log ───────────────────────────────────────────────────────────


def test_freeze_rows_are_read_and_are_not_tokens(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    rows = [
        h.log_row(0),
        h.log_row(1),
        {"event": "freeze", "token_index": 2, "frozen_ms": 1500},
        h.log_row(2),
        {"event": "freeze", "token_index": 3, "frozen_ms": 250},
        h.log_row(3),
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert [r["token_index"] for r in parse_engine_log(path)] == [0, 1, 2, 3]
    assert read_freezes(path) == FreezeSummary(count=2, total_ms=1750)
    plain = tmp_path / "p.jsonl"
    plain.write_text(json.dumps(h.log_row(0)) + "\n", encoding="utf-8")
    assert read_freezes(plain) is None


def test_a_row_without_freezes_keeps_its_bytes() -> None:
    from qr_llm_evals.store.artifacts import dump_row

    row = GenerationRow.model_validate(_gen_row())
    assert "freezes" not in dump_row(row)
    frozen = row.model_copy(update={"freezes": Freezes(count=1, total_ms=20)})
    assert dump_row(frozen)["freezes"] == {"count": 1, "total_ms": 20}


def _gen_row() -> dict[str, Any]:
    return {
        "sample_ref": "qrng/c/p/0",
        "arm_id": "qrng",
        "card_id": "c",
        "prompt_id": "p",
        "epoch": 0,
        "messages_hash": "a" * 64,
        "output": "x",
        "finish_reason": "stop",
        "provenance": {
            "model_id": "qr-llm",
            "served_name": "qr-llm",
            "sampling": "creative",
            "envelope_hash": "b" * 64,
            "source_label": "quantum",
            "quantum": True,
            "determinism_tier": "none",
            "pipeline_pinned": True,
        },
        "timing": {"started": h.NOW.isoformat()},
        "request_id": "qrng/c/p/0",
    }


# ── a run in which a freeze arrives mid-reply (acceptance 14, evals half) ──


def _frozen_run(tmp_path: Path, **runner: Any):
    config, cards = h.study(seeded=2), {h.CARD: h.card(judged=False)}
    rs = h.run_store(tmp_path / "data", config)
    log_dir = tmp_path / "token-log"
    probe = h.orchestrator(h.run_store(tmp_path / "probe", config), config, cards, StubEngine())
    frozen_ref = next(j.sample_ref for j in probe.schedule_order() if j.arm.id == "qrng")
    engine = StubEngine(token_log_dir=log_dir, freezes={frozen_ref: (3, 1.5)})
    config_ = RunnerConfig(
        vllm_origin="http://stub",
        max_inflight=3,
        repo_root=h.FIXTURES,
        token_log_dir=str(log_dir),
        token_log_wait_s=0.0,
        stream_idle_s=0.5,
        **runner,
    )
    orch = h.orchestrator(rs, config, cards, engine, runner_config=config_)
    return orch, rs, engine, config, cards, frozen_ref


def test_a_freeze_mid_reply_is_recorded_and_nothing_else(tmp_path: Path) -> None:
    orch, rs, engine, config, cards, frozen_ref = _frozen_run(tmp_path)
    run = orch.run()
    taints = list(iter_jsonl(rs.run_dir.taints_jsonl))
    assert run.state == "complete", (run.halts, taints)
    assert not run.halts, "a freeze trips no stop rule"
    assert run.schedule_version is not None

    refs = engine.request_ids
    assert len(refs) == len(set(refs)), "no sample was sent twice"
    rows = {
        row["sample_ref"]: row
        for arm in h.arm_ids(config)
        for row in iter_jsonl(rs.arm_card(arm, h.CARD).generations_jsonl)
    }
    frozen = rows[frozen_ref]
    assert frozen["finish_reason"] in ("stop", "length")
    assert frozen["freezes"] == {"count": 1, "total_ms": 1500}
    assert all("freezes" not in row for ref, row in rows.items() if ref != frozen_ref)
    assert not list(iter_jsonl(rs.run_dir.taints_jsonl)), "a freeze writes no taint"
    assert not h.flags(rs), "nor a flag"
    # the frozen sample's tokens are all there, the freeze row is not one of them
    tier0 = [r for r in rs.iter_tier0_rows("qrng", h.CARD) if r["sample_ref"] == frozen_ref]
    assert [r["token_index"] for r in tier0] == list(range(6))

    # every request named its class; nothing here is watched by a person
    assert {b["vllm_xargs"]["qr_request_class"] for b in engine.requests} == {"research"}

    table = freeze_report.build(rs.run_dir.path)
    assert table is not None
    qrng = [row for row in table["by_arm"] if row["arm_id"] == "qrng"]
    assert qrng[0]["n_frozen"] == 1 and qrng[0]["total_ms"] == 1500
    assert table["n_frozen"] == 1
    assert freeze_report.frozen_refs(rs.run_dir.path) == {frozen_ref}

    plan = StatisticalPlan.from_config(config, cards)
    tables = execute(load_data(rs.run_dir.path), plan)
    assert tables[freeze_report.FREEZE_TABLE] == table
    sensitivity = tables[freeze_report.FREEZE_SENSITIVITY_TABLE]
    assert sensitivity["n_set_aside"] == 1 and sensitivity["corrected"] is False
    primaries = [e for e in plan.endpoints if e.role == "primary"]
    assert len(sensitivity["endpoints"]) == len(primaries)
    # the main analysis keeps the frozen sample: every completed sample is in it
    data = load_data(rs.run_dir.path)
    assert frozen_ref in data.completed
    assert any(
        row.get("sample_ref") == frozen_ref
        for rows_ in data.scores.get(h.CARD, {}).values()
        for row in rows_
    )


def test_the_class_of_a_watched_sample_is_interactive(tmp_path: Path) -> None:
    config, cards = h.study(), {h.CARD: h.card(judged=False)}
    rs = h.run_store(tmp_path, config)
    engine = StubEngine()

    def tagger(job: Any) -> tuple[Any, str | None]:
        return ("supervised", "s1") if job.arm.id == "qrng" else ("unsupervised", None)

    orch = h.orchestrator(rs, config, cards, engine, tagger=tagger)
    orch.run()
    by_arm = {
        (b["request_id"].split("/")[0], b["vllm_xargs"]["qr_request_class"])
        for b in engine.requests
    }
    assert by_arm == {("qrng", "interactive"), ("prng_seed_7", "research")}


def test_a_run_without_a_schedule_has_no_freeze_tables(tmp_path: Path) -> None:
    config, cards = h.study(), {h.CARD: h.card(judged=False)}
    rs = h.per_arm_order(h.run_store(tmp_path, config))
    h.orchestrator(rs, config, cards, StubEngine()).run()
    assert rs.read_run().schedule_version is None
    assert freeze_report.build(rs.run_dir.path) is None
    assert freeze_report.frozen_refs(rs.run_dir.path) == set()
    tables = execute(load_data(rs.run_dir.path), StatisticalPlan.from_config(config, cards))
    assert freeze_report.FREEZE_TABLE not in tables
    assert freeze_report.FREEZE_SENSITIVITY_TABLE not in tables
