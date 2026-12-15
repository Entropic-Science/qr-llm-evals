"""How a study shares the engine with people (PREV engine-sharing.md, items 1 to 7).

The engine runs the study's streams and four slots more; beyond four a
person's request waits in vLLM's priority queue. Readiness says, one sentence
each, what does not agree (cautions); one setting refuses a start (a limit on
requests in flight above the engine's slots). A silent stream keeps waiting
while requests wait in the engine's queue. A preempted reply is counted and
reported, never excluded or generated again (invariant 11).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

import run_check_helpers as h
from qr_llm_evals.client.idle import EngineIdle, IdleRule, IdleWatch
from qr_llm_evals.client.metrics import (
    PREEMPTIONS_TOTAL,
    REQUESTS_RUNNING,
    REQUESTS_WAITING,
    EngineQueueProbe,
    fetch_metrics,
    parse_metrics,
)
from qr_llm_evals.client.openai_client import OpenAIClient
from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.readiness import ReadinessConfig, run_readiness
from qr_llm_evals.readiness.engine_sharing import (
    PEOPLE_TOKENS,
    cautions,
    context_too_short,
    inflight_above_slots,
    kv_budget,
    read_engine,
)
from qr_llm_evals.readiness.gate import blocking
from qr_llm_evals.runner.sample import priority_of
from qr_llm_evals.store.health import summarise
from qr_llm_evals.store.schema import EngineSettings, ReadinessReport
from stub_engine import StubEngine, ref_of

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
BOX = {"max_num_seqs": 16, "scheduling_policy": "priority", "freeze": False}


def _engine(**over: Any) -> EngineSettings:
    return read_engine({"engine": {**BOX, **over}}, max_inflight=12, priority=100)


# ── item 1: the priority ─────────────────────────────────────────────────────


def test_research_at_priority_0_or_below_is_cautioned_and_100_is_not() -> None:
    at_zero = read_engine({"engine": BOX}, max_inflight=12, priority=0)
    assert cautions(at_zero, None, metrics_read=True) == [
        "QR_EVALS_PRIORITY is 0: research is not behind people in the engine's queue (lower is "
        "sooner; the chat sends -100, the API keys -50 to 0). Set it above every interactive "
        "client, 100 on the box"
    ]
    assert cautions(_engine(), None, metrics_read=True) == []


# ── item 2: what the engine reports of its slots, queue and freeze ───────────


def test_each_setting_that_does_not_agree_gets_one_sentence() -> None:
    (slots,) = cautions(_engine(max_num_seqs=14), None, metrics_read=True)
    assert slots == (
        "the engine runs 14 replies at once and this backend sends up to 12: fewer than 4 "
        "slots are left for people, so people will wait for the study's replies, or the study "
        "for theirs. Set the engine's SHARED_MAX_NUM_SEQS to 16"
    )
    (policy,) = cautions(_engine(scheduling_policy="fcfs"), None, metrics_read=True)
    assert policy.startswith("the engine orders the requests that wait by fcfs, not by priority")
    (freeze,) = cautions(_engine(freeze=True), None, metrics_read=True)
    assert freeze.startswith("the engine freezes research replies while a person's reply runs")
    older = read_engine({"rpc_ok": True}, max_inflight=12, priority=100)
    assert older.reported is False and older.max_num_seqs is None
    (absent,) = cautions(older, None, metrics_read=True)
    assert absent.startswith("the engine does not report its slots, queue policy or freeze")


def _study() -> StudyConfig:
    return h.study()


def _run(engine: StubEngine, tmp_path: Path, **config: Any) -> ReadinessReport:
    base: dict[str, Any] = {
        "vllm_origin": "http://stub",
        "priority": 100,
        "replays": 2,
        "replay_tokens": 4,
        "load_streams": 1,
        "load_tokens": 4,
        "token_log_dir": str(tmp_path / "logs"),
        "token_log_wait_s": 0.0,
        "max_inflight": 12,
    }
    base.update(config)
    return run_readiness(
        _study(),
        ReadinessConfig(**base),
        transport=engine.transport,
        clock=lambda: NOW,
        cards={h.CARD: h.card()},
    )


def test_readiness_stores_what_the_engine_reported_and_its_kv_budget(tmp_path: Path) -> None:
    engine = StubEngine(n_tokens=4, token_log_dir=tmp_path / "logs")
    report = _run(engine, tmp_path)
    assert report.engine == EngineSettings(
        reported=True,
        max_num_seqs=16,
        scheduling_policy="priority",
        freeze=False,
        max_inflight=12,
        priority=100,
        # The stub names no context length here; the study's longest request is 32 + 500.
        max_model_len=None,
        largest_request_tokens=532,
    )
    assert report.kv_budget is not None and report.kv_budget.capacity_tokens == 246_813
    assert report.warnings == []
    assert blocking(report, _study()) == []
    # An engine whose qr-sampler is older than the block: a caution, no refusal.
    older = _run(StubEngine(n_tokens=4, token_log_dir=tmp_path / "logs", engine=None), tmp_path)
    assert older.engine is not None and older.engine.reported is False
    assert [w for w in older.warnings if "does not report its slots" in w]
    assert blocking(older, _study()) == []


# ── item 2a: the one refusal ─────────────────────────────────────────────────


def test_a_limit_above_the_engines_slots_blocks_a_start(tmp_path: Path) -> None:
    engine = StubEngine(n_tokens=4, token_log_dir=tmp_path / "logs")
    report = _run(engine, tmp_path, max_inflight=20)
    reasons = blocking(report, _study())
    assert reasons == [inflight_above_slots(report.engine)]
    assert reasons[0].startswith(
        "this backend's limit on requests in flight (QR_EVALS_MAX_INFLIGHT, 20) is above what "
        "the engine runs at once (16)"
    )
    # At the engine's slots there is no refusal, only the caution that none is left for people.
    at_slots = _run(
        StubEngine(n_tokens=4, token_log_dir=tmp_path / "logs"), tmp_path, max_inflight=16
    )
    assert blocking(at_slots, _study()) == []
    assert inflight_above_slots(None) is None


def test_a_request_longer_than_the_engines_context_blocks_a_start(tmp_path: Path) -> None:
    """AUDIT-2 A2-011: an engine built with a shorter context refuses every such request."""
    short = _run(
        StubEngine(n_tokens=4, token_log_dir=tmp_path / "logs", max_model_len=500), tmp_path
    )
    assert short.engine is not None
    longest = short.engine.largest_request_tokens
    # The stub card's limit of 32 tokens and the prompt allowance of 500.
    assert (short.engine.max_model_len, longest) == (500, 532)
    assert blocking(short, _study()) == [
        f"the study's longest request ({longest} tokens: its largest token limit and a prompt "
        "of 500) is longer than the engine's context (max_model_len 500), so the engine would "
        "refuse it. Raise the engine's --max-model-len or lower the eval's token limit"
    ]
    # The box's context holds it; an engine that names none is not refused.
    long_ = _run(
        StubEngine(n_tokens=4, token_log_dir=tmp_path / "logs", max_model_len=131_072), tmp_path
    )
    assert blocking(long_, _study()) == []
    assert context_too_short(None) is None


# ── item 3: the KV budget ────────────────────────────────────────────────────

METRICS = """\
# HELP vllm:cache_config_info Information of the LLMEngine CacheConfig
vllm:cache_config_info{block_size="1",num_gpu_blocks="246813",engine="0"} 1.0
vllm:num_requests_running{engine="0",model_name="qr-llm"} 12.0
vllm:num_requests_waiting{engine="0",model_name="qr-llm"} 1.0
vllm:num_preemptions_total{engine="0",model_name="qr-llm"} 3.0
vllm:kv_cache_usage_perc{engine="0",model_name="qr-llm"} 0.25
vllm:prompt_tokens_total{engine="0",model_name="qr-llm"} 99.0
"""


def test_the_metrics_text_is_read_for_the_five_names() -> None:
    found = parse_metrics(METRICS)
    assert found.kv_capacity_tokens() == 246_813
    assert (found.count(REQUESTS_RUNNING), found.count(REQUESTS_WAITING)) == (12, 1)
    assert found.count(PREEMPTIONS_TOTAL) == 3 and "vllm:prompt_tokens_total" not in found.values
    assert parse_metrics("").kv_capacity_tokens() is None


def test_the_kv_budget_with_the_boxs_numbers() -> None:
    metrics = parse_metrics(METRICS)
    budget = kv_budget(metrics, 12, 16_000)
    assert budget is not None
    # 12 streams x (16,000 + 500 for a prompt) = 198,000; 246,813 - 198,000 = 48,813.
    assert (budget.worst_case_tokens, budget.left_tokens) == (198_000, 48_813)
    assert (
        budget.left_tokens >= PEOPLE_TOKENS and cautions(_engine(), budget, metrics_read=True) == []
    )
    over = kv_budget(metrics, 16, 16_000)
    assert over is not None and over.left_tokens == 246_813 - 264_000
    (text,) = cautions(_engine(), over, metrics_read=True)
    assert text.startswith("a run of this study can need 264,000 tokens of the engine's KV cache")
    tight = kv_budget(metrics, 13, 16_000)  # 214,500: 32,313 left, above four chats of 8,000
    assert tight is not None and cautions(_engine(), tight, metrics_read=True) == []
    tighter = kv_budget(metrics, 14, 16_000)  # 231,000: 15,813 left
    (milder,) = cautions(_engine(), tighter, metrics_read=True)
    assert milder.startswith("with every stream of the study at its largest token limit, 15,813")
    (unread,) = cautions(_engine(), None, metrics_read=False)
    assert unread.startswith("the engine's metrics (GET /metrics, vllm:cache_config_info)")


# ── item 4: the idle rule waits while requests wait in the engine's queue ────


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_a_silent_stream_waits_while_the_engine_keeps_requests_waiting() -> None:
    clock = _Clock()
    waiting = [1, 1, 0]
    watch = IdleWatch(IdleRule(lambda: waiting.pop(0), idle_s=10.0), clock=clock)
    for _ in range(2):
        clock.now += 10
        watch.on_silence()  # a request waits for a slot: no raise
    clock.now += 10
    with pytest.raises(EngineIdle, match="no request waited in the engine's queue"):
        watch.on_silence()
    unread = IdleWatch(IdleRule(lambda: None, idle_s=10.0), clock=clock)
    clock.now += 10
    unread.on_silence()  # metrics unreadable: one more read timeout
    clock.now += 10
    with pytest.raises(EngineIdle, match="metrics could not be read"):
        unread.on_silence()
    bounded = IdleWatch(IdleRule(lambda: 1, idle_s=10.0, freeze_max_s=15.0), clock=clock)
    clock.now += 10
    bounded.on_silence()
    clock.now += 10
    with pytest.raises(EngineIdle, match="waited in the engine's queue for more than 15 s"):
        bounded.on_silence()


BODY: dict[str, Any] = {
    "model": "qr-llm",
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 6,
    "request_id": "r1",
    "logprobs": True,
}


def _client(engine: StubEngine, idle_s: float = 0.15) -> OpenAIClient:
    rule = IdleRule(EngineQueueProbe("http://stub", transport=engine.transport), idle_s=idle_s)
    return OpenAIClient("http://stub", timeout=idle_s, transport=engine.transport, idle_rule=rule)


def test_a_reply_that_waits_for_a_slot_completes_and_one_that_waits_for_nothing_fails() -> None:
    engine = StubEngine(queue_waits={"r1": 0.5})
    completion = _client(engine).generate(BODY)
    assert completion.finish_reason == "length" and len(engine.requests) == 1
    assert engine.metrics_reads >= 1 and engine.waiting_now == 0
    silent = StubEngine(stalls={"r1": (2, 0.6)})
    with pytest.raises(EngineIdle):
        _client(silent).generate(BODY)
    assert "r1" in silent.closed_early


# ── item 5: resume rows and the engine's preemptions, counted ───────────────


def test_resumes_are_counted_per_arm_and_preemptions_over_generation(tmp_path: Path) -> None:
    config, cards = h.study(), {h.CARD: h.card()}
    rs = h.run_store(tmp_path / "data", config)
    first = "qrng/" + h.CARD + "/"
    engine = StubEngine(token_log_dir=tmp_path / "logs", preemptions=7)
    refs: list[str] = []

    def on_request(body: dict[str, Any]) -> None:
        ref = ref_of(body)
        refs.append(ref)
        if ref.startswith(first) and len([r for r in refs if r.startswith(first)]) == 1:
            engine.resumes[ref] = [2]
            engine.preemptions += 1

    engine.on_request = on_request
    run = h.orchestrator(
        rs, config, cards, engine, runner_config=h.log_config(tmp_path / "logs")
    ).run()
    assert run.state == "complete"
    assert run.engine_preemptions == 1
    rows = {row.sample_ref: row for row in rs.generations("qrng", h.CARD)}
    resumed = [ref for ref, row in rows.items() if row.resumes]
    assert resumed == [next(r for r in refs if r.startswith(first))]
    assert rows[resumed[0]].resumes == 1 and h.taint_kinds(rs, resumed[0]) == {}
    summary = summarise(rs)
    cells = {(c.arm_id, c.card_id): c for c in summary.cells}
    assert cells[("qrng", h.CARD)].resumed == 1 and cells[("prng_seed_7", h.CARD)].resumed == 0
    (caution,) = [c for c in summary.cautions if c.kind == "engine_preemptions"]
    assert "moved by 1, and 1 completed sample of this run has a resume row" in caution.text
    assert "Nothing was excluded or generated again for it." in caution.text


# ── item 6: a supervised session's samples are not behind research ──────────


def test_a_session_sample_takes_the_session_priority_and_research_its_own() -> None:
    assert priority_of("unsupervised", 100, -10) == 100
    assert priority_of("supervised", 100, -10) == -10
    assert priority_of("break", 100, -10) == -10


def test_the_runner_sends_research_at_the_research_priority(tmp_path: Path) -> None:
    config, cards = h.study(seeded=0), {h.CARD: h.card()}
    engine = StubEngine()
    runner = h.log_config(tmp_path / "logs")
    from dataclasses import replace

    orch = h.orchestrator(
        h.run_store(tmp_path / "data", config),
        config,
        cards,
        engine,
        runner_config=replace(runner, priority=100, session_priority=-5),
        tagger=lambda job: ("supervised", "s1") if job.ctx.epoch == 0 else ("unsupervised", None),
    )
    orch.run()
    by_epoch = {
        (b["vllm_xargs"]["qr_request_id"].split("/")[3], b["priority"]) for b in engine.requests
    }
    assert {priority for epoch, priority in by_epoch if epoch == "0"} == {-5}
    assert {priority for epoch, priority in by_epoch if epoch != "0"} == {100}


# ── the warm-up before the throughput probe ─────────────────────────────────


def test_the_throughput_probe_warms_the_engine_up_first_and_does_not_time_it(
    tmp_path: Path,
) -> None:
    engine = StubEngine(n_tokens=8, token_log_dir=tmp_path / "logs")
    clock = iter([0.0, 2.0])
    report = run_readiness(
        _study(),
        ReadinessConfig(
            vllm_origin="http://stub",
            priority=100,
            replays=2,
            replay_tokens=4,
            load_streams=1,
            load_tokens=4,
            throughput_probe=True,
            throughput_streams=2,
            throughput_tokens=8,
        ),
        transport=engine.transport,
        clock=lambda: NOW,
        perf=lambda: next(clock, 2.0),
        cards={h.CARD: h.card()},
    )
    ids = engine.request_ids
    warm = [i for i in ids if "/warmup" in i]
    timed = [i for i in ids if "/throughput/" in i]
    assert len(warm) == 1 and len(timed) == 2
    assert ids.index(warm[0]) < min(ids.index(i) for i in timed)
    assert report.measured_tps == pytest.approx(2 * 8 / 2.0)


# ── the metrics route of the stub stands for the engine's ───────────────────


def test_an_engine_without_metrics_answers_none() -> None:
    assert fetch_metrics("http://stub", transport=StubEngine(metrics_down=True).transport) is None
    down = httpx.MockTransport(lambda request: httpx.Response(404))
    assert EngineQueueProbe("http://stub", transport=down)() is None
