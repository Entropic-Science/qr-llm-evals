"""The two lines of a run: the quantum line and the pseudo-random line (schedule version 2).

The rule (``cards/schedule.line_streams``, ``line_key``, ``inflight_problem``)
and the runner against the stub engine, which counts the requests of each
entropy source that are open at one moment: at most half of the limit on
requests in flight are quantum replies, each line is in prompt order across
its arms, a free stream takes the next sample of its own line, no line waits
for the other, and a pause, an abort and a check stop leave nothing on the
engine.
"""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import run_check_helpers as h
from qr_llm_evals.analysis import schedule_report
from qr_llm_evals.cards import schedule
from qr_llm_evals.cards.schedule import PSEUDO_RANDOM_LINE, QUANTUM_LINE
from qr_llm_evals.models.envelope import SampleContext
from qr_llm_evals.models.schema import CardSelection, StudyConfig
from qr_llm_evals.runner import ListEventSink, RunControl, RunnerConfig, StartRefused
from qr_llm_evals.store import GenerationRow, RunStore
from stub_engine import StubEngine

QUANTUM = "quantum_grpc"
CONTROL = "qbert_prng_uniform"
MODEL = {"id": "qr-llm", "family": "qr_llm", "provider": "qr_server", "served_name": "qr-llm"}
#: Samples of one arm on the stub card: 2 prompts, 2 repetitions, 3 told cells.
PER_ARM = 12


def _now() -> datetime:
    return datetime.now(UTC)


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


def _runner(log_dir: Path, max_inflight: int, **over: Any) -> RunnerConfig:
    return RunnerConfig(
        vllm_origin="http://stub",
        max_inflight=max_inflight,
        repo_root=h.FIXTURES,
        token_log_dir=str(log_dir),
        token_log_wait_s=0.0,
        **over,
    )


def _orchestrator(
    rs: RunStore, config: StudyConfig, engine: StubEngine, max_inflight: int, **kwargs: Any
) -> Any:
    assert engine.token_log_dir is not None
    return h.orchestrator(
        rs,
        config,
        kwargs.pop("cards", {h.CARD: h.card(judged=False)}),
        engine,
        runner_config=_runner(engine.token_log_dir, max_inflight, **kwargs.pop("runner", {})),
        tier0_source="engine_log",
        clock=_now,
        perf=time.perf_counter,
        **kwargs,
    )


def _rows(rs: RunStore, config: StudyConfig) -> list[GenerationRow]:
    return [row for arm in config.arms for row in rs.generations(arm.id, h.CARD)]


def _is_quantum(ref: str) -> bool:
    return ref.startswith("qrng_")


def _of_line(refs: list[str], line: str) -> list[str]:
    return [ref for ref in refs if _is_quantum(ref) == (line == QUANTUM_LINE)]


def _lines(orch: Any) -> dict[str, list[str]]:
    """The pending samples of each line in the order its streams take them."""
    return {line: [job.sample_ref for job in jobs] for line, jobs in orch.plan_lines().items()}


def _set_of(ref: str) -> str:
    return ref.split("/", 2)[2]


def _arm_of(ref: str) -> str:
    return ref.split("/", 1)[0]


# ── the rule ────────────────────────────────────────────────────────────────


def test_the_dispatch_is_version_two_and_the_order_rule_kept_its_prefix() -> None:
    assert schedule.SCHEDULE_VERSION == 2
    # The order of the sets did not change with the dispatch: a resumed run keeps it.
    assert schedule.SCHEDULE_PREFIX == "qr-evals-schedule/1:"
    assert schedule.LINES == (QUANTUM_LINE, PSEUDO_RANDOM_LINE)
    for gone in (
        "CARD_STREAMS",
        "waves",
        "late_arms",
        "set_demand",
        "sets_in_flight",
        "arm_streams",
        "streams_in_flight",
    ):
        assert not hasattr(schedule, gone), gone


@pytest.mark.parametrize(
    ("quantum", "controls", "limit", "streams"),
    [
        # one and one (the smoke)
        (1, 1, 2, (1, 1)),
        (1, 1, 12, (6, 6)),
        (1, 1, 16, (8, 8)),
        # three and three (the study): the owner's example is the limit of 12
        (3, 3, 2, (1, 1)),
        (3, 3, 8, (4, 4)),
        (3, 3, 12, (6, 6)),
        (3, 3, 16, (8, 8)),
        # an odd limit: the quantum line has half, rounded down
        (3, 3, 5, (2, 3)),
        (1, 2, 3, (1, 2)),
        # one kind of arm: quantum replies never have more than half
        (3, 0, 12, (6, 0)),
        (0, 3, 12, (0, 12)),
        (0, 3, 1, (0, 1)),
    ],
)
def test_half_of_the_limit_are_quantum_streams_and_the_others_pseudo_random(
    quantum: int, controls: int, limit: int, streams: tuple[int, int], tmp_path: Path
) -> None:
    expected = dict(zip(schedule.LINES, streams, strict=True))
    assert schedule.line_streams(quantum, controls, limit) == expected
    assert sum(streams) <= limit and streams[0] <= limit // 2
    assert schedule.quantum_streams(limit) == limit // 2
    assert schedule.inflight_problem(quantum, controls, limit) is None
    if quantum == 0:
        config = h.study(seeded=controls)
        config = config.model_copy(update={"arms": config.arms[1:]})
    else:
        config = designed_study(quantum=quantum, seeds=(1, 7, 42)[:controls])
    engine = StubEngine(token_log_dir=tmp_path / "logs")
    orch = _orchestrator(h.run_store(tmp_path / "data", config), config, engine, limit)
    assert orch.start_refusals() == []
    assert orch.line_streams() == expected


def test_the_line_of_an_arm_follows_from_whether_it_draws_from_a_card(tmp_path: Path) -> None:
    assert schedule.line_of(draws_from_card=True) == QUANTUM_LINE
    assert schedule.line_of(draws_from_card=False) == PSEUDO_RANDOM_LINE
    config = designed_study()
    engine = StubEngine(token_log_dir=tmp_path / "logs")
    orch = _orchestrator(h.run_store(tmp_path / "data", config), config, engine, 12)
    assert {arm.id: orch.line_of(arm) for arm in config.arms} == {
        "qrng_a": QUANTUM_LINE,
        "qrng_b": QUANTUM_LINE,
        "qrng_c": QUANTUM_LINE,
        "prng_uniform_1": PSEUDO_RANDOM_LINE,
        "prng_uniform_7": PSEUDO_RANDOM_LINE,
        "prng_uniform_42": PSEUDO_RANDOM_LINE,
    }


@pytest.mark.parametrize(("quantum", "controls"), [(1, 1), (3, 3), (2, 0)])
def test_a_limit_that_leaves_the_quantum_line_no_stream_is_refused_before_anything_is_written(
    quantum: int, controls: int, tmp_path: Path
) -> None:
    problem = schedule.inflight_problem(quantum, controls, 1)
    assert problem is not None
    assert "QR_EVALS_MAX_INFLIGHT) is 1" in problem and "to 2 or more" in problem
    assert f"{quantum} quantum arm" in problem

    config = designed_study(quantum=quantum, seeds=(1, 7, 42)[:controls])
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(token_log_dir=tmp_path / "logs")
    sink = ListEventSink()
    orch = _orchestrator(rs, config, engine, 1, sink=sink)
    reasons = orch.start_refusals()
    assert len(reasons) == 1 and "at most half of it" in reasons[0]
    with pytest.raises(StartRefused, match="to 2 or more"):
        orch.run()
    # Nothing was written: the run can be started again once the limit is raised.
    run = rs.read_run()
    assert run.state == "created" and run.schedule_version is None and run.sittings == []
    assert engine.requests == [] and _rows(rs, config) == []
    refused = [event for event in sink.events if event.type == "error"]
    assert len(refused) == 1 and refused[0].data["code"] == "start_refused"
    assert _orchestrator(h.reopen(rs), config, engine, 2).run().state == "complete"


def test_a_run_from_before_the_schedule_is_not_refused_for_its_limit(tmp_path: Path) -> None:
    config = h.study(seeded=2)
    rs = h.per_arm_order(h.run_store(tmp_path / "data", config))
    orch = h.orchestrator(
        rs,
        config,
        {h.CARD: h.card(judged=False)},
        StubEngine(),
        runner_config=RunnerConfig(vllm_origin="http://stub", max_inflight=1, repo_root=h.FIXTURES),
    )
    # It never went by the schedule: the arms share the one request slot, as they did.
    assert orch.start_refusals() == []
    assert orch.run().state == "complete"


# ── the lines of a run ───────────────────────────────────────────────────────


def test_each_line_is_in_prompt_order_across_its_arms(tmp_path: Path) -> None:
    config = designed_study()
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(token_log_dir=tmp_path / "logs")
    # One stream for each line: the order of a line's requests is the order of the line.
    orch = _orchestrator(rs, config, engine, 2)
    key = orch.schedule_key()
    lines = _lines(orch)
    assert orch.run().state == "complete"

    arms = {
        QUANTUM_LINE: [arm.id for arm in config.arms if arm.source == "qrng"],
        PSEUDO_RANDOM_LINE: [arm.id for arm in config.arms if arm.source != "qrng"],
    }
    sets = schedule.order_sets(key, h.CARD, {_set_of(ref) for ref in engine.request_ids})
    assert len(sets) == PER_ARM
    for line in schedule.LINES:
        sent = _of_line(engine.request_ids, line)
        # Set 1 on every arm of the line, then set 2 on every arm, in the registered
        # orders of the sets and of the arms within a set, recomputed here from the key.
        expected = [
            f"{arm_id}/{h.CARD}/{sid}"
            for sid in sets
            for arm_id in schedule.order_arms(key, h.CARD, sid, arms[line])
        ]
        assert sent == expected == lines[line] and len(sent) == 3 * PER_ARM
        # So no arm is ever more than one set ahead of another arm of its source.
        seen = dict.fromkeys(arms[line], 0)
        for ref in sent:
            seen[_arm_of(ref)] += 1
            assert max(seen.values()) - min(seen.values()) <= 1
    # The order of the sets is not the order the eval lists its prompts in,
    assert sets != sorted(sets)
    # and the arms of a line do not come in one fixed order in every set.
    firsts = {_arm_of(ref) for ref in lines[QUANTUM_LINE][::3]}
    assert len(firsts) > 1


def test_with_a_limit_of_twelve_the_run_starts_with_prompts_one_and_two_of_all_six_arms(
    tmp_path: Path,
) -> None:
    """The owner's example (decisions.md, 13 December 15:45)."""
    config = designed_study()
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(token_log_dir=tmp_path / "logs")
    orch = _orchestrator(rs, config, engine, 12)
    assert orch.line_streams() == {QUANTUM_LINE: 6, PSEUDO_RANDOM_LINE: 6}
    lines = _lines(orch)
    first_twelve = lines[QUANTUM_LINE][:6] + lines[PSEUDO_RANDOM_LINE][:6]
    key = orch.schedule_key()
    two_sets = schedule.order_sets(key, h.CARD, {_set_of(ref) for ref in lines[QUANTUM_LINE]})[:2]
    assert {(_arm_of(ref), _set_of(ref)) for ref in first_twelve} == {
        (arm.id, sid) for arm in config.arms for sid in two_sets
    }
    # Every one of the first twelve replies stands still after its first token. One
    # control reply of prompt 1 is let go long before the others.
    fast = lines[PSEUDO_RANDOM_LINE][0]
    engine.stalls = {ref: (1, 1.0 if ref == fast else 4.0) for ref in first_twelve}
    assert orch.run().state == "complete"

    sent = engine.request_ids
    assert set(sent[:12]) == set(first_twelve)
    # The control reply ended first. The stream it freed took the first open control
    # sample of prompt 3, and not a quantum sample, although quantum samples of
    # prompt 3 were waiting as well.
    third_set = schedule.order_sets(key, h.CARD, {_set_of(ref) for ref in sent})[2]
    assert sent[12] == lines[PSEUDO_RANDOM_LINE][6]
    assert not _is_quantum(sent[12]) and _set_of(sent[12]) == third_set
    # No quantum sample of prompt 3 was sent before a quantum reply had ended.
    rows = {row.sample_ref: row for row in _rows(rs, config)}
    first_quantum_end = min(rows[ref].timing.finished for ref in lines[QUANTUM_LINE][:6])
    for ref in lines[QUANTUM_LINE][6:]:
        assert rows[ref].timing.started >= first_quantum_end
    assert engine.peak_open[QUANTUM] == 6 and engine.peak_open[CONTROL] == 6


@pytest.mark.parametrize(
    ("quantum", "controls", "limit"),
    [(3, 3, 12), (3, 3, 5), (1, 1, 16), (1, 3, 8), (3, 1, 8), (3, 0, 12)],
)
def test_quantum_replies_never_have_more_than_half_of_the_limit(
    quantum: int, controls: int, limit: int, tmp_path: Path
) -> None:
    config = designed_study(quantum=quantum, seeds=(1, 7, 42)[:controls])
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(chunk_delay_s=0.03, token_log_dir=tmp_path / "logs")
    orch = _orchestrator(rs, config, engine, limit)
    # Long and short replies on both lines: every third sample stands still for a while.
    lines = _lines(orch)
    engine.stalls = {
        ref: (1, 0.25)
        for refs in lines.values()
        for index, ref in enumerate(refs)
        if index % 3 == 0
    }
    run = orch.run()
    assert run.state == "complete" and run.schedule_version == 2 and run.resumed_under is None
    assert len(engine.requests) == PER_ARM * (quantum + controls)

    half = limit // 2
    # Never more than half, at any moment, and the whole half was in use.
    assert engine.peak_open[QUANTUM] == half
    assert engine.peak_open[CONTROL] == (limit - half if controls else 0)
    assert sum(engine.open_now.values()) == 0
    # The same from the stored times of the replies.
    report = schedule_report.build(rs.run_dir.path)
    assert report is not None
    in_flight = {row["line"]: row["max_in_flight"] for row in report["lines"]}
    assert in_flight[QUANTUM_LINE] == half
    if controls:
        assert in_flight[PSEUDO_RANDOM_LINE] == limit - half
    # Nothing waited for a card, and nothing says it did.
    rows = _rows(rs, config)
    assert all(row.card_wait_ms is None for row in rows)
    assert "card_wait_ms" not in rs.arm_card(config.arms[0].id, h.CARD).generations_jsonl.read_text(
        encoding="utf-8"
    )
    # No reply was tainted and every quantum reply is labelled quantum.
    assert rs.taints() == []
    assert all(row.provenance.quantum == _is_quantum(row.sample_ref) for row in rows)


def test_more_than_two_quantum_replies_are_in_flight_when_the_limit_allows_it(
    tmp_path: Path,
) -> None:
    """Version 1 held the quantum arms to two replies, one for each card."""
    config = designed_study()
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(chunk_delay_s=0.05, token_log_dir=tmp_path / "logs")
    assert _orchestrator(rs, config, engine, 16).run().state == "complete"
    assert engine.peak_open[QUANTUM] == 8 > 2
    assert engine.peak_open[CONTROL] == 8


def test_a_study_without_a_quantum_arm_uses_every_stream_for_its_one_line(tmp_path: Path) -> None:
    config = h.study(seeded=3)
    config = config.model_copy(update={"arms": config.arms[1:]})
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(chunk_delay_s=0.05)
    orch = h.orchestrator(
        rs,
        config,
        {h.CARD: h.card(judged=False)},
        engine,
        runner_config=RunnerConfig(vllm_origin="http://stub", max_inflight=6, repo_root=h.FIXTURES),
    )
    assert orch.line_streams() == {QUANTUM_LINE: 0, PSEUDO_RANDOM_LINE: 6}
    assert list(orch.plan_lines()) == [PSEUDO_RANDOM_LINE]
    assert orch.run().state == "complete"
    assert sum(engine.peak_open.values()) == 6


def test_a_long_reply_on_one_source_does_not_delay_the_line_of_the_other(tmp_path: Path) -> None:
    config = designed_study(quantum=1, seeds=(1,))
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(token_log_dir=tmp_path / "logs")
    orch = _orchestrator(rs, config, engine, 2)
    assert orch.line_streams() == {QUANTUM_LINE: 1, PSEUDO_RANDOM_LINE: 1}
    # The control's first reply stands still for two seconds after its first token.
    slow = _lines(orch)[PSEUDO_RANDOM_LINE][0]
    engine.stalls = {slow: (1, 2.0)}
    assert orch.run().state == "complete"

    rows = {row.sample_ref: row for row in _rows(rs, config)}
    held = rows[slow].timing
    quantum = [row.timing for ref, row in rows.items() if _is_quantum(ref)]
    assert len(quantum) == PER_ARM
    # The quantum line took sample after sample while that one reply was in flight.
    meanwhile = [t for t in quantum if held.started < t.started and t.finished < held.finished]
    assert len(meanwhile) >= 3
    # The control's own line waited for it, as a line of one stream does.
    later = [row.timing for ref, row in rows.items() if not _is_quantum(ref) and ref != slow]
    assert all(t.started >= held.finished for t in later)


def test_a_resumed_run_continues_both_lines_where_they_stopped(tmp_path: Path) -> None:
    config = designed_study()
    rs = h.run_store(tmp_path / "data", config)
    control = RunControl()
    first_engine = StubEngine(token_log_dir=tmp_path / "logs")

    def abort_part_way(body: dict[str, Any]) -> None:
        if len(first_engine.requests) == 25:
            control.abort("host")

    first_engine.on_request = abort_part_way
    first = _orchestrator(rs, config, first_engine, 2, control=control)
    lines = _lines(first)
    assert first.run().state == "aborted"
    done = {row.sample_ref for row in _rows(rs, config) if row.finish_reason in ("stop", "length")}
    assert 0 < len(done) < 6 * PER_ARM
    for line in schedule.LINES:
        # A line of one stream stopped at one place: what is done is its beginning.
        n_done = sum(1 for ref in lines[line] if ref in done)
        assert set(lines[line][:n_done]) <= done

    resumed = h.reopen(rs)
    resumed.write_run(resumed.read_run().model_copy(update={"state": "paused"}))
    engine = StubEngine(token_log_dir=tmp_path / "logs")
    again = _orchestrator(resumed, config, engine, 2)
    run = again.run()
    assert run.state == "complete" and len(run.sittings) == 2
    assert run.schedule_version == 2 and run.resumed_under is None
    assert set(engine.request_ids).isdisjoint(done)
    for line in schedule.LINES:
        # The same line without the samples that were completed, in the same order.
        left = [ref for ref in lines[line] if ref not in done]
        assert _of_line(engine.request_ids, line) == left and left
    completed = [row for row in _rows(resumed, config) if row.finish_reason in ("stop", "length")]
    assert len({row.sample_ref for row in completed}) == 6 * PER_ARM


def _two_evals(tmp_path: Path, **kwargs: Any) -> tuple[Any, RunStore, StubEngine, str]:
    base = h.card(judged=False)
    second = base.model_copy(update={"id": "stub_second"})
    config = designed_study(quantum=1, seeds=(1,))
    config = config.model_copy(
        update={"cards": [CardSelection(card_id=h.CARD), CardSelection(card_id=second.id)]}
    )
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(token_log_dir=tmp_path / "logs")
    orch = _orchestrator(rs, config, engine, 2, cards={h.CARD: base, second.id: second}, **kwargs)
    return orch, rs, engine, second.id


def test_a_line_goes_on_to_its_next_eval_without_waiting_for_the_other_line(tmp_path: Path) -> None:
    orch, rs, engine, second = _two_evals(tmp_path)
    lines = _lines(orch)
    # Each line holds the evals in the run's order: all of the first, then the second.
    for line in schedule.LINES:
        evals = [ref.split("/")[1] for ref in lines[line]]
        assert evals == [h.CARD] * PER_ARM + [second] * PER_ARM
    slow = lines[PSEUDO_RANDOM_LINE][0]
    engine.stalls = {slow: (1, 4.0)}
    assert orch.run().state == "complete"
    held = next(row for row in rs.generations("prng_uniform_1", h.CARD) if row.sample_ref == slow)
    on_second = rs.generations("qrng_a", second)
    assert len(on_second) == PER_ARM
    # The quantum line was in its second eval while the other line was still at the
    # first sample of its first.
    assert min(row.timing.started for row in on_second) < held.timing.finished


def test_the_end_of_an_eval_is_told_when_its_last_sample_is_done_on_every_arm(
    tmp_path: Path,
) -> None:
    """``end_of_card`` needs every reply of an eval, whichever line gets there last."""
    orch, rs, engine, second = _two_evals(tmp_path)
    lines = _lines(orch)
    ended: list[tuple[str, int, int]] = []
    real = orch._breaker.end_of_card

    def end_of_card(card_id: str) -> Any:
        done = {
            (arm, card): len(rs.completed_refs(arm, card))
            for arm in ("qrng_a", "prng_uniform_1")
            for card in (h.CARD, second)
        }
        ended.append((card_id, done[("qrng_a", card_id)], done[("prng_uniform_1", card_id)]))
        return real(card_id)

    orch._breaker.end_of_card = end_of_card
    # The pseudo-random line is held at its first sample while the quantum line runs through.
    engine.stalls = {lines[PSEUDO_RANDOM_LINE][0]: (1, 1.0)}
    assert orch.run().state == "complete"
    # Each eval ended once, and only when both arms had every reply of it.
    assert ended == [(h.CARD, PER_ARM, PER_ARM), (second, PER_ARM, PER_ARM)]


def _inspect_executor(runner: Any, arm: Any, selected: Any) -> None:
    for epoch in range(4):
        runner.dispatch_inspect(
            arm,
            selected,
            SampleContext(selected.id, "p1", epoch, selected.max_tokens),
            [{"role": "user", "content": "hi"}],
        )


def test_an_eval_that_runs_through_inspect_keeps_quantum_replies_to_half_of_the_limit(
    tmp_path: Path,
) -> None:
    card = h.card(judged=False).model_copy(update={"id": "stub_inspect", "engine": "inspect"})
    config = designed_study().model_copy(update={"cards": [CardSelection(card_id=card.id)]})
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(chunk_delay_s=0.05, token_log_dir=tmp_path / "logs")
    orch = _orchestrator(
        rs, config, engine, 4, cards={card.id: card}, inspect_executor=_inspect_executor
    )
    assert orch.run().state == "complete"
    assert len(engine.requests) == 6 * 4
    # Inspect has a loop for each of the three quantum arms; two of their requests at a time.
    assert engine.peak_open[QUANTUM] == 2
    assert engine.peak_open[CONTROL] == 2


# ── pause, abort, a check stop ───────────────────────────────────────────────


def _run_in_thread(orch: Any) -> tuple[threading.Thread, list[Any]]:
    result: list[Any] = []
    thread = threading.Thread(target=lambda: result.append(orch.run()), daemon=True)
    thread.start()
    return thread, result


def test_a_pause_lets_the_replies_in_flight_finish_and_leaves_nothing_on_the_engine(
    tmp_path: Path,
) -> None:
    config = designed_study()
    rs = h.run_store(tmp_path / "data", config)
    control = RunControl()
    engine = StubEngine(chunk_delay_s=0.03, token_log_dir=tmp_path / "logs")

    def pause_on_the_first(body: dict[str, Any]) -> None:
        if len(engine.requests) == 1:
            control.pause()

    engine.on_request = pause_on_the_first
    orch = _orchestrator(rs, config, engine, 12, control=control)
    thread, result = _run_in_thread(orch)
    deadline = time.monotonic() + 180  # a bound for a failure; a busy machine is slow
    while rs.read_run().state != "paused" or not control.quiet:
        assert time.monotonic() < deadline, "the run did not come to rest under the pause"
        time.sleep(0.01)
    sent = len(engine.requests)
    # What was sent before the pause was seen finished; a stream holds one sample at most.
    assert 1 <= sent <= 12
    time.sleep(0.4)
    assert len(engine.requests) == sent, "a paused run sends nothing"
    assert control.quiet and control.in_flight_count == 0
    assert sum(engine.open_now.values()) == 0
    done = [row for row in _rows(rs, config) if row.finish_reason in ("stop", "length")]
    assert len(done) == sent
    control.resume()
    thread.join(timeout=600)
    run = result[0]
    assert run.state == "complete" and len(engine.requests) == 6 * PER_ARM
    # The many streams wrote one pause and one return from it.
    assert len(run.sittings) == 2


def test_an_abort_closes_every_stream_and_leaves_nothing_on_the_engine(tmp_path: Path) -> None:
    config = designed_study()
    rs = h.run_store(tmp_path / "data", config)
    control = RunControl()
    engine = StubEngine(chunk_delay_s=0.05, token_log_dir=tmp_path / "logs")

    def abort_when_all_streams_are_open(body: dict[str, Any]) -> None:
        if len(engine.requests) == 12:
            control.abort("host")

    engine.on_request = abort_when_all_streams_are_open
    run = _orchestrator(rs, config, engine, 12, control=control).run()
    assert run.state == "aborted"
    assert control.quiet and control.in_flight_count == 0
    assert sum(engine.open_now.values()) == 0
    assert len(engine.requests) < 6 * PER_ARM


def test_a_check_stop_lets_the_replies_in_flight_finish_and_the_run_pauses(tmp_path: Path) -> None:
    config = designed_study()
    rs = h.run_store(tmp_path / "data", config)
    control = RunControl()
    engine = StubEngine(chunk_delay_s=0.03, token_log_dir=tmp_path / "logs")
    holder: list[Any] = []

    def stop_on_the_twelfth(body: dict[str, Any]) -> None:
        if len(engine.requests) == 12:
            holder[0].stop_for(lambda breaker: breaker.judge_phase_error("TestStop"))

    engine.on_request = stop_on_the_twelfth
    orch = _orchestrator(rs, config, engine, 12, control=control)
    holder.append(orch)
    run = orch.run()
    assert run.state == "paused" and len(run.halts) == 1
    assert control.quiet and control.in_flight_count == 0
    assert sum(engine.open_now.values()) == 0
    sent = len(engine.requests)
    assert 12 <= sent < 6 * PER_ARM
    # Every reply that was sent finished and is stored: a stop cuts nothing.
    done = [row for row in _rows(rs, config) if row.finish_reason in ("stop", "length")]
    assert len(done) == sent

    # The host's resume builds a new orchestrator, which goes on with what is left.
    again_engine = StubEngine(token_log_dir=tmp_path / "logs")
    again = _orchestrator(h.reopen(rs), config, again_engine, 12)
    assert again.run().state == "complete"
    assert len(again_engine.requests) == 6 * PER_ARM - sent


def test_quiet_also_counts_a_reply_that_is_on_its_way_and_not_yet_in_flight() -> None:
    control = RunControl()
    assert control.quiet and control.in_flight_count == 0
    with control.starting():
        # Its request is being built: nothing is in flight.
        assert control.in_flight_count == 0 and not control.quiet
        with control.in_flight():
            assert control.in_flight_count == 1 and not control.quiet
        assert not control.quiet
    assert control.quiet
    with control.in_flight():
        assert not control.quiet
    assert control.quiet


# ── a run that started under version 1 ───────────────────────────────────────


def test_a_run_started_under_version_one_goes_on_in_two_lines_and_says_so(tmp_path: Path) -> None:
    from qr_llm_evals.cards.result_checks import CHECKS_VERSION
    from qr_llm_evals.store.health import summarise

    config = designed_study()
    rs = h.run_store(tmp_path / "data", config)
    # As the paused canary is: started under sets and waves, nothing else known of it.
    rs.write_run(
        rs.read_run().model_copy(
            update={
                "state": "paused",
                "checks_version": CHECKS_VERSION,
                "schedule_version": 1,
                "sittings": [h.NOW],
            }
        )
    )
    assert [c.kind for c in summarise(rs).cautions] == ["run_not_complete"]
    engine = StubEngine(chunk_delay_s=0.05, token_log_dir=tmp_path / "logs")
    orch = _orchestrator(rs, config, engine, 12)
    # Under version 1 this run needed five in flight and held the quantum arms to two.
    assert orch.start_refusals() == []
    # The order of the sets is the one version 1 had: the same key, the same ranks.
    line = [_set_of(ref) for ref in _lines(orch)[QUANTUM_LINE] if _arm_of(ref) == "qrng_a"]
    assert line == schedule.order_sets(orch.schedule_key(), h.CARD, line) and len(line) == PER_ARM
    run = orch.run()
    assert run.state == "complete"
    assert run.schedule_version == 1 and run.resumed_under == 2 and len(run.sittings) == 2
    assert engine.peak_open[QUANTUM] == 6

    cautions = [c for c in summarise(rs).cautions if c.kind == "schedule_versions"]
    assert len(cautions) == 1
    assert "started under version 1" in cautions[0].text
    assert "resumed under version 2" in cautions[0].text
    report = schedule_report.build(rs.run_dir.path)
    assert report is not None
    assert report["schedule_version"] == 1 and report["resumed_under"] == 2
    on_disk = rs.run_dir.run_json.read_text(encoding="utf-8")
    assert '"resumed_under": 2' in on_disk


def test_a_row_of_a_version_one_run_that_carries_its_card_wait_still_loads(tmp_path: Path) -> None:
    config = designed_study(quantum=1, seeds=(1,))
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(token_log_dir=tmp_path / "logs")
    assert _orchestrator(rs, config, engine, 2).run().state == "complete"
    row = rs.generations("qrng_a", h.CARD)[0]
    assert "card_wait_ms" not in row.model_dump(mode="json", exclude_none=True)
    old = GenerationRow.model_validate({**row.model_dump(mode="json"), "card_wait_ms": 412})
    assert old.card_wait_ms == 412
