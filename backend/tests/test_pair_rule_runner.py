"""The pair rule in the runner, against the stub engine (schedule version 2).

A study with a ``conditioning`` block starts under the pair rule: every
quantum arm of a matched set goes out with its share of the set's controls as
soon as a card and the request slots are free. The stub engine gives each open
quantum request a card of its own while one is free and counts the requests
that found none, and its replies here are of very uneven length.

What is held, for three and three, one and one, one and three and three and
one: at most two card replies in flight and never two on one card, never more
requests than the limit, every sample generated exactly once (also across a
pause, a stop by a check, an abort with a reply the crash cut, and a reply
the fallback rule set aside), the two replies of a pair sent together, and the
time report. Which run goes by which rule is the last part.
``test_pair_rule.py`` holds the rule and the line without an engine.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import run_check_helpers as h
from qr_llm_evals.analysis import schedule_report
from qr_llm_evals.cards import schedule
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.readiness.server_route import inflight_warning
from qr_llm_evals.runner import CardGate, RunControl, StartRefused
from qr_llm_evals.runner.scoring import TASK_SCORER
from qr_llm_evals.store import RunStore
from stub_engine import WORDS, Reply, StubEngine
from test_card_gate import (
    CONTROL,
    QUANTUM,
    _orchestrator,
    _rows,
    _runner,
    _set_of,
    designed_study,
)

DONE = ("stop", "length")
#: Multiplies the number of matched sets of the test over the four mixes. The gate runs
#: it at 1 (24 to 72 sets a mix, each through the whole pipeline); the numbers of the pull
#: request that built the rule are from a run at 60, thousands of sets a mix.
SCALE = int(os.environ.get("QR_EVALS_PAIR_RULE_SCALE", "1"))


def _uneven(body: dict[str, Any]) -> Reply:
    """A reply of 1 to 40 tokens, fixed by the request: most are short and a few are long."""
    digest = hashlib.sha256(str(body["request_id"]).encode()).digest()
    tokens = 1 + (digest[0] % 8 if digest[1] % 4 else 8 + digest[0] % 32)
    return Reply(text=" ".join(WORDS[(digest[2] + 5 * i) % len(WORDS)] for i in range(tokens)))


def _engine(tmp_path: Path, **over: Any) -> StubEngine:
    return StubEngine(
        chunk_delay_s=over.pop("chunk_delay_s", 0.004),
        token_log_dir=tmp_path / "logs",
        script=over.pop("script", _uneven),
        **over,
    )


def _quantum(config: StudyConfig) -> set[str]:
    return {arm.id for arm in config.arms if arm.source == "qrng"}


def _parts_of(orch: Any, rs: RunStore, config: StudyConfig) -> list[list[Any]]:
    """The completed rows of the run by part, as the registered hashes cut each set."""
    key, quantum = orch.schedule_key(), _quantum(config)
    by_set: dict[str, dict[str, Any]] = {}
    for row in _rows(rs, config):
        if row.finish_reason in DONE:
            by_set.setdefault(_set_of(row), {})[row.arm_id] = row
    out: list[list[Any]] = []
    for sid, members in by_set.items():
        order = schedule.order_arms(key, h.CARD, sid, [arm.id for arm in config.arms])
        for group in schedule.parts(order, quantum):
            out.append([members[arm] for arm in group if arm in members])
    return out


def _report(rs: RunStore, orch: Any) -> dict[str, Any] | None:
    """The time report of the run, under the plan hash its runner planned from.

    The run's stand-in pre-registration states no plan hash, so the runner
    planned from the study and its cards; the report is given the same hash,
    or it would cut the sets in another arm order.
    """
    plan = StatisticalPlan.from_config(orch.study, orch.cards)
    return schedule_report.build(rs.run_dir.path, plan.plan_hash)


def _completed(rs: RunStore, config: StudyConfig) -> list[str]:
    return [row.sample_ref for row in _rows(rs, config) if row.finish_reason in DONE]


class TimedGate(CardGate):
    """The card gate, adding up how long its cards were held."""

    def __init__(self, streams: int = schedule.CARD_STREAMS) -> None:
        super().__init__(streams)
        self._clock = threading.Lock()
        self._held = 0
        self._at = self.first = self.last = 0.0
        self.card_seconds = 0.0

    def _change(self, delta: int) -> None:
        now = time.perf_counter()
        with self._clock:
            self.card_seconds += self._held * (now - self._at)
            self._at, self._held = now, self._held + delta
            self.first, self.last = self.first or now, now

    def acquire(self, place: Any, timeout: float) -> bool:
        got = super().acquire(place, timeout)
        if got:
            self._change(1)
        return got

    def release(self) -> None:
        self._change(-1)
        super().release()

    @property
    def use(self) -> float:
        """The share of the cards' time, from the first card taken to the last given back, in use."""
        return self.card_seconds / (self.streams * (self.last - self.first))


def _with_prompts(
    rs: RunStore,
    config: StudyConfig,
    engine: StubEngine,
    limit: int,
    prompts: int,
    gate: CardGate | None = None,
) -> Any:
    """An orchestrator whose stub card has ``prompts`` prompts: six matched sets each."""
    assert engine.token_log_dir is not None
    card = h.card(items=prompts, judged=False)
    orch = h.orchestrator(
        rs,
        config,
        {h.CARD: card},
        engine,
        runner_config=_runner(engine.token_log_dir, limit),
        tier0_source="engine_log",
        clock=lambda: datetime.now(UTC),
        perf=time.perf_counter,
        card_gate=gate,
    )
    items = [{"prompt_id": f"m{i}", "prompt": f"Write about item {i}."} for i in range(prompts)]
    h.with_task(orch, card, build_items=lambda **_: [dict(item) for item in items])
    return orch


# ── one run of the full study ────────────────────────────────────────────────


def test_three_and_three_go_out_in_pairs_and_the_next_pair_does_not_wait_for_the_set(
    tmp_path: Path,
) -> None:
    config = designed_study()
    rs = h.run_store(tmp_path / "data", config)
    engine = _engine(tmp_path, chunk_delay_s=0.006)
    orch = _orchestrator(rs, config, engine, 6)
    assert orch.schedule_rule == schedule.PAIR_RULE and orch.start_refusals() == []
    run = orch.run()
    assert run.state == "complete" and run.schedule_version == 2 and len(run.sittings) == 1
    assert len(engine.requests) == 72 and len(set(engine.request_ids)) == 72

    # Two cards, a reply on each, and never more requests than the limit.
    assert engine.peak_open[QUANTUM] == 2 and engine.card_conflicts == 0
    assert engine.peak_open_total <= 6 and sum(engine.open_now.values()) == 0

    quantum = _quantum(config)
    parts = _parts_of(orch, rs, config)
    assert len(parts) == 36
    card_rows = [row for part in parts for row in part if row.arm_id in quantum]
    for part in parts:
        # A pair: one quantum arm and one control, in flight at one moment, with one wait.
        assert sorted(row.arm_id in quantum for row in part) == [False, True]
        assert max(r.timing.started for r in part) < min(r.timing.finished for r in part)
        assert len({row.card_wait_ms for row in part}) == 1
        # It went out when a card was free: at most one other quantum reply was in flight.
        (own,) = [row for row in part if row.arm_id in quantum]
        beside = [
            row
            for row in card_rows
            if row is not own and row.timing.started < own.timing.started < row.timing.finished
        ]
        assert len(beside) <= 1
    # The lane asks for the next pair as soon as it has sent one, so nearly every pair
    # stood in line; only the two that found both cards free at the start did not.
    assert sum(part[0].card_wait_ms is None for part in parts) <= 2

    # Pairs of two sets were in flight together: the cards did not wait for a set to end.
    by_set: dict[str, list[Any]] = {}
    for row in _rows(rs, config):
        by_set.setdefault(_set_of(row), []).append(row)
    spans = sorted(
        (min(r.timing.started for r in rows), max(r.timing.finished for r in rows))
        for rows in by_set.values()
    )
    assert any(later[0] < earlier[1] for earlier, later in zip(spans, spans[1:], strict=False))

    assert rs.taints() == []
    assert all(row.provenance.quantum == (row.arm_id in quantum) for row in _rows(rs, config))

    report = _report(rs, orch)
    assert report is not None and report["schedule_version"] == 2
    late = {row["arm_id"]: row for row in report["late"]["by_arm"]}
    # In every set two of three arms of each side are not in the first pair.
    assert {row["n_late"] for row in late.values()} <= set(range(0, 13))
    sides = {row["side"]: row for row in report["late"]["by_side"]}
    assert sides["quantum"]["n_late"] == sides["control"]["n_late"] == 24
    assert sides["quantum"]["share_late"] == sides["control"]["share_late"] == 0.667
    assert report["parts"]["kind"] == "part" and report["parts"]["n_groups"] == 36
    assert report["parts"]["n_measured"] == 36 and report["parts"]["n_split_over_sittings"] == 0
    # The spread of a pair's two starts is the rows' own, and the two overlapped (above).
    widest = max(
        (max(r.timing.started for r in part) - min(r.timing.started for r in part)).total_seconds()
        for part in parts
    )
    assert report["parts"]["start_spread"]["max_s"] == round(widest, 3)
    # Each reply of a pair carries the pair's wait, on both sides alike.
    waits = {row["arm_id"]: row for row in report["card_waits"]}
    assert set(waits) == {arm.id for arm in config.arms}
    assert sum(waits[a]["n_waited"] for a in quantum) == sum(
        waits[a]["n_waited"] for a in waits if a not in quantum
    )


@pytest.mark.parametrize(
    ("quantum", "seeds", "limit", "prompts"),
    [(3, (1, 7, 42), 6, 4), (1, (1,), 6, 12), (1, (1, 7, 42), 8, 6), (3, (1,), 6, 6)],
    ids=["three-and-three", "one-and-one", "one-and-three", "three-and-one"],
)
def test_every_mix_keeps_the_cards_the_limit_and_one_reply_for_each_sample(
    tmp_path: Path, quantum: int, seeds: tuple[int, ...], limit: int, prompts: int
) -> None:
    prompts *= SCALE
    config = designed_study(quantum=quantum, seeds=seeds)
    rs = h.run_store(tmp_path / "data", config)
    engine = _engine(tmp_path, chunk_delay_s=0.001)
    gate = TimedGate()
    orch = _with_prompts(rs, config, engine, limit, prompts, gate)
    began = time.perf_counter()
    assert orch.run().state == "complete"
    seconds = time.perf_counter() - began
    assert gate.in_use == 0 and gate.waiting == 0

    sets = prompts * 6
    n_arms = quantum + len(seeds)
    assert len(engine.requests) == sets * n_arms
    assert Counter(engine.request_ids) == Counter(_completed(rs, config))
    assert set(Counter(engine.request_ids).values()) == {1}
    # Never more card replies than cards, never two on one card, never above the limit.
    assert engine.peak_open[QUANTUM] == schedule.CARD_STREAMS and engine.card_conflicts == 0
    assert engine.peak_open_total <= limit and engine.peak_open[CONTROL] <= limit - 1
    assert rs.taints() == []

    drawing = _quantum(config)
    parts = _parts_of(orch, rs, config)
    assert len(parts) == sets * quantum
    for part in parts:
        assert [row.arm_id in drawing for row in part].count(True) == 1
        assert len({row.card_wait_ms for row in part}) == 1
        assert max(r.timing.started for r in part) < min(r.timing.finished for r in part) or (
            len(part) == 1
        )

    report = _report(rs, orch)
    assert report is not None and report["parts"]["n_groups"] == sets * quantum
    # The replies of a part started together: far closer than a reply takes to store.
    assert report["parts"]["n_measured"] == sets * min(quantum, len(seeds))
    assert report["parts"]["start_spread"]["median_s"] < 0.05
    late = {row["arm_id"]: row["share_late"] for row in report["late"]["by_arm"]}
    sides = {row["side"]: row for row in report["late"]["by_side"]}
    if quantum == len(seeds):
        # As many late controls as late quantum replies, and no arm favoured.
        assert sides["quantum"]["n_late"] == sides["control"]["n_late"]
        share = (quantum - 1) / quantum
        assert all(abs(value - share) < 0.3 / SCALE**0.5 for value in late.values()), late
    elif quantum == 1:
        assert set(late.values()) == {0.0}, "one quantum arm takes every control with it"
    else:
        assert sides["control"]["share_late"] == 1.0, "the control starts with the middle arm"
        assert abs(sides["quantum"]["share_late"] - 0.667) < 0.001
    late_shares = {side: row["share_late"] for side, row in sides.items()}
    # Shown with ``pytest -s``: the numbers of a scaled run.
    print(
        f"pair rule, {quantum} + {len(seeds)}, limit {limit}: {sets} sets, "
        f"{len(engine.requests)} replies in {seconds:.1f} s; card replies at most "
        f"{engine.peak_open[QUANTUM]}, two on one card {engine.card_conflicts}, requests at "
        f"most {engine.peak_open_total}; cards in use {gate.use:.1%} of the time; "
        f"late {late_shares}; "
        f"start spread in a part {report['parts']['start_spread']}"
    )


def test_the_pair_rule_keeps_the_cards_busier_than_sets_and_waves_on_the_same_replies(
    tmp_path: Path,
) -> None:
    """Three and three, a limit of six, replies of 1 to 40 tokens: both rules, one after the other.

    A seeded control gives the same reply under either rule and the script
    fixes every reply's length by its request, so the two runs generate
    replies of the same lengths. Under sets and waves a set waits for its
    longest reply; under the pair rule the next pair takes the card.
    """
    config = designed_study()
    use: dict[int, float] = {}
    seconds: dict[int, float] = {}
    for rule in (schedule.SET_RULE, schedule.PAIR_RULE):
        rs = h.run_store(tmp_path / f"data-{rule}", config)
        if rule == schedule.SET_RULE:
            h.sets_and_waves(rs)
        engine = StubEngine(
            chunk_delay_s=0.012, token_log_dir=tmp_path / f"logs-{rule}", script=_uneven
        )
        gate = TimedGate()
        orch = _with_prompts(rs, config, engine, 6, 2 * SCALE, gate)
        began = time.perf_counter()
        run = orch.run()
        seconds[rule] = time.perf_counter() - began
        assert run.state == "complete" and run.schedule_version == rule
        assert engine.peak_open[QUANTUM] == 2 and engine.card_conflicts == 0
        assert len(set(engine.request_ids)) == len(engine.requests) == 72 * SCALE
        use[rule] = gate.use
    print(
        f"three and three, limit 6, {12 * SCALE} sets: cards in use "
        f"{use[schedule.SET_RULE]:.1%} under sets and waves ({seconds[schedule.SET_RULE]:.1f} s), "
        f"{use[schedule.PAIR_RULE]:.1%} under the pair rule ({seconds[schedule.PAIR_RULE]:.1f} s)"
    )
    assert use[schedule.PAIR_RULE] >= 0.9, use
    assert use[schedule.PAIR_RULE] > use[schedule.SET_RULE] + 0.1, use
    assert seconds[schedule.PAIR_RULE] < seconds[schedule.SET_RULE]


def test_a_limit_of_one_part_is_valid_and_slow_and_below_a_part_the_run_is_refused(
    tmp_path: Path,
) -> None:
    config = designed_study()
    rs = h.run_store(tmp_path / "data", config)
    engine = _engine(tmp_path)
    refused = _orchestrator(rs, config, engine, 1)
    reasons = refused.start_refusals()
    assert len(reasons) == 1 and "largest part" in reasons[0] and "needs 2 in flight" in reasons[0]
    with pytest.raises(StartRefused, match="to 4 or more"):
        refused.run()
    stored = rs.read_run()
    assert stored.state == "created" and stored.schedule_version is None and engine.requests == []

    # Two requests carry one pair at a time: every pair still goes out whole.
    orch = _orchestrator(h.reopen(rs), config, engine, 2)
    assert orch.start_refusals() == []
    assert orch.run().state == "complete"
    assert engine.peak_open_total == 2 and engine.peak_open[QUANTUM] == 1
    assert len(set(engine.request_ids)) == 72

    assert "will not start" in (inflight_warning(config, 1) or "")
    advice = inflight_warning(config, 3) or ""
    assert "valid and slower" in advice and "will not start" not in advice
    assert inflight_warning(config, 4) is None and inflight_warning(config, 6) is None


# ── a pause, a stop, an abort and a crash ────────────────────────────────────


def test_a_pause_lets_the_pairs_in_flight_finish_and_holds_the_next_one_back(
    tmp_path: Path,
) -> None:
    config = designed_study()
    rs = h.run_store(tmp_path / "data", config)
    control = RunControl()
    engine = _engine(tmp_path, chunk_delay_s=0.01)

    def pause_on_the_first(body: dict[str, Any]) -> None:
        if len(engine.requests) == 1:
            control.pause()

    engine.on_request = pause_on_the_first
    orch = _orchestrator(rs, config, engine, 6, control=control)
    result: list[Any] = []
    thread = threading.Thread(target=lambda: result.append(orch.run()), daemon=True)
    thread.start()
    deadline = time.monotonic() + 180  # a bound for a failure; a busy machine is slow
    while rs.read_run().state != "paused" or not control.quiet:
        assert time.monotonic() < deadline, "the pairs in flight did not finish under the pause"
        time.sleep(0.01)
    time.sleep(0.3)
    first = engine.request_ids
    # Both cards were free, so one or two pairs were on their way; each finished whole,
    # and the rest of their set was held back with every later set.
    assert len(first) in (2, 4) and control.quiet
    done = set(_completed(rs, config))
    assert done == set(first)
    assert all(len(part) in (0, 2) for part in _parts_of(orch, rs, config))
    assert len({ref.split("/", 2)[2] for ref in first}) <= 2 and len(first) < 6
    control.resume()
    thread.join(timeout=600)
    assert result and result[0].state == "complete"
    assert Counter(engine.request_ids) == Counter(_completed(rs, config))
    assert len(engine.request_ids) == 72 and engine.peak_open[QUANTUM] == 2
    assert engine.card_conflicts == 0
    run = rs.read_run()
    assert len(run.sittings) == 2
    # The set the pause cut is completed in the second sitting, and the report says so.
    report = _report(rs, orch)
    assert report is not None and len(report["split_sets"]) >= 1
    assert report["parts"]["n_split_over_sittings"] == 0, "no pair was cut: a pause falls between"


def test_a_stop_by_a_check_and_the_resume_generate_every_sample_once(tmp_path: Path) -> None:
    config = designed_study()
    rs = h.run_store(tmp_path / "data", config)
    # Every request of one quantum arm fails: eight in a row stop the run.
    broken = _engine(
        tmp_path,
        script=lambda body: (
            Reply(status=500) if str(body["request_id"]).startswith("qrng_a/") else _uneven(body)
        ),
    )
    first = _orchestrator(rs, config, broken, 6)
    run = first.run()
    assert run.state == "paused" and len(run.open_halts()) == 1
    assert broken.peak_open[QUANTUM] <= 2 and broken.card_conflicts == 0
    done = set(_completed(rs, config))
    assert done and not any(ref.startswith("qrng_a/") for ref in done)

    engine = _engine(tmp_path)
    again = _orchestrator(h.reopen(rs), config, engine, 6)
    assert again.schedule_rule == schedule.PAIR_RULE
    resumed = again.run()
    assert resumed.state == "complete" and resumed.schedule_version == 2
    # Nothing that was complete was generated again, and nothing is missing.
    assert set(engine.request_ids).isdisjoint(done)
    assert len(set(engine.request_ids)) == len(engine.request_ids) == 72 - len(done)
    completed = _completed(rs, config)
    assert len(completed) == 72 and len(set(completed)) == 72
    assert engine.peak_open[QUANTUM] <= 2 and engine.card_conflicts == 0


def test_an_abort_with_a_reply_the_crash_cut_is_resumed_without_a_second_reply(
    tmp_path: Path,
) -> None:
    config = designed_study()
    rs = h.run_store(tmp_path / "data", config)
    control = RunControl()
    first_engine = _engine(tmp_path, chunk_delay_s=0.02)

    def abort_in_the_fourth_set(body: dict[str, Any]) -> None:
        if len(first_engine.requests) == 20:
            control.abort("host")

    first_engine.on_request = abort_in_the_fourth_set
    first = _orchestrator(rs, config, first_engine, 6, control=control)
    assert first.run().state == "aborted"
    done = set(_completed(rs, config))
    assert 0 < len(done) < 72

    # The process died between a reply's row and its score: the reply is complete, unscored.
    quantum = _quantum(config)
    cut = next(ref for ref in sorted(done) if ref.split("/")[0] in quantum)
    scores = rs.arm_card(cut.split("/")[0], h.CARD).scores_jsonl(TASK_SCORER)
    lines = scores.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [line for line in lines if json.loads(line)["sample_ref"] != cut]
    assert len(kept) == len(lines) - 1
    scores.write_text("".join(kept), encoding="utf-8", newline="\n")

    resumed = h.reopen(rs)
    resumed.write_run(resumed.read_run().model_copy(update={"state": "paused"}))
    engine = _engine(tmp_path, chunk_delay_s=0.02)
    again = _orchestrator(resumed, config, engine, 6)

    # The resume pairs the arms of a half-done set as the first sitting did: every part
    # it plans is what is left of a part of the whole set, never a new pairing.
    stored: dict[tuple[str, str], set[str]] = {}
    plans = {arm.id: again.plan_arm(arm, stored=stored) for arm in config.arms}
    planned = again.matched_parts(config.arms, [h.card(judged=False)], plans, stored)
    key = again.schedule_key()
    half_done = 0
    for part in planned:
        job = part.jobs[0]
        sid = schedule.set_id(job.ctx.prompt_id, job.epoch, job.told)
        whole = schedule.parts(
            schedule.order_arms(key, h.CARD, sid, [arm.id for arm in config.arms]), quantum
        )
        ids = [j.arm.id for j in part.jobs]
        (origin,) = [group for group in whole if set(ids) <= set(group)]
        assert ids == [arm for arm in origin if arm in ids]
        half_done += len(ids) < len(origin)
        assert all(j.sample_ref not in done for j in part.jobs)
    assert sum(len(part.jobs) for part in planned) == 72 - len(done)

    run = again.run()
    assert run.state == "complete" and len(run.sittings) == 2
    assert engine.peak_open[QUANTUM] <= 2 and engine.card_conflicts == 0
    assert set(engine.request_ids).isdisjoint(done), "a completed reply was generated again"
    assert cut not in engine.request_ids
    completed = _completed(resumed, config)
    assert len(completed) == 72 and len(set(completed)) == 72
    # The reply the crash cut was scored from what was stored.
    scored = [json.loads(line)["sample_ref"] for line in scores.read_text("utf-8").splitlines()]
    assert scored.count(cut) == 1
    report = _report(resumed, again)
    assert report is not None
    assert report["parts"]["n_split_over_sittings"] == half_done


# ── the fallback rule ────────────────────────────────────────────────────────


def test_a_reply_set_aside_is_generated_again_on_its_card_and_its_control_is_not(
    tmp_path: Path,
) -> None:
    config = designed_study()
    rs = h.run_store(tmp_path / "data", config)
    quantum = _quantum(config)
    planner = _orchestrator(rs, config, _engine(tmp_path), 6, started=False)
    target = next(job for job in planner.schedule_order()[12:] if job.arm.id in quantum)
    sid = schedule.set_id(target.ctx.prompt_id, target.epoch, target.told)
    order = schedule.order_arms(planner.schedule_key(), h.CARD, sid, [a.id for a in config.arms])
    (pair,) = [group for group in schedule.parts(order, quantum) if target.arm.id in group]
    (control_arm,) = [arm for arm in pair if arm not in quantum]
    control_ref = target.sample_ref.replace(target.arm.id + "/", control_arm + "/", 1)

    # Every token of the sample's first reply falls back: far above one percent.
    engine = _engine(
        tmp_path, chunk_delay_s=0.01, fallback_tokens={target.sample_ref: range(0, 64)}
    )
    orch = _orchestrator(rs, config, engine, 6)
    assert orch.run().state == "complete"
    assert orch.fallback_rule

    asked = Counter(str(body["vllm_xargs"]["qr_request_id"]) for body in engine.requests)
    # The reply was generated again, at once, on that arm alone.
    assert asked[target.sample_ref] == 1 and asked[target.sample_ref + "@2"] == 1
    assert asked[control_ref] == 1 and asked[control_ref + "@2"] == 0
    assert len(engine.requests) == 73 and set(asked.values()) == {1}
    # The new reply was no third stream on the cards: it had the card of the first.
    assert engine.peak_open[QUANTUM] == 2 and engine.card_conflicts == 0
    assert engine.peak_open_total <= 6
    rows = {row.sample_ref: row for row in _rows(rs, config) if row.finish_reason in DONE}
    assert len(rows) == 72 and rows[target.sample_ref].attempt == 2
    assert rs.set_aside_counts(target.arm.id, h.CARD) == {target.sample_ref: 1}
    assert rs.taints() == []


# ── a lane that waits for its session ────────────────────────────────────────


class _Session:
    """Dispatch hooks of a run whose supervised arms wait until a session opens."""

    def __init__(self) -> None:
        self.open = threading.Event()
        self.asked: Counter[str] = Counter()
        self.lock = threading.Lock()

    def admit(self, job: Any) -> tuple[str, str | None] | None:
        if job.arm.observer_mode != "supervised":
            return "unsupervised", None
        with self.lock:
            self.asked[job.sample_ref] += 1
        return ("supervised", "ses_1") if self.open.is_set() else None

    def finished(self, job: Any, outcome: Any) -> None:
        return None

    def stopped(self) -> None:
        return None


def test_a_supervised_lane_without_a_session_holds_no_card_and_few_threads(
    tmp_path: Path,
) -> None:
    base = designed_study(quantum=1, seeds=(1,))
    supervised = [
        arm.model_copy(update={"id": arm.id + "_s", "observer_mode": "supervised"})
        for arm in base.arms
    ]
    config = base.model_copy(update={"arms": [*base.arms, *supervised]})
    rs = h.run_store(tmp_path / "data", config)
    engine = _engine(tmp_path, chunk_delay_s=0.002)
    session = _Session()
    orch = _orchestrator(rs, config, engine, 6, dispatch_hooks=session)
    result: list[Any] = []
    thread = threading.Thread(target=lambda: result.append(orch.run()), daemon=True)
    thread.start()
    deadline = time.monotonic() + 180
    while len(engine.requests) < 24:
        assert time.monotonic() < deadline, "the unsupervised lane stood still"
        time.sleep(0.01)
    time.sleep(0.3)
    # The unsupervised sets ran through while nobody observed; no supervised reply was sent,
    # and the lane that waits holds no card: at most the parts two cards let out ask at all.
    assert len(engine.requests) == 24
    assert not any("_s/" in ref for ref in engine.request_ids)
    assert sum(engine.open_now.values()) == 0
    with session.lock:
        assert 1 <= len(session.asked) <= 4
    session.open.set()
    thread.join(timeout=600)
    assert result and result[0].state == "complete"
    assert len(engine.requests) == 48 and len(set(engine.request_ids)) == 48
    assert engine.peak_open[QUANTUM] <= 2 and engine.card_conflicts == 0


# ── which run goes by which rule ─────────────────────────────────────────────


def test_the_rule_is_chosen_at_the_first_start_and_kept(tmp_path: Path) -> None:
    cards = {h.CARD: h.card(judged=False)}
    conditioned = designed_study()
    # A study with a conditioning block starts under the pair rule.
    fresh = _orchestrator(
        h.run_store(tmp_path / "a", conditioned), conditioned, _engine(tmp_path), 6
    )
    assert fresh.schedule_rule == schedule.PAIR_RULE
    # A run of it that started under sets and waves keeps them: it is what it registered.
    old = h.sets_and_waves(h.run_store(tmp_path / "b", conditioned))
    engine = _engine(tmp_path)
    kept = _orchestrator(old, conditioned, engine, 6)
    assert kept.schedule_rule == schedule.SET_RULE and kept.set_workers(conditioned.arms) == 1
    run = kept.run()
    assert run.state == "complete" and run.schedule_version == 1
    report = _report(old, kept)
    assert report is not None and report["schedule_version"] == 1
    assert report["parts"]["kind"] == "wave" and report["parts"]["n_groups"] == 24
    sides = {row["side"]: row for row in report["late"]["by_side"]}
    assert sides["quantum"]["share_late"] == sides["control"]["share_late"] == 0.333

    # A study without the block starts under sets and waves, as it always did.
    plain = h.study(seeded=2)
    rs = h.run_store(tmp_path / "c", plain)
    plain_engine = StubEngine(chunk_delay_s=0.01)
    legacy = h.orchestrator(rs, plain, cards, plain_engine, max_inflight=3)
    assert legacy.schedule_rule == schedule.SET_RULE
    assert legacy.run().schedule_version == 1
    refs = plain_engine.request_ids
    # One set at a time, its three arms together, and the next set after the last reply.
    for start in range(0, 36, 3):
        assert len({ref.split("/", 2)[2] for ref in refs[start : start + 3]}) == 1
    # A run from before the schedule has no rule and keeps the per-arm loops.
    before = h.orchestrator(
        h.per_arm_order(h.run_store(tmp_path / "d", plain)), plain, cards, StubEngine()
    )
    assert before.schedule_rule is None


def test_a_run_of_a_version_this_backend_does_not_know_is_not_started(tmp_path: Path) -> None:
    config = designed_study()
    rs = h.sets_and_waves(h.run_store(tmp_path / "data", config))
    rs.write_run(rs.read_run().model_copy(update={"schedule_version": 3}))
    engine = _engine(tmp_path)
    orch = _orchestrator(rs, config, engine, 6)
    reasons = orch.start_refusals()
    assert len(reasons) == 1 and "schedule version 3" in reasons[0]
    with pytest.raises(StartRefused, match="does not know"):
        orch.run()
    assert engine.requests == []
    report = _report(rs, orch)
    assert report is not None and report["late"]["available"] is False
    assert "schedule version 3" in report["parts"]["reason"]
