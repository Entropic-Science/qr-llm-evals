"""At most two card-drawing replies in flight, each on its own card.

The gate itself (``runner/control.CardGate``), the rules derived from the
constant (``cards/schedule``), and the runner against the stub engine, which
counts the requests of each entropy source that are open at one moment: one
matched set of three quantum arms and three controls, several sets in flight,
the per-arm loops of an old run, a pause, and a resumed run.

The runs here are sent under schedule version 1, sets and waves
(``h.sets_and_waves``): the rule of a run that started before the pair rule,
which such a run keeps when it is resumed. ``test_pair_rule.py`` holds the
same limits against the pair rule.
"""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import run_check_helpers as h
from qr_llm_evals.cards import schedule
from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.runner import CardGate, RunControl, RunnerConfig, StartRefused
from qr_llm_evals.runner.control import WaveStart
from qr_llm_evals.store import RunStore
from stub_engine import StubEngine

QUANTUM = "quantum_grpc"
CONTROL = "qbert_prng_uniform"
MODEL = {"id": "qr-llm", "family": "qr_llm", "provider": "qr_server", "served_name": "qr-llm"}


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
            "title": "Two cards test study",
            "authors": ["Entropic Science"],
            "contact": "hello@entropic.science",
            "created_at": h.NOW.isoformat(),
            "models": [MODEL],
            "arms": arms,
            "seeds": list(seeds),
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
        {h.CARD: h.card(judged=False)},
        engine,
        runner_config=_runner(engine.token_log_dir, max_inflight, **kwargs.pop("runner", {})),
        tier0_source="engine_log",
        clock=_now,
        perf=time.perf_counter,
        **kwargs,
    )


def _rows(rs: RunStore, config: StudyConfig) -> list[Any]:
    return [row for arm in config.arms for row in rs.generations(arm.id, h.CARD)]


def _set_of(row: Any) -> str:
    return schedule.set_id(row.prompt_id, row.epoch, row.told_condition)


# ── the gate ────────────────────────────────────────────────────────────────


def test_two_places_get_a_card_at_once_and_the_third_waits_its_turn() -> None:
    gate = CardGate(2)
    first, second, third, fourth = (gate.queue() for _ in range(4))
    # The second is served although the first has not asked yet: a card is free for each.
    assert gate.acquire(second, 0.0) and gate.acquire(first, 0.0)
    assert not first.waited and not second.waited
    assert gate.in_use == 2 and gate.waiting == 2
    # The fourth asks before the third and still does not overtake it.
    assert not gate.acquire(fourth, 0.01)
    gate.release()
    assert not gate.acquire(fourth, 0.01), "the card that came free belongs to the third"
    assert gate.acquire(third, 0.0) and third.waited is False
    assert fourth.waited
    gate.release()
    assert gate.acquire(fourth, 0.0)
    assert gate.in_use == 2 and gate.waiting == 0


def test_a_waiting_place_is_woken_by_a_release_and_a_place_that_left_holds_nothing_back() -> None:
    gate = CardGate(1)
    holder, leaver, waiter = gate.queue(), gate.queue(), gate.queue()
    assert gate.acquire(holder, 0.0)
    got: list[bool] = []
    thread = threading.Thread(target=lambda: got.append(gate.acquire(waiter, 5.0)), daemon=True)
    thread.start()
    gate.leave(leaver)  # it stood before the waiter and never asked
    gate.leave(leaver)  # leaving twice is harmless
    gate.release()
    thread.join(timeout=60)
    assert got == [True] and waiter.waited
    assert gate.in_use == 1
    gate.release()
    with pytest.raises(RuntimeError, match="nobody held"):
        gate.release()
    with pytest.raises(ValueError, match="at least one card"):
        CardGate(0)


def test_the_gate_never_hands_out_more_cards_than_it_has() -> None:
    gate = CardGate(2)
    held = peak = 0
    lock = threading.Lock()

    def reply() -> None:
        nonlocal held, peak
        place = gate.queue()
        while not gate.acquire(place, 0.01):
            pass
        with lock:
            held += 1
            peak = max(peak, held)
        time.sleep(0.002)
        with lock:
            held -= 1
        gate.release()

    threads = [threading.Thread(target=reply, daemon=True) for _ in range(24)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert peak == 2 and gate.in_use == 0 and gate.waiting == 0


# ── the rules derived from the constant ──────────────────────────────────────


def test_the_box_has_two_cards() -> None:
    assert schedule.CARD_STREAMS == 2
    # The order rule did not change with the card rule, nor with the pair rule:
    # the version names how a set is sent, and the key keeps its prefix.
    assert (schedule.SET_RULE, schedule.PAIR_RULE, schedule.SCHEDULE_VERSION) == (1, 2, 2)
    assert schedule.SCHEDULE_PREFIX == "qr-evals-schedule/1:"


@pytest.mark.parametrize(
    ("card_arms", "other_arms", "max_inflight", "demand", "sets"),
    [
        (3, 3, 5, 5, 1),  # the full study: three controls and two of three quantum arms
        (3, 3, 12, 5, 1),  # more requests do not start a set whose quantum arms would all wait
        (1, 1, 2, 2, 1),  # the smoke
        (1, 1, 4, 2, 2),  # two sets, each quantum reply on its own card
        (1, 1, 9, 2, 2),  # and never a third
        (1, 2, 3, 3, 1),
        (2, 2, 8, 4, 1),
        (0, 3, 9, 3, 3),  # no quantum arm: the limit on requests alone
        (0, 3, 2, 3, 1),
    ],
)
def test_what_a_set_needs_and_how_many_sets_are_in_flight(
    card_arms: int, other_arms: int, max_inflight: int, demand: int, sets: int
) -> None:
    assert schedule.set_demand(card_arms, other_arms) == demand
    assert schedule.sets_in_flight(card_arms, other_arms, max_inflight) == sets
    problem = schedule.inflight_problem(card_arms, other_arms, max_inflight)
    assert (problem is None) == (max_inflight >= demand)


def test_the_refusal_names_the_number_to_set() -> None:
    problem = schedule.inflight_problem(3, 3, 4)
    assert problem is not None
    assert "QR_EVALS_MAX_INFLIGHT) is 4" in problem and "needs 5 in flight" in problem
    assert "2 of its 3 quantum arms, one for each card" in problem
    assert "to 5 or more" in problem


# ── one matched set of the full study ────────────────────────────────────────


def test_a_set_of_three_and_three_is_sent_in_two_waves_that_hold_both_sources_alike(
    tmp_path: Path,
) -> None:
    config = designed_study()
    rs = h.sets_and_waves(h.run_store(tmp_path / "data", config))
    # Replies long enough that a busy machine cannot make one end before the next starts.
    engine = StubEngine(chunk_delay_s=0.03, token_log_dir=tmp_path / "logs")
    orch = _orchestrator(rs, config, engine, 5)
    assert orch.start_refusals() == []
    assert orch.set_workers(config.arms) == 1
    run = orch.run()
    assert run.state == "complete"
    assert len(engine.requests) == 72

    # Never three card-drawing requests open.
    assert engine.peak_open[QUANTUM] == 2
    assert sum(engine.open_now.values()) == 0

    key = orch.schedule_key()
    quantum_arms = [arm.id for arm in config.arms if arm.source == "qrng"]
    by_set: dict[str, dict[str, Any]] = {}
    for row in _rows(rs, config):
        by_set.setdefault(_set_of(row), {})[row.arm_id] = row
    assert len(by_set) == 12
    late_arms: set[str] = set()
    for sid, members in by_set.items():
        assert len(members) == 6
        order = schedule.order_arms(key, h.CARD, sid, members)
        early, late = schedule.waves(order, quantum_arms)
        assert set(late) == schedule.late_arms(order, quantum_arms)
        # The late wave is one quantum arm and one control: the last of each
        # source in the set's registered arm order, and nothing else waited.
        assert [arm in quantum_arms for arm in late].count(True) == 1 and len(late) == 2, sid
        waited = sorted(arm for arm, row in members.items() if row.card_wait_ms is not None)
        assert waited == sorted(late), sid
        late_arms.update(late)
        # Both were sent when a quantum reply of the first wave had ended, not before,
        early_quantum = [members[arm] for arm in early if arm in quantum_arms]
        freed = min(row.timing.finished for row in early_quantum)
        assert all(members[arm].timing.started >= freed for arm in late), sid
        # together (they were in flight at one moment), and with one wait between them.
        pair = [members[arm].timing for arm in late]
        assert max(t.started for t in pair) < min(t.finished for t in pair)
        assert len({members[arm].card_wait_ms for arm in late}) == 1
        assert members[late[0]].card_wait_ms >= 1
        # The two quantum arms and the two controls of the first wave started
        # together: all four were in flight before the first of them had ended.
        together = [members[arm].timing for arm in early]
        assert len(together) == 4
        assert max(t.started for t in together) < min(t.finished for t in together)
    # Which arms are late follows the hashes: not one arm of a source in every set.
    assert len(late_arms & set(quantum_arms)) > 1
    assert len(late_arms - set(quantum_arms)) > 1

    # No reply was tainted and every quantum reply is labelled quantum.
    assert rs.taints() == []
    assert all(row.provenance.quantum == (row.arm_id in quantum_arms) for row in _rows(rs, config))


def test_over_many_sets_every_arm_is_in_the_late_wave_about_equally_often() -> None:
    """The order is a hash, so this is a count and not a chance: a third of the sets each."""
    config = designed_study()
    quantum = {arm.id for arm in config.arms if arm.source == "qrng"}
    arm_ids = [arm.id for arm in config.arms]
    key = schedule.schedule_key("a" * 64, "b" * 64)
    sets = 6000
    late: dict[str, int] = dict.fromkeys(arm_ids, 0)
    for index in range(sets):
        sid = schedule.set_id(f"p{index}", 0)
        order = schedule.order_arms(key, h.CARD, sid, arm_ids)
        for arm in schedule.late_arms(order, quantum):
            late[arm] += 1
    assert sum(late[arm] for arm in quantum) == sets
    assert sum(late[arm] for arm in arm_ids if arm not in quantum) == sets
    # Each arm of a source is late in a third of the sets, whichever source it is.
    for arm, count in late.items():
        assert abs(count / sets - 1 / 3) < 0.02, (arm, count)


def test_a_wave_starts_when_each_of_its_card_replies_holds_a_card() -> None:
    wave = WaveStart(2, queued_at=10.0)
    assert not wave.started and not wave.wait(0.0) and wave.wait_ms is None
    wave.arrived(waited=False, now=10.0)
    assert not wave.started, "one of its two quantum arms has no card yet"
    wave.arrived(waited=True, now=10.5)
    assert wave.started and wave.wait(0.0)
    assert wave.wait_ms == 500
    # A wave whose replies all found a card free did not wait, however long it took.
    prompt = WaveStart(1, queued_at=3.0)
    prompt.arrived(waited=False, now=3.2)
    assert prompt.started and prompt.wait_ms is None
    # A wave without a card-drawing reply has nothing to wait for.
    assert WaveStart(0).started and WaveStart(0).wait_ms is None
    # A wave that stood in line records at least a millisecond.
    quick = WaveStart(1, queued_at=1.0)
    quick.arrived(waited=True, now=1.0)
    assert quick.wait_ms == 1


def test_the_places_of_a_set_are_taken_in_one_step() -> None:
    gate = CardGate(2)
    assert gate.queue_many(0) == [] and gate.waiting == 0
    first = gate.queue_many(3, now=1.5)
    other = gate.queue()
    assert [place.queued_at for place in first] == [1.5, 1.5, 1.5] and gate.waiting == 4
    # Served in the order taken: the set's three before the place taken after them.
    assert gate.acquire(first[0], 0.0) and gate.acquire(first[1], 0.0)
    assert not gate.acquire(other, 0.01)
    gate.release()
    assert not gate.acquire(other, 0.01) and gate.acquire(first[2], 0.0)
    gate.release()
    assert gate.acquire(other, 0.0)


def test_a_pause_lets_a_started_set_finish_also_the_quantum_arm_that_waits(tmp_path: Path) -> None:
    config = designed_study()
    rs = h.sets_and_waves(h.run_store(tmp_path / "data", config))
    control = RunControl()
    engine = StubEngine(chunk_delay_s=0.03, token_log_dir=tmp_path / "logs")

    def pause_on_the_first(body: dict[str, Any]) -> None:
        if len(engine.requests) == 1:
            control.pause()

    engine.on_request = pause_on_the_first
    orch = _orchestrator(rs, config, engine, 5, control=control)
    result: list[Any] = []
    thread = threading.Thread(target=lambda: result.append(orch.run()), daemon=True)
    thread.start()
    deadline = time.monotonic() + 180  # a bound for a failure; a busy machine is slow
    while rs.read_run().state != "paused" or len(engine.requests) < 6:
        assert time.monotonic() < deadline, "the first set did not finish under the pause"
        time.sleep(0.01)
    time.sleep(0.3)
    first = engine.request_ids
    assert len(first) == 6, "the set in flight finished, its waiting arm too; no new set started"
    assert len({ref.split("/", 2)[2] for ref in first}) == 1
    assert engine.peak_open[QUANTUM] == 2
    control.resume()
    thread.join(timeout=600)
    assert result and result[0].state == "complete"
    assert len(engine.requests) == 72 and engine.peak_open[QUANTUM] == 2


# ── several sets in flight ───────────────────────────────────────────────────


def test_two_sets_in_flight_each_have_a_card_and_nobody_waits(tmp_path: Path) -> None:
    config = designed_study(quantum=1, seeds=(1,))
    rs = h.sets_and_waves(h.run_store(tmp_path / "data", config))
    engine = StubEngine(chunk_delay_s=0.03, token_log_dir=tmp_path / "logs")
    orch = _orchestrator(rs, config, engine, 4)
    assert orch.set_workers(config.arms) == 2
    assert orch.run().state == "complete"
    assert engine.peak_open[QUANTUM] == 2 and engine.peak_open[CONTROL] == 2
    assert all(row.card_wait_ms is None for row in _rows(rs, config))


def test_more_sets_than_cards_still_never_open_a_third_card_request(tmp_path: Path) -> None:
    """The gate holds whatever starts the replies: here three sets at once, which the runner
    does not do by itself."""
    config = designed_study(quantum=1, seeds=(1,))
    rs = h.sets_and_waves(h.run_store(tmp_path / "data", config))
    engine = StubEngine(chunk_delay_s=0.03, token_log_dir=tmp_path / "logs")
    orch = _orchestrator(rs, config, engine, 6)
    orch.set_workers = lambda arms: 3  # type: ignore[method-assign]
    assert orch.run().state == "complete"
    assert len(engine.requests) == 24
    assert engine.peak_open[QUANTUM] == 2
    # A set whose quantum arm stood in line waited whole: its control started with it.
    waited: dict[str, dict[str, Any]] = {}
    for row in _rows(rs, config):
        if row.card_wait_ms is not None:
            waited.setdefault(_set_of(row), {})[row.arm_id] = row
    assert waited
    for members in waited.values():
        assert sorted(members) == ["prng_uniform_1", "qrng_a"]
        assert members["qrng_a"].card_wait_ms == members["prng_uniform_1"].card_wait_ms


def test_the_per_arm_loops_of_an_old_run_pass_the_same_gate(tmp_path: Path) -> None:
    config = h.study(seeded=1)
    rs = h.per_arm_order(h.run_store(tmp_path / "data", config))
    engine = StubEngine(chunk_delay_s=0.03)
    # Six requests over two arms: three of each arm at once, were it not for the cards.
    orch = h.orchestrator(
        rs, config, {h.CARD: h.card(judged=False)}, engine, max_inflight=6, clock=_now
    )
    assert orch.arm_window(2) == 3
    run = orch.run()
    assert run.state == "complete" and run.schedule_version is None
    assert engine.peak_open[QUANTUM] == 2
    waited = {row.arm_id for row in _rows(rs, config) if row.card_wait_ms is not None}
    assert waited == {"qrng"}, "the quantum arm's third reply stood in line, the seeded arm's never"


# ── after a resume ───────────────────────────────────────────────────────────


def test_a_resumed_run_keeps_the_limit_and_the_waiting_arm_of_each_set(tmp_path: Path) -> None:
    config = designed_study()
    rs = h.sets_and_waves(h.run_store(tmp_path / "data", config))
    control = RunControl()
    first_engine = StubEngine(chunk_delay_s=0.03, token_log_dir=tmp_path / "logs")

    def abort_in_the_fourth_set(body: dict[str, Any]) -> None:
        if len(first_engine.requests) == 20:
            control.abort("host")

    first_engine.on_request = abort_in_the_fourth_set
    first = _orchestrator(rs, config, first_engine, 5, control=control)
    assert first.run().state == "aborted"
    assert first_engine.peak_open[QUANTUM] == 2
    done = {row.sample_ref for row in _rows(rs, config) if row.finish_reason in ("stop", "length")}
    assert 0 < len(done) < 72

    # A new orchestrator, as a resume builds one: a new gate with both cards free.
    resumed = h.reopen(rs)
    resumed.write_run(resumed.read_run().model_copy(update={"state": "paused"}))
    engine = StubEngine(chunk_delay_s=0.03, token_log_dir=tmp_path / "logs")
    again = _orchestrator(resumed, config, engine, 5)
    run = again.run()
    assert run.state == "complete" and len(run.sittings) == 2
    assert engine.peak_open[QUANTUM] == 2
    assert set(engine.request_ids).isdisjoint(done)
    completed = [row for row in _rows(resumed, config) if row.finish_reason in ("stop", "length")]
    assert len(completed) == 72 and len({row.sample_ref for row in completed}) == 72


# ── a limit below what a set needs ───────────────────────────────────────────


def test_a_scheduled_run_is_not_started_under_a_limit_below_its_set(tmp_path: Path) -> None:
    config = designed_study()
    rs = h.sets_and_waves(h.run_store(tmp_path / "data", config))
    engine = StubEngine(token_log_dir=tmp_path / "logs")
    sink = h_sink()
    orch = _orchestrator(rs, config, engine, 4, sink=sink)
    reasons = orch.start_refusals()
    assert len(reasons) == 1 and "needs 5 in flight" in reasons[0]
    with pytest.raises(StartRefused, match="to 5 or more"):
        orch.run()
    # Nothing was written: the run can be started again once the limit is raised.
    run = rs.read_run()
    assert run.state == "created" and run.sittings == []
    assert engine.requests == [] and _rows(rs, config) == []
    refused = [event for event in sink.events if event.type == "error"]
    assert len(refused) == 1 and refused[0].data["code"] == "start_refused"
    assert _orchestrator(h.reopen(rs), config, engine, 5).run().state == "complete"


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
    # Its arms never started in sets, so there is no set the limit could split.
    assert orch.start_refusals() == []
    assert orch.run().state == "complete"


def h_sink() -> Any:
    from qr_llm_evals.runner import ListEventSink

    return ListEventSink()


# ── when nothing of a run is on the engine or on its way ─────────────────────


def test_quiet_also_counts_a_reply_that_is_on_its_way_and_not_yet_in_flight() -> None:
    control = RunControl()
    assert control.quiet and control.in_flight_count == 0
    with control.starting():
        # Its request is being built, or it stands in line for a card: nothing is in flight.
        assert control.in_flight_count == 0 and not control.quiet
        with control.in_flight():
            assert control.in_flight_count == 1 and not control.quiet
        assert not control.quiet
    assert control.quiet
    with control.in_flight():
        assert not control.quiet
    assert control.quiet


def test_a_run_is_never_quiet_between_the_replies_of_a_started_set(tmp_path: Path) -> None:
    """A readiness check before a resume draws from the cards: it waits for ``quiet``."""
    config = designed_study()
    rs = h.sets_and_waves(h.run_store(tmp_path / "data", config))
    control = RunControl()
    engine = StubEngine(chunk_delay_s=0.03, token_log_dir=tmp_path / "logs")
    seen: list[bool] = []
    stop = threading.Event()

    def pause_on_the_first(body: dict[str, Any]) -> None:
        if len(engine.requests) == 1:
            control.pause()

    def watch() -> None:
        while not stop.is_set():
            # From the first request to the end of the set, its sixth request included.
            if engine.requests and len(engine.requests) < 6:
                seen.append(control.quiet)
            time.sleep(0.002)

    engine.on_request = pause_on_the_first
    orch = _orchestrator(rs, config, engine, 5, control=control)
    watcher = threading.Thread(target=watch, daemon=True)
    runner = threading.Thread(target=orch.run, daemon=True)
    watcher.start()
    runner.start()
    deadline = time.monotonic() + 180  # a bound for a failure; a busy machine is slow
    while rs.read_run().state != "paused" or len(engine.requests) < 6:
        assert time.monotonic() < deadline, "the first set did not finish under the pause"
        time.sleep(0.01)
    # The set has ended and the pause holds the next one: now a check may use the cards.
    while not control.quiet:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert len(engine.requests) == 6
    assert seen and not any(seen), "quiet while a reply of the started set was still to come"
    stop.set()
    control.abort("test over")
    runner.join(timeout=600)
