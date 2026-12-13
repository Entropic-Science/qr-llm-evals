"""The pair rule (schedule version 2): the cut of a set into parts, and the line that sends them.

The rule (``cards/schedule.parts`` and what follows from it) against counts
over thousands of sets, and the feeder (``runner/pair_rule.PartFeeder``) driven
without an engine: replies that are threads which sleep for very uneven
times, for three and three, one and one, one and three, and three and one.
What is held: never more card replies in flight than cards and never two on
one card, never more replies in flight than the limit, every reply exactly
once and in the registered order, the arms of a part handed out together, a
pause, a stop and a reply that waits for a session, and how busy the cards
are kept. ``test_pair_rule_runner.py`` holds the runner against the stub engine.
"""

from __future__ import annotations

import math
import random
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence

import pytest

from qr_llm_evals.cards import schedule
from qr_llm_evals.runner import CardGate, RunControl
from qr_llm_evals.runner.pair_rule import Part, PartFeeder, RequestSlots, Sent

KEY = schedule.schedule_key("a" * 64, "b" * 64)
EVAL = "eval"
Job = tuple[int, str]


def _arms(quantum: int, controls: int) -> tuple[list[str], set[str]]:
    q = [f"q{i}" for i in range(quantum)]
    return [*q, *(f"c{i}" for i in range(controls))], set(q)


def _order(index: int, arms: Sequence[str]) -> list[str]:
    return schedule.order_arms(KEY, EVAL, schedule.set_id(f"p{index}", 0), arms)


# ── the rule ────────────────────────────────────────────────────────────────


def test_three_and_three_are_three_pairs_in_the_sets_arm_order() -> None:
    order = ["c1", "q1", "q2", "c2", "c3", "q3"]
    quantum = {"q1", "q2", "q3"}
    # The first quantum arm with the first control, and so on; a part keeps the set's order.
    assert schedule.parts(order, quantum) == [["c1", "q1"], ["q2", "c2"], ["c3", "q3"]]
    assert schedule.late_arms(order, quantum, schedule.PAIR_RULE) == {"q2", "c2", "q3", "c3"}
    assert schedule.split(order, quantum, schedule.PAIR_RULE) == schedule.parts(order, quantum)
    assert schedule.split(order, quantum, schedule.SET_RULE) == schedule.waves(order, quantum)
    with pytest.raises(ValueError, match="unknown schedule version 3"):
        schedule.split(order, quantum, 3)


def test_the_parts_of_unequal_sides() -> None:
    # One quantum arm takes every other arm with it: the smoke, and one and three.
    assert schedule.parts(["c1", "q1"], {"q1"}) == [["c1", "q1"]]
    assert schedule.parts(["c1", "q1", "c2", "c3"], {"q1"}) == [["c1", "q1", "c2", "c3"]]
    assert schedule.late_arms(["c1", "q1", "c2", "c3"], {"q1"}, schedule.PAIR_RULE) == frozenset()
    # Three and one: the control starts with the middle quantum arm.
    assert schedule.parts(["q1", "q2", "c1", "q3"], {"q1", "q2", "q3"}) == [
        ["q1"],
        ["q2", "c1"],
        ["q3"],
    ]
    assert schedule.parts(["q1", "c1", "c2", "q2", "c3"], {"q1", "q2"}) == [
        ["q1", "c1", "c2"],
        ["q2", "c3"],
    ]
    # No quantum arm: the set is one part and needs no card.
    assert schedule.parts(["c1", "c2"], set()) == [["c1", "c2"]]
    assert schedule.parts([], set()) == []


def test_every_part_holds_one_quantum_arm_and_its_share_of_the_others() -> None:
    for q in range(1, 8):
        for c in range(0, 9):
            order, quantum = _arms(q, c)
            cut = schedule.parts(order, quantum)
            assert sorted(arm for part in cut for arm in part) == sorted(order)
            assert [sum(arm in quantum for arm in part) for part in cut] == [1] * q
            sent = 0
            for index, part in enumerate(cut, start=1):
                sent += sum(arm not in quantum for arm in part)
                assert abs(sent - c * index / q) <= 0.5
            assert schedule.part_demand(q, c) == max(len(part) for part in cut)
    assert schedule.part_demand(0, 3) == 3 and schedule.part_demand(0, 0) == 0


@pytest.mark.parametrize(("quantum", "controls"), [(3, 3), (2, 2), (4, 4)])
def test_over_many_sets_every_arm_is_late_equally_often_on_both_sides(
    quantum: int, controls: int
) -> None:
    """The order is a hash, so these are counts: no arm and no side is favoured."""
    arms, drawing = _arms(quantum, controls)
    sets = 6000
    late: Counter[str] = Counter()
    together: Counter[tuple[str, str]] = Counter()
    for index in range(sets):
        order = _order(index, arms)
        cut = schedule.parts(order, drawing)
        found = schedule.late_arms(order, drawing, schedule.PAIR_RULE)
        # In every single set as many controls are late as quantum arms.
        assert len(found & drawing) == len(found - drawing) == quantum - 1
        late.update(found)
        for part in cut:
            (q,) = [arm for arm in part if arm in drawing]
            (c,) = [arm for arm in part if arm not in drawing]
            together[(q, c)] += 1
    share = (quantum - 1) / quantum
    for arm in arms:
        assert abs(late[arm] / sets - share) < 0.02, (arm, late[arm])
    # Which control starts with which quantum arm differs from set to set: every pairing alike.
    assert len(together) == quantum * controls
    for pair, count in together.items():
        assert abs(count / sets - 1 / controls) < 0.025, (pair, count)


def test_where_the_sides_are_unequal_the_shares_of_late_replies_differ() -> None:
    arms, drawing = _arms(3, 1)
    late: Counter[str] = Counter()
    sets = 3000
    for index in range(sets):
        late.update(schedule.late_arms(_order(index, arms), drawing, schedule.PAIR_RULE))
    assert late["c0"] == sets  # always with the middle quantum arm
    for arm in drawing:
        assert abs(late[arm] / sets - 2 / 3) < 0.03


def test_a_study_with_a_conditioning_block_starts_under_the_pair_rule() -> None:
    assert schedule.version_for(True) == schedule.PAIR_RULE == schedule.SCHEDULE_VERSION == 2
    assert schedule.version_for(False) == schedule.SET_RULE == 1


@pytest.mark.parametrize(
    ("card_arms", "other_arms", "max_inflight", "demand", "refused", "advised", "streams"),
    [
        (3, 3, 6, 2, False, False, 4.0),  # the study: two pairs in flight, two slots to spare
        (3, 3, 4, 2, False, False, 4.0),
        (3, 3, 3, 2, False, True, 2.0),  # one pair at a time: valid, and a card stands idle
        (3, 3, 1, 2, True, False, 2.0),
        (1, 1, 6, 2, False, False, 4.0),  # the smoke
        (1, 1, 2, 2, False, True, 2.0),
        (1, 3, 8, 4, False, False, 8.0),
        (1, 3, 6, 4, False, True, 4.0),
        (1, 3, 3, 4, True, False, 4.0),
        (3, 1, 6, 2, False, False, 8 / 3),
        (0, 3, 6, 3, False, False, 6.0),  # no quantum arm: the limit alone
        (0, 3, 2, 3, True, False, 3.0),
    ],
)
def test_what_the_pair_rule_needs_of_the_limit_on_requests_in_flight(
    card_arms: int,
    other_arms: int,
    max_inflight: int,
    demand: int,
    refused: bool,
    advised: bool,
    streams: float,
) -> None:
    rule = schedule.PAIR_RULE
    assert schedule.start_demand(card_arms, other_arms, rule) == demand
    problem = schedule.inflight_problem(card_arms, other_arms, max_inflight, rule)
    assert (problem is not None) == refused
    assert (schedule.inflight_advice(card_arms, other_arms, max_inflight) is not None) == advised
    assert schedule.streams_in_flight(card_arms, other_arms, max_inflight, rule) == pytest.approx(
        streams
    )


def test_the_refusal_and_the_advice_name_the_number_to_set() -> None:
    problem = schedule.inflight_problem(3, 3, 1, schedule.PAIR_RULE)
    assert problem is not None
    assert "QR_EVALS_MAX_INFLIGHT) is 1" in problem and "needs 2 in flight" in problem
    assert "to 4 or more" in problem
    advice = schedule.inflight_advice(3, 3, 3)
    assert advice is not None
    assert (
        "carries 1 of a study's parts" in advice and "1 of the entropy server's 2 cards" in advice
    )
    assert "valid and slower" in advice and "to 4 or more" in advice
    # Sets and waves keep their own demand and their own words.
    assert schedule.start_demand(3, 3) == schedule.set_demand(3, 3) == 5
    assert "needs 5 in flight when it starts" in (schedule.inflight_problem(3, 3, 4) or "")
    # Three and three under sets and waves: six arms over two waves.
    assert schedule.streams_in_flight(3, 3, 6, schedule.SET_RULE) == 3.0
    assert schedule.streams_in_flight(1, 1, 6, schedule.SET_RULE) == 4.0


# ── the request slots ───────────────────────────────────────────────────────


def test_the_slots_of_a_part_are_taken_in_one_step_or_not_at_all() -> None:
    slots = RequestSlots(3)
    assert slots.acquire(2, 0.0) and slots.in_use == 2
    # Two are asked and one is free: nothing is taken, so nothing is held while waiting.
    assert not slots.acquire(2, 0.01) and slots.in_use == 2
    assert slots.acquire(1, 0.0) and slots.in_use == 3
    got: list[bool] = []
    waiter = threading.Thread(target=lambda: got.append(slots.acquire(3, 5.0)), daemon=True)
    waiter.start()
    slots.release(2)
    time.sleep(0.02)
    assert got == [], "two of three are free: the waiter still holds none"
    slots.release()
    waiter.join(timeout=60)
    assert got == [True] and slots.in_use == 3
    slots.release(3)
    with pytest.raises(RuntimeError, match="nobody held"):
        slots.release()
    with pytest.raises(ValueError, match="asked of a limit of 3"):
        slots.acquire(4, 0.0)
    with pytest.raises(ValueError, match="at least 1"):
        RequestSlots(0)


# ── the line, driven without an engine ──────────────────────────────────────


class Flight:
    """The replies of a feeder run: threads that sleep, and what was in flight beside them."""

    def __init__(self, duration: Callable[[Job], float]) -> None:
        self.duration = duration
        self.lock = threading.Lock()
        self.in_flight = self.peak = self.on_cards = self.card_peak = self.conflicts = 0
        self.free_cards = ["dragonfly-1", "dragonfly-0"]
        #: The order in which the feeder handed the replies out, taken in its own thread.
        self.handed: list[Job] = []
        self.ran: Counter[Job] = Counter()
        self.waits: dict[Job, int | None] = {}
        self.card_busy = 0.0
        self.first_start = math.inf
        self.last_end = 0.0
        self.on_job: Callable[[Job, Sent], None] | None = None

    def name(self, job: Job) -> str:
        self.handed.append(job)
        return f"reply-{job[0]}-{job[1]}"

    def run_job(self, job: Job, sent: Sent) -> None:
        started = time.perf_counter()
        card: str | None = None
        with self.lock:
            self.ran[job] += 1
            self.waits[job] = sent.wait_ms
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            if sent.holds_card:
                self.on_cards += 1
                self.card_peak = max(self.card_peak, self.on_cards)
                if self.free_cards:
                    card = self.free_cards.pop()
                else:
                    self.conflicts += 1
        if self.on_job is not None:
            self.on_job(job, sent)
        seconds = self.duration(job)
        if seconds > 0:
            time.sleep(seconds)
        ended = time.perf_counter()
        with self.lock:
            self.in_flight -= 1
            if sent.holds_card:
                self.on_cards -= 1
                self.card_busy += ended - started
                self.first_start = min(self.first_start, started)
                self.last_end = max(self.last_end, ended)
            if card is not None:
                self.free_cards.append(card)

    @property
    def card_use(self) -> float:
        """The share of the two cards' time in which a reply held them."""
        return self.card_busy / (schedule.CARD_STREAMS * (self.last_end - self.first_start))


def _line(quantum: int, controls: int, sets: int) -> list[Part[Job]]:
    """``sets`` matched sets as the runner cuts them: in set order, each in its parts."""
    arms, drawing = _arms(quantum, controls)
    ids = {schedule.set_id(f"p{index}", 0): index for index in range(sets)}
    line: list[Part[Job]] = []
    for sid in schedule.order_sets(KEY, EVAL, ids):
        order = schedule.order_arms(KEY, EVAL, sid, arms)
        for group in schedule.parts(order, drawing):
            jobs = tuple((ids[sid], arm) for arm in group)
            line.append(Part(jobs, next((job for job in jobs if job[1] in drawing), None)))
    return line


def _lengths(seed: int, mean_s: float, spread: float) -> Callable[[Job], float]:
    """Lognormal reply lengths with the given mean and coefficient of variation, fixed by job."""
    sigma = math.sqrt(math.log(1 + spread * spread))

    def duration(job: Job) -> float:
        rng = random.Random(f"{seed}:{job[0]}:{job[1]}")
        return mean_s * rng.lognormvariate(-sigma * sigma / 2, sigma)

    return duration


def _feeder(
    flight: Flight,
    limit: int,
    *,
    control: RunControl | None = None,
    may_go_on: Callable[[], bool] | None = None,
    wait_out_pause: Callable[[], bool] | None = None,
    run_whole: Callable[[Sequence[Job]], None] | None = None,
) -> tuple[PartFeeder[Job], CardGate, RequestSlots, RunControl]:
    gate, slots = CardGate(schedule.CARD_STREAMS), RequestSlots(limit)
    control = control or RunControl()
    control.start()
    feeder = PartFeeder[Job](
        gate=gate,
        slots=slots,
        control=control,
        may_go_on=may_go_on or (lambda: True),
        wait_out_pause=wait_out_pause or control.wait_while_paused,
        run_job=flight.run_job,
        run_whole=run_whole or (lambda jobs: pytest.fail("no part is larger than the limit")),
        thread_name=flight.name,
        poll=0.01,
    )
    return feeder, gate, slots, control


@pytest.mark.parametrize(
    ("quantum", "controls", "limit"),
    [(3, 3, 6), (1, 1, 6), (1, 3, 8), (3, 1, 6)],
    ids=["three-and-three", "one-and-one", "one-and-three", "three-and-one"],
)
def test_thousands_of_sets_with_uneven_replies_keep_every_limit(
    quantum: int, controls: int, limit: int
) -> None:
    sets = 2000
    line = _line(quantum, controls, sets)
    lengths = _lengths(7, 0.0004, 1.5)
    # Most replies end at once and a few last many times the mean: nothing is even.
    flight = Flight(lambda job: seconds if (seconds := lengths(job)) > 0.0003 else 0.0)
    feeder, gate, slots, control = _feeder(flight, limit)
    feeder.run(line)

    jobs = [job for part in line for job in part.jobs]
    assert len(jobs) == sets * (quantum + controls)
    # Every reply exactly once, handed out in the line's order.
    assert flight.ran == Counter(jobs) and set(flight.ran.values()) == {1}
    assert flight.handed == jobs
    # Never more card replies than cards, never two on one card, never above the limit.
    assert flight.card_peak == schedule.CARD_STREAMS
    assert flight.conflicts == 0
    assert flight.peak <= limit
    # The replies of a part were sent as one: they carry one wait.
    for part in line:
        assert len({flight.waits[job] for job in part.jobs}) == 1
    # Nothing is left held, and nothing of the run is on its way.
    assert gate.in_use == 0 and gate.waiting == 0 and slots.in_use == 0 and control.quiet


@pytest.mark.parametrize(
    ("quantum", "controls", "sets", "floor"),
    [(3, 3, 30, 0.85), (1, 1, 90, 0.85)],
    ids=["three-and-three", "one-and-one"],
)
def test_the_cards_are_kept_busy_whatever_the_reply_lengths(
    quantum: int, controls: int, sets: int, floor: float
) -> None:
    """Replies of lognormal length, standard deviation equal to the mean, at a limit of six.

    The simulation of the rule gives 98% of the two cards' time in use
    (``docs/ANALYSIS_PLAN.md``, "The interleaved schedule"). Here the replies
    are threads, so starting one costs a part of a millisecond of a card's
    time, and more on a busy machine; the replies are long (40 ms on average)
    and the floor low so that this cannot decide the test. The same lengths
    under sets and waves, worked out below from the lengths alone, leave the
    cards idle far more.
    """
    line = _line(quantum, controls, sets)
    lengths = _lengths(11, 0.04, 1.0)
    flight = Flight(lengths)
    feeder, _, _, _ = _feeder(flight, 6)
    feeder.run(line)
    assert flight.card_peak == schedule.CARD_STREAMS and flight.conflicts == 0
    assert flight.card_use >= floor, flight.card_use

    # Sets and waves on the same replies: a set waits for its longest reply.
    arms, drawing = _arms(quantum, controls)
    busy = wall = 0.0
    in_flight = schedule.sets_in_flight(quantum, controls, 6)
    for index in range(sets):
        order = schedule.order_arms(KEY, EVAL, schedule.set_id(f"p{index}", 0), arms)
        ends: list[float] = []
        start = 0.0
        for wave in schedule.waves(order, drawing):
            wave_ends = [start + lengths((index, arm)) for arm in wave]
            ends += wave_ends
            start = min(end for end, arm in zip(wave_ends, wave, strict=True) if arm in drawing)
        busy += sum(lengths((index, arm)) for arm in drawing)
        wall += max(ends) / in_flight
    under_sets = busy / (schedule.CARD_STREAMS * wall)
    assert flight.card_use > under_sets + 0.15, (flight.card_use, under_sets)


def test_a_part_is_sent_while_replies_of_the_set_before_are_still_in_flight() -> None:
    """The point of the rule: the next pair does not wait for a long control."""
    line = _line(3, 3, 4)
    first_control = next(job for job in line[0].jobs if job is not line[0].card_job)
    flight = Flight(lambda job: 0.6 if job == first_control else 0.02)
    started: dict[Job, float] = {}
    ended: dict[Job, float] = {}
    inner = flight.run_job

    def timed(job: Job, sent: Sent) -> None:
        started[job] = time.perf_counter()
        inner(job, sent)
        ended[job] = time.perf_counter()

    feeder, gate, slots, control = _feeder(flight, 6)
    feeder._run_job = timed
    feeder.run(line)
    # Every later part, of this set and of the next ones, went out before that control ended.
    later = [job for part in line[1:] for job in part.jobs]
    assert all(started[job] < ended[first_control] for job in later)
    assert flight.peak <= 6 and flight.card_peak == 2


def test_a_pause_holds_the_next_part_back_and_gives_its_card_and_slots_back() -> None:
    line = _line(3, 3, 30)
    flight = Flight(lambda job: 0.01)
    control = RunControl()
    seen: dict[str, int] = {}

    def pause_at_the_twentieth(job: Job, sent: Sent) -> None:
        with flight.lock:
            if sum(flight.ran.values()) == 20 and "paused_at" not in seen:
                seen["paused_at"] = len(flight.handed)
                control.pause()

    feeder_box: list[PartFeeder[Job]] = []

    def wait_out_pause() -> bool:
        # The feeder stands here: it holds no place in the line for a card.
        seen["handed_at_wait"] = len(flight.handed)
        deadline = time.monotonic() + 30
        while not control.quiet:
            assert time.monotonic() < deadline, "the parts in flight never ended"
            time.sleep(0.005)
        gate, slots = feeder_box[0].gate, feeder_box[0].slots
        seen["held"] = gate.in_use + gate.waiting + slots.in_use
        threading.Timer(0.1, control.resume).start()
        go_on = control.wait_while_paused()
        seen["handed_at_resume"] = len(flight.handed)
        return go_on

    flight.on_job = pause_at_the_twentieth
    feeder, _, _, _ = _feeder(flight, 6, control=control, wait_out_pause=wait_out_pause)
    feeder_box.append(feeder)
    feeder.run(line)
    # At most the part that was past its last look at the pause went out after it.
    assert 0 <= seen["handed_at_wait"] - seen["paused_at"] <= 2
    assert seen["handed_at_resume"] == seen["handed_at_wait"]
    # While it was paused and quiet, no card, no place in the line and no slot was held.
    assert seen["held"] == 0
    # A part that was sent finished whole, and after the resume every reply ran once.
    jobs = [job for part in line for job in part.jobs]
    assert flight.ran == Counter(jobs) and flight.handed == jobs
    assert flight.card_peak <= 2 and flight.conflicts == 0


def test_a_stop_sends_nothing_more_and_a_resume_sends_the_rest_once() -> None:
    line = _line(3, 3, 40)
    flight = Flight(lambda job: 0.004)
    stopped = threading.Event()

    def stop_at_the_fiftieth(job: Job, sent: Sent) -> None:
        with flight.lock:
            if sum(flight.ran.values()) >= 50:
                stopped.set()

    flight.on_job = stop_at_the_fiftieth
    feeder, gate, slots, control = _feeder(flight, 6, may_go_on=lambda: not stopped.is_set())
    feeder.run(line)
    done = set(flight.ran)
    assert 50 <= len(done) < 240 and set(flight.ran.values()) == {1}
    # Only whole parts were sent: a control never without its quantum arm.
    assert all(done.issuperset(part.jobs) or done.isdisjoint(part.jobs) for part in line)
    assert gate.in_use == 0 and gate.waiting == 0 and slots.in_use == 0 and control.quiet

    # The resume plans what is missing, in the same order, and sends it once.
    rest = [part for part in line if done.isdisjoint(part.jobs)]
    flight.on_job = None
    again, _, _, _ = _feeder(flight, 6)
    again.run(rest)
    jobs = [job for part in line for job in part.jobs]
    assert flight.ran == Counter(jobs) and flight.handed == jobs


def test_a_lane_sends_no_part_while_a_reply_of_it_waits_for_its_session() -> None:
    line = _line(1, 1, 12)
    flight = Flight(lambda job: 0.0)
    admitted = threading.Event()
    waiting = threading.Semaphore(0)
    first = set(line[0].jobs) | set(line[1].jobs)

    def wait_for_the_session(job: Job, sent: Sent) -> None:
        if job in first and not admitted.is_set():
            with sent.waiting_for_session():
                waiting.release()
                admitted.wait(30)

    flight.on_job = wait_for_the_session
    feeder, gate, slots, control = _feeder(flight, 6)
    runner = threading.Thread(target=feeder.run, args=(line,), daemon=True)
    runner.start()
    # Both cards were free, so at most two parts went out before the first reply said it waits.
    assert waiting.acquire(timeout=30)
    time.sleep(0.2)
    assert len(flight.handed) <= 4, "a part was sent while a reply waited for its session"
    # A reply that waits for an observer holds no card and no request slot.
    assert gate.in_use == 0 and slots.in_use == 0
    admitted.set()
    runner.join(timeout=60)
    jobs = [job for part in line for job in part.jobs]
    assert flight.ran == Counter(jobs)


def test_a_part_larger_than_the_limit_is_handed_over_whole() -> None:
    """Only a run that allows split sets has one (a test with one request at a time)."""
    line = _line(1, 1, 5)
    flight = Flight(lambda job: 0.0)
    whole: list[tuple[Job, ...]] = []
    feeder, gate, slots, _ = _feeder(flight, 1, run_whole=lambda jobs: whole.append(tuple(jobs)))
    feeder.run(line)
    assert whole == [part.jobs for part in line]
    assert not flight.ran and gate.in_use == 0 and slots.in_use == 0
