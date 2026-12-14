"""The watchdog of a running run (audit R-08, the first layer).

Three parts: the Breaker's rules for what the watchdog measures, the
watchdog's own look (with a fake clock, engine and disk), and a real
orchestrator on the stub engine that the watchdog stops. What a stop does is
the same as for a result check: one halt, one event, the run ``paused``,
nothing removed, and only a host resume goes on.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

import run_check_helpers as h
from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.runner import ListEventSink, RunControl
from qr_llm_evals.runner.events import RunEvent
from qr_llm_evals.runner.orchestrator import EntropyStatus
from qr_llm_evals.runner.watchdog import EngineHealthProbe, Watchdog, Watched
from qr_llm_evals.store.schema import Halt
from stub_engine import StubEngine

GIB = 2**30


# ── the Breaker ───────────────────────────────────────────────────────────────


def test_the_watchdog_rules_are_in_the_catalogue_with_their_numbers() -> None:
    for rule in ("engine_unreachable", "no_progress", "disk_low"):
        spec = rc.STOP_RULES[rule]
        assert spec.scopes == ("run",) and spec.after_resume == "checked_again"
    assert str(rc.ENGINE_UNREACHABLE_S) in rc.STOP_RULES["engine_unreachable"].sentence
    assert str(rc.NO_PROGRESS_S) in rc.STOP_RULES["no_progress"].sentence
    assert str(rc.QUEUE_ALLOWANCE_S) in rc.STOP_RULES["no_progress"].sentence
    assert f"{rc.DISK_MIN_FREE_GIB} GiB" in rc.STOP_RULES["disk_low"].sentence
    entropy = rc.STOP_RULES["entropy_degraded"].sentence
    assert f"{rc.ENTROPY_WATCH_S} seconds" in entropy and "10%" in entropy


def test_each_rule_fires_at_its_threshold_and_not_before() -> None:
    def fresh() -> rc.Breaker:
        return rc.Breaker(server_arms=["qrng"])

    assert fresh().watch_engine(rc.ENGINE_UNREACHABLE_S - 1, "HTTP 503") is None
    trip = fresh().watch_engine(rc.ENGINE_UNREACHABLE_S, "ConnectError")
    assert trip is not None and (trip.rule, trip.scope, trip.phase) == (
        "engine_unreachable",
        "run",
        "generation",
    )
    assert trip.counts == {"seconds": rc.ENGINE_UNREACHABLE_S}
    assert trip.causes == {"ConnectError": 1}
    assert trip.recovery == rc.STOP_RULES["engine_unreachable"].recovery

    assert fresh().watch_entropy(rc.ENTROPY_WATCH_S - 1) is None
    trip = fresh().watch_entropy(rc.ENTROPY_WATCH_S)
    assert trip is not None and trip.rule == "entropy_degraded" and trip.scope == "run"
    assert "without a break while the run was generating" in trip.sentence
    # A run without an arm that draws from the entropy server is not stopped for it.
    assert rc.Breaker().watch_entropy(10 * rc.ENTROPY_WATCH_S) is None

    assert fresh().watch_progress(rc.NO_PROGRESS_S - 1, 3, queued_s=0) is None
    assert fresh().watch_progress(rc.NO_PROGRESS_S, 0, queued_s=0) is None  # nothing in flight
    trip = fresh().watch_progress(rc.NO_PROGRESS_S, 3, queued_s=0)
    assert trip is not None and trip.counts == {"seconds": rc.NO_PROGRESS_S, "streams": 3}
    assert trip.sentence == (
        f"3 replies were being generated and none of them received a token for "
        f"{rc.NO_PROGRESS_S} seconds. No request waited in the engine's queue meanwhile."
    )
    # Time in the engine's queue is not counted: all of it up to the allowance, and no more.
    assert fresh().watch_progress(rc.NO_PROGRESS_S + 99, 3, queued_s=100) is None
    trip = fresh().watch_progress(rc.NO_PROGRESS_S + 100, 3, queued_s=100)
    assert trip is not None and trip.counts["allowed"] == 100
    queued_long = rc.QUEUE_ALLOWANCE_S + 600
    assert (
        fresh().watch_progress(rc.QUEUE_ALLOWANCE_S + rc.NO_PROGRESS_S - 1, 3, queued_s=queued_long)
        is None
    )
    trip = fresh().watch_progress(rc.QUEUE_ALLOWANCE_S + rc.NO_PROGRESS_S, 3, queued_s=queued_long)
    assert trip is not None and trip.counts == {
        "seconds": rc.QUEUE_ALLOWANCE_S + rc.NO_PROGRESS_S,
        "streams": 3,
        "queued": queued_long,
        "allowed": rc.QUEUE_ALLOWANCE_S,
    }

    assert fresh().watch_disk(rc.DISK_MIN_FREE_GIB * GIB) is None
    trip = fresh().watch_disk(rc.DISK_MIN_FREE_GIB * GIB - 1, "judge")
    assert trip is not None and (trip.rule, trip.phase) == ("disk_low", "judge")
    assert trip.counts == {"free_gib": rc.DISK_MIN_FREE_GIB - 1, "min_free_gib": 10}


def test_a_watchdog_stop_is_a_halt_like_any_other_and_latches() -> None:
    breaker = rc.Breaker(server_arms=["qrng"])
    first = breaker.watch_disk(0)
    assert first is not None and breaker.tripped is first
    assert breaker.watch_engine(9999, "HTTP 500") is None  # one stop, not two
    halt = Halt(at=h.NOW, **first.halt_fields())
    assert halt.counts == first.counts and halt.scope_id is None and halt.sample_refs == []
    # The causes the watchdog writes are kept under their own names.
    for cause in ("HTTP 503", "ConnectError", "ReadTimeout"):
        trip = rc.Breaker().watch_engine(rc.ENGINE_UNREACHABLE_S, cause)
        assert trip is not None
        assert Halt(at=h.NOW, **trip.halt_fields()).causes == {cause: 1}


def _outcome(n: int, *, tainted: bool, arm: str = "qrng") -> rc.GenerationOutcome:
    return rc.GenerationOutcome(
        arm_id=arm,
        card_id="c",
        prompt_id=f"p{n}",
        sample_ref=f"{arm}/c/p{n}/0",
        finish_reason="stop",
        taints=frozenset({"engine_fallback"}) if tainted else frozenset(),
    )


def test_a_share_of_an_arms_samples_tainted_for_entropy_stops_the_run() -> None:
    """Fallbacks that never come ten in a row still stop the run once they are a tenth."""
    breaker = rc.Breaker(server_arms=["qrng"])
    trip = None
    for n in range(rc.SHARE_WINDOW):
        # Every tenth sample: never two in a row, so the streak clause stays silent.
        trip = breaker.feed_generation(_outcome(n, tainted=n % 10 == 0))
        if n < rc.SHARE_WINDOW - 1:
            assert trip is None, n  # not before the arm has a full window
    assert trip is not None and (trip.rule, trip.scope, trip.scope_id) == (
        "entropy_degraded",
        "arm",
        "qrng",
    )
    assert trip.counts == {"tainted": 4, "of_last": rc.SHARE_WINDOW}
    assert trip.causes == {"engine_fallback": 4}
    assert trip.sample_refs == ("qrng/c/p10/0", "qrng/c/p20/0", "qrng/c/p30/0")
    assert trip.sentence.startswith("4 of the last 40 completed replies on arm qrng")


def test_fewer_than_a_tenth_does_not_stop_and_other_arms_are_not_counted() -> None:
    breaker = rc.Breaker(server_arms=["qrng"])
    for n in range(400):  # three of every forty
        assert breaker.feed_generation(_outcome(n, tainted=n % 14 == 0)) is None
    seeded = rc.Breaker(server_arms=["qrng"])
    for n in range(60):  # an arm that does not draw from the entropy server
        assert seeded.feed_generation(_outcome(n, tainted=True, arm="prng_seed_7")) is None


# ── the watchdog's look ───────────────────────────────────────────────────────


class Scene:
    """A run as the watchdog sees it, with a clock a test moves by hand."""

    def __init__(self, *, server_arms: tuple[str, ...] = ("qrng",)) -> None:
        self.now = 1000.0
        self.engine: str | None = None
        self.entropy: EntropyStatus | None = EntropyStatus(True, False, 0)
        #: Requests waiting in the engine's queue (``vllm:num_requests_waiting``).
        self.waiting: int | None = 0
        self.free = 500 * GIB
        self.control = RunControl()
        self.control.start()
        self.breaker = rc.Breaker(server_arms=server_arms)
        self.trips: list[rc.Trip] = []
        self.watchdog = Watchdog(
            self.control,
            vllm_origin="http://stub",
            data_dir="/data",
            engine_probe=lambda: self.engine,
            entropy_probe=lambda: self.entropy,
            queue_probe=lambda: self.waiting,
            disk_free=lambda path: self.free,
            monotonic=lambda: self.now,
        )
        self.watchdog.attach(self._stop, lambda: self.breaker.tripped is not None)
        self._streams: list[Any] = []

    def _stop(self, observe: Any) -> None:
        trip = observe(self.breaker)
        if trip is not None:
            self.trips.append(trip)

    def streams(self, n: int) -> None:
        """Make ``n`` replies be in flight."""
        while len(self._streams) > n:
            self._streams.pop().__exit__(None, None, None)
        while len(self._streams) < n:
            stream = self.control.in_flight()
            stream.__enter__()
            self._streams.append(stream)

    def after(self, seconds: float) -> list[rc.Trip]:
        self.now += seconds
        self.watchdog.tick()
        return self.trips

    def token(self) -> None:
        self.watchdog.note(RunEvent("sample.delta", {"sample_ref": "x", "text": "a"}))


def test_a_healthy_run_is_never_stopped() -> None:
    scene = Scene()
    scene.streams(3)
    for _ in range(400):  # 100 minutes
        scene.token()
        assert scene.after(rc.WATCH_INTERVAL_S) == []


def test_an_engine_that_stops_answering_while_replies_are_generated_stops_the_run() -> None:
    scene = Scene()
    scene.streams(2)
    scene.after(rc.WATCH_INTERVAL_S)
    scene.engine = "HTTP 503"
    steps = rc.ENGINE_UNREACHABLE_S // rc.WATCH_INTERVAL_S
    for _ in range(steps):
        scene.token()  # tokens still arrive: only the engine rule may fire
        assert scene.after(rc.WATCH_INTERVAL_S) == []
    (trip,) = scene.after(rc.WATCH_INTERVAL_S)
    assert trip.rule == "engine_unreachable" and trip.causes == {"HTTP 503": 1}
    assert trip.counts == {"seconds": rc.ENGINE_UNREACHABLE_S}
    assert scene.after(600) == [trip]  # stopped: the watchdog looks no more


def test_an_engine_that_answers_again_starts_the_count_again() -> None:
    scene = Scene()
    scene.streams(1)
    scene.engine = "ConnectError"
    scene.after(0), scene.after(rc.ENGINE_UNREACHABLE_S - rc.WATCH_INTERVAL_S)
    scene.engine = None
    scene.token()
    scene.after(rc.WATCH_INTERVAL_S)
    scene.engine = "ConnectError"
    scene.token()
    assert scene.after(rc.WATCH_INTERVAL_S) == []
    scene.token()
    assert scene.after(rc.ENGINE_UNREACHABLE_S - rc.WATCH_INTERVAL_S) == []


def test_the_engine_is_not_watched_while_nothing_is_being_generated() -> None:
    """A run that waits (for its host, a key, an observer, the judge) uses no engine."""
    scene = Scene()
    scene.engine = "ConnectError"
    scene.entropy = EntropyStatus(False, True, 5)
    assert scene.after(10 * rc.ENGINE_UNREACHABLE_S) == []
    assert scene.after(10 * rc.NO_PROGRESS_S) == []
    # And the time spent waiting does not count once replies are generated.
    scene.streams(1)
    assert scene.after(rc.WATCH_INTERVAL_S) == []


def test_a_degraded_entropy_check_stops_a_run_that_draws_from_the_entropy_server() -> None:
    scene = Scene()
    scene.streams(2)
    scene.entropy = EntropyStatus(False, True, 3)
    scene.after(0)
    scene.token()
    assert scene.after(rc.ENTROPY_WATCH_S - 1) == []
    scene.token()
    (trip,) = scene.after(1)
    assert trip.rule == "entropy_degraded" and trip.counts == {"seconds": rc.ENTROPY_WATCH_S}


def test_an_entropy_check_that_has_no_status_yet_or_cannot_be_read_is_not_degraded() -> None:
    scene = Scene()
    scene.streams(1)
    for status in (None, EntropyStatus(False, False, 0)):  # unreadable; no draw since start
        scene.entropy = status
        scene.after(0)
        scene.token()
        assert scene.after(2 * rc.ENTROPY_WATCH_S - 1) == []
        scene.token()


def test_a_run_without_a_server_arm_is_not_stopped_for_the_entropy_check() -> None:
    scene = Scene(server_arms=())
    scene.streams(1)
    scene.entropy = EntropyStatus(False, True, 3)
    scene.after(0)
    scene.token()
    assert scene.after(rc.NO_PROGRESS_S - 1) == []


def test_replies_that_receive_no_token_stop_the_run() -> None:
    scene = Scene()
    scene.streams(3)
    scene.after(0)
    scene.token()
    assert scene.after(rc.NO_PROGRESS_S - 1) == []
    (trip,) = scene.after(1)
    assert trip.rule == "no_progress" and trip.counts == {
        "seconds": rc.NO_PROGRESS_S,
        "streams": 3,
    }
    assert "No request waited in the engine's queue meanwhile." in trip.sentence


def test_a_reply_that_finishes_is_progress_and_a_new_one_starts_its_own_wait() -> None:
    scene = Scene()
    scene.streams(1)
    scene.after(0)
    scene.after(rc.NO_PROGRESS_S - 1)
    scene.watchdog.note(RunEvent("sample.finished", {"sample_ref": "x"}))
    assert scene.after(rc.NO_PROGRESS_S - 1) == []
    # Nothing in flight for a long time (scoring, the judge), then one reply starts.
    scene.streams(0)
    scene.after(50 * rc.NO_PROGRESS_S)
    scene.streams(1)
    scene.after(0)
    assert scene.after(rc.NO_PROGRESS_S - 1) == []
    assert [trip.rule for trip in scene.after(1)] == ["no_progress"]


def test_time_in_the_engines_queue_is_not_counted_as_silence() -> None:
    """People's requests go first: research replies that wait in the queue are not stuck."""
    scene = Scene()
    scene.streams(2)
    scene.after(0)
    scene.token()
    # Three requests wait in the queue for ten looks, then none.
    scene.waiting = 3
    for _ in range(10):
        assert scene.after(rc.WATCH_INTERVAL_S) == []
    scene.waiting = 0
    queued = 10 * rc.WATCH_INTERVAL_S
    assert scene.after(rc.NO_PROGRESS_S - 1) == []
    (trip,) = scene.after(1)
    assert (trip.rule, trip.counts) == (
        "no_progress",
        {"seconds": rc.NO_PROGRESS_S + queued, "streams": 2, "queued": queued, "allowed": queued},
    )
    # A token starts a new silence, with no queue time of its own.
    fresh = Scene()
    fresh.streams(1)
    fresh.after(0)
    fresh.waiting = 2
    fresh.after(rc.WATCH_INTERVAL_S)
    fresh.waiting = 0
    fresh.token()
    assert fresh.after(rc.NO_PROGRESS_S - 1) == []
    assert [trip.rule for trip in fresh.after(1)] == ["no_progress"]


def test_a_nearly_full_disk_stops_the_run_in_any_phase() -> None:
    scene = Scene()
    scene.free = rc.DISK_MIN_FREE_GIB * GIB
    assert scene.after(rc.WATCH_INTERVAL_S) == []
    # The judge phase reports its progress as analysis events.
    scene.watchdog.note(RunEvent("analysis.progress", {"phase": "judge"}))
    scene.free = 3 * GIB
    (trip,) = scene.after(rc.WATCH_INTERVAL_S)
    assert (trip.rule, trip.phase) == ("disk_low", "judge")
    assert trip.counts == {"free_gib": 3, "min_free_gib": rc.DISK_MIN_FREE_GIB}


def test_a_disk_that_cannot_be_asked_stops_nothing() -> None:
    scene = Scene()

    def broken(path: str) -> int:
        raise OSError("gone")

    scene.watchdog._disk_free = broken
    assert scene.after(rc.WATCH_INTERVAL_S) == []


def test_an_aborted_run_is_not_looked_at() -> None:
    scene = Scene()
    scene.free = 0
    scene.control.abort("host")
    assert scene.after(rc.WATCH_INTERVAL_S) == []


def test_the_engine_probe_names_a_status_or_an_error_class() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health"
        if request.url.host == "down":
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(503 if request.url.host == "sick" else 200)

    transport = httpx.MockTransport(handle)
    assert EngineHealthProbe("http://ok", transport=transport)() is None
    assert EngineHealthProbe("http://sick", transport=transport)() == "HTTP 503"
    assert EngineHealthProbe("http://down/", transport=transport)() == "ConnectError"


# ── a real run that the watchdog stops ────────────────────────────────────────


class _StopAt:
    """A sink that makes a watchdog rule fire (the disk rule unless told) while the n-th
    sample is finishing."""

    def __init__(self, at: int, trip: Any = None) -> None:
        self.at = at
        self.trip = trip or (lambda breaker: breaker.watch_disk(GIB))
        self.seen = 0
        self.stop: Any = None
        self.events = ListEventSink()

    def emit(self, event: RunEvent) -> None:
        self.events.emit(event)
        if event.type == "sample.finished":
            self.seen += 1
            if self.seen == self.at and self.stop is not None:
                self.stop(self.trip)


def test_a_watchdog_stop_pauses_a_real_run_and_a_resume_finishes_it(tmp_path: Path) -> None:
    config, cards = h.study(), {h.CARD: h.card(judged=False)}
    rs = h.run_store(tmp_path, config)
    sink = _StopAt(3)
    orch = h.orchestrator(rs, config, cards, StubEngine(), sink=sink)
    sink.stop = orch.stop_for
    run = orch.run()

    assert run.state == "paused"
    (halt,) = run.open_halts()
    assert (halt.rule, halt.scope, halt.phase) == ("disk_low", "run", "generation")
    assert halt.counts == {"free_gib": 1, "min_free_gib": rc.DISK_MIN_FREE_GIB}
    assert halt.recovery == rc.STOP_RULES["disk_low"].recovery
    (event,) = sink.events.of_type("check.stopped")
    assert event.data["rule"] == "disk_low" and event.data["run_id"] == rs.run_id
    # Nothing was removed, nothing was aborted, and the rest is still to do.
    kept = {row.sample_ref for arm in config.arms for row in rs.generations(arm.id, h.CARD)}
    assert 3 <= len(kept) < 24 and set(h.finishes(rs, config)) <= {"stop", "length"}

    # Only a host resume goes on: a new orchestrator, which stamps the halt.
    resumed = h.orchestrator(h.reopen(rs), config, cards, StubEngine()).run()
    assert resumed.state == "complete" and resumed.open_halts() == []
    assert resumed.halts[0].rule == "disk_low" and resumed.halts[0].resumed_at is not None
    after = {row.sample_ref for arm in config.arms for row in rs.generations(arm.id, h.CARD)}
    assert kept <= after and len(after) == 24


#: Each rule of the watchdog, made to fire through the Breaker as the watchdog makes it.
WATCHDOG_TRIPS: dict[str, Any] = {
    "engine_unreachable": lambda b: b.watch_engine(rc.ENGINE_UNREACHABLE_S, "HTTP 503"),
    "entropy_degraded": lambda b: b.watch_entropy(rc.ENTROPY_WATCH_S),
    "no_progress": lambda b: b.watch_progress(rc.NO_PROGRESS_S, 2, queued_s=0),
    "disk_low": lambda b: b.watch_disk(GIB),
}


@pytest.mark.parametrize("rule", sorted(WATCHDOG_TRIPS))
def test_every_watchdog_rule_stores_an_open_halt_that_holds_the_run(
    tmp_path: Path, rule: str
) -> None:
    """The admin-approval rule asks ``Run.open_halts()`` whether a stop rule or the watchdog
    paused a run, so every watchdog rule must leave an open halt behind, not only a pause."""
    config, cards = h.study(), {h.CARD: h.card(judged=False)}
    rs = h.run_store(tmp_path, config)
    sink = _StopAt(2, WATCHDOG_TRIPS[rule])
    orch = h.orchestrator(rs, config, cards, StubEngine(), sink=sink)
    sink.stop = orch.stop_for
    run = orch.run()
    assert run.state == "paused"
    assert [(halt.rule, halt.resumed_at) for halt in run.open_halts()] == [(rule, None)]
    assert rs.read_run().open_halts() == run.open_halts()


def test_a_run_on_a_disk_that_is_still_full_stops_again_after_resume(tmp_path: Path) -> None:
    config, cards = h.study(), {h.CARD: h.card(judged=False)}
    rs = h.run_store(tmp_path, config)
    for expected in (1, 2):
        sink = _StopAt(1)
        orch = h.orchestrator(h.reopen(rs), config, cards, StubEngine(), sink=sink)
        sink.stop = orch.stop_for
        run = orch.run()
        assert run.state == "paused" and len(run.halts) == expected
        assert [halt.rule for halt in run.open_halts()] == ["disk_low"]


def test_the_watchdog_looks_for_as_long_as_the_run_lasts_and_reports_an_error(
    tmp_path: Path,
) -> None:
    config, cards = h.study(), {h.CARD: h.card(judged=False)}
    rs = h.run_store(tmp_path, config)
    control = RunControl()
    control.start()
    looked = threading.Event()
    watchdog = Watchdog(
        control,
        vllm_origin="http://stub",
        data_dir=str(tmp_path),
        engine_probe=lambda: None,
        entropy_probe=lambda: None,
        queue_probe=lambda: 0,
        disk_free=lambda path: (looked.set(), 500 * GIB)[1],
        interval_s=0.01,
    )
    # The replies wait until the watchdog has looked once, so it looks while the run generates.
    engine = StubEngine(hold=True)
    engine.release_when(looked.is_set)
    orch = h.orchestrator(
        rs, config, cards, engine, control=control, sink=watchdog.tap(ListEventSink())
    )
    run = Watched(orch, watchdog).run()
    assert run.state == "complete" and looked.is_set()
    assert (
        watchdog._thread is None and watchdog._last_token is not None
    )  # stopped; tokens were seen
    names = {thread.name for thread in threading.enumerate()}
    deadline = time.monotonic() + 2
    while "run-watchdog" in names and time.monotonic() < deadline:
        time.sleep(0.01)
        names = {thread.name for thread in threading.enumerate()}
    assert "run-watchdog" not in names

    class Boom:
        stopped = False

        def stop_for(self, observe: Any) -> None: ...

        def run(self) -> Any:
            raise KeyError("a message that may quote a reply")

    said: list[str] = []
    with pytest.raises(KeyError):
        Watched(Boom(), watchdog, on_error=said.append).run()  # type: ignore[arg-type]
    assert said == ["KeyError"] and watchdog._thread is None


def test_the_default_probes_read_the_engine_s_own_routes() -> None:
    """Without injected probes the watchdog asks ``/health`` and ``/health/entropy`` itself."""
    engine = StubEngine()
    control = RunControl()
    control.start()
    breaker = rc.Breaker(server_arms=["qrng"])
    trips: list[rc.Trip] = []
    now = [0.0]
    watchdog = Watchdog(
        control,
        vllm_origin="http://stub",
        data_dir="/data",
        transport=engine.transport,
        disk_free=lambda path: 500 * GIB,
        monotonic=lambda: now[0],
    )

    def stop(observe: Any) -> None:
        trip = observe(breaker)
        if trip is not None:
            trips.append(trip)

    watchdog.attach(stop, lambda: breaker.tripped is not None)
    with control.in_flight():
        watchdog.tick()
        now[0] += 10 * rc.ENGINE_UNREACHABLE_S
        watchdog.note(RunEvent("sample.delta", {"sample_ref": "x", "text": "a"}))
        watchdog.tick()
        assert trips == [] and engine.health_reads >= 2  # a healthy engine, asked each time
        engine.engine_down = True
        watchdog.tick()
        now[0] += rc.ENGINE_UNREACHABLE_S
        watchdog.note(RunEvent("sample.delta", {"sample_ref": "x", "text": "a"}))
        watchdog.tick()
    (trip,) = trips
    assert trip.rule == "engine_unreachable" and trip.causes == {"HTTP 503": 1}
