"""The watchdog of one running run: what no single sample can show.

The result checks look at each sample as it is stored. Some failures store
nothing for a long time: an engine that accepts requests and then goes
silent, an entropy server that degrades in the middle of a long reply, a
disk that fills up. The watchdog is a thread beside the run that looks every
:data:`~qr_llm_evals.cards.result_checks.WATCH_INTERVAL_S` seconds at:

* the engine's health route, while replies are being generated;
* the engine's entropy check, while replies are being generated;
* the time since any reply last received a token;
* the free space on the disk of the data folder.

**The watchdog measures and the Breaker decides.** Every threshold and
sentence is in the catalogue (``cards/result_checks.py``). The watchdog
hands the Breaker a duration or a number through ``stop``; a rule that
fires is stored and handled exactly like a stop by a result check: one
``Halt``, one ``check.stopped`` event, the run ``paused``. The watchdog
never aborts a run, never cancels a request and never resumes anything
(AGENTS.md invariants 6 and 11).

The engine rules count only time in which replies are being generated: a
run that waits for its host, for a key or for an observer generates nothing
and is not stopped for an engine it is not using. An engine that refuses
connections outright fails every generation at once, and the
``generation_errors`` rule stops that run within seconds; the watchdog is
for the engine that hangs.

Token progress is read from the run's own events (``sample.delta`` and
``sample.finished``): :meth:`Watchdog.tap` wraps the event sink the
orchestrator is given, so the orchestrator needs no hook for it.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from collections.abc import Callable

import httpx

from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.client.metrics import EngineQueueProbe
from qr_llm_evals.runner.control import RunControl
from qr_llm_evals.runner.events import EventSink, RunEvent
from qr_llm_evals.runner.orchestrator import EntropyProbe, EntropyStatus, Orchestrator
from qr_llm_evals.store.schema import Run

logger = logging.getLogger("qr_llm_evals.runner.watchdog")

ENGINE_HEALTH_PATH = "/health"
PROBE_TIMEOUT_S = 2.0

#: Events that show a reply received a token or ended.
PROGRESS_EVENTS: frozenset[str] = frozenset({"sample.delta", "sample.finished"})

#: Hands the Breaker an observation: ``stop(lambda breaker: breaker.watch_disk(free))``.
Stop = Callable[[Callable[[rc.Breaker], rc.Trip | None]], None]
#: The harness's own name for why the engine's health route failed, or None when it answered.
EngineProbe = Callable[[], str | None]


def free_bytes(path: str) -> int:
    """Free space on the disk that holds ``path``."""
    return shutil.disk_usage(path).free


class EngineHealthProbe:
    """``GET /health`` of the engine: ``None`` when it answers, else a status or an error class."""

    def __init__(
        self,
        origin: str,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = PROBE_TIMEOUT_S,
    ) -> None:
        self.url = origin.rstrip("/") + ENGINE_HEALTH_PATH
        self._transport = transport
        self._timeout = timeout

    def __call__(self) -> str | None:
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                resp = client.get(self.url)
        except httpx.HTTPError as err:
            return type(err).__name__
        return None if resp.status_code < 400 else f"HTTP {resp.status_code}"


class _Tap:
    """The event sink the orchestrator writes to: notes token progress, passes everything on."""

    def __init__(self, watchdog: Watchdog, inner: EventSink) -> None:
        self._watchdog = watchdog
        self._inner = inner

    def emit(self, event: RunEvent) -> None:
        self._watchdog.note(event)
        self._inner.emit(event)


class Watchdog:
    """Looks at the engine, the entropy check, token progress and the disk of one run."""

    def __init__(
        self,
        control: RunControl,
        *,
        vllm_origin: str,
        data_dir: str,
        transport: httpx.BaseTransport | None = None,
        engine_probe: EngineProbe | None = None,
        entropy_probe: Callable[[], EntropyStatus | None] | None = None,
        queue_probe: Callable[[], int | None] | None = None,
        disk_free: Callable[[str], int] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        interval_s: float = rc.WATCH_INTERVAL_S,
    ) -> None:
        self._control = control
        self._data_dir = data_dir
        self._engine: EngineProbe = engine_probe or EngineHealthProbe(
            vllm_origin, transport=transport
        )
        self._entropy = entropy_probe or EntropyProbe(vllm_origin, transport=transport).probe
        #: Requests waiting in the engine's queue (``vllm:num_requests_waiting``), or None.
        self._queue: Callable[[], int | None] = queue_probe or EngineQueueProbe(
            vllm_origin, transport=transport
        )
        # Looked up when it is called, so the tests can give every watchdog a roomy disk.
        self._disk_free = disk_free or (lambda path: free_bytes(path))
        self._monotonic = monotonic
        self._interval = interval_s
        self._stop: Stop | None = None
        self._stopped: Callable[[], bool] = lambda: False
        self._lock = threading.Lock()
        self._last_token: float | None = None
        self._phase: rc.HaltPhase = "generation"
        #: Since when replies have been in flight without a break.
        self._busy_since: float | None = None
        self._engine_down_since: float | None = None
        self._degraded_since: float | None = None
        #: The silence the queue time belongs to (its start), the queue time of it, and the last look.
        self._silence_from: float | None = None
        self._queued_s = 0.0
        self._looked_at = 0.0
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    # ── wiring ────────────────────────────────────────────────────────────

    def tap(self, sink: EventSink) -> EventSink:
        """``sink`` behind a tap that tells the watchdog when a reply received a token."""
        return _Tap(self, sink)

    def attach(self, stop: Stop, stopped: Callable[[], bool]) -> None:
        """Give the watchdog the run it watches: how to stop it, and whether it is stopped."""
        self._stop = stop
        self._stopped = stopped

    def note(self, event: RunEvent) -> None:
        """Called for every event of the run, on the thread that emits it. Must stay cheap."""
        if event.type in PROGRESS_EVENTS:
            now = self._monotonic()
            with self._lock:
                self._last_token = now
                self._phase = "generation"
        elif event.type == "analysis.progress":
            # The judge and the group phase report here; generation is over.
            with self._lock:
                self._phase = "judge"

    # ── one look ──────────────────────────────────────────────────────────

    def _fire(self, observe: Callable[[rc.Breaker], rc.Trip | None]) -> None:
        if self._stop is not None:
            self._stop(observe)

    def tick(self) -> None:
        """One look. A rule that fires stops the run through the Breaker; nothing else happens."""
        if self._stop is None or self._stopped() or self._control.aborted:
            return
        now = self._monotonic()
        with self._lock:
            last_token, phase = self._last_token, self._phase

        try:
            free = self._disk_free(self._data_dir)
        except OSError:
            free = None  # the disk cannot be asked; the write that fails will say so
        if free is not None:
            self._fire(lambda breaker: breaker.watch_disk(free, phase))

        streams = self._control.in_flight_count
        if streams <= 0:
            self._busy_since = self._engine_down_since = self._degraded_since = None
            self._silence_from = None
            return
        if self._busy_since is None:
            self._busy_since = now

        cause = self._engine()
        if cause is None:
            self._engine_down_since = None
            status = self._entropy()
            if status is not None and status.currently_degraded:
                if self._degraded_since is None:
                    self._degraded_since = now
                degraded_s = now - self._degraded_since
                self._fire(lambda breaker: breaker.watch_entropy(degraded_s))
            else:
                self._degraded_since = None
        else:
            # One outage is one stop: an engine that does not answer is not also
            # asked about its entropy source.
            self._degraded_since = None
            if self._engine_down_since is None:
                self._engine_down_since = now
            down_s = now - self._engine_down_since
            self._fire(lambda breaker: breaker.watch_engine(down_s, cause))

        since = self._busy_since if last_token is None else max(last_token, self._busy_since)
        if self._silence_from != since:
            # A token came (or replies began): a new silence, with no queue time yet.
            self._silence_from, self._queued_s, self._looked_at = since, 0.0, since
        # The time since the last look counts as queued when requests wait in the queue now.
        if (self._queue() or 0) > 0:
            self._queued_s += now - self._looked_at
        self._looked_at = now
        silent_s, queued_s = now - since, self._queued_s
        if silent_s >= rc.NO_PROGRESS_S:
            self._fire(lambda breaker: breaker.watch_progress(silent_s, streams, queued_s=queued_s))

    # ── the thread ────────────────────────────────────────────────────────

    def start(self) -> None:
        if self._thread is not None:
            return
        self._done.clear()
        self._thread = threading.Thread(target=self._loop, name="run-watchdog", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._done.wait(self._interval):
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - a look that fails must not end the watching
                logger.warning("the watchdog's look failed; it goes on", exc_info=True)

    def stop(self, timeout: float = 5.0) -> None:
        """End the thread. Called when the orchestrator returns, however it ended."""
        self._done.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout)


class Watched:
    """An orchestrator with its watchdog: the watchdog looks for as long as ``run()`` lasts."""

    def __init__(
        self,
        orchestrator: Orchestrator,
        watchdog: Watchdog,
        *,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.watchdog = watchdog
        self._on_error = on_error
        watchdog.attach(orchestrator.stop_for, lambda: orchestrator.stopped)

    def start_refusals(self) -> list[str]:
        """Why the run must not be started now (``Orchestrator.start_refusals``)."""
        return self.orchestrator.start_refusals()

    def run(self) -> Run:
        self.watchdog.start()
        try:
            return self.orchestrator.run()
        except Exception as err:
            if self._on_error is not None:
                try:
                    # The class only: the message may quote a reply, a path or a key.
                    self._on_error(type(err).__name__)
                except Exception:  # noqa: BLE001 - telling somebody must not hide the error
                    logger.warning("the error hook raised; ignoring", exc_info=True)
            raise
        finally:
            self.watchdog.stop()


__all__ = [
    "ENGINE_HEALTH_PATH",
    "PROGRESS_EVENTS",
    "EngineHealthProbe",
    "EngineProbe",
    "Stop",
    "Watchdog",
    "Watched",
    "free_bytes",
]
