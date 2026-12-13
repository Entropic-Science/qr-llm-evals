"""``RunControl`` — start / pause / resume / abort shared by the API and the workers (spec §2.5).

Semantics:

* **start** is explicit. The orchestrator refuses to dispatch until
  :meth:`RunControl.start` has been called (AGENTS.md invariant 6: nothing
  auto-starts; in supervised mode the session machine calls ``start``/``resume``
  only on a host click).
* **pause** is honoured at the *item boundary*: no new sample is dispatched
  while paused; in-flight streams finish (a vLLM request cannot be paused).
* **resume** lifts the pause.
* **abort** latches, wakes any paused wait, and trips every registered
  :class:`~qr_llm_evals.client.cancel.CancelToken`, which closes the in-flight
  HTTP streams so the engine aborts those sequences server-side.
* **shutdown** is the abort of a backend that is stopping. The workers see an
  abort; the run is stored as ``paused`` and can be resumed.

Thread-safe: backed by ``threading.Event`` / ``Lock``; queried from worker
threads, driven from the API's event loop.

:class:`CardGate` is the other thing the workers of a run share: the entropy
server's cards, of which a card-drawing reply holds one while it is in flight.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

from qr_llm_evals.client.cancel import CancelToken

ControlState = Literal["created", "running", "paused", "aborted"]


class RunControlError(RuntimeError):
    """A control call that is not valid in the current state."""


@dataclass(eq=False, slots=True)
class CardPlace:
    """One reply's place in the line for a card."""

    #: The runner's clock when the place was taken; the wait is measured from here.
    queued_at: float = 0.0
    #: True once the place was asked for a card and none was free for it.
    waited: bool = False


class CardGate:
    """The entropy server's cards, one for each card-drawing reply in flight.

    At most ``streams`` replies hold a card at any moment
    (``cards/schedule.CARD_STREAMS``), whatever the limit on requests in
    flight is. A reply takes a place in line (:meth:`queue`), asks until a
    card is free for it (:meth:`acquire`) and gives the card back when it has
    ended (:meth:`release`).

    Places are served in the order they were taken. The runner takes the
    places of a matched set in the schedule's arm order before it starts the
    set's requests, so the registered hashes decide which quantum arm of a set
    waits, and no thread's timing does. A place is served as soon as it is
    among the first ``free`` of the line, so two replies that both have a card
    waiting for them never wait for each other.

    A place that is not being asked for must not stay in the line: it would
    hold a card back from the places behind it. A reply that stops asking (a
    pause, a session it waits for, an abort) calls :meth:`leave`.
    """

    def __init__(self, streams: int) -> None:
        if streams < 1:
            raise ValueError("a card gate needs at least one card")
        self.streams = streams
        self._free = streams
        self._line: deque[CardPlace] = deque()
        self._changed = threading.Condition()

    def queue(self, now: float = 0.0) -> CardPlace:
        """Take the last place in the line."""
        place = CardPlace(queued_at=now)
        with self._changed:
            self._line.append(place)
        return place

    def acquire(self, place: CardPlace, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds for a card; ``True`` when ``place`` holds one.

        The place leaves the line when it gets its card. On ``False`` it keeps
        its place and may ask again.
        """
        with self._changed:
            if not self._served(place):
                place.waited = True
                self._changed.wait_for(lambda: self._served(place), timeout)
                if not self._served(place):
                    return False
            self._line.remove(place)
            self._free -= 1
            return True

    def _served(self, place: CardPlace) -> bool:
        for index, queued in enumerate(self._line):
            if index >= self._free:
                return False
            if queued is place:
                return True
        raise ValueError("this place is not in the line")

    def leave(self, place: CardPlace) -> None:
        """Give up a place that holds no card; nothing happens when it has left already."""
        with self._changed:
            try:
                self._line.remove(place)
            except ValueError:
                return
            self._changed.notify_all()

    def release(self) -> None:
        """Give a card back."""
        with self._changed:
            if self._free >= self.streams:
                raise RuntimeError("a card was given back that nobody held")
            self._free += 1
            self._changed.notify_all()

    @property
    def in_use(self) -> int:
        """Cards held now."""
        with self._changed:
            return self.streams - self._free

    @property
    def waiting(self) -> int:
        """Places in the line now."""
        with self._changed:
            return len(self._line)


class RunControl:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started = threading.Event()
        self._not_paused = threading.Event()
        self._not_paused.set()
        self._abort = threading.Event()
        self._abort_reason = "aborted"
        self._interrupted = False
        self._tokens: set[CancelToken] = set()
        #: Replies on their way to the engine that a pause no longer holds back.
        self._starting = 0

    # ── host controls ─────────────────────────────────────────────────────

    def start(self) -> None:
        """Explicit host start; idempotent while not aborted."""
        if self._abort.is_set():
            raise RunControlError("cannot start an aborted run")
        self._started.set()

    def pause(self) -> None:
        if self._abort.is_set():
            raise RunControlError("cannot pause an aborted run")
        self._not_paused.clear()

    def resume(self) -> None:
        """Explicit host resume (also the transition used after a supervised break)."""
        if self._abort.is_set():
            raise RunControlError("cannot resume an aborted run")
        self._started.set()
        self._not_paused.set()

    def abort(self, reason: str = "aborted") -> None:
        """Latch abort, wake paused waiters and close every in-flight stream."""
        with self._lock:
            if not self._abort.is_set():
                self._abort_reason = reason
            self._abort.set()
            self._not_paused.set()
            tokens = list(self._tokens)
        for token in tokens:
            token.cancel(reason)

    def shutdown(self, reason: str = "backend shutdown") -> None:
        """End the run's work because the backend is stopping, not because the host gave it up.

        To the workers this is an abort: a paused wait wakes, the streams in
        flight are closed and ``aborted`` is true. The difference is what the
        run is stored as. ``interrupted`` tells the orchestrator to store
        ``paused``, so the host can resume the run on the next backend. An
        abort the host gave first stays an abort.
        """
        with self._lock:
            if not self._abort.is_set():
                self._interrupted = True
        self.abort(reason)

    # ── queries (workers) ─────────────────────────────────────────────────

    @property
    def started(self) -> bool:
        return self._started.is_set()

    @property
    def aborted(self) -> bool:
        return self._abort.is_set()

    @property
    def abort_reason(self) -> str:
        return self._abort_reason

    @property
    def interrupted(self) -> bool:
        """True when the work was ended by :meth:`shutdown`: the run is stored as paused."""
        return self._interrupted

    @property
    def paused(self) -> bool:
        return not self._not_paused.is_set() and not self._abort.is_set()

    @property
    def state(self) -> ControlState:
        if self._abort.is_set():
            return "aborted"
        if not self._started.is_set():
            return "created"
        return "paused" if not self._not_paused.is_set() else "running"

    def wait_while_paused(
        self, poll: float = 0.05, *, stop: Callable[[], bool] | None = None
    ) -> bool:
        """Block at a boundary while paused; ``True`` if the run may continue, ``False`` on abort.

        ``stop`` ends the wait early with ``False``. The orchestrator passes
        its result-check latch: a check that stops the run while the host has
        it paused must not leave the run's thread waiting for a resume.
        """
        while not self._not_paused.wait(poll):
            if self._abort.is_set():
                return False
            if stop is not None and stop():
                return False
        return not self._abort.is_set()

    def wait_for_start(self, timeout: float | None = None) -> bool:
        return self._started.wait(timeout)

    # ── in-flight stream registry ─────────────────────────────────────────

    def register(self, token: CancelToken) -> None:
        with self._lock:
            self._tokens.add(token)
            aborted = self._abort.is_set()
        if aborted:  # abort raced the registration: trip it now
            token.cancel(self._abort_reason)

    def unregister(self, token: CancelToken) -> None:
        with self._lock:
            self._tokens.discard(token)

    @contextmanager
    def in_flight(self) -> Iterator[CancelToken]:
        """``with control.in_flight() as cancel:`` — a token registered for the block."""
        token = CancelToken()
        self.register(token)
        try:
            yield token
        finally:
            self.unregister(token)

    @property
    def in_flight_count(self) -> int:
        with self._lock:
            return len(self._tokens)

    @contextmanager
    def starting(self) -> Iterator[None]:
        """``with control.starting():`` around work that a pause no longer holds back.

        The runner holds it from its last look at the pause until the reply, or
        the matched set, has ended. So it also covers a reply that is not in
        flight yet: one whose request is being built, and one of a started set
        that stands in line for a card.
        """
        with self._lock:
            self._starting += 1
        try:
            yield
        finally:
            with self._lock:
                self._starting -= 1

    @property
    def quiet(self) -> bool:
        """True when no reply of the run is in flight and none is on its way.

        ``in_flight_count`` alone can be 0 while a reply of a started set waits
        for a card and will be sent a moment later. A caller that must not meet
        a reply of this run on the engine or on the cards (a readiness check
        before a resume draws from the cards itself) pauses the run and waits
        for this.
        """
        with self._lock:
            return not self._tokens and self._starting == 0


__all__ = ["CardGate", "CardPlace", "ControlState", "RunControl", "RunControlError"]
