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
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Literal

from qr_llm_evals.client.cancel import CancelToken

ControlState = Literal["created", "running", "paused", "aborted"]


class RunControlError(RuntimeError):
    """A control call that is not valid in the current state."""


class StartRefused(RunControlError):
    """The run cannot be generated as its pre-registration says, so it is not started.

    Raised before anything is written: the run keeps its state and can be
    started again once the reasons are gone. ``reasons`` are complete
    sentences in the harness's own words.
    """

    def __init__(self, reasons: Sequence[str]) -> None:
        self.reasons = list(reasons)
        super().__init__("the run was not started: " + " ".join(self.reasons))


class CheckStopped(RunControlError):
    """A result check stopped the run while an Inspect card was being generated.

    Raised into the Inspect bridge, which closes its child process and keeps
    every artifact. The orchestrator turns it into a pause, never an abort.
    """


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
        #: Set by the runner when it has generated what it had to generate.
        self._generation_over = threading.Event()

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

        The runner holds it from its last look at the pause until the reply
        has ended and is stored. So it also covers a reply that is not in
        flight yet (its request is being built) and one that is generated
        again under the fallback rule.
        """
        with self._lock:
            self._starting += 1
        try:
            yield
        finally:
            with self._lock:
                self._starting -= 1

    def end_generation(self) -> None:
        """The runner sends no more replies to the engine: what follows is judged and computed."""
        self._generation_over.set()

    @property
    def generation_over(self) -> bool:
        """True once the runner has left its generation phases (:meth:`end_generation`)."""
        return self._generation_over.is_set()

    @property
    def quiet(self) -> bool:
        """True when no reply of the run is in flight and none is on its way.

        ``in_flight_count`` alone can be 0 between two replies of one sample
        (a reply the fallback rule set aside, and the one generated in its
        place) and while a request is being built. A caller that must not
        meet a reply of this run on the engine or on the cards (a readiness
        check before a resume draws from the cards itself) pauses the run and
        waits for this.
        """
        with self._lock:
            return not self._tokens and self._starting == 0


__all__ = ["ControlState", "RunControl", "RunControlError"]
