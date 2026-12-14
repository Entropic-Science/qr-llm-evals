"""The idle rule of an engine stream (spec 7.6, R48): a reply waiting in the engine's queue is not a failed one.

People's requests go ahead of research in the engine's queue
(``QR_EVALS_PRIORITY``). When people hold more slots than the engine has
spare, a request of the study waits in the queue without a token until a slot
frees, and a plain read timeout would end it as a failed sample. So when the
stream has been silent for the read timeout, the rule asks the engine's
``/metrics`` for ``vllm:num_requests_waiting``:

* above ``0``: requests wait for a slot, so this one may be among them. The
  client keeps waiting, without a limit unless ``QR_EVALS_FREEZE_MAX_S`` sets
  one (the name is kept from the archived freeze, which it also bounded).
  Nothing about the wait is stored.
* ``0``: the stream is idle for another reason, and the sample ends as a
  ``stream_error`` (:class:`EngineIdle`, a ``ReadTimeout``).
* the metrics cannot be read: the client waits one more read timeout, and
  ends the sample only when they stayed unreadable that long.

The queue is a count over the whole engine, so any waiting request keeps every
silent research stream waiting. Nothing here retries a request: the client
only keeps reading the one it has. (qr-sampler's freeze of research replies is
archived; a ``research_frozen`` field of the engine is no longer read.)
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

#: How often a silent stream looks at its cancel token.
POLL_S = 0.25

#: Requests waiting in the engine's queue, or ``None`` when its metrics cannot be read.
QueueProbe = Callable[[], int | None]


class EngineIdle(httpx.ReadTimeout):
    """The stream was silent past its read timeout and nothing waited in the engine's queue."""


@dataclass(frozen=True, slots=True)
class IdleRule:
    """What a silent stream of the engine does (spec 7.6).

    Attributes:
        queue: Reads the engine's waiting requests.
        idle_s: The read timeout: how long the stream may stay silent before
            the queue is asked.
        freeze_max_s: The longest wait in the engine's queue waited out; ``0``
            is no limit (``QR_EVALS_FREEZE_MAX_S``).
    """

    queue: QueueProbe
    idle_s: float
    freeze_max_s: float = 0.0


@dataclass(slots=True)
class IdleWatch:
    """The idle clock of one stream under an :class:`IdleRule`."""

    rule: IdleRule
    clock: Callable[[], float] = time.monotonic
    _last: float = field(default=0.0, init=False)
    _queued_since: float | None = field(default=None, init=False)
    _unreachable_since: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._last = self.clock()

    def remaining(self) -> float:
        """Seconds until the silence reaches the read timeout (never below zero)."""
        return max(0.0, self._last + self.rule.idle_s - self.clock())

    def on_data(self) -> None:
        """Something arrived: the clock starts again."""
        self._queued_since = None
        self._unreachable_since = None
        self._last = self.clock()

    def on_silence(self) -> None:
        """The stream has been silent for the read timeout: wait on, or raise :class:`EngineIdle`."""
        now = self.clock()
        waiting = self.rule.queue()
        if waiting is None:
            if self._unreachable_since is None:
                # One more read timeout before the sample is given up.
                self._unreachable_since = now
                self._last = now
                return
            if now - self._unreachable_since >= self.rule.idle_s:
                raise EngineIdle(
                    "the stream was silent and the engine's metrics could not be read"
                )
            self._last = now
            return
        self._unreachable_since = None
        if waiting <= 0:
            raise EngineIdle(
                f"the stream was silent for {self.rule.idle_s:g} s and no request "
                "waited in the engine's queue"
            )
        if self._queued_since is None:
            self._queued_since = self._last
        if self.rule.freeze_max_s > 0 and now - self._queued_since > self.rule.freeze_max_s:
            raise EngineIdle(
                f"the reply waited in the engine's queue for more than "
                f"{self.rule.freeze_max_s:g} s (QR_EVALS_FREEZE_MAX_S)"
            )
        self._last = now


__all__ = [
    "POLL_S",
    "EngineIdle",
    "IdleRule",
    "IdleWatch",
    "QueueProbe",
]
