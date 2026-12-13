"""The idle rule of an engine stream (spec 7.6, R48): a reply the engine holds is not a failed one.

The engine can keep a research reply silent for two reasons, and a plain read
timeout would end it as a failed sample in both:

* **A freeze.** Where the engine runs qr-sampler's freeze (archived, off on
  the box), it holds every research reply back between two tokens while a
  person chats with it (spec 7.3).
* **The queue.** People's requests go ahead of research in the engine's queue
  (``QR_EVALS_PRIORITY``). When people hold more slots than the engine has
  spare, a request of the study waits in the queue without a token until a
  slot frees.

So when the stream has been silent for the read timeout, the rule asks:

* ``research_frozen > 0`` on the engine's health route: the engine is holding
  research replies back. The idle clock starts again and the client keeps
  waiting, without a limit unless ``QR_EVALS_FREEZE_MAX_S`` sets one.
* ``vllm:num_requests_waiting > 0`` on the engine's ``/metrics`` (when the
  rule has a queue probe): requests wait for a slot, so this one may be among
  them. The client keeps waiting under the same limit. Nothing about the
  wait is stored: it is not a freeze.
* the engine answers and holds nothing back (``0``, or a route without the
  field) and nothing waits: the stream is idle for another reason, and the
  sample ends as a ``stream_error`` (:class:`EngineIdle`, a ``ReadTimeout``).
* the route cannot be reached: the client waits one more read timeout, and
  ends the sample only when the route stayed unreachable that long.

``research_frozen`` and the queue are counts over the whole engine, so any
frozen reply or waiting request keeps every silent research stream waiting.
Nothing here retries a request: the client only keeps reading the one it has.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

#: The engine's entropy health route (qr-sampler ``engines/vllm/health.py``).
ENTROPY_HEALTH_PATH = "/health/entropy"
#: How often a silent stream looks at its cancel token.
POLL_S = 0.25

#: ``research_frozen`` of the engine, or ``None`` when its health route cannot be read.
FrozenProbe = Callable[[], int | None]
#: Requests waiting in the engine's queue, or ``None`` when its metrics cannot be read.
QueueProbe = Callable[[], int | None]


class EngineIdle(httpx.ReadTimeout):
    """The stream was silent past its read timeout and the engine was not holding it."""


def research_frozen_of(data: object) -> int | None:
    """``research_frozen`` of a health body: ``0`` when the field is absent, ``None`` for junk."""
    if not isinstance(data, dict):
        return None
    value = data.get("research_frozen", 0)
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0
    return max(0, int(value))


class EngineFreezeProbe:
    """``GET /health/entropy`` of the engine, read for ``research_frozen``."""

    def __init__(
        self, origin: str, *, transport: httpx.BaseTransport | None = None, timeout: float = 2.0
    ) -> None:
        self.url = origin.rstrip("/") + ENTROPY_HEALTH_PATH
        self._transport = transport
        self._timeout = timeout

    def __call__(self) -> int | None:
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                resp = client.get(self.url)
            if resp.status_code >= 400:
                return None
            return research_frozen_of(resp.json())
        except (httpx.HTTPError, ValueError):
            return None


@dataclass(frozen=True, slots=True)
class IdleRule:
    """What a silent stream of the engine does (spec 7.6).

    Attributes:
        probe: Reads the engine's ``research_frozen``.
        idle_s: The read timeout: how long the stream may stay silent before
            the probe is asked.
        freeze_max_s: The longest freeze, or wait in the engine's queue, waited
            out; ``0`` is no limit (``QR_EVALS_FREEZE_MAX_S``).
        queue: Reads the engine's waiting requests; ``None`` does not ask.
    """

    probe: FrozenProbe
    idle_s: float
    freeze_max_s: float = 0.0
    queue: QueueProbe | None = None


@dataclass(slots=True)
class IdleWatch:
    """The idle clock of one stream under an :class:`IdleRule`."""

    rule: IdleRule
    clock: Callable[[], float] = time.monotonic
    #: Seconds of silence the engine reported as a freeze, summed over the stream.
    frozen_s: float = 0.0
    _last: float = field(default=0.0, init=False)
    _frozen_since: float | None = field(default=None, init=False)
    _queued_since: float | None = field(default=None, init=False)
    _unreachable_since: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._last = self.clock()

    def remaining(self) -> float:
        """Seconds until the silence reaches the read timeout (never below zero)."""
        return max(0.0, self._last + self.rule.idle_s - self.clock())

    def on_data(self) -> None:
        """Something arrived: the clock starts again and a freeze, if any, has ended."""
        now = self.clock()
        if self._frozen_since is not None:
            self.frozen_s += now - self._frozen_since
            self._frozen_since = None
        self._queued_since = None
        self._unreachable_since = None
        self._last = now

    def on_silence(self) -> None:
        """The stream has been silent for the read timeout: wait on, or raise :class:`EngineIdle`."""
        now = self.clock()
        frozen = self.rule.probe()
        if frozen is None:
            if self._unreachable_since is None:
                # One more read timeout before the sample is given up.
                self._unreachable_since = now
                self._last = now
                return
            if now - self._unreachable_since >= self.rule.idle_s:
                raise EngineIdle(
                    "the stream was silent and the engine's health route could not be reached"
                )
            self._last = now
            return
        self._unreachable_since = None
        if frozen <= 0:
            self._wait_in_queue(now)
            return
        self._queued_since = None
        if self._frozen_since is None:
            self._frozen_since = self._last
        if self.rule.freeze_max_s > 0 and now - self._frozen_since > self.rule.freeze_max_s:
            raise EngineIdle(
                f"the reply stayed frozen for more than {self.rule.freeze_max_s:g} s "
                "(QR_EVALS_FREEZE_MAX_S)"
            )
        self._last = now

    def _wait_in_queue(self, now: float) -> None:
        """No freeze: wait on while requests wait in the engine's queue, else give up."""
        waiting = self.rule.queue() if self.rule.queue is not None else None
        if not waiting:
            raise EngineIdle(
                f"the stream was silent for {self.rule.idle_s:g} s and the engine "
                "was neither freezing research replies nor keeping requests waiting"
            )
        if self._queued_since is None:
            self._queued_since = self._last
        if self.rule.freeze_max_s > 0 and now - self._queued_since > self.rule.freeze_max_s:
            raise EngineIdle(
                f"the reply waited in the engine's queue for more than "
                f"{self.rule.freeze_max_s:g} s (QR_EVALS_FREEZE_MAX_S)"
            )
        self._last = now

    def close(self) -> None:
        """The stream ended: a freeze still open counts up to now."""
        if self._frozen_since is not None:
            self.frozen_s += self.clock() - self._frozen_since
            self._frozen_since = None


__all__ = [
    "ENTROPY_HEALTH_PATH",
    "POLL_S",
    "EngineFreezeProbe",
    "EngineIdle",
    "FrozenProbe",
    "IdleRule",
    "IdleWatch",
    "QueueProbe",
    "research_frozen_of",
]
