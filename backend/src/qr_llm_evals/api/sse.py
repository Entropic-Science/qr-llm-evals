"""Server-sent events for ``GET /runs/{id}/events`` (spec §4.8).

The stream is a plain ``text/event-stream``. The route is open, so what one
viewer costs is bounded here:

* **One subscription per run.** :class:`EventStreams` keeps one hub per run
  bus. The hub holds the only :class:`~qr_llm_evals.runner.events.Subscription`
  on that bus and hands every event to the streams of the run, on the event
  loop. The generation thread therefore fills one queue per run, whatever the
  number of viewers, and one task per viewed run polls the bus.
* **A stream sleeps until it has something to send.** Each stream waits on an
  ``asyncio.Event`` the hub sets, and wakes by itself only to write the
  keep-alive.
* **Limits.** At most :data:`MAX_STREAMS_PER_RUN` streams on one run,
  :data:`MAX_STREAMS_PER_CLIENT` from one address and :data:`MAX_STREAMS` in
  the process. A stream over a limit is refused with ``429`` before it opens.

Three things happen to the frames themselves:

* **Keep-alive.** ``: keep-alive`` is written every :data:`KEEPALIVE_S`
  seconds of silence so cloudflared and browsers keep the connection open.
* **Coalescing.** The orchestrator already limits ``sample.delta`` to 20 Hz per
  stream; when a burst is queued (a slow tab catching up) consecutive deltas
  for the same ``sample_ref`` are merged into one frame so the client never
  receives more than :data:`MAX_DELTA_HZ` per stream.
* **Resync.** A stream whose backlog overflowed drops its oldest events and
  next sends a ``resync`` event, so the client refetches ``GET /runs/{id}``.

A stream ends when the bus closes (terminal run state) or the client
disconnects; the hub leaves the bus when its last stream has gone.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import Counter, deque
from collections.abc import AsyncIterator

from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from qr_llm_evals.runner.events import DEFAULT_QUEUE_SIZE, RunEvent, RunEventBus

KEEPALIVE_S = 10.0
MAX_DELTA_HZ = 20
#: How often a hub looks at its bus. The bus is filled from worker threads and
#: has no way to wake the event loop, so one task per viewed run polls it.
POLL_S = 0.05
KEEPALIVE_FRAME = ": keep-alive\n\n"
SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}

#: Open streams on one run. A supervised sitting with a full room and the
#: public run page of a study that is being talked about both fit.
MAX_STREAMS_PER_RUN = 256
#: Open streams from one address. The observers of a sitting usually share
#: one, so this is a room, not a browser.
MAX_STREAMS_PER_CLIENT = 32
#: Open streams in the process.
MAX_STREAMS = 1024
#: Seconds a refused client is told to wait.
RETRY_AFTER_S = 15


class StreamLimitReached(Exception):
    """A limit on open event streams is reached; ``what`` names the limit."""

    def __init__(self, what: str) -> None:
        super().__init__(f"too many open event streams {what}")
        self.what = what


def merge_deltas(events: list[RunEvent]) -> list[RunEvent]:
    """Merge runs of consecutive ``sample.delta`` events that share a ``sample_ref``."""
    out: list[RunEvent] = []
    for ev in events:
        prev = out[-1] if out else None
        if (
            prev is not None
            and ev.type == "sample.delta"
            and prev.type == "sample.delta"
            and ev.data.get("sample_ref") == prev.data.get("sample_ref")
        ):
            merged = dict(prev.data)
            for key in ("text", "thinking"):
                if key in ev.data:
                    merged[key] = str(merged.get(key, "")) + str(ev.data[key])
            out[-1] = RunEvent(prev.type, merged, ev.seq)
        else:
            out.append(ev)
    return out


class Stream:
    """The backlog of one open stream: bounded, drop-oldest, read on the event loop."""

    def __init__(self, maxsize: int) -> None:
        self._queue: deque[RunEvent] = deque(maxlen=maxsize)
        self._wake = asyncio.Event()
        self._resync_pending = False
        self.dropped = 0
        self.closed = False

    def offer(self, event: RunEvent) -> None:
        if self._queue.maxlen is not None and len(self._queue) >= self._queue.maxlen:
            self.dropped += 1
            self._resync_pending = True
        self._queue.append(event)  # a full deque evicts its head: drop-oldest
        self._wake.set()

    def close(self) -> None:
        self.closed = True
        self._wake.set()

    def drain(self) -> list[RunEvent]:
        """Everything queued, after a ``resync`` event when events were dropped."""
        out: list[RunEvent] = []
        if self._resync_pending:
            self._resync_pending = False
            out.append(RunEvent("resync", {"dropped": self.dropped}))
        out.extend(self._queue)
        self._queue.clear()
        self._wake.clear()
        return out

    async def wait(self, timeout: float) -> bool:
        """Sleep until an event is offered or the stream closes; ``False`` on timeout."""
        if timeout <= 0:
            return self._wake.is_set()
        try:
            await asyncio.wait_for(self._wake.wait(), timeout)
        except TimeoutError:
            return False
        return True


async def event_frames(stream: Stream, *, keepalive_s: float = KEEPALIVE_S) -> AsyncIterator[str]:
    """Yield SSE frames from ``stream`` until it is closed and empty."""
    loop = asyncio.get_running_loop()
    last_write = loop.time()
    delta_gap = 1.0 / MAX_DELTA_HZ
    last_delta: dict[str, float] = {}
    while True:
        batch = merge_deltas(stream.drain())
        if batch:
            for ev in batch:
                if ev.type == "sample.delta":
                    ref = str(ev.data.get("sample_ref", ""))
                    now = loop.time()
                    wait = delta_gap - (now - last_delta.get(ref, 0.0))
                    if wait > 0:
                        await asyncio.sleep(wait)
                    last_delta[ref] = loop.time()
                elif ev.type == "sample.finished":
                    last_delta.pop(str(ev.data.get("sample_ref", "")), None)
                yield ev.to_sse()
            last_write = loop.time()
            continue
        if stream.closed:
            return
        if not await stream.wait(keepalive_s - (loop.time() - last_write)):
            yield KEEPALIVE_FRAME
            last_write = loop.time()


class _Hub:
    """The one subscription on a run's bus and the streams it feeds."""

    def __init__(self, bus: RunEventBus, *, queue_size: int, poll_s: float) -> None:
        self.bus = bus
        self.streams: set[Stream] = set()
        self._queue_size = queue_size
        self._poll_s = poll_s
        self._last_state: RunEvent | None = None
        self._pump: asyncio.Task[None] | None = None

    def attach(self) -> Stream:
        stream = Stream(self._queue_size)
        if self._pump is None:
            # The bus replays its last ``run.state`` to a new subscription, and
            # the pump hands it on: the first stream gets its header that way.
            self._pump = asyncio.create_task(self._run(), name="sse-hub")
        elif self._last_state is not None:
            stream.offer(self._last_state)  # a later tab gets the same header
        self.streams.add(stream)
        return stream

    def detach(self, stream: Stream) -> None:
        self.streams.discard(stream)
        if not self.streams and self._pump is not None:
            self._pump.cancel()
            self._pump = None

    async def _run(self) -> None:
        subscription = self.bus.subscribe()
        try:
            while True:
                events = subscription.drain()
                for event in events:
                    if event.type == "run.state":
                        self._last_state = event
                    for stream in self.streams:
                        stream.offer(event)
                if not events and subscription.closed:
                    break
                await asyncio.sleep(self._poll_s)
            for stream in self.streams:
                stream.close()
        finally:
            self.bus.unsubscribe(subscription)
            if self._pump is asyncio.current_task():
                self._pump = None


class _Lease:
    """One counted stream; released once, however the response ends."""

    def __init__(
        self, streams: EventStreams, hub: _Hub, stream: Stream, run_id: str, client: str
    ) -> None:
        self._streams = streams
        self.hub = hub
        self.stream = stream
        self.run_id = run_id
        self.client = client
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._streams._release(self)


class EventStreams:
    """Every open event stream of the process: one hub per bus, and the limits."""

    def __init__(
        self,
        *,
        per_run: int = MAX_STREAMS_PER_RUN,
        per_client: int = MAX_STREAMS_PER_CLIENT,
        total: int = MAX_STREAMS,
        queue_size: int = DEFAULT_QUEUE_SIZE,
        keepalive_s: float = KEEPALIVE_S,
        poll_s: float = POLL_S,
    ) -> None:
        self.per_run = per_run
        self.per_client = per_client
        self.total = total
        self._queue_size = queue_size
        self._keepalive_s = keepalive_s
        self._poll_s = poll_s
        # Keyed by the bus object: a run gets a new bus for its analysis phase.
        self._hubs: dict[int, _Hub] = {}
        self._by_run: Counter[str] = Counter()
        self._by_client: Counter[str] = Counter()

    def __len__(self) -> int:
        return sum(self._by_run.values())

    def open_on(self, run_id: str) -> int:
        return self._by_run[run_id]

    def open(self, bus: RunEventBus, *, run_id: str, client: str) -> StreamingResponse:
        """A stream of ``bus`` for ``client``, or :class:`StreamLimitReached`.

        Called on the event loop. The stream is counted from here until the
        response has ended, also when the client never reads a byte.
        """
        if len(self) >= self.total:
            raise StreamLimitReached("on this server")
        if self._by_run[run_id] >= self.per_run:
            raise StreamLimitReached("on this run")
        if self._by_client[client] >= self.per_client:
            raise StreamLimitReached("from this address")
        hub = self._hubs.get(id(bus))
        if hub is None:
            hub = self._hubs[id(bus)] = _Hub(bus, queue_size=self._queue_size, poll_s=self._poll_s)
        lease = _Lease(self, hub, hub.attach(), run_id, client)
        self._by_run[run_id] += 1
        self._by_client[client] += 1
        return StreamingResponse(
            self._frames(lease),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
            # A response that is cancelled before its body is read never enters
            # the generator, so its ``finally`` cannot be what releases the lease.
            background=BackgroundTask(lease.release),
        )

    async def _frames(self, lease: _Lease) -> AsyncIterator[str]:
        try:
            async for frame in event_frames(lease.stream, keepalive_s=self._keepalive_s):
                yield frame
        finally:
            lease.release()

    def _release(self, lease: _Lease) -> None:
        lease.hub.detach(lease.stream)
        if not lease.hub.streams:
            with contextlib.suppress(KeyError):
                if self._hubs[id(lease.hub.bus)] is lease.hub:
                    del self._hubs[id(lease.hub.bus)]
        for counter, key in ((self._by_run, lease.run_id), (self._by_client, lease.client)):
            counter[key] -= 1
            if counter[key] <= 0:
                del counter[key]


__all__ = [
    "KEEPALIVE_FRAME",
    "KEEPALIVE_S",
    "MAX_DELTA_HZ",
    "MAX_STREAMS",
    "MAX_STREAMS_PER_CLIENT",
    "MAX_STREAMS_PER_RUN",
    "RETRY_AFTER_S",
    "SSE_HEADERS",
    "EventStreams",
    "Stream",
    "StreamLimitReached",
    "event_frames",
    "merge_deltas",
]
