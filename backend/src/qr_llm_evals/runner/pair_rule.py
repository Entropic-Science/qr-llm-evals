"""The pair rule's dispatch: one line of parts for each observer mode (``cards/schedule.parts``).

Under the pair rule (``Run.schedule_version`` 2) a matched set is cut into
parts, each one quantum arm and its share of the set's other arms, and the
parts of an eval form one line. :class:`PartFeeder` is that line for one
observer mode. It sends the next part as soon as

1. a card of the entropy server is free for the part's quantum arm
   (:class:`~qr_llm_evals.client.card_gate.CardGate`, the backend's one gate), and
2. the limit on requests in flight has room for every reply of the part
   (:class:`RequestSlots`, taken in one step: all of them or none),

whether or not the parts it sent before have ended. It takes the card first
and the slots second, looks at the pause a last time, and only then starts
the part's replies, each in a thread of its own with its slot, and the
quantum arm with its card, already in hand (:class:`Sent`). So the arms of a
part start together, a control never starts without its quantum arm, and no
reply stands on the engine waiting for something another reply holds.

What the feeder is told, so that it can be driven without an engine:
``may_go_on`` (false once an abort, a check stop or an error has ended the
generation), ``wait_out_pause`` (announce a host pause, wait, announce the
return; false when no more work is taken), ``run_job`` (generate one reply;
called in the reply's own thread) and ``run_whole`` (a part with more replies
than the limit carries, which only a run that allows split sets has).

A pause, a stop and an abort are tested before each part. A part that was
sent finishes. A part that was not sent stays in the line, and the feeder
gives back what it held for it and leaves the line for a card: a place that
is not being asked for would hold a card back from whoever stands behind it.

A reply of a supervised arm that its session does not admit gives back its
card and its slot and asks again on its own (:meth:`Sent.waiting_for_session`).
The feeder sends no further part while a reply of its lane waits like that,
so a lane without a session keeps a handful of threads and no card.

Layer 2. Imports the card gate and the run's control, nothing else of the runner.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Generic, TypeVar

from qr_llm_evals.client.card_gate import CardGate, CardPlace
from qr_llm_evals.runner.control import RunControl

J = TypeVar("J")

#: Seconds the feeder waits for a card or for request slots before it looks
#: again at whether the run was paused, stopped or aborted.
FEED_POLL_S = 0.05


class RequestSlots:
    """The limit on requests in flight (``QR_EVALS_MAX_INFLIGHT``), as slots to take and give back.

    :meth:`acquire` takes ``count`` slots in one step or none at all. A part
    of a matched set needs one for each of its replies before any of them is
    sent; taken one by one, two lanes could each hold some of a part's slots
    and wait for the rest.
    """

    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ValueError("the limit on requests in flight is at least 1")
        self.limit = limit
        self._free = limit
        self._changed = threading.Condition()

    def acquire(self, count: int = 1, timeout: float | None = None) -> bool:
        """Wait up to ``timeout`` seconds for ``count`` free slots; ``True`` when they are taken."""
        if count > self.limit:
            raise ValueError(f"{count} slots were asked of a limit of {self.limit}")
        with self._changed:
            if not self._changed.wait_for(lambda: self._free >= count, timeout):
                return False
            self._free -= count
            return True

    def release(self, count: int = 1) -> None:
        """Give ``count`` slots back."""
        with self._changed:
            if self._free + count > self.limit:
                raise RuntimeError("a request slot was given back that nobody held")
            self._free += count
            self._changed.notify_all()

    @property
    def in_use(self) -> int:
        """Slots held now."""
        with self._changed:
            return self.limit - self._free


@dataclass(frozen=True, slots=True)
class Part(Generic[J]):
    """The replies of a matched set that are sent together, in the set's arm order.

    ``jobs`` are the part's arms that still have a reply to generate: a
    resumed run cuts a set as its first sitting did and leaves out what is
    stored. ``card_job`` is the one of them that draws from a card, if any.
    """

    jobs: tuple[J, ...]
    card_job: J | None = None


class _Lane:
    """What the replies of one lane share with its feeder."""

    def __init__(self, gate: CardGate, slots: RequestSlots) -> None:
        self.gate = gate
        self.slots = slots
        self.lock = threading.Lock()
        #: Replies of the lane that gave everything back and wait for their session.
        self.waiting_for_session = 0


class Sent:
    """What one reply of a sent part holds: a request slot and, on the quantum arm, a card.

    The reply's thread gets it with both in hand and gives them back when the
    reply has ended and is stored (:meth:`release`; the feeder does it for a
    thread that did not). ``wait_ms`` is the time the part stood in line
    before it was sent, the same number for every reply of the part, and
    ``None`` when the card and the slots were free at once.
    """

    def __init__(self, lane: _Lane, *, holds_card: bool, wait_ms: int | None) -> None:
        self._lane = lane
        self._lock = threading.Lock()
        self._holds_slot = True
        self._holds_card = holds_card
        self.wait_ms = wait_ms

    @property
    def holds_card(self) -> bool:
        with self._lock:
            return self._holds_card

    def release(self) -> None:
        """Give the slot and the card back; nothing happens when it was done already."""
        with self._lock:
            slot, card = self._holds_slot, self._holds_card
            self._holds_slot = self._holds_card = False
        if card:
            self._lane.gate.release()
        if slot:
            self._lane.slots.release()

    @contextmanager
    def waiting_for_session(self) -> Iterator[None]:
        """``with sent.waiting_for_session():`` around a reply that asks again on its own.

        The reply's session had no room for it. It gives back what it holds,
        and its lane sends no further part until the block has ended. The
        count goes up before anything is given back, so the feeder, which
        looks at the count after it has taken a card and its slots, never
        sends the next part on what this reply returned.
        """
        with self._lane.lock:
            self._lane.waiting_for_session += 1
        try:
            self.release()
            yield
        finally:
            with self._lane.lock:
                self._lane.waiting_for_session -= 1


class PartFeeder(Generic[J]):
    """The line of one observer mode's parts: the next one out when a card and the slots are free."""

    def __init__(
        self,
        *,
        gate: CardGate,
        slots: RequestSlots,
        control: RunControl,
        may_go_on: Callable[[], bool],
        wait_out_pause: Callable[[], bool],
        run_job: Callable[[J, Sent], None],
        run_whole: Callable[[Sequence[J]], None],
        perf: Callable[[], float] = time.perf_counter,
        thread_name: Callable[[J], str] | None = None,
        poll: float = FEED_POLL_S,
    ) -> None:
        self.gate = gate
        self.slots = slots
        self._lane = _Lane(gate, slots)
        self._control = control
        self._may_go_on = may_go_on
        self._wait_out_pause = wait_out_pause
        self._run_job = run_job
        self._run_whole = run_whole
        self._perf = perf
        self._thread_name = thread_name
        self._poll = poll
        self._threads: list[threading.Thread] = []

    # ── the line ──────────────────────────────────────────────────────────

    def run(self, parts: Iterable[Part[J]]) -> None:
        """Send ``parts`` in their order; returns when the last reply that was sent has ended."""
        line = deque(parts)
        try:
            while line and self._may_go_on():
                if self._control.paused:
                    if not self._wait_out_pause():
                        break
                    continue
                if self._session_wait():
                    time.sleep(self._poll)
                    continue
                part = line[0]
                whole = len(part.jobs) > self.slots.limit
                if self._send_whole(part) if whole else self._send(part):
                    line.popleft()
        finally:
            for thread in self._threads:
                thread.join()

    def _session_wait(self) -> bool:
        with self._lane.lock:
            return self._lane.waiting_for_session > 0

    def _held_back(self) -> bool:
        """Whether the next part must not be sent now."""
        return (
            not self._may_go_on()
            or self._control.aborted
            or self._control.paused
            or self._session_wait()
        )

    def _send(self, part: Part[J]) -> bool:
        """Take the part's card and slots and start its replies; ``False`` when it was held back.

        On ``False`` nothing is held and the part is still the next of the
        line: the caller looks at the pause and comes back.
        """
        asked = self._perf()
        place: CardPlace | None = self.gate.queue(asked) if part.card_job is not None else None
        holds_card = False
        slots = 0
        waited = False
        # One for each reply: the part is on its way (RunControl.quiet) from the
        # last look at the pause to the end of each reply.
        on_way = [ExitStack() for _ in part.jobs]
        try:
            while not slots:
                if self._held_back():
                    return False
                if place is not None:
                    if not self.gate.acquire(place, self._poll):
                        continue
                    holds_card = True
                    waited = waited or place.waited
                    place = None  # it left the line with its card
                if self.slots.acquire(len(part.jobs), 0.0):
                    slots = len(part.jobs)
                else:
                    waited = True
                    if self.slots.acquire(len(part.jobs), self._poll):
                        slots = len(part.jobs)
            for stack in on_way:
                stack.enter_context(self._control.starting())
            if self._held_back():
                return False
            wait_ms = max(1, round(max(0.0, self._perf() - asked) * 1000)) if waited else None
            self._threads = [thread for thread in self._threads if thread.is_alive()]
            for job, stack in zip(part.jobs, on_way, strict=True):
                # From here the reply holds its own slot and, on the quantum arm, the card.
                sent = Sent(self._lane, holds_card=job is part.card_job, wait_ms=wait_ms)
                handed = stack.pop_all()
                slots -= 1
                holds_card = holds_card and job is not part.card_job
                thread = threading.Thread(
                    target=self._reply,
                    args=(job, sent, handed),
                    name=self._thread_name(job) if self._thread_name is not None else None,
                    daemon=True,
                )
                try:
                    thread.start()
                except BaseException:
                    sent.release()
                    handed.close()
                    raise
                self._threads.append(thread)
            return True
        finally:
            for stack in on_way:
                stack.close()
            if holds_card:
                self.gate.release()
            if place is not None:
                self.gate.leave(place)
            if slots:
                self.slots.release(slots)

    def _reply(self, job: J, sent: Sent, on_way: ExitStack) -> None:
        """One reply of a sent part, in its own thread."""
        try:
            self._run_job(job, sent)
        finally:
            sent.release()
            on_way.close()

    def _send_whole(self, part: Part[J]) -> bool:
        """A part with more replies than the limit carries: handed over whole, and waited for.

        Only a run that allows split sets has such a part (a test with one
        request at a time). Its replies cannot start together, so each takes
        its card and its slot itself.
        """
        with self._control.starting():
            if self._held_back():
                return False
            self._run_whole(part.jobs)
            return True


__all__ = ["FEED_POLL_S", "Part", "PartFeeder", "RequestSlots", "Sent"]
