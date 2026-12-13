"""The entropy server's cards: one for each card-drawing reply in flight.

The entropy server has ``cards/schedule.CARD_STREAMS`` cards. A reply that
draws from one is sent to the engine only while it holds a card of
:class:`CardGate`, so no more such replies are in flight than there are cards
and each has a card of its own.

**One gate for one backend.** The cards belong to the machine, not to a run:
the API builds a single gate and hands it to every orchestrator and to the
readiness check, so two runs, or a run and a check of another study, share
the same cards. An orchestrator built without one (a test, a script that runs
one study alone) makes its own.

What no gate of this process can see: a second backend on the same machine
and the people who chat on the shared engine. They draw from the same cards
(``docs/SETUP_GUIDE.md``, "One generating run at a time").

Layer 0, standard library only: the runner and the readiness check both use
it, and neither may import the other.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass


class CardsBusy(RuntimeError):
    """No card became free within the time the caller was willing to wait."""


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

    def queue_many(self, count: int, now: float = 0.0) -> list[CardPlace]:
        """Take the last ``count`` places in the line, next to one another.

        A matched set takes the places of all its quantum arms in one step, so
        no other caller stands between them. A wave of the set holds a card
        idle until each of its arms has one; with its places next to one
        another, the wave at the head of the line is always served whole
        before a later one gets a card, and two waves can never each hold one
        card while waiting for the other's.
        """
        places = [CardPlace(queued_at=now) for _ in range(max(0, count))]
        with self._changed:
            self._line.extend(places)
        return places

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

    @contextmanager
    def hold(self, timeout: float) -> Iterator[float]:
        """``with gate.hold(timeout) as waited_s:`` one card for the block, or :class:`CardsBusy`.

        For a caller with one request and no order of its own to keep (a probe
        of the readiness check): it takes the last place, waits at most
        ``timeout`` seconds, and leaves the line when no card became free. The
        block is given the seconds it stood in line: 0.0 when a card was free
        for it at once.
        """
        place = self.queue()
        asked = time.monotonic()
        if not self.acquire(place, max(0.0, timeout)):
            self.leave(place)
            raise CardsBusy(
                f"no card of the entropy server became free within {timeout:.0f} seconds"
            )
        try:
            yield time.monotonic() - asked if place.waited else 0.0
        finally:
            self.release()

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


class WaveStart:
    """The moment a wave of a matched set goes out (``cards/schedule.waves``).

    A wave's requests are sent together, when every card-drawing reply of the
    wave holds a card. Each such reply says so once (:meth:`arrived`); every
    reply of the wave, the ones that draw from no card included, waits for
    :meth:`wait` to answer true. So a control of a late wave starts with its
    quantum arm and not with the wave before it.

    A wave without a card-drawing reply has nothing to wait for and has
    started when it is made.
    """

    def __init__(self, card_replies: int, queued_at: float = 0.0) -> None:
        self.card_replies = max(0, card_replies)
        #: The runner's clock when the set took its places in the line.
        self.queued_at = queued_at
        self._lock = threading.Lock()
        self._go = threading.Event()
        self._arrived = 0
        self._waited = False
        self._started_at = queued_at
        if self.card_replies == 0:
            self._go.set()

    def arrived(self, *, waited: bool, now: float) -> None:
        """A card-drawing reply of the wave holds its card; ``waited`` when it stood in line."""
        with self._lock:
            self._arrived += 1
            self._waited = self._waited or waited
            if self._arrived >= self.card_replies and not self._go.is_set():
                self._started_at = now
                self._go.set()

    def wait(self, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds for the wave to start; ``True`` when it has."""
        return self._go.wait(timeout)

    @property
    def started(self) -> bool:
        return self._go.is_set()

    @property
    def wait_ms(self) -> int | None:
        """How long the wave stood in line, in milliseconds; ``None`` when no reply of it did.

        From the moment the set took its places to the moment the wave went
        out, and at least one millisecond. It is the same number for every
        reply of the wave, whichever source it draws from.
        """
        with self._lock:
            if not self._go.is_set() or not self._waited:
                return None
            return max(1, round(max(0.0, self._started_at - self.queued_at) * 1000))


__all__ = ["CardGate", "CardPlace", "CardsBusy", "WaveStart"]
