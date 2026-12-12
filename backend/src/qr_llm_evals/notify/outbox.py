"""The outbox: notices wait here, are sent on a thread of their own and are tried again.

Whoever has something to say calls :meth:`Outbox.submit` and goes on. The
call never blocks and never raises, so a relay that is down cannot hold up a
pause, a state change or a request. A mail that fails is logged with the
step and the class of the error, tried again after each of
:data:`RETRY_AFTER_S` and then given up. What became of each notice is kept
as a :class:`Delivery`, which the run page shows.

One notice per ``key``: a second submit with a key the outbox has seen is
dropped, so an event that is delivered twice sends one mail.

Nothing here is written to disk. After a restart the outbox is empty, and a
run that was interrupted gets its own notice at boot.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Literal

from qr_llm_evals.notify.mail import Mail, Mailer, MailError

log = logging.getLogger("qr_llm_evals.notify")

#: Seconds waited before each further attempt; after the last one the notice is given up.
RETRY_AFTER_S: tuple[float, ...] = (30.0, 120.0, 600.0, 1800.0, 3600.0)
#: Deliveries remembered for the run pages.
KEPT = 500

DeliveryState = Literal["queued", "sent", "failed"]


@dataclass(frozen=True, slots=True)
class Delivery:
    """What became of one notice. Holds no address and no text of the mail."""

    key: str
    #: What the notice is about: ``halt``, ``complete``, ``needs_keys``, ``orphaned``, ...
    kind: str
    run_id: str | None
    recipients: int
    queued_at: datetime
    state: DeliveryState = "queued"
    attempts: int = 0
    #: ``step: ErrorClass [code]`` of the last failed attempt.
    error: str | None = None
    sent_at: datetime | None = None


@dataclass(slots=True)
class _Pending:
    mail: Mail
    key: str
    due: float


class Outbox:
    """Sends notices in the background, with retries, and remembers what became of them."""

    def __init__(
        self,
        mailer: Mailer,
        *,
        retry_after_s: tuple[float, ...] = RETRY_AFTER_S,
        monotonic: Callable[[], float] = time.monotonic,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        threaded: bool = True,
    ) -> None:
        self._mailer = mailer
        self._retry_after = retry_after_s
        self._monotonic = monotonic
        self._clock = clock
        self._threaded = threaded
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._closed = False
        self._pending: list[_Pending] = []
        self._deliveries: OrderedDict[str, Delivery] = OrderedDict()
        self._thread: threading.Thread | None = None

    @property
    def enabled(self) -> bool:
        """False when mail is switched off: nothing is queued and nothing is sent."""
        return self._mailer.enabled

    def submit(self, mail: Mail, *, key: str, kind: str, run_id: str | None = None) -> bool:
        """Queue one notice. False when mail is off, nobody is named or the key was seen."""
        if not self._mailer.enabled or not mail.to:
            return False
        with self._lock:
            if self._closed or key in self._deliveries:
                return False
            self._deliveries[key] = Delivery(
                key=key,
                kind=kind,
                run_id=run_id,
                recipients=len(mail.to),
                queued_at=self._clock(),
            )
            while len(self._deliveries) > KEPT:
                self._deliveries.popitem(last=False)
            self._pending.append(_Pending(mail, key, self._monotonic()))
            if self._threaded and self._thread is None:
                self._thread = threading.Thread(
                    target=self._loop, name="notify-outbox", daemon=True
                )
                self._thread.start()
        self._wake.set()
        return True

    def deliveries(self, run_id: str | None = None) -> list[Delivery]:
        """The notices of one run, or all of them, oldest first."""
        with self._lock:
            return [d for d in self._deliveries.values() if run_id is None or d.run_id == run_id]

    # ── sending ───────────────────────────────────────────────────────────

    def pump(self) -> float | None:
        """Send everything that is due now; seconds until the next attempt, if one is waiting."""
        while True:
            now = self._monotonic()
            with self._lock:
                due = [p for p in self._pending if p.due <= now]
                if not due:
                    waiting = [p.due - now for p in self._pending]
                    return min(waiting) if waiting else None
                item = due[0]
                self._pending.remove(item)
            self._attempt(item)

    def _attempt(self, item: _Pending) -> None:
        error: str | None = None
        try:
            self._mailer.send(item.mail)
        except MailError as err:
            error = str(err)
        except Exception as err:  # noqa: BLE001 - a broken mailer must not end the outbox
            error = f"send: {type(err).__name__}"
        with self._lock:
            delivery = self._deliveries.get(item.key)
            attempts = (delivery.attempts if delivery is not None else 0) + 1
            retry = error is not None and attempts <= len(self._retry_after)
            if delivery is not None:
                self._deliveries[item.key] = replace(
                    delivery,
                    attempts=attempts,
                    error=error,
                    state="sent" if error is None else ("queued" if retry else "failed"),
                    sent_at=self._clock() if error is None else None,
                )
            if retry:
                wait = self._retry_after[attempts - 1]
                self._pending.append(_Pending(item.mail, item.key, self._monotonic() + wait))
        if error is None:
            log.info("notice sent", extra={"event": "notify.sent", "notice": item.key})
        elif retry:
            log.warning(
                "notice not sent (%s); attempt %d, next in %.0f s",
                error,
                attempts,
                self._retry_after[attempts - 1],
                extra={"event": "notify.retry", "notice": item.key},
            )
        else:
            log.error(
                "notice given up after %d attempts (%s)",
                attempts,
                error,
                extra={"event": "notify.failed", "notice": item.key},
            )

    def _loop(self) -> None:
        while True:
            self._wake.clear()
            with self._lock:
                if self._closed:
                    return
            wait = self.pump()
            self._wake.wait(wait)

    def close(self, timeout: float = 5.0) -> None:
        """Stop the thread. A notice that is still waiting is not sent."""
        with self._lock:
            self._closed = True
            thread = self._thread
        self._wake.set()
        if thread is not None:
            thread.join(timeout)


__all__ = ["KEPT", "RETRY_AFTER_S", "Delivery", "DeliveryState", "Outbox"]
