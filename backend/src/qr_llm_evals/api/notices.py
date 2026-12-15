"""Who is told what about a run, and when (audit R-08).

A notice goes to the operator (``QR_EVALS_ADMIN_EMAIL``) and to the address
of the account that launched the run, when that account gave one. One is
sent when:

* a check or the watchdog stops the run (``check.stopped``): once per halt;
* the run completes, or stops for a missing key (``run.state``);
* the orchestrator ends on an error nobody expected;
* the account's token quota is used up and the run is paused for it;
* the backend starts and finds a run that was running when the last process
  ended. A run that was paused or never started gets no notice: a restart
  interrupted nothing there.

The first three are read from the run's own events: :meth:`Notices.tap`
wraps the event sink an orchestrator is given, so the runner knows nothing
about mail. A notice is only queued here (``notify.Outbox``). Building it
reads ``run.json`` and the account, and whatever goes wrong with that, or
with the mail, is logged and changes nothing about the run: a stop is stored
and the run pauses whether or not anybody can be told.

Mail is off unless ``QR_EVALS_MAIL_ENABLED`` is set. Then nothing is queued.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from functools import partial
from typing import Any

from qr_llm_evals.accounts import AccountError, Accounts
from qr_llm_evals.config import Settings
from qr_llm_evals.notify import Delivery, Mail, Outbox, valid_address
from qr_llm_evals.notify.messages import (
    ApprovalFacts,
    Notice,
    RunFacts,
    approval_answer_notice,
    approval_request_notice,
    complete_notice,
    failed_notice,
    halt_notice,
    needs_keys_notice,
    orphaned_notice,
    quota_notice,
)
from qr_llm_evals.runner.events import EventSink, RunEvent
from qr_llm_evals.store.schema import Run
from qr_llm_evals.store.store import RunStore

log = logging.getLogger("qr_llm_evals.api.notices")


class _Tap:
    """The sink an orchestrator writes to: every event is passed on, a few start a notice."""

    def __init__(self, notices: Notices, run_store: RunStore, inner: EventSink) -> None:
        self._notices = notices
        self._run_store = run_store
        self._inner = inner

    def emit(self, event: RunEvent) -> None:
        self._inner.emit(event)
        if event.type in ("check.stopped", "run.state"):
            self._notices.on_event(self._run_store, event)


class Notices:
    """Builds the notices about runs and hands them to the outbox."""

    def __init__(
        self,
        settings: Settings,
        accounts: Accounts,
        outbox: Outbox,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._settings = settings
        self._accounts = accounts
        self.outbox = outbox
        self._clock = clock

    @property
    def enabled(self) -> bool:
        return self.outbox.enabled

    def tap(self, run_store: RunStore, sink: EventSink) -> EventSink:
        """``sink`` behind a tap that sends the run's notices. The same sink when mail is off."""
        return _Tap(self, run_store, sink) if self.enabled else sink

    def deliveries(self, run_id: str) -> list[Delivery]:
        """What became of the notices of one run, for the run page."""
        return self.outbox.deliveries(run_id)

    # ── who and what ──────────────────────────────────────────────────────

    def recipients(self, run: Run) -> tuple[str, ...]:
        """The operator and the launching account's address, each once."""
        found: list[str] = []
        if self._settings.admin_email:
            found.append(self._settings.admin_email)
        if run.owner_id:
            try:
                email = self._accounts.get_user(run.owner_id).email
            except AccountError:
                email = None
            if email and valid_address(email):
                found.append(email)
        return tuple(dict.fromkeys(found))

    def facts(self, run_store: RunStore, run: Run) -> RunFacts:
        done = total = 0
        try:
            progress = run_store.progress()
        except Exception:  # noqa: BLE001 - the index is a convenience; the record has it too
            progress = run.progress
        for arm in progress.by_arm.values():
            for cell in arm.by_card.values():
                done += cell.done
                total += cell.total
        return RunFacts(
            run_id=run.run_id,
            study_id=run.study_id,
            done=done,
            total=total,
            link=f"{self._settings.public_url}/runs/{run.run_id}",
        )

    def _send(
        self,
        run_store: RunStore,
        kind: str,
        key: str,
        build: Callable[[RunFacts], Notice],
    ) -> None:
        """Queue one notice about a run. Never raises: a notice must not change a run."""
        if not self.enabled:
            return
        try:
            run = run_store.read_run()
            notice = build(self.facts(run_store, run))
            self.outbox.submit(
                Mail(self.recipients(run), notice.subject, notice.body),
                key=f"{run.run_id}:{key}",
                kind=kind,
                run_id=run.run_id,
            )
        except Exception:  # noqa: BLE001 - logged; the run goes on as it would without mail
            log.warning(
                "notice %s of run %s could not be built",
                kind,
                run_store.run_id,
                exc_info=True,
                extra={"event": "notify.build_failed", "run_id": run_store.run_id},
            )

    # ── the occasions ─────────────────────────────────────────────────────

    def on_event(self, run_store: RunStore, event: RunEvent) -> None:
        data: Mapping[str, Any] = event.data
        if event.type == "check.stopped":
            self._send(
                run_store, "halt", f"halt:{data.get('at')}", lambda run: halt_notice(run, data)
            )
        elif event.type == "run.state":
            state = data.get("state")
            if state == "complete":
                self._send(run_store, "complete", "complete", complete_notice)
            elif state == "needs_keys":
                self._send(
                    run_store, "needs_keys", f"needs_keys:{data.get('at')}", needs_keys_notice
                )

    def failed(self, run_store: RunStore, error_class: str) -> None:
        """The orchestrator ended on an error nobody expected. The class is named, never the text."""
        at = self._clock().isoformat()
        self._send(run_store, "failed", f"failed:{at}", lambda run: failed_notice(run, error_class))

    def quota_exhausted(self, run_store: RunStore, used: int, limit: int) -> None:
        self._send(
            run_store,
            "quota",
            f"quota:{used}",
            lambda run: quota_notice(run, used=used, limit=limit),
        )

    # ── requests for an admin's approval ──────────────────────────────────

    def _queue(self, to: Iterable[str], notice: Notice, key: str, kind: str) -> None:
        """Queue a notice that is about no run's progress. Never raises.

        It is not filed under the run, so the open run page does not list it.
        """
        if not self.enabled:
            return
        try:
            self.outbox.submit(
                Mail(tuple(dict.fromkeys(to)), notice.subject, notice.body), key=key, kind=kind
            )
        except Exception:  # noqa: BLE001 - logged; the request stands without the mail
            log.warning(
                "notice %s could not be queued",
                kind,
                exc_info=True,
                extra={"event": "notify.build_failed"},
            )

    def admin_addresses(self) -> tuple[str, ...]:
        """The operator's address and that of every admin account that gave one."""
        found = [self._settings.admin_email] if self._settings.admin_email else []
        with contextlib.suppress(AccountError):
            found += [
                user.email
                for user in self._accounts.list_users()
                if user.is_admin and not user.disabled and user.email
            ]
        return tuple(dict.fromkeys(a for a in found if a and valid_address(a)))

    def approval_requested(self, request: ApprovalFacts) -> None:
        self._queue(
            self.admin_addresses(),
            approval_request_notice(request),
            f"approval:{request.approval_id}:asked",
            "approval_request",
        )

    def approval_answered(
        self,
        request: ApprovalFacts,
        requester_email: str | None,
        *,
        approved: bool,
        decision_note: str,
        expires_at: str | None,
    ) -> None:
        if not requester_email or not valid_address(requester_email):
            return
        self._queue(
            (requester_email,),
            approval_answer_notice(
                request, approved=approved, decision_note=decision_note, expires_at=expires_at
            ),
            f"approval:{request.approval_id}:answered",
            "approval_answer",
        )

    def orphaned(self, run_stores: Iterable[RunStore]) -> None:
        """The backend started and found these runs, which were running when the last one ended."""
        at = self._clock().isoformat()
        for run_store in run_stores:
            try:
                needs_keys = run_store.read_run().needs_keys
            except (OSError, ValueError):
                continue
            self._send(
                run_store,
                "orphaned",
                f"orphaned:{at}",
                partial(orphaned_notice, needs_keys=needs_keys),
            )


__all__ = ["Notices"]
