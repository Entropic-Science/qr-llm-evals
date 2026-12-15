"""Requests for an admin's approval, and the answers (the table ``approvals``).

A user asks an admin to allow one action on one of his runs: a start above the
free size, a resume after a stop by a check or the watchdog, an abort, a
withdrawal. An admin approves or refuses; the user may cancel a pending
request. An approval **never acts by itself**: the user presses the button
afterwards, and the route asks this module whether an approval covers the
press (``api.approvals``). Nothing here runs on a timer: an approval expires
when the clock passes ``decided_at`` plus :data:`APPROVAL_VALID`, which is
compared when it is asked.

Layer 0, beside :mod:`~qr_llm_evals.accounts.usage`: it shares the
connection of :class:`~qr_llm_evals.accounts.service.Accounts`, the database
that is never rebuilt and is in the nightly backup. Both notes pass through
the log redaction before they are stored (invariant 3), so a key pasted into
a reason is never written.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal, get_args

from qr_llm_evals.accounts.service import AccountError, Accounts
from qr_llm_evals.logging_utils import redact

ApprovalAction = Literal["start", "resume", "abort", "withdraw"]
ApprovalState = Literal["pending", "approved", "refused", "cancelled", "used"]
APPROVAL_ACTIONS: tuple[ApprovalAction, ...] = get_args(ApprovalAction)
#: How long an answer of "approve" can be used, from the moment it was given.
APPROVAL_VALID = timedelta(hours=72)
#: The longest note kept, the user's or the admin's.
NOTE_MAX = 2000
APPROVAL_ID_BYTES = 8

Clock = Callable[[], datetime]


class ApprovalError(AccountError):
    """A request or an answer that is not allowed in the request's state."""


class UnknownApproval(ApprovalError):
    pass


@dataclass(frozen=True, slots=True)
class Approval:
    approval_id: str
    action: ApprovalAction
    run_id: str
    study_id: str
    config_hash: str
    #: The stops that were open when a resume was asked; empty for the other actions.
    halt_keys: tuple[str, ...]
    requester_id: str
    note: str
    state: ApprovalState
    requested_at: datetime
    decided_at: datetime | None = None
    decided_by: str | None = None
    decision_note: str | None = None
    used_at: datetime | None = None

    @property
    def expires_at(self) -> datetime | None:
        """Until when an approval can be used; ``None`` for one that was not approved."""
        if self.decided_at is None or self.state not in ("approved", "used"):
            return None
        return self.decided_at + APPROVAL_VALID

    def usable(self, now: datetime) -> bool:
        expires = self.expires_at
        return self.state == "approved" and expires is not None and now < expires


def _iso(at: datetime) -> str:
    return at.astimezone(UTC).isoformat()


def _at(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value is not None else None


def _note(text: str | None) -> str:
    cleaned = redact((text or "").strip())
    if len(cleaned) > NOTE_MAX:
        raise ApprovalError(f"a note is at most {NOTE_MAX} characters")
    return cleaned


def _row(row: sqlite3.Row) -> Approval:
    return Approval(
        approval_id=row["approval_id"],
        action=row["action"],
        run_id=row["run_id"],
        study_id=row["study_id"],
        config_hash=row["config_hash"],
        halt_keys=tuple(json.loads(row["halt_keys"])),
        requester_id=row["requester_id"],
        note=row["note"],
        state=row["state"],
        requested_at=datetime.fromisoformat(row["requested_at"]),
        decided_at=_at(row["decided_at"]),
        decided_by=row["decided_by"],
        decision_note=row["decision_note"],
        used_at=_at(row["used_at"]),
    )


class Approvals:
    """The requests and answers, on the accounts database."""

    def __init__(self, accounts: Accounts, *, clock: Clock = lambda: datetime.now(UTC)) -> None:
        self._accounts = accounts
        self._clock = clock

    def _rows(self, sql: str, params: tuple[object, ...]) -> list[Approval]:
        with self._accounts._lock:
            return [_row(r) for r in self._accounts._conn.execute(sql, params).fetchall()]

    def get(self, approval_id: str) -> Approval:
        found = self._rows("SELECT * FROM approvals WHERE approval_id = ?", (approval_id,))
        if not found:
            raise UnknownApproval(f"no request {approval_id!r}")
        return found[0]

    def request(
        self,
        *,
        action: ApprovalAction,
        run_id: str,
        study_id: str,
        config_hash: str,
        requester_id: str,
        note: str | None,
        halt_keys: Iterable[str] = (),
    ) -> Approval:
        """A new pending request, or the one already pending for this run and action."""
        if action not in APPROVAL_ACTIONS:
            raise ApprovalError(f"nothing to approve for {action!r}")
        text = _note(note)
        pending = self.pending_for(run_id, action)
        if pending is not None:
            return pending
        approval_id = "apr_" + secrets.token_hex(APPROVAL_ID_BYTES)
        with self._accounts._tx() as conn:
            conn.execute(
                "INSERT INTO approvals (approval_id, action, run_id, study_id, config_hash, "
                "halt_keys, requester_id, note, state, requested_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)",
                (
                    approval_id,
                    action,
                    run_id,
                    study_id,
                    config_hash,
                    json.dumps(sorted(halt_keys)),
                    requester_id,
                    text,
                    _iso(self._clock()),
                ),
            )
        return self.get(approval_id)

    def pending_for(self, run_id: str, action: ApprovalAction) -> Approval | None:
        found = self._rows(
            "SELECT * FROM approvals WHERE run_id = ? AND action = ? AND state = 'pending' "
            "ORDER BY requested_at",
            (run_id, action),
        )
        return found[0] if found else None

    def decide(
        self, approval_id: str, *, admin_id: str, approve: bool, note: str | None
    ) -> Approval:
        """An admin's answer to a pending request. Nobody answers his own request."""
        text = _note(note)
        current = self.get(approval_id)
        if current.state != "pending":
            raise ApprovalError(f"request {approval_id} is {current.state}, not pending")
        if current.requester_id == admin_id:
            raise ApprovalError("an admin does not answer his own request: he needs none")
        with self._accounts._tx() as conn:
            conn.execute(
                "UPDATE approvals SET state = ?, decided_at = ?, decided_by = ?, "
                "decision_note = ? WHERE approval_id = ? AND state = 'pending'",
                (
                    "approved" if approve else "refused",
                    _iso(self._clock()),
                    admin_id,
                    text,
                    approval_id,
                ),
            )
        return self.get(approval_id)

    def cancel(self, approval_id: str, *, requester_id: str) -> Approval:
        current = self.get(approval_id)
        if current.requester_id != requester_id:
            raise ApprovalError("only the account that asked can cancel a request")
        if current.state != "pending":
            raise ApprovalError(f"request {approval_id} is {current.state}, not pending")
        with self._accounts._tx() as conn:
            conn.execute(
                "UPDATE approvals SET state = 'cancelled' WHERE approval_id = ? "
                "AND state = 'pending'",
                (approval_id,),
            )
        return self.get(approval_id)

    def use(self, approval_id: str) -> Approval:
        """Mark an approval used by the action it allowed."""
        with self._accounts._tx() as conn:
            conn.execute(
                "UPDATE approvals SET state = 'used', used_at = ? WHERE approval_id = ? "
                "AND state = 'approved'",
                (_iso(self._clock()), approval_id),
            )
        return self.get(approval_id)

    def listing(
        self,
        *,
        requester_id: str | None = None,
        run_id: str | None = None,
        state: ApprovalState | None = None,
    ) -> list[Approval]:
        """Requests, newest first, narrowed by whichever of the three is given."""
        clauses, params = [], []
        for column, value in (("requester_id", requester_id), ("run_id", run_id), ("state", state)):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        return self._rows(
            f"SELECT * FROM approvals{where} ORDER BY requested_at DESC",  # nosec B608 - fixed columns
            tuple(params),
        )

    def usable(
        self,
        action: ApprovalAction,
        *,
        run_id: str,
        requester_id: str,
        config_hash: str,
        halt_keys: Iterable[str] = (),
    ) -> Approval | None:
        """The approval that allows ``action`` now, if one does.

        * ``start``: an approval of a start by the same account for a run of the
          same frozen study (``config_hash``), any run of it, within its 72 hours.
          It is not used up: a run after an aborted one starts under it.
        * ``resume``: an approval for this run, asked while exactly the stops
          that are open now were open. A new stop needs a new request.
        * ``abort``, ``withdraw``: an approval for this run.
        """
        now = self._clock()
        if action == "start":
            candidates = self._rows(
                "SELECT * FROM approvals WHERE action = 'start' AND requester_id = ? "
                "AND config_hash = ? AND state = 'approved' ORDER BY decided_at DESC",
                (requester_id, config_hash),
            )
        else:
            candidates = self._rows(
                "SELECT * FROM approvals WHERE action = ? AND run_id = ? AND requester_id = ? "
                "AND state = 'approved' ORDER BY decided_at DESC",
                (action, run_id, requester_id),
            )
        wanted = tuple(sorted(halt_keys))
        for approval in candidates:
            if not approval.usable(now):
                continue
            if action == "resume" and approval.halt_keys != wanted:
                continue
            return approval
        return None


__all__ = [
    "APPROVAL_ACTIONS",
    "APPROVAL_VALID",
    "NOTE_MAX",
    "Approval",
    "ApprovalAction",
    "ApprovalError",
    "ApprovalState",
    "Approvals",
    "UnknownApproval",
]
