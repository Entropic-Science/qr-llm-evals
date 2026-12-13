"""The readiness reports this server made and a launch may name (audit D-01).

A run starts under a readiness report, and the report is printed in the
pre-registration the study is frozen with. A report that arrived in a request
could say anything, so the server takes none: ``POST /readiness`` keeps the
report it made here and answers with an id, and ``POST /runs`` names that id.

A report is kept for the study it was made for (the config hash) and for the
launcher who asked for it, for as long as a run may start under it
(:data:`~qr_llm_evals.readiness.gate.READINESS_MAX_AGE`). The ledger lives in
memory: a restart loses it, and the host makes the check again, which the
restart has made necessary anyway.

Also here: :attr:`IssuedReports.engine`, the lock one readiness check holds
while it generates. Two checks at once would each measure an engine that is
busy with the other.
"""

from __future__ import annotations

import secrets
import threading
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta

from qr_llm_evals.readiness.gate import READINESS_MAX_AGE
from qr_llm_evals.store.schema import ReadinessReport

REPORT_ID_PREFIX = "rdy_"
REPORT_ID_BYTES = 16
#: Reports kept at once. The oldest goes first; a launch that names it makes the check again.
CAPACITY = 256

#: Who asked for a report: ``("account", user_id)`` or ``("key", key_name)``.
LauncherId = tuple[str, str]


class UnknownReport(LookupError):
    """No report under that id for this study and launcher, or it is too old."""


@dataclass(frozen=True, slots=True)
class Issued:
    report_id: str
    report: ReadinessReport
    config_hash: str
    launcher: LauncherId

    @property
    def expires_at(self) -> datetime:
        return self.report.at + READINESS_MAX_AGE


class IssuedReports:
    """``report_id -> report`` for this process, bounded in number and in age."""

    def __init__(self, *, max_age: timedelta = READINESS_MAX_AGE, capacity: int = CAPACITY) -> None:
        self._max_age = max_age
        self._capacity = capacity
        self._lock = threading.Lock()
        self._issued: OrderedDict[str, Issued] = OrderedDict()
        #: Held by the one readiness check that is generating on the engine.
        self.engine = threading.Lock()

    def issue(self, report: ReadinessReport, *, config_hash: str, launcher: LauncherId) -> Issued:
        """Keep ``report`` and return it with its new id."""
        issued = Issued(
            report_id=REPORT_ID_PREFIX + secrets.token_hex(REPORT_ID_BYTES),
            report=report,
            config_hash=config_hash,
            launcher=launcher,
        )
        with self._lock:
            self._issued[issued.report_id] = issued
            while len(self._issued) > self._capacity:
                self._issued.popitem(last=False)
        return issued

    def get(
        self, report_id: str, *, config_hash: str, launcher: LauncherId, now: datetime
    ) -> ReadinessReport:
        """The report under ``report_id``, if it is this study's, this launcher's and young enough.

        Raises :class:`UnknownReport` otherwise, with one message for every
        cause: an id says nothing about a report it does not open.
        """
        with self._lock:
            for key in [k for k, v in self._issued.items() if now - v.report.at > self._max_age]:
                del self._issued[key]
            issued = self._issued.get(report_id)
        if issued is None or issued.config_hash != config_hash or issued.launcher != launcher:
            minutes = int(self._max_age.total_seconds() // 60)
            raise UnknownReport(
                "the server holds no readiness report under this id for this study and this "
                f"account, or the report is older than {minutes} minutes; make the readiness "
                "check again and launch with the new report"
            )
        return issued.report

    def __len__(self) -> int:
        with self._lock:
            return len(self._issued)


__all__ = ["CAPACITY", "REPORT_ID_PREFIX", "Issued", "IssuedReports", "LauncherId", "UnknownReport"]
