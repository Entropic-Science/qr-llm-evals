"""The box watchdog: a look from outside the backend, because a dead process reports nothing.

``python -m qr_llm_evals.notify watch`` is run by a systemd timer every two
minutes (``infra/qr-llm-evals-watch.timer``). One pass looks at:

* the harness: ``GET /api/health`` on its own port;
* the engine: ``GET /health``;
* the entropy server, as the engine sees it: ``GET /health/entropy`` (the
  harness never calls the entropy server itself);
* the systemd units named in the settings: a unit that failed, or a service
  that should be running and is not;
* the free space on the disk of the data folder.

A check that fails in two passes in a row is an incident. The operator gets
**one** mail when an incident begins and one when it is over; the state file
remembers what was reported, so nothing is repeated. A mail that cannot be
sent leaves the state as it was, and the next pass tries again.

The watchdog only reads and reports. It restarts nothing, resumes nothing
and deletes nothing.
"""

from __future__ import annotations

import json
import logging
import shutil
import socket
import subprocess  # nosec B404 - one fixed systemctl call, see systemctl_show
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from qr_llm_evals.cards.result_checks import DISK_MIN_FREE_GIB
from qr_llm_evals.config import Settings
from qr_llm_evals.notify.mail import Mail, Mailer, MailError
from qr_llm_evals.notify.messages import box_notice

log = logging.getLogger("qr_llm_evals.notify.watch")

STATE_VERSION = 1
#: Seconds one HTTP check may take.
HTTP_TIMEOUT_S = 5.0
#: Passes in a row a check must fail before it is reported.
FAILS_BEFORE_REPORT = 2
#: The box warning comes while a run can still go on: twice what stops a run.
DISK_WARN_GIB = 2 * DISK_MIN_FREE_GIB
#: States of a long-running unit that are not a problem.
UNIT_STATES_OK: frozenset[str] = frozenset({"active", "activating", "reloading"})

#: ``(unit) -> {"Type": ..., "ActiveState": ..., "LoadState": ...}``, or None when it cannot be asked.
UnitReader = Callable[[str], Mapping[str, str] | None]
#: ``(path) -> free bytes``.
DiskReader = Callable[[str], int]


def systemctl_show(unit: str) -> Mapping[str, str] | None:
    """``systemctl show`` of one unit, or None on a machine without systemd."""
    exe = shutil.which("systemctl")
    if exe is None:
        return None
    try:
        # Fixed arguments, no shell; the unit name comes from the settings.
        done = subprocess.run(  # noqa: S603  # nosec B603
            [exe, "show", "--property=Type,ActiveState,LoadState", "--", unit],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    pairs = (line.split("=", 1) for line in done.stdout.splitlines() if "=" in line)
    return {key.strip(): value.strip() for key, value in pairs}


def _free_bytes(path: str) -> int:
    return shutil.disk_usage(path).free


@dataclass(slots=True)
class Watch:
    """One pass of the box watchdog over a machine described by ``settings``."""

    settings: Settings
    transport: httpx.BaseTransport | None = None
    units: UnitReader = systemctl_show
    disk: DiskReader = _free_bytes

    def _get(self, url: str) -> tuple[Any | None, str | None]:
        """``(body, None)`` of a good answer, ``(None, what went wrong)`` otherwise."""
        try:
            with httpx.Client(timeout=HTTP_TIMEOUT_S, transport=self.transport) as client:
                resp = client.get(url)
        except httpx.HTTPError as err:
            return None, type(err).__name__
        if resp.status_code >= 400:
            return None, f"HTTP {resp.status_code}"
        try:
            return resp.json(), None
        except ValueError:
            return {}, None

    def problems(self) -> dict[str, str]:
        """Every check that fails now, by name, with what it found."""
        found: dict[str, str] = {}
        s = self.settings
        # A harness bound to every interface is asked on loopback; nothing is bound here.
        wildcard = ("0.0.0.0", "::")  # noqa: S104  # nosec B104
        host = "127.0.0.1" if s.bind_host in wildcard else s.bind_host
        _, error = self._get(f"http://{host}:{s.bind_port}/api/health")
        if error is not None:
            found["harness"] = f"GET /api/health gave no good answer ({error})"
        _, error = self._get(s.vllm_origin + "/health")
        if error is not None:
            found["engine"] = f"GET /health of the engine gave no good answer ({error})"
        else:
            # Asked only of an engine that answers: one outage is one problem.
            body, error = self._get(s.vllm_origin + "/health/entropy")
            sampler = body.get("sampler") if isinstance(body, dict) else None
            degraded = isinstance(body, dict) and bool(
                body.get("currently_degraded")
                or (isinstance(sampler, dict) and sampler.get("currently_degraded"))
            )
            if degraded:
                found["entropy"] = "the engine reports the entropy server degraded"
        for unit in s.watch_units:
            state = self.units(unit)
            if state is None:
                continue  # no systemd here, or the unit cannot be asked
            active = state.get("ActiveState", "")
            if state.get("LoadState") == "not-found":
                found[unit] = "the unit is not installed"
            elif active == "failed":
                found[unit] = "the unit failed"
            elif state.get("Type") != "oneshot" and active not in UNIT_STATES_OK:
                found[unit] = f"the unit is {active or 'in an unknown state'}"
        try:
            free_gib = self.disk(s.data_dir) // 2**30
        except OSError as err:
            found["disk"] = f"the data folder cannot be read ({type(err).__name__})"
        else:
            if free_gib < DISK_WARN_GIB:
                found["disk"] = (
                    f"{free_gib} GiB free on the disk of the data folder; a run stops "
                    f"below {DISK_MIN_FREE_GIB} GiB"
                )
        return found


@dataclass(slots=True)
class WatchState:
    """What the watchdog remembers between passes."""

    #: Checks that failed in the last passes and are not reported yet, with how often.
    pending: dict[str, int] = field(default_factory=dict)
    #: Reported incidents that are still open: name to what was found.
    reported: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> WatchState:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        if not isinstance(raw, dict) or raw.get("version") != STATE_VERSION:
            return cls()
        pending = raw.get("pending")
        reported = raw.get("reported")
        return cls(
            pending={str(k): int(v) for k, v in pending.items()}
            if isinstance(pending, dict)
            else {},
            reported={str(k): str(v) for k, v in reported.items()}
            if isinstance(reported, dict)
            else {},
        )

    def save(self, path: Path, at: datetime) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        body = {
            "version": STATE_VERSION,
            "at": at.isoformat(),
            "pending": self.pending,
            "reported": self.reported,
        }
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)


@dataclass(frozen=True, slots=True)
class PassResult:
    problems: dict[str, str]
    new: tuple[str, ...]
    recovered: tuple[str, ...]
    #: A mail went out, mail is off (``None``), or the mail failed (``False``).
    mailed: bool | None


def run_pass(
    watch: Watch,
    mailer: Mailer,
    state_file: Path,
    *,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    host: str | None = None,
) -> PassResult:
    """One pass: look, compare with the last pass, mail what changed, remember."""
    state = WatchState.load(state_file)
    problems = watch.problems()
    pending = {name: state.pending.get(name, 0) + 1 for name in problems}
    new = {
        name: detail
        for name, detail in problems.items()
        if name not in state.reported and pending[name] >= FAILS_BEFORE_REPORT
    }
    recovered = tuple(name for name in state.reported if name not in problems)
    still = {name: detail for name, detail in problems.items() if name in state.reported}
    for name, detail in problems.items():
        log.warning("watch: %s: %s", name, detail, extra={"event": "watch.problem"})

    mailed: bool | None = None
    admin = watch.settings.admin_email
    if (new or recovered) and mailer.enabled and admin is not None:
        notice = box_notice(host or socket.gethostname(), new=new, still=still, recovered=recovered)
        try:
            mailer.send(Mail((admin,), notice.subject, notice.body))
            mailed = True
        except MailError as err:
            mailed = False
            log.error("watch: notice not sent (%s)", err, extra={"event": "watch.mail_failed"})
    if mailed is False:
        # Nothing counts as reported: the next pass finds the same change and tries again.
        state.pending = {name: n for name, n in pending.items() if name not in state.reported}
    else:
        state.reported = {**still, **new}
        state.pending = {name: n for name, n in pending.items() if name not in state.reported}
    state.save(state_file, clock())
    return PassResult(problems, tuple(new), recovered, mailed)


__all__ = [
    "DISK_WARN_GIB",
    "FAILS_BEFORE_REPORT",
    "STATE_VERSION",
    "PassResult",
    "Watch",
    "WatchState",
    "run_pass",
    "systemctl_show",
]
