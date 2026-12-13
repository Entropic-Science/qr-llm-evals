"""The box watchdog: one pass from outside the backend (audit R-08, the second layer).

A dead backend reports nothing, so a timer runs
``python -m qr_llm_evals.notify watch``. These tests give one pass a fake
network, fake units and a fake disk, and read the mails and the state file.
"""

from __future__ import annotations

import configparser
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.config import DEFAULT_WATCH_UNITS, load_settings
from qr_llm_evals.notify import Mail, MailError
from qr_llm_evals.notify.__main__ import main, watch_once
from qr_llm_evals.notify.watch import DISK_WARN_GIB, Watch, WatchState, run_pass

ROOT = Path(__file__).resolve().parents[2]
ADMIN = "admin@example.org"
NOW = datetime(2026, 12, 12, 9, 0, tzinfo=UTC)
GIB = 2**30


class Box:
    """A machine as the watchdog sees it. Everything is in order until a test says otherwise."""

    def __init__(self, tmp_path: Path) -> None:
        self.settings = load_settings(
            {
                "QR_EVALS_MAIL_ENABLED": "1",
                "QR_EVALS_SMTP_HOST": "smtp.example.org",
                "QR_EVALS_MAIL_FROM": "harness@example.org",
                "QR_EVALS_ADMIN_EMAIL": ADMIN,
                "QR_EVALS_DATA_DIR": str(tmp_path / "data"),
                "QR_EVALS_VLLM_ORIGIN": "http://engine:8000",
                "QR_EVALS_WATCH_STATE_FILE": str(tmp_path / "watch" / "state.json"),
            }
        )
        self.state_file = Path(self.settings.watch_state_file)
        self.harness: int | type[Exception] = 200
        self.engine: int | type[Exception] = 200
        self.entropy: dict[str, Any] = {"rpc_ok": True, "sampler": {"currently_degraded": False}}
        self.units: dict[str, dict[str, str]] = {
            unit: {"Type": "simple", "ActiveState": "active", "LoadState": "loaded"}
            for unit in DEFAULT_WATCH_UNITS
        }
        self.units["qr-llm-evals-backup.service"] = {
            "Type": "oneshot",
            "ActiveState": "inactive",
            "LoadState": "loaded",
        }
        self.free = 200 * GIB
        self.sent: list[Mail] = []
        self.mail_fails = False
        self.enabled = True

    # the mailer
    def send(self, mail: Mail) -> None:
        if self.mail_fails:
            raise MailError("connect: ConnectionRefusedError")
        self.sent.append(mail)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "engine":
            if request.url.path == "/health/entropy":
                return httpx.Response(200, json=self.entropy)
            answer = self.engine
        else:
            assert (request.url.host, request.url.port) == ("127.0.0.1", 8830)
            assert request.url.path == "/api/health"
            answer = self.harness
        if isinstance(answer, int):
            return httpx.Response(answer, json={"status": "ok"})
        raise answer("refused", request=request)

    def _unit(self, unit: str) -> Mapping[str, str] | None:
        return self.units.get(unit)

    def look(self) -> Any:
        watch = Watch(
            self.settings,
            transport=httpx.MockTransport(self._handle),
            units=self._unit,
            disk=lambda path: self.free,
        )
        return run_pass(watch, self, self.state_file, clock=lambda: NOW, host="box")


@pytest.fixture
def box(tmp_path: Path) -> Box:
    return Box(tmp_path)


def test_a_box_in_order_sends_nothing_and_writes_its_state(box: Box) -> None:
    result = box.look()
    assert result.problems == {} and result.mailed is None and box.sent == []
    state = json.loads(box.state_file.read_text(encoding="utf-8"))
    assert state == {"version": 1, "at": NOW.isoformat(), "pending": {}, "reported": {}}


def test_an_incident_is_mailed_once_at_the_second_failing_pass_and_once_when_over(
    box: Box,
) -> None:
    box.harness = httpx.ConnectError
    first = box.look()
    assert "harness" in first.problems and first.new == () and box.sent == []  # one blip is not one
    second = box.look()
    assert second.new == ("harness",) and second.mailed is True and len(box.sent) == 1
    began = box.sent[0]
    assert began.to == (ADMIN,) and began.subject == "[qr-llm-evals] box: harness not in order"
    assert "GET /api/health gave no good answer (ConnectError)" in began.body
    for _ in range(3):  # the incident goes on: nothing is repeated
        assert box.look().mailed is None
    assert len(box.sent) == 1
    box.harness = 200
    over = box.look()
    assert over.recovered == ("harness",) and len(box.sent) == 2
    assert box.sent[1].subject == "[qr-llm-evals] box: harness in order again"
    assert box.look().mailed is None and len(box.sent) == 2
    assert WatchState.load(box.state_file).reported == {}


def test_a_blip_that_is_over_at_the_next_pass_is_never_mailed(box: Box) -> None:
    box.engine = 503
    assert "engine" in box.look().problems
    box.engine = 200
    assert box.look().problems == {}
    box.engine = 503
    assert box.look().new == ()  # the count started again
    assert box.sent == []


def test_a_mail_that_cannot_be_sent_is_tried_again_at_the_next_pass(box: Box) -> None:
    box.free = 1 * GIB
    box.look()
    box.mail_fails = True
    failed = box.look()
    assert failed.mailed is False and failed.new == ("disk",) and box.sent == []
    assert WatchState.load(box.state_file).reported == {}  # nothing counts as reported
    box.mail_fails = False
    assert box.look().mailed is True and len(box.sent) == 1
    # The same for the notice that says it is over.
    box.free = 200 * GIB
    box.mail_fails = True
    assert box.look().mailed is False
    box.mail_fails = False
    assert box.look().recovered == ("disk",) and len(box.sent) == 2


def test_a_second_problem_during_an_incident_is_mailed_with_the_first_as_still_open(
    box: Box,
) -> None:
    box.engine = httpx.ConnectTimeout
    box.look(), box.look()
    box.units["qbert0g.service"]["ActiveState"] = "failed"
    box.look(), box.look()
    assert len(box.sent) == 2
    assert box.sent[1].subject == "[qr-llm-evals] box: qbert0g.service not in order"
    assert "Still a problem:\n- engine:" in box.sent[1].body


def test_what_each_check_reports(box: Box) -> None:
    box.harness = 502
    box.entropy = {"rpc_ok": False, "sampler": {"currently_degraded": True}}
    box.units["qr-sampler-vllm.service"]["ActiveState"] = "inactive"
    box.units["qr-llm-evals-backup.service"]["ActiveState"] = "failed"
    box.units["qbert0g.service"] = {"LoadState": "not-found", "ActiveState": "inactive"}
    box.free = (DISK_WARN_GIB - 1) * GIB
    problems = box.look().problems
    assert problems == {
        "harness": "GET /api/health gave no good answer (HTTP 502)",
        "entropy": "the engine reports the entropy server degraded",
        "qr-sampler-vllm.service": "the unit is inactive",
        "qbert0g.service": "the unit is not installed",
        "qr-llm-evals-backup.service": "the unit failed",
        "disk": (
            f"{DISK_WARN_GIB - 1} GiB free on the disk of the data folder; a run stops "
            f"below {rc.DISK_MIN_FREE_GIB} GiB"
        ),
    }


def test_what_is_not_a_problem(box: Box) -> None:
    # A timer's service that is waiting for its next run, a unit that is starting,
    # a machine without systemd, an engine that has not drawn yet.
    box.units["qr-llm-evals.service"]["ActiveState"] = "activating"
    del box.units["qbert0g.service"]
    box.entropy = {"rpc_ok": None, "sampler": None, "summary": "no entropy status yet"}
    box.free = DISK_WARN_GIB * GIB
    assert box.look().problems == {}


def test_an_engine_that_is_down_is_one_problem_not_two(box: Box) -> None:
    box.engine = httpx.ConnectError
    box.entropy = {"sampler": {"currently_degraded": True}}
    assert set(box.look().problems) == {"engine"}


def test_with_mail_off_the_pass_still_looks_and_remembers(box: Box) -> None:
    box.enabled = False
    box.engine = 500
    box.look()
    result = box.look()
    assert result.new == ("engine",) and result.mailed is None and box.sent == []
    assert "engine" in WatchState.load(box.state_file).reported


def test_a_broken_state_file_is_started_again(box: Box) -> None:
    box.state_file.parent.mkdir(parents=True)
    box.state_file.write_text("{not json", encoding="utf-8")
    assert box.look().problems == {}
    assert WatchState.load(box.state_file) == WatchState()


def test_the_command_runs_one_pass_and_ends_with_zero(
    box: Box, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``watch`` ends with 0 whatever it finds: a problem is not a failure of its own unit."""
    refuse = httpx.MockTransport(lambda request: httpx.Response(503))
    # The units and the disk are the box's, so the pass reads nothing of this machine.
    monkeypatch.setattr(
        "qr_llm_evals.notify.__main__.Watch",
        lambda s: Watch(s, transport=refuse, units=box._unit, disk=lambda path: box.free),
    )
    assert watch_once(box.settings, box, box.state_file) == 0
    out = capsys.readouterr().out
    assert "harness: GET /api/health gave no good answer (HTTP 503)" in out
    monkeypatch.setattr("qr_llm_evals.notify.__main__.load_settings", lambda: box.settings)
    assert main(["watch", "--state", str(box.state_file)]) == 0
    with pytest.raises(SystemExit):
        main(["nonsense"])


# ── the units and the deploy script ───────────────────────────────────────────


def _unit(name: str) -> configparser.ConfigParser:
    unit = configparser.ConfigParser(interpolation=None, strict=False)
    unit.optionxform = str  # type: ignore[assignment,method-assign]
    unit.read_string((ROOT / "infra" / name).read_text(encoding="utf-8"))
    return unit


def test_the_watch_unit_runs_one_pass_as_the_service_user_and_can_change_nothing() -> None:
    service = _unit("qr-llm-evals-watch.service")["Service"]
    assert service["Type"] == "oneshot"
    assert service["User"] == service["Group"] == "qr-llm-evals"
    assert service["ExecStart"].endswith(" -m qr_llm_evals.notify watch")
    assert service["StateDirectory"] == "qr-llm-evals-watch"
    assert service["ProtectSystem"] == "strict" and service["NoNewPrivileges"] == "true"
    assert service["CapabilityBoundingSet"] == ""
    text = (ROOT / "infra" / "qr-llm-evals-watch.service").read_text(encoding="utf-8")
    assert "EnvironmentFile=/etc/qr-llm-evals/qr-llm-evals.env" in text
    # Its default state file is inside its own state directory.
    default = load_settings({}).watch_state_file
    assert default.startswith("/var/lib/qr-llm-evals-watch/")
    timer = _unit("qr-llm-evals-watch.timer")
    assert timer["Timer"]["OnUnitActiveSec"] == "2min"
    assert timer["Install"]["WantedBy"] == "timers.target"


def test_deploy_installs_the_watch_units_as_links_through_the_release() -> None:
    deploy = (ROOT / "scripts" / "deploy.sh").read_text(encoding="utf-8")
    assert "qr-llm-evals-watch.service qr-llm-evals-watch.timer" in deploy
    assert 'ln -s -- "$ROOT/current/infra/$watch_unit"' in deploy
    assert "systemctl enable --now qr-llm-evals-watch.timer" in deploy
    assert deploy.index("activate ") < deploy.index("qr-llm-evals-watch.timer")
