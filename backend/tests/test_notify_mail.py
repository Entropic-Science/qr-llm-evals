"""The mail transport, the outbox and the texts of the notices (audit R-08).

Every test uses a fake SMTP connection: nothing here opens a socket. The
password of the relay is the thing these tests guard most: it is read from
its file when a mail is sent and may appear in no attribute, error, log
line or delivery record (AGENTS.md invariant 3).
"""

from __future__ import annotations

import logging
import os
import smtplib
import ssl
import time
from datetime import UTC, datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import pytest

from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.config import load_settings
from qr_llm_evals.notify import Mail, MailError, NullMailer, Outbox, SmtpMailer, build_mailer
from qr_llm_evals.notify import mail as mail_module
from qr_llm_evals.notify.__main__ import send_test
from qr_llm_evals.notify.mail import read_password, valid_address
from qr_llm_evals.notify.messages import (
    RunFacts,
    box_notice,
    complete_notice,
    failed_notice,
    halt_notice,
    needs_keys_notice,
    orphaned_notice,
    quota_notice,
    trial_notice,
)

PASSWORD = "re_SMTP-key-9f8e7d6c5b4a"
ADMIN = "admin@example.org"
NOW = datetime(2026, 12, 12, 9, 0, tzinfo=UTC)


class FakeSmtp:
    """Stands in for ``smtplib.SMTP`` after the connection is open and encrypted."""

    def __init__(self, *, fail_at: str | None = None, refuse: dict[str, Any] | None = None) -> None:
        self.fail_at = fail_at
        self.refuse = refuse or {}
        self.calls: list[tuple[str, Any]] = []
        self.sent: list[tuple[EmailMessage, str, list[str]]] = []

    def login(self, user: str, password: str) -> None:
        self.calls.append(("login", (user, password)))
        if self.fail_at == "login":
            # A real server may answer with text that names the login.
            raise smtplib.SMTPAuthenticationError(
                535, f"bad credentials for {user}:{password}".encode()
            )

    def send_message(self, message: EmailMessage, sender: str, to: list[str]) -> dict[str, Any]:
        self.calls.append(("send", to))
        if self.fail_at == "send":
            raise smtplib.SMTPServerDisconnected("connection lost")
        self.sent.append((message, sender, list(to)))
        return self.refuse

    def quit(self) -> None:
        self.calls.append(("quit", None))

    def close(self) -> None:
        self.calls.append(("close", None))


def mailer(tmp_path: Path, smtp: FakeSmtp, **over: Any) -> tuple[SmtpMailer, list[tuple[str, int]]]:
    secret = tmp_path / "smtp-password"
    secret.write_text(PASSWORD + "\n", encoding="utf-8")
    if os.name == "posix":
        secret.chmod(0o640)
    opened: list[tuple[str, int]] = []

    def connect(host: str, port: int, timeout: float, context: ssl.SSLContext) -> FakeSmtp:
        opened.append((host, port))
        if smtp.fail_at == "connect":
            raise ConnectionRefusedError("refused")
        return smtp

    options: dict[str, Any] = {"user": "resend", "password_file": str(secret), "connect": connect}
    options.update(over)
    return SmtpMailer("smtp.example.org", 587, "harness@example.org", **options), opened


def mail_settings(tmp_path: Path, **over: str) -> Any:
    env = {
        "QR_EVALS_MAIL_ENABLED": "1",
        "QR_EVALS_SMTP_HOST": "smtp.example.org",
        "QR_EVALS_SMTP_USER": "resend",
        "QR_EVALS_SMTP_PASSWORD_FILE": str(tmp_path / "smtp-password"),
        "QR_EVALS_MAIL_FROM": "harness@example.org",
        "QR_EVALS_ADMIN_EMAIL": ADMIN,
        "QR_EVALS_DATA_DIR": str(tmp_path / "data"),
    }
    env.update(over)
    return load_settings(env)


# ── the transport ─────────────────────────────────────────────────────────────


def test_a_mail_is_sent_with_the_password_read_from_its_file(tmp_path: Path) -> None:
    smtp = FakeSmtp()
    sender, opened = mailer(tmp_path, smtp)
    sender.send(Mail((ADMIN, "user@example.org"), "Run stopped", "The body.\n"))
    assert opened == [("smtp.example.org", 587)]
    assert [name for name, _ in smtp.calls] == ["login", "send", "quit"]
    assert smtp.calls[0][1] == ("resend", PASSWORD)
    message, envelope_from, to = smtp.sent[0]
    assert envelope_from == "harness@example.org" and to == [ADMIN, "user@example.org"]
    assert message["Subject"] == "Run stopped" and message["From"] == "harness@example.org"
    assert message["Auto-Submitted"] == "auto-generated"
    assert message.get_content() == "The body.\n"


def test_the_mailer_holds_the_path_of_the_password_and_never_the_password(tmp_path: Path) -> None:
    smtp = FakeSmtp()
    sender, _ = mailer(tmp_path, smtp)
    sender.send(Mail((ADMIN,), "s", "b"))
    held = {name: getattr(sender, name) for name in vars(sender)}
    assert PASSWORD not in repr(held) and PASSWORD not in repr(sender)
    # A rotated key is used by the next mail without a restart.
    Path(sender.password_file or "").write_text("rotated-key\n", encoding="utf-8")
    sender.send(Mail((ADMIN,), "s", "b"))
    assert smtp.calls[-3][1] == ("resend", "rotated-key")


@pytest.mark.parametrize(
    ("fail_at", "said"),
    [
        ("connect", "connect: ConnectionRefusedError"),
        ("login", "login: SMTPAuthenticationError 535"),
        ("send", "send: SMTPServerDisconnected"),
    ],
)
def test_a_failure_names_the_step_and_the_class_and_nothing_from_outside(
    tmp_path: Path, fail_at: str, said: str
) -> None:
    sender, _ = mailer(tmp_path, FakeSmtp(fail_at=fail_at))
    with pytest.raises(MailError) as caught:
        sender.send(Mail((ADMIN,), "s", "b"))
    assert str(caught.value) == said
    # The server's own words, which here quote the login, are not chained either.
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert PASSWORD not in repr(caught.value)


def test_a_missing_or_empty_password_file_is_a_mail_error(tmp_path: Path) -> None:
    sender, opened = mailer(tmp_path, FakeSmtp(), password_file=str(tmp_path / "nowhere"))
    with pytest.raises(MailError, match="password file: FileNotFoundError"):
        sender.send(Mail((ADMIN,), "s", "b"))
    assert opened == []  # no connection is opened without the password
    empty = tmp_path / "empty"
    empty.write_text("\n", encoding="utf-8")
    if os.name == "posix":
        empty.chmod(0o640)  # the mode is checked first; this test is about the content
    with pytest.raises(ValueError, match="empty"):
        read_password(empty)
    # Through the mailer it is a mail error like any other, and nothing is opened.
    sender, opened = mailer(tmp_path, FakeSmtp(), password_file=str(empty))
    with pytest.raises(MailError, match="password file: ValueError"):
        sender.send(Mail((ADMIN,), "s", "b"))
    assert opened == []


@pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
def test_a_password_file_every_user_can_read_is_refused(tmp_path: Path) -> None:
    secret = tmp_path / "open"
    secret.write_text(PASSWORD, encoding="utf-8")
    secret.chmod(0o644)
    with pytest.raises(PermissionError):
        read_password(secret)
    secret.chmod(0o640)
    assert read_password(secret) == PASSWORD


def test_a_recipient_the_relay_refuses_is_a_failure(tmp_path: Path) -> None:
    sender, _ = mailer(tmp_path, FakeSmtp(refuse={ADMIN: (550, b"no such user")}))
    with pytest.raises(MailError, match="send: SMTPRecipientsRefused"):
        sender.send(Mail((ADMIN,), "s", "b"))


def test_a_subject_is_one_line_and_a_bad_address_is_left_out(tmp_path: Path) -> None:
    smtp = FakeSmtp()
    sender, _ = mailer(tmp_path, smtp)
    sender.send(Mail((ADMIN, "not an address", "a@b"), "Run x\r\nBcc: evil@example.org", "b"))
    message, _, to = smtp.sent[0]
    assert to == [ADMIN]
    assert message["Subject"] == "Run x Bcc: evil@example.org" and message["Bcc"] is None
    with pytest.raises(MailError, match="recipients"):
        sender.send(Mail(("nobody",), "s", "b"))


@pytest.mark.parametrize(
    ("address", "ok"),
    [
        ("jachym@entropic.science", True),
        ("a.b+c@sub.example.org", True),
        ("no-at.example.org", False),
        ("a@b", False),
        ("a@b.c, d@e.f", False),
        ("Name <a@b.c>", False),
        ("a@b.c\nBcc: x@y.z", False),
        ("a" * 251 + "@b.c", False),
    ],
)
def test_valid_address(address: str, ok: bool) -> None:
    assert valid_address(address) is ok


def test_without_starttls_nothing_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Port 587: a server that does not offer STARTTLS gets no login and no notice."""
    closed: list[bool] = []

    class Plain:
        def __init__(self, host: str, port: int, timeout: float) -> None:
            pass

        def starttls(self, context: ssl.SSLContext) -> None:
            raise smtplib.SMTPNotSupportedError("STARTTLS extension not supported by server.")

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(mail_module.smtplib, "SMTP", Plain)
    with pytest.raises(smtplib.SMTPNotSupportedError):
        mail_module._connect("smtp.example.org", 587, 1.0, ssl.create_default_context())
    assert closed == [True]


# ── the settings ──────────────────────────────────────────────────────────────


def test_mail_is_off_by_default_and_then_nothing_is_sent(tmp_path: Path) -> None:
    settings = load_settings({"QR_EVALS_DATA_DIR": str(tmp_path)})
    assert settings.mail_enabled is False
    built = build_mailer(settings)
    assert isinstance(built, NullMailer) and built.enabled is False
    outbox = Outbox(built, threaded=False)
    assert outbox.submit(Mail((ADMIN,), "s", "b"), key="k", kind="halt") is False
    assert outbox.deliveries() == []
    assert send_test(settings, built) == 2


@pytest.mark.parametrize(
    "missing", ["QR_EVALS_SMTP_HOST", "QR_EVALS_MAIL_FROM", "QR_EVALS_ADMIN_EMAIL"]
)
def test_mail_switched_on_with_half_a_configuration_fails_at_boot(
    tmp_path: Path, missing: str
) -> None:
    with pytest.raises(SystemExit, match=missing):
        mail_settings(tmp_path, **{missing: ""})
    with pytest.raises(SystemExit, match="QR_EVALS_SMTP_PASSWORD_FILE"):
        mail_settings(tmp_path, QR_EVALS_SMTP_PASSWORD_FILE="")


def test_the_settings_hold_no_password(tmp_path: Path) -> None:
    settings = mail_settings(tmp_path)
    (tmp_path / "smtp-password").write_text(PASSWORD, encoding="utf-8")
    assert PASSWORD not in settings.model_dump_json()
    assert isinstance(build_mailer(settings), SmtpMailer)


def test_the_test_command_sends_one_mail_to_the_operator(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = mail_settings(tmp_path)
    smtp = FakeSmtp()
    sender, _ = mailer(tmp_path, smtp)
    assert send_test(settings, sender, ["second@example.org"]) == 0
    assert smtp.sent[0][2] == [ADMIN, "second@example.org"]
    assert "sent to" in capsys.readouterr().out
    assert send_test(settings, sender, ["nonsense"]) == 1
    failing, _ = mailer(tmp_path, FakeSmtp(fail_at="login"))
    assert send_test(settings, failing) == 1
    out = capsys.readouterr().out
    assert "not sent: login: SMTPAuthenticationError 535" in out and PASSWORD not in out


# ── the outbox ────────────────────────────────────────────────────────────────


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Flaky:
    """A mailer that fails its first ``failures`` sends."""

    enabled = True

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.attempts = 0
        self.sent: list[Mail] = []

    def send(self, mail: Mail) -> None:
        self.attempts += 1
        if self.attempts <= self.failures:
            raise MailError("connect: ConnectionRefusedError")
        self.sent.append(mail)


def outbox(mailer_: Any, clock: Clock) -> Outbox:
    return Outbox(
        mailer_, retry_after_s=(30.0, 120.0), monotonic=clock, clock=lambda: NOW, threaded=False
    )


def test_a_failed_mail_is_tried_again_after_each_wait_and_then_sent(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock, flaky = Clock(), Flaky(failures=2)
    box = outbox(flaky, clock)
    assert box.submit(Mail((ADMIN,), "s", "b"), key="run1:halt:t", kind="halt", run_id="run1")
    with caplog.at_level(logging.WARNING, logger="qr_llm_evals.notify"):
        assert box.pump() == 30.0  # failed once; the next attempt is 30 s away
        assert flaky.attempts == 1 and box.deliveries("run1")[0].state == "queued"
        clock.now = 29.0
        assert box.pump() == 1.0 and flaky.attempts == 1  # not due yet
        clock.now = 30.0
        assert box.pump() == 120.0 and flaky.attempts == 2
        clock.now = 150.0
        assert box.pump() is None
    delivery = box.deliveries("run1")[0]
    assert (delivery.state, delivery.attempts, delivery.error) == ("sent", 3, None)
    assert delivery.sent_at == NOW and delivery.recipients == 1 and len(flaky.sent) == 1
    assert "connect: ConnectionRefusedError" in caplog.text


def test_a_mail_is_given_up_after_the_last_wait_and_says_so() -> None:
    clock, flaky = Clock(), Flaky(failures=99)
    box = outbox(flaky, clock)
    box.submit(Mail((ADMIN,), "s", "b"), key="k", kind="halt", run_id="run1")
    for now in (0.0, 30.0, 150.0, 9999.0):
        clock.now = now
        box.pump()
    delivery = box.deliveries("run1")[0]
    assert (delivery.state, delivery.attempts) == ("failed", 3)
    assert delivery.error == "connect: ConnectionRefusedError" and delivery.sent_at is None
    assert flaky.attempts == 3  # the first attempt and one after each wait


def test_one_notice_per_key_and_submit_never_raises() -> None:
    class Broken:
        enabled = True

        def send(self, mail: Mail) -> None:
            raise RuntimeError("not a MailError")

    clock = Clock()
    box = outbox(Broken(), clock)
    assert box.submit(Mail((ADMIN,), "s", "b"), key="k", kind="halt", run_id="run1") is True
    assert box.submit(Mail((ADMIN,), "s", "b"), key="k", kind="halt", run_id="run1") is False
    assert box.submit(Mail((), "s", "b"), key="nobody", kind="halt") is False
    box.pump()  # a mailer that raises something else does not end the outbox
    assert box.deliveries("run1")[0].error == "send: RuntimeError"
    assert box.deliveries("other") == []


def test_the_outbox_thread_sends_and_stops() -> None:
    flaky = Flaky(failures=0)
    box = Outbox(flaky)
    box.submit(Mail((ADMIN,), "s", "b"), key="k", kind="complete", run_id="run1")
    deadline = time.monotonic() + 5
    while not flaky.sent and time.monotonic() < deadline:
        time.sleep(0.01)
    box.close()
    assert len(flaky.sent) == 1 and box.deliveries("run1")[0].state == "sent"
    assert box.submit(Mail((ADMIN,), "s", "b"), key="later", kind="halt") is False


# ── the texts ─────────────────────────────────────────────────────────────────

RUN = RunFacts(
    run_id="run_abc", study_id="s_1", done=12, total=40, link="https://evals.example/runs/run_abc"
)


def test_a_halt_notice_says_what_stopped_the_run_and_how_to_resume() -> None:
    breaker = rc.Breaker(server_arms=["qrng"])
    trip = breaker.watch_engine(rc.ENGINE_UNREACHABLE_S + 15, "HTTP 503")
    assert trip is not None
    halt = {**trip.halt_fields(), "at": NOW.isoformat()}
    notice = halt_notice(RUN, halt)
    spec = rc.STOP_RULES["engine_unreachable"]
    assert notice.subject == f"[qr-llm-evals] Run run_abc stopped: {spec.label}"
    for part in (
        trip.sentence,
        spec.recovery,
        RUN.link,
        "s_1",
        "(engine_unreachable)",
        f"seconds: {rc.ENGINE_UNREACHABLE_S + 15}",
        "HTTP 503: 1",
        "12 of 40 samples",
        "press Resume",
        "does not go on by itself",
        NOW.isoformat(),
    ):
        assert part in notice.body, part


def test_a_halt_notice_names_the_arm_and_the_samples_of_a_result_check() -> None:
    halt = {
        "rule": "generation_errors",
        "scope": "arm",
        "scope_id": "qrng",
        "phase": "generation",
        "at": NOW.isoformat(),
        "sentence": "8 generations in a row on arm qrng ended in an error.",
        "recovery": rc.STOP_RULES["generation_errors"].recovery,
        "counts": {"in_a_row": 8},
        "causes": {"HTTP 500": 8},
        "sample_refs": ["qrng/c/p1/0", "qrng/c/p2/0"],
    }
    body = halt_notice(RUN, halt).body
    assert "Where: generation, arm qrng" in body
    assert "Samples: qrng/c/p1/0, qrng/c/p2/0" in body and "in_a_row: 8" in body


def test_every_notice_names_the_run_its_page_and_what_to_do() -> None:
    notices = {
        "complete": complete_notice(RUN),
        "needs a key": needs_keys_notice(RUN),
        "interrupted by a restart": orphaned_notice(RUN, needs_keys=True),
        "token quota": quota_notice(RUN, used=100, limit=100),
        "ended on an error": failed_notice(RUN, "KeyError"),
    }
    for subject, notice in notices.items():
        assert subject in notice.subject and "run_abc" in notice.subject
        assert RUN.link in notice.body and "\n\n" in notice.body
        assert "\n" not in notice.subject
    assert "enter the run's keys again" in orphaned_notice(RUN, needs_keys=True).body
    assert "keys" not in orphaned_notice(RUN, needs_keys=False).body.split("To go on:")[1]
    assert "Error class: KeyError" in notices["ended on an error"].body
    assert (
        "no sample is recorded yet"
        in complete_notice(RunFacts("r", "s", 0, 0, "https://x/runs/r")).body
    )
    assert "qr_llm_evals.notify test" in trial_notice("qr-server").body


def test_the_box_notice_lists_what_is_new_what_is_over_and_what_is_still_open() -> None:
    began = box_notice("box", new={"engine": "no answer"}, still={"disk": "low"}, recovered=())
    assert began.subject == "[qr-llm-evals] box: engine not in order"
    assert "- engine: no answer" in began.body and "Still a problem:\n- disk: low" in began.body
    assert "Nothing is restarted, resumed or deleted" in began.body
    over = box_notice("box", new={}, still={}, recovered=("engine",))
    assert over.subject == "[qr-llm-evals] box: engine in order again"
    assert "In order again:\n- engine" in over.body and "New problems" not in over.body
