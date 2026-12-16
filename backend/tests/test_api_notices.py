"""Who is mailed about a run, and that a mail can never hold a run up (audit R-08).

A fake mailer stands in for the relay. The runs are real: an orchestrator on
the stub engine behind the app's own factory, so the notices come from the
events a run really emits.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

import run_check_helpers as h
from qr_llm_evals.accounts import Accounts, InvalidEmail
from qr_llm_evals.api import create_app
from qr_llm_evals.api.app import default_orchestrator_factory
from qr_llm_evals.api.notices import Notices
from qr_llm_evals.api.registry import LiveRun
from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.config import Settings, load_settings
from qr_llm_evals.keys.secrets import SecretBag
from qr_llm_evals.keys.verify import FileKeyVerifier, sha256_hex
from qr_llm_evals.notify import Mail, MailError, Outbox
from qr_llm_evals.notify.messages import ApprovalFacts
from qr_llm_evals.runner.events import RunEvent
from qr_llm_evals.runner.watchdog import Watched
from qr_llm_evals.store import Run, RunStore, Store
from stub_engine import Reply, StubEngine, StubJudge

API = "/api"
ADMIN = "jachym@example.org"
OWNER_MAIL = "taran@example.org"
NOW = datetime(2026, 12, 12, 9, 0, tzinfo=UTC)
FAST_N = 2**4
KEY = "qrk_" + "notices_key_0123456789abcd"
JUDGE_KEY = "sk-ant-" + "api03-notices-judge-0123456789"
SMTP_PASSWORD = "re_" + "relay-password-0123456789"


class Relay:
    """The fake mailer: keeps what it was given, or refuses it."""

    enabled = True

    def __init__(self) -> None:
        self.sent: list[Mail] = []
        self.down = False

    def send(self, mail: Mail) -> None:
        if self.down:
            raise MailError("connect: ConnectionRefusedError")
        self.sent.append(mail)


class World:
    """An app with mail switched on, one account and one run of that account."""

    def __init__(self, tmp_path: Path, *, owner_email: str | None = OWNER_MAIL) -> None:
        keys = tmp_path / "keys.json"
        keys.write_text("[]\n", encoding="utf-8")
        (tmp_path / "smtp-password").write_text(SMTP_PASSWORD, encoding="utf-8")
        self.settings: Settings = load_settings(
            {
                "QR_EVALS_DATA_DIR": str(tmp_path / "data"),
                "QR_EVALS_KEYS_FILE": str(keys),
                "QR_EVALS_VLLM_ORIGIN": "http://stub",
                "QR_EVALS_MAIL_ENABLED": "1",
                "QR_EVALS_SMTP_HOST": "smtp.example.org",
                "QR_EVALS_SMTP_USER": "relay",
                "QR_EVALS_SMTP_PASSWORD_FILE": str(tmp_path / "smtp-password"),
                "QR_EVALS_MAIL_FROM": "harness@example.org",
                "QR_EVALS_ADMIN_EMAIL": ADMIN,
                "QR_EVALS_PUBLIC_URL": "https://evals.example.org/",
            }
        )
        self.store = Store(self.settings.data_dir)
        self.accounts = Accounts(Path(self.settings.data_dir) / "accounts.sqlite", scrypt_n=FAST_N)
        self.user = self.accounts.create_user(
            "taran",
            "correct horse battery",
            key_sha256=sha256_hex(KEY),
            key_name="taran",
            key_fingerprint="abcd1234",
        )
        if owner_email is not None:
            self.accounts.set_email(self.user.user_id, owner_email)
        self.relay = Relay()
        #: The outbox's clock, moved by hand: a real one makes the waits inexact.
        self.elapsed = 0.0
        self.outbox = Outbox(
            self.relay,
            retry_after_s=(30.0,),
            threaded=False,
            clock=lambda: NOW,
            monotonic=lambda: self.elapsed,
        )
        self.notices = Notices(self.settings, self.accounts, self.outbox, clock=lambda: NOW)
        self.config = h.study()
        self.cards = {h.CARD: h.card(judged=False)}
        self.engine = StubEngine()

    def run_store(self, run_id: str = "run1", **fields: Any) -> RunStore:
        study_dir = self.store.freeze_study(self.config, "# prereg\n")
        return self.store.create_run(
            Run.model_validate(
                {
                    "run_id": run_id,
                    "study_id": study_dir.study_id,
                    "kind": "pilot",
                    "state": "created",
                    "created_at": NOW,
                    "key_name": "taran",
                    "owner_id": self.user.user_id,
                    "host_token_hash": h.H,
                    "config_hash": h.config_hash(self.config),
                    "tier0_source": "engine_log",
                    **fields,
                }
            )
        )

    def factory(self) -> Any:
        return default_orchestrator_factory(
            self.settings,
            self.store,
            self.cards,
            repo_root=h.FIXTURES,
            transport=self.engine.transport,
            judge_transport=StubJudge().transport,
            notices=self.notices,
        )

    def app(self) -> FastAPI:
        return create_app(
            self.settings,
            store=self.store,
            accounts=self.accounts,
            verifier=FileKeyVerifier(self.settings.keys_file),
            cards=self.cards,
            orchestrator_factory=self.factory(),
            notices=self.notices,
            repo_root=h.FIXTURES,
        )

    def launch(self, rs: RunStore) -> Run:
        """Start the run the way the host's Start does and wait until its thread ends."""
        live = LiveRun(rs, SecretBag({"anthropic": JUDGE_KEY}), queue_size=2000)
        live.start(self.factory())
        live.join(30)
        assert not live.thread_alive
        return rs.read_run()

    def close(self) -> None:
        self.store.close()
        self.accounts.close()


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    found = World(tmp_path)
    yield found
    found.close()


# ── a real run ────────────────────────────────────────────────────────────────


def test_a_run_that_completes_sends_one_notice_to_the_operator_and_the_owner(
    world: World,
) -> None:
    run = world.launch(world.run_store())
    assert run.state == "complete"
    world.outbox.pump()
    (mail,) = world.relay.sent
    assert mail.to == (ADMIN, OWNER_MAIL)
    assert mail.subject == "[qr-llm-evals] Run run1 is complete"
    assert "https://evals.example.org/runs/run1" in mail.body
    assert "24 of 24 samples have a completed reply" in mail.body
    (delivery,) = world.notices.deliveries("run1")
    assert (delivery.kind, delivery.state, delivery.recipients) == ("complete", "sent", 2)


def test_a_check_that_stops_a_run_sends_one_notice_with_the_halt(world: World) -> None:
    world.engine = StubEngine(script=lambda body: Reply(status=500, error_body="UPSTREAM-TEXT"))
    run = world.launch(world.run_store())
    assert run.state == "paused"
    (halt,) = run.open_halts()
    world.outbox.pump()
    (mail,) = world.relay.sent  # one mail for the halt; none for the state `paused`
    spec = rc.STOP_RULES["generation_errors"]
    assert mail.subject == f"[qr-llm-evals] Run run1 stopped: {spec.label}"
    assert mail.to == (ADMIN, OWNER_MAIL)
    for part in (
        halt.sentence,
        halt.recovery,
        "HTTP 500: 8",
        "https://evals.example.org/runs/run1",
    ):
        assert part in mail.body, part
    # The halt names the harness's own words; the upstream text is in neither.
    assert "UPSTREAM-TEXT" not in mail.body and JUDGE_KEY not in mail.body
    assert [d.kind for d in world.notices.deliveries("run1")] == ["halt"]


def test_a_relay_that_is_down_does_not_keep_the_run_from_pausing(world: World) -> None:
    world.relay.down = True
    world.engine = StubEngine(script=lambda body: Reply(status=500))
    run = world.launch(world.run_store())
    assert run.state == "paused" and len(run.open_halts()) == 1  # stored whatever the mail does
    assert world.outbox.pump() == 30.0
    (delivery,) = world.notices.deliveries("run1")
    assert (delivery.state, delivery.attempts) == ("queued", 1)
    assert delivery.error == "connect: ConnectionRefusedError"
    world.relay.down = False
    world.elapsed = 29.0
    assert world.outbox.pump() == 1.0 and world.relay.sent == []  # not before its wait is over
    world.elapsed = 30.0
    assert world.outbox.pump() is None
    assert world.notices.deliveries("run1")[0].state == "sent" and len(world.relay.sent) == 1


def test_a_run_that_ends_on_an_unexpected_error_is_reported_by_its_class(world: World) -> None:
    rs = world.run_store()

    class Boom:
        stopped = False

        def stop_for(self, observe: Any) -> None: ...

        def run(self) -> Run:
            raise RuntimeError(f"a message with {JUDGE_KEY} in it")

    built = world.factory()(
        rs, SecretBag(), LiveRun(rs, SecretBag(), queue_size=10).control, _Null()
    )
    assert isinstance(built, Watched)
    built.orchestrator = Boom()  # type: ignore[assignment]
    with pytest.raises(RuntimeError):
        built.run()
    world.outbox.pump()
    (mail,) = world.relay.sent
    assert "ended on an error" in mail.subject and "Error class: RuntimeError" in mail.body
    assert JUDGE_KEY not in mail.body


class _Null:
    def emit(self, event: RunEvent) -> None:
        return None


# ── who is told ───────────────────────────────────────────────────────────────


def test_only_the_operator_is_told_when_the_account_gave_no_address(tmp_path: Path) -> None:
    world = World(tmp_path, owner_email=None)
    try:
        rs = world.run_store()
        assert world.notices.recipients(rs.read_run()) == (ADMIN,)
        gone = rs.read_run().model_copy(update={"owner_id": "usr_deleted"})
        assert world.notices.recipients(gone) == (ADMIN,)
        keyed = rs.read_run().model_copy(update={"owner_id": None})  # launched with a bare key
        assert world.notices.recipients(keyed) == (ADMIN,)
        world.accounts.set_email(world.user.user_id, ADMIN)  # the operator's own account
        assert world.notices.recipients(rs.read_run()) == (ADMIN,)
    finally:
        world.close()


def test_which_events_send_a_notice_and_that_each_is_sent_once(world: World) -> None:
    rs = world.run_store()
    tap = world.notices.tap(rs, _Null())
    for state in ("running", "paused", "aborted"):
        tap.emit(RunEvent("run.state", {"run_id": "run1", "state": state, "at": "t0"}))
    tap.emit(RunEvent("sample.finished", {"sample_ref": "x"}))
    assert world.notices.deliveries("run1") == []
    needs = RunEvent("run.state", {"run_id": "run1", "state": "needs_keys", "at": "t1"})
    tap.emit(needs)
    tap.emit(needs)  # delivered twice: one notice
    tap.emit(RunEvent("run.state", {"run_id": "run1", "state": "needs_keys", "at": "t2"}))
    halt = {**_halt_fields(), "run_id": "run1"}
    tap.emit(RunEvent("check.stopped", halt))
    tap.emit(RunEvent("check.stopped", halt))
    assert [d.kind for d in world.notices.deliveries("run1")] == [
        "needs_keys",
        "needs_keys",
        "halt",
    ]
    world.outbox.pump()
    assert "needs a key" in world.relay.sent[0].subject
    assert "the data disk is nearly full" in world.relay.sent[2].subject


def _halt_fields() -> dict[str, Any]:
    trip = rc.Breaker().watch_disk(0)
    assert trip is not None
    return {**trip.halt_fields(), "at": NOW.isoformat()}


def test_a_notice_that_cannot_be_built_changes_nothing_and_raises_nothing(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    rs = world.run_store()
    rs.run_dir.run_json.write_text("{not json", encoding="utf-8")
    world.notices.on_event(rs, RunEvent("check.stopped", {**_halt_fields(), "run_id": "run1"}))
    assert world.notices.deliveries("run1") == [] and "could not be built" in caplog.text


def test_with_mail_off_the_tap_is_the_sink_itself_and_nothing_is_queued(tmp_path: Path) -> None:
    settings = load_settings({"QR_EVALS_DATA_DIR": str(tmp_path / "data")})
    accounts = Accounts(tmp_path / "accounts.sqlite", scrypt_n=FAST_N)
    try:
        app = create_app(
            settings,
            accounts=accounts,
            verifier=FileKeyVerifier(str(tmp_path / "none.json")),
            cards={},
        )
        notices: Notices = app.state.qr.notices
        sink = _Null()
        assert notices.enabled is False
        assert notices.tap(None, sink) is sink  # type: ignore[arg-type]
        notices.failed(None, "KeyError")  # type: ignore[arg-type]
        assert notices.deliveries("run1") == []
    finally:
        app.state.qr.store.close()
        accounts.close()


# ── the app: a restart, the quota, the run page ───────────────────────────────


async def test_a_restart_reports_every_run_it_interrupted_and_the_run_page_shows_it(
    world: World,
) -> None:
    world.run_store("run_keys", state="running", keys_present={"anthropic": True})
    world.run_store("run_plain", state="running")
    # A backend that stopped in order stored this run as paused and marked it interrupted.
    world.run_store("run_stopped", state="paused", interrupted_at=NOW)
    # A restart interrupted nothing here: no notice, on this start or any later one.
    world.run_store("run_paused", state="paused", keys_present={"anthropic": True})
    world.run_store("run_created", state="created")
    world.run_store("run_done", state="complete")
    app = world.app()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        world.outbox.pump()
        by_run = {mail.subject: mail for mail in world.relay.sent}
        assert set(by_run) == {
            "[qr-llm-evals] Run run_keys was interrupted by a restart",
            "[qr-llm-evals] Run run_plain was interrupted by a restart",
            "[qr-llm-evals] Run run_stopped was interrupted by a restart",
        }
        keys = by_run["[qr-llm-evals] Run run_keys was interrupted by a restart"]
        assert keys.to == (ADMIN, OWNER_MAIL) and "enter the run's keys again" in keys.body
        plain = by_run["[qr-llm-evals] Run run_plain was interrupted by a restart"]
        assert "keys" not in plain.body.split("To go on:")[1]
        assert (await c.get(f"{API}/runs/run_paused")).json()["notices"] == []
        view = (await c.get(f"{API}/runs/run_keys")).json()
        assert view["run"]["state"] == "needs_keys"
        (notice,) = view["notices"]
        assert notice == {
            "kind": "orphaned",
            "state": "sent",
            "recipients": 2,
            "attempts": 1,
            "queued_at": NOW.isoformat().replace("+00:00", "Z"),
            "sent_at": NOW.isoformat().replace("+00:00", "Z"),
            "error": None,
        }
        # The route is open: it names how many were told, never whom.
        assert ADMIN not in str(view) and OWNER_MAIL not in str(view)
        assert (await c.get(f"{API}/runs/run_done")).json()["notices"] == []


async def test_a_restart_resumes_no_run_that_waits_for_its_host(world: World) -> None:
    """Invariants 6 and 11 at boot: a stop, a host's pause and a run that waits for keys stay.

    Each of these runs goes on only when its host presses Resume or enters the
    keys. Starting the app resumes none of them and sends nothing to the engine.
    """
    trip = rc.Breaker(server_arms=["qrng"]).watch_engine(rc.ENGINE_UNREACHABLE_S + 15, "HTTP 503")
    assert trip is not None
    halt = {**trip.halt_fields(), "at": NOW}
    waiting = {
        "run_halted": world.run_store("run_halted", state="paused", halts=[halt]),
        "run_host_paused": world.run_store("run_host_paused", state="paused"),
        "run_needs_keys": world.run_store(
            "run_needs_keys",
            state="needs_keys",
            needs_keys=True,
            keys_present={"anthropic": True},
        ),
    }
    before = {run_id: rs.read_run() for run_id, rs in waiting.items()}
    assert before["run_halted"].open_halts() and before["run_needs_keys"].needs_keys
    app = world.app()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        for run_id, rs in waiting.items():
            assert rs.read_run() == before[run_id], run_id
            assert app.state.qr.live_run(run_id).thread_alive is False, run_id
            view = (await c.get(f"{API}/runs/{run_id}")).json()
            assert view["run"]["state"] == before[run_id].state, run_id
            assert view["notices"] == [], run_id
        assert [halt.resumed_at for halt in waiting["run_halted"].read_run().halts] == [None]
    assert world.engine.requests == []
    world.outbox.pump()
    assert world.relay.sent == []


def test_a_quota_pause_sends_a_notice_through_the_recorder_hook(world: World) -> None:
    rs = world.run_store()
    app = world.app()
    try:
        hook = app.state.qr.usage.on_quota_pause
        assert hook is not None
        hook("run1", 2_000_000, 2_000_000)
        hook("no_such_run", 1, 1)
        world.outbox.pump()
        (mail,) = world.relay.sent
        assert "token quota used up" in mail.subject and "2000000 of 2000000" in mail.body
        assert rs.read_run().state == "created"  # a notice changes nothing about the run
    finally:
        pass


def test_no_file_and_no_record_holds_the_relay_password(world: World) -> None:
    world.engine = StubEngine(script=lambda body: Reply(status=500))
    world.launch(world.run_store())
    world.outbox.pump()
    data = Path(world.settings.data_dir)
    for path in data.rglob("*"):
        if path.is_file():
            assert SMTP_PASSWORD.encode() not in path.read_bytes(), path
    assert SMTP_PASSWORD not in repr(world.notices.deliveries("run1"))
    assert SMTP_PASSWORD not in world.settings.model_dump_json()


# ── the account's address ─────────────────────────────────────────────────────


def test_the_address_of_an_account_is_stored_checked_and_removed(world: World) -> None:
    user_id = world.user.user_id
    assert world.accounts.get_user(user_id).email == OWNER_MAIL
    assert world.accounts.set_email(user_id, "  new@example.org ").email == "new@example.org"
    for bad in ("two@@example.org", "a b@example.org", "line@example.org\nBcc: x@y.z", "x" * 255):
        with pytest.raises(InvalidEmail):
            world.accounts.set_email(user_id, bad)
    assert world.accounts.get_user(user_id).email == "new@example.org"
    assert world.accounts.set_email(user_id, None).email is None
    assert world.accounts.set_email(user_id, "  ").email is None


def test_an_accounts_database_made_before_the_address_gains_the_column(tmp_path: Path) -> None:
    """``accounts.sqlite`` cannot be rebuilt: the column is added, nothing else changes."""
    path = tmp_path / "accounts.sqlite"
    first = Accounts(path, scrypt_n=FAST_N)
    user = first.create_user(
        "old", "correct horse battery", key_sha256="d" * 64, key_name=None, key_fingerprint="dddd"
    )
    first.close()
    conn = sqlite3.connect(path)
    conn.execute("ALTER TABLE users DROP COLUMN email")
    conn.execute("DELETE FROM schema_migrations WHERE version = 4")
    conn.commit()
    conn.close()
    again = Accounts(path, scrypt_n=FAST_N)
    try:
        found = again.get_user(user.user_id)
        assert found.username == "old" and found.email is None
        assert again.set_email(user.user_id, "old@example.org").email == "old@example.org"
    finally:
        again.close()


async def test_the_email_route_sets_and_removes_the_address_of_the_signed_in_account(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    app = world.app()
    session = world.accounts.create_session(world.user.user_id)
    auth = {"Authorization": f"Bearer {session.token}"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as c:
        assert (await c.get(f"{API}/me", headers=auth)).json()["email"] == OWNER_MAIL
        with caplog.at_level("INFO", logger="qr_llm_evals.api.auth"):
            changed = await c.post(
                f"{API}/me/email", json={"email": "elsewhere@example.org"}, headers=auth
            )
        assert changed.status_code == 200 and changed.json()["email"] == "elsewhere@example.org"
        assert "elsewhere@example.org" not in caplog.text  # the log says that, not what
        for bad in ("not-an-address", "a@b", "x@example.org, y@example.org"):
            refused = await c.post(f"{API}/me/email", json={"email": bad}, headers=auth)
            assert refused.status_code == 400 and refused.json()["error"]["param"] == "email"
        assert (await c.post(f"{API}/me/email", json={"email": "a@b.c"})).status_code == 401
        removed = await c.post(f"{API}/me/email", json={"email": None}, headers=auth)
        assert removed.json()["email"] is None
        assert world.accounts.get_user(world.user.user_id).email is None


def _approval_facts(action: str) -> ApprovalFacts:
    return ApprovalFacts(
        approval_id="apr_0123456789abcdef",
        action=action,
        run_id="run1",
        study_id="s_1",
        study_title="A study",
        kind="full",
        requester="taran",
        note="the smoke passed; this is the full study",
        estimate_tokens=10_240_000,
        stops=(),
        run_link="https://evals.example.org/runs/run1",
        admin_link="https://evals.example.org/admin",
    )


def test_a_request_mails_every_admin_and_an_answer_mails_the_requester(world: World) -> None:
    admin = world.accounts.create_user(
        "boss",
        "correct horse battery",
        key_sha256=sha256_hex("qrk_" + "boss_key_0123456789abcdefgh"),
        key_name="boss",
        key_fingerprint="0000ffff",
    )
    world.accounts.set_admin(admin.user_id, True)
    world.accounts.set_email(admin.user_id, "boss@example.org")
    world.notices.approval_requested(_approval_facts("start"))
    world.notices.approval_answered(
        _approval_facts("start"),
        OWNER_MAIL,
        approved=True,
        decision_note="go ahead",
        expires_at="2026-12-15T09:00:00+00:00",
    )
    world.outbox.pump()
    asked, answered = world.relay.sent
    assert asked.to == (ADMIN, "boss@example.org")
    assert asked.subject == "[qr-llm-evals] Approval asked: start run run1"
    assert "Estimate: 10,240,000 generated tokens on the engine." in asked.body
    assert answered.to == (OWNER_MAIL,)
    assert answered.subject == "[qr-llm-evals] Request approved: start run run1"
    assert "The approval holds until 2026-12-15T09:00:00+00:00." in answered.body
    # Not filed under the run: the open run page lists none of them.
    assert world.notices.deliveries("run1") == []
