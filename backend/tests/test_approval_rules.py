"""The rules of ``accounts.approvals.Approvals`` with an injected clock, below the routes.

``test_approvals.py`` holds what the routes add (who may ask, the status codes, a whole
start, resume, abort and withdrawal); the rules of which approval counts are here once.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from qr_llm_evals.accounts import Accounts
from qr_llm_evals.accounts.approvals import APPROVAL_VALID, ApprovalError, Approvals

T0 = datetime(2026, 12, 14, 9, 0, tzinfo=UTC)


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def world(tmp_path: Path) -> tuple[Approvals, Clock, str, str, str]:
    accounts = Accounts(tmp_path / "accounts.sqlite", scrypt_n=2**4)
    alice = accounts.create_user(
        "alice", "correct horse battery", key_sha256="a" * 64, key_name="a", key_fingerprint="a" * 8
    ).user_id
    carol = accounts.create_user(
        "carol", "correct horse battery", key_sha256="c" * 64, key_name="c", key_fingerprint="c" * 8
    ).user_id
    bob = accounts.create_user(
        "bob", "correct horse battery", key_sha256="b" * 64, key_name="b", key_fingerprint="b" * 8
    ).user_id
    clock = Clock()
    return Approvals(accounts, clock=clock), clock, alice, carol, bob


def _approved(
    approvals: Approvals,
    action: str,
    requester: str,
    admin: str,
    *,
    run_id: str = "run_1",
    config_hash: str = "h1",
    halt_keys: tuple[str, ...] = (),
) -> str:
    asked = approvals.request(
        action=action,  # type: ignore[arg-type]
        run_id=run_id,
        study_id="study_1",
        config_hash=config_hash,
        requester_id=requester,
        note="please",
        halt_keys=halt_keys,
    )
    return approvals.decide(asked.approval_id, admin_id=admin, approve=True, note=None).approval_id


def test_a_start_approval_holds_for_the_same_account_and_frozen_study_until_72_hours(
    world: tuple[Approvals, Clock, str, str, str],
) -> None:
    approvals, clock, alice, carol, bob = world
    approval_id = _approved(approvals, "start", alice, bob)

    def usable(requester: str, config_hash: str, run_id: str = "run_2") -> str | None:
        found = approvals.usable(
            "start", run_id=run_id, requester_id=requester, config_hash=config_hash
        )
        return None if found is None else found.approval_id

    # Any run of the same frozen study, by the same account.
    assert usable(alice, "h1") == approval_id
    assert usable(alice, "h2") is None
    assert usable(carol, "h1") is None
    clock.now = T0 + APPROVAL_VALID - timedelta(seconds=1)
    assert usable(alice, "h1") == approval_id
    clock.now = T0 + APPROVAL_VALID
    assert usable(alice, "h1") is None


def test_a_refused_or_cancelled_request_allows_nothing_and_cannot_be_answered(
    world: tuple[Approvals, Clock, str, str, str],
) -> None:
    approvals, _, alice, carol, bob = world
    asked = approvals.request(
        action="abort", run_id="run_1", study_id="s", config_hash="h1", requester_id=alice, note=""
    )
    refused = approvals.decide(asked.approval_id, admin_id=bob, approve=False, note="no")
    assert refused.state == "refused"
    assert approvals.usable("abort", run_id="run_1", requester_id=alice, config_hash="h1") is None

    again = approvals.request(
        action="abort", run_id="run_1", study_id="s", config_hash="h1", requester_id=alice, note=""
    )
    with pytest.raises(ApprovalError, match="only the account that asked"):
        approvals.cancel(again.approval_id, requester_id=carol)
    assert approvals.cancel(again.approval_id, requester_id=alice).state == "cancelled"
    with pytest.raises(ApprovalError, match="is cancelled, not pending"):
        approvals.decide(again.approval_id, admin_id=bob, approve=True, note=None)
    assert approvals.usable("abort", run_id="run_1", requester_id=alice, config_hash="h1") is None


def test_nobody_answers_his_own_request(world: tuple[Approvals, Clock, str, str, str]) -> None:
    approvals, _, _, _, bob = world
    asked = approvals.request(
        action="withdraw", run_id="run_1", study_id="s", config_hash="h1", requester_id=bob, note=""
    )
    with pytest.raises(ApprovalError, match="does not answer his own request"):
        approvals.decide(asked.approval_id, admin_id=bob, approve=True, note=None)


def test_a_resume_approval_covers_exactly_the_stops_open_when_asked_and_is_used_once(
    world: tuple[Approvals, Clock, str, str, str],
) -> None:
    approvals, clock, alice, _, bob = world
    approval_id = _approved(approvals, "resume", alice, bob, halt_keys=("stop_b", "stop_a"))

    def usable(*halt_keys: str) -> str | None:
        found = approvals.usable(
            "resume", run_id="run_1", requester_id=alice, config_hash="h1", halt_keys=halt_keys
        )
        return None if found is None else found.approval_id

    assert usable("stop_a", "stop_b") == approval_id
    assert usable("stop_a") is None
    assert usable("stop_a", "stop_b", "stop_c") is None  # a later stop needs a new request
    clock.now = T0 + timedelta(minutes=1)
    used = approvals.use(approval_id)
    assert (used.state, used.used_at) == ("used", T0 + timedelta(minutes=1))
    assert usable("stop_a", "stop_b") is None
