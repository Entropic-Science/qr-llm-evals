"""Admin approval of dangerous actions on a run, through the HTTP routes.

The rule (``api.approvals``): a start above ``PILOT_FREE_TOKENS`` estimated
generated tokens, a resume after a stop by a check or the watchdog, an abort
and a withdrawal need an admin's approval; a pause never does, and an admin
needs none. An approval never acts: the user presses the button afterwards.
Each test fails when one clause of the rule is dropped.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from api_helpers import API, _study_dict, _wait_state
from qr_llm_evals.accounts.approvals import APPROVAL_VALID
from qr_llm_evals.api import approvals as approval_rule
from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.logging_utils import REDACTED
from qr_llm_evals.store.schema import Halt
from site_helpers import KEY_B, Site, open_site, site_settings
from stub_engine import StubEngine

FREE = approval_rule.PILOT_FREE_TOKENS


@pytest.fixture
async def site(tmp_path: Path) -> AsyncIterator[Site]:
    async with open_site(site_settings(tmp_path), StubEngine()) as s:
        yield s


def _estimate(monkeypatch: pytest.MonkeyPatch, tokens: int) -> None:
    """Every study is estimated at ``tokens`` generated tokens (the stub study is tiny)."""
    monkeypatch.setattr(approval_rule, "estimated_tokens", lambda state, config: tokens)


async def _people(site: Site) -> tuple[dict[str, str], dict[str, str]]:
    """Alice, who launches, and bob, an admin."""
    alice, _ = await site.signup()
    bob, bob_id = await site.signup("bob", KEY_B)
    site.h.state.accounts.set_admin(bob_id, True)
    return alice, bob


async def _launched(site: Site, auth: dict[str, str], **body: Any) -> dict[str, Any]:
    resp = await site.launch(auth, **body)
    assert resp.status_code == 201, resp.text
    data: dict[str, Any] = resp.json()
    return data


async def _ask(
    site: Site, auth: dict[str, str], run_id: str, action: str, note: str = "please"
) -> httpx.Response:
    return await site.c.post(
        f"{API}/approvals", json={"run_id": run_id, "action": action, "note": note}, headers=auth
    )


async def _answer(
    site: Site, admin: dict[str, str], approval_id: str, decision: str = "approve"
) -> httpx.Response:
    return await site.c.post(
        f"{API}/approvals/{approval_id}/decision",
        json={"decision": decision, "note": "looked at it"},
        headers=admin,
    )


async def _approved(
    site: Site, user: dict[str, str], admin: dict[str, str], run_id: str, action: str
) -> str:
    asked = await _ask(site, user, run_id, action)
    assert asked.status_code == 201, asked.text
    approval_id: str = asked.json()["approval_id"]
    answered = await _answer(site, admin, approval_id)
    assert answered.status_code == 200, answered.text
    return approval_id


def _refusal(resp: httpx.Response) -> tuple[int, str | None, str | None]:
    error = resp.json()["error"]
    return resp.status_code, error["type"], error["param"]


def _stop(site: Site, run_id: str, minute: int = 0) -> None:
    """Store a stop by the watchdog on a run that rests, as the orchestrator does."""
    run_store = site.h.store.find_run(run_id)
    assert run_store is not None
    trip = rc.Breaker().watch_disk(0)
    assert trip is not None
    halt = Halt(at=site.h.state.clock() + timedelta(minutes=minute), **trip.halt_fields())
    run_store.update_run(
        lambda run: run.model_copy(update={"state": "paused", "halts": [*run.halts, halt]})
    )


# ── start ─────────────────────────────────────────────────────────────────────


async def test_a_start_above_the_free_size_waits_for_an_approval_and_then_starts(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    _estimate(monkeypatch, FREE + 1)
    alice, bob = await _people(site)
    launched = await _launched(site, alice, kind="full")  # POST /runs itself is not gated

    refused = await site.control(launched, "start", alice)
    assert _refusal(refused) == (403, "approval_required", "start")
    assert refused.json()["error"]["message"].startswith(
        "this study is estimated at more than 5,000,000 generated tokens on the shared engine"
    )
    approval_id = await _approved(site, alice, bob, launched["run_id"], "start")
    assert (await site.control(launched, "start", alice)).status_code == 200
    await _wait_state(site.c, launched["run_id"], {"running", "complete"})
    # A start approval is not used up: it covers the study's later starts for 72 hours.
    listed = (await site.c.get(f"{API}/approvals", headers=alice)).json()["approvals"]
    assert [(a["approval_id"], a["state"], a["usable"]) for a in listed] == [
        (approval_id, "approved", True)
    ]


async def test_a_start_at_the_free_size_needs_no_approval_whatever_the_kind(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    _estimate(monkeypatch, FREE)  # the smoke is 3.43 M; this is the threshold itself
    alice, _ = await _people(site)
    launched = await _launched(site, alice, kind="full")
    assert (await site.control(launched, "start", alice)).status_code == 200
    asked = await _ask(site, alice, launched["run_id"], "start")
    assert asked.status_code == 409, "nobody asks for what needs no approval"


async def test_an_approval_holds_only_for_the_same_frozen_study_and_the_same_account(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    _estimate(monkeypatch, FREE + 1)
    alice, bob = await _people(site)
    first = await _launched(site, alice, kind="full")
    await _approved(site, alice, bob, first["run_id"], "start")
    other = await _launched(site, alice, kind="full", config=_study_dict(title="Another study"))
    assert _refusal(await site.control(other, "start", alice)) == (
        403,
        "approval_required",
        "start",
    )
    # Bob may not ask on Alice's run: only the launching account asks.
    assert (await _ask(site, bob, first["run_id"], "start")).status_code == 403


async def test_an_approval_older_than_72_hours_no_longer_counts(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    _estimate(monkeypatch, FREE + 1)
    alice, bob = await _people(site)
    launched = await _launched(site, alice, kind="full")
    await _approved(site, alice, bob, launched["run_id"], "start")
    now = site.h.state.clock()
    site.h.state.clock = lambda: now + APPROVAL_VALID + timedelta(seconds=1)
    assert _refusal(await site.control(launched, "start", alice))[1] == "approval_required"


async def test_a_refused_or_cancelled_request_allows_nothing(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    _estimate(monkeypatch, FREE + 1)
    alice, bob = await _people(site)
    launched = await _launched(site, alice, kind="full")
    asked = (await _ask(site, alice, launched["run_id"], "start")).json()
    assert (await _answer(site, bob, asked["approval_id"], "refuse")).json()["state"] == "refused"
    assert _refusal(await site.control(launched, "start", alice))[1] == "approval_required"

    again = (await _ask(site, alice, launched["run_id"], "start")).json()
    cancel = await site.c.post(f"{API}/approvals/{again['approval_id']}/cancel", headers=alice)
    assert cancel.json()["state"] == "cancelled"
    assert (await _answer(site, bob, again["approval_id"])).status_code == 409
    assert _refusal(await site.control(launched, "start", alice))[1] == "approval_required"


# ── resume, pause, abort, withdraw ────────────────────────────────────────────


async def test_a_resume_after_the_users_own_pause_needs_nothing(site: Site) -> None:
    alice, _ = await _people(site)
    launched = await _launched(site, alice)
    site.h.engine.hold = True
    assert (await site.control(launched, "start", alice)).status_code == 200
    await site.held(2)  # one reply of each of the two streams: none is on its way
    assert (await site.control(launched, "pause", alice)).status_code == 200, "never gated"
    site.h.engine.release_all()
    await _wait_state(site.c, launched["run_id"], {"paused"})
    assert (await site.control(launched, "resume", alice)).status_code == 200


async def test_each_stop_needs_its_own_approval_to_resume_even_on_a_small_run(
    site: Site,
) -> None:
    alice, bob = await _people(site)
    launched = await _launched(site, alice)
    run_id = launched["run_id"]
    _stop(site, run_id)
    assert _refusal(await site.control(launched, "resume", alice)) == (
        403,
        "approval_required",
        "resume",
    )
    approval_id = await _approved(site, alice, bob, run_id, "resume")
    assert (await site.control(launched, "resume", alice)).status_code == 200
    await _wait_state(site.c, run_id, {"complete"})
    used = (await site.c.get(f"{API}/approvals", headers=alice)).json()["approvals"][0]
    assert (used["approval_id"], used["state"]) == (approval_id, "used")

    _stop(site, run_id, minute=5)  # a second stop: the first approval does not cover it
    assert _refusal(await site.control(launched, "resume", alice))[1] == "approval_required"


async def test_abort_of_a_run_that_generated_and_withdraw_need_an_approval_each_time(
    site: Site,
) -> None:
    alice, bob = await _people(site)
    # A run that was never started generated nothing: its abort needs no one (AUDIT-2 A2-016).
    never = await _launched(site, alice, config=_study_dict(title="The wrong file"))
    assert (await site.control(never, "abort", alice)).status_code == 200
    launched = await _launched(site, alice)
    run_id, study_id = launched["run_id"], launched["study_id"]
    withdraw = f"{API}/studies/{study_id}/withdraw"
    site.h.engine.hold = True
    assert (await site.control(launched, "start", alice)).status_code == 200
    await site.held(2)
    assert (await site.control(launched, "pause", alice)).status_code == 200
    site.h.engine.release_all()
    await _wait_state(site.c, run_id, {"paused"})

    assert _refusal(await site.control(launched, "abort", alice))[1] == "approval_required"
    refused = await site.c.post(withdraw, json={"reason": "wrong study"}, headers=alice)
    assert _refusal(refused) == (403, "approval_required", "withdraw")

    await _approved(site, alice, bob, run_id, "abort")
    assert (await site.control(launched, "abort", alice)).status_code == 200
    await _approved(site, alice, bob, run_id, "withdraw")
    done = await site.c.post(withdraw, json={"reason": "wrong study"}, headers=alice)
    assert done.status_code == 200, done.text


async def test_an_admin_needs_no_approval_on_his_own_run_or_another(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    _estimate(monkeypatch, FREE + 1)
    alice, bob = await _people(site)
    hers = await _launched(site, alice, kind="full")
    his = await _launched(site, bob, kind="full", config=_study_dict(title="Bob's study"))
    assert (await site.control(his, "start", bob)).status_code == 200
    assert (await site.control(hers, "abort", bob)).status_code == 200
    assert (await _ask(site, bob, his["run_id"], "abort")).status_code == 409


# ── what is stored and shown ──────────────────────────────────────────────────


async def test_a_note_is_stored_redacted_and_the_open_run_record_names_no_requester(
    site: Site,
) -> None:
    alice, _ = await _people(site)
    launched = await _launched(site, alice)
    key = "sk-ant-" + "api03-pasted-into-a-note-0123456789"
    asked = await _ask(site, alice, launched["run_id"], "withdraw", note=f"my key is {key}")
    assert asked.json()["note"] == f"my key is {REDACTED}"
    stored = site.h.state.approvals.get(asked.json()["approval_id"])
    assert stored.note == f"my key is {REDACTED}"

    visitor = (await site.c.get(f"{API}/runs/{launched['run_id']}")).json()
    assert visitor["approvals"] == [] and "alice" not in str(visitor)
    owner = (await site.c.get(f"{API}/runs/{launched['run_id']}", headers=alice)).json()
    withdraw = next(row for row in owner["approvals"] if row["action"] == "withdraw")
    assert (withdraw["needed"], withdraw["latest"]["state"]) == (True, "pending")
    # The abort of this never-started run needs nothing.
    abort = next(row for row in owner["approvals"] if row["action"] == "abort")
    assert (abort["needed"], abort["latest"]) == (False, None)


async def test_requests_and_answers_survive_a_restart(tmp_path: Path) -> None:
    settings = site_settings(tmp_path)
    async with open_site(settings, StubEngine()) as first:
        alice, bob = await _people(first)
        launched = await _launched(first, alice)
        approval_id = await _approved(first, alice, bob, launched["run_id"], "withdraw")
    async with open_site(settings, StubEngine()) as second:
        login = await second.c.post(
            f"{API}/auth/login", json={"username": "alice", "password": "correct horse battery"}
        )
        again = {"Authorization": f"Bearer {login.json()['session_token']}"}
        listed = (await second.c.get(f"{API}/approvals", headers=again)).json()["approvals"]
        assert [(a["approval_id"], a["state"]) for a in listed] == [(approval_id, "approved")]
        withdraw = f"{API}/studies/{launched['study_id']}/withdraw"
        done = await second.c.post(withdraw, json={"reason": "wrong study"}, headers=again)
        assert done.status_code == 200, done.text


async def test_an_unused_resume_approval_does_not_cover_a_later_stop(site: Site) -> None:
    """Approved for the stops open when it was asked, and for no other: here an admin
    resumed the run himself, so the user's approval was never used when a new stop came."""
    alice, bob = await _people(site)
    launched = await _launched(site, alice)
    run_id = launched["run_id"]
    _stop(site, run_id)
    await _approved(site, alice, bob, run_id, "resume")
    assert (await site.control(launched, "resume", bob)).status_code == 200
    await _wait_state(site.c, run_id, {"complete"})
    _stop(site, run_id, minute=5)
    assert _refusal(await site.control(launched, "resume", alice))[1] == "approval_required"
