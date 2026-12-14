"""Who may act on a run: the owner's session, an admin's session, or the run's host token.

A user who closed the tab that launched a run has lost its host token (the web
app keeps it in session storage), so a signed-in owner must be able to control
the run without it (``api.deps.check_actor``). Each test below fails when one
of the three proofs is dropped or a fourth is let in.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from api_helpers import API, _study_dict, _wait_state
from site_helpers import KEY_ADMIN, KEY_B, Site, open_site, site_settings
from stub_engine import StubEngine


@pytest.fixture
async def slow_site(tmp_path: Path) -> AsyncIterator[Site]:
    async with open_site(site_settings(tmp_path), StubEngine()) as s:
        yield s


async def _launched(site: Site, auth: dict[str, str], **body: Any) -> dict[str, Any]:
    resp = await site.launch(auth, **body)
    assert resp.status_code == 201, resp.text
    data: dict[str, Any] = resp.json()
    return data


async def _approve(site: Site, owner: dict[str, str], run_id: str, action: str) -> None:
    """An admin approves the owner's request for ``action``."""
    admin, admin_id = await site.signup("admin", KEY_ADMIN)
    site.h.state.accounts.set_admin(admin_id, True)
    asked = await site.c.post(
        f"{API}/approvals", json={"run_id": run_id, "action": action}, headers=owner
    )
    assert asked.status_code == 201, asked.text
    answered = await site.c.post(
        f"{API}/approvals/{asked.json()['approval_id']}/decision",
        json={"decision": "approve"},
        headers=admin,
    )
    assert answered.status_code == 200, answered.text


async def _can_control(site: Site, run_id: str, headers: dict[str, str]) -> bool:
    resp = await site.c.get(f"{API}/runs/{run_id}", headers=headers)
    assert resp.status_code == 200, resp.text
    value: bool = resp.json()["can_control"]
    return value


async def test_the_owners_session_controls_the_run_without_its_host_token(
    slow_site: Site,
) -> None:
    alice, _ = await slow_site.signup()
    launched = await _launched(slow_site, alice)
    run_id = launched["run_id"]
    slow_site.h.engine.hold = True

    assert (await slow_site.control(launched, "start", alice)).status_code == 200
    await slow_site.held(2)  # one reply of each of the two streams: none is on its way
    assert (await slow_site.control(launched, "pause", alice)).status_code == 200
    slow_site.h.engine.release_all()
    await _wait_state(slow_site.c, run_id, {"paused"})
    assert (await slow_site.control(launched, "resume", alice)).status_code == 200
    await _wait_state(slow_site.c, run_id, {"running"})
    # An abort needs an admin's approval (test_approvals.py); with one, the owner's session does it.
    await _approve(slow_site, alice, run_id, "abort")
    aborted = await slow_site.control(launched, "abort", alice)
    assert aborted.status_code == 200, aborted.text
    slow_site.h.engine.stop_holding()
    assert (await _wait_state(slow_site.c, run_id, {"aborted"}))["run"]["state"] == "aborted"


async def test_another_accounts_session_is_refused(slow_site: Site) -> None:
    alice, _ = await slow_site.signup()
    bob, _ = await slow_site.signup("bob", KEY_B)
    launched = await _launched(slow_site, alice)

    refused = await slow_site.control(launched, "start", bob)
    assert refused.status_code == 403
    assert refused.json()["error"]["message"] == "this run was launched by another account"


async def test_an_admins_session_controls_another_accounts_run(slow_site: Site) -> None:
    alice, _ = await slow_site.signup()
    bob, bob_id = await slow_site.signup("bob", KEY_B)
    slow_site.h.state.accounts.set_admin(bob_id, True)
    launched = await _launched(slow_site, alice)
    slow_site.h.engine.hold = True

    assert (await slow_site.control(launched, "start", bob)).status_code == 200
    assert (await slow_site.control(launched, "abort", bob)).status_code == 200
    slow_site.h.engine.stop_holding()
    await _wait_state(slow_site.c, launched["run_id"], {"aborted"})


async def test_a_disabled_owners_session_is_refused(slow_site: Site) -> None:
    alice, alice_id = await slow_site.signup()
    launched = await _launched(slow_site, alice)
    slow_site.h.state.accounts.set_disabled(alice_id, True)

    refused = await slow_site.control(launched, "start", alice)
    assert refused.status_code == 401
    assert refused.json()["error"]["message"] == (
        "session is invalid or has expired; sign in again"
    )


async def test_can_control_is_true_for_the_three_proofs_only(slow_site: Site) -> None:
    alice, _ = await slow_site.signup()
    bob, bob_id = await slow_site.signup("bob", KEY_B)
    launched = await _launched(slow_site, alice)
    run_id = launched["run_id"]
    expired = {"Authorization": "Bearer qrs_" + "x" * 43}

    seen = {
        "visitor": await _can_control(slow_site, run_id, {}),
        "another account": await _can_control(slow_site, run_id, bob),
        "a session that is not one": await _can_control(slow_site, run_id, expired),
        "owner": await _can_control(slow_site, run_id, alice),
        "host token": await _can_control(
            slow_site, run_id, {"X-Host-Token": launched["host_token"]}
        ),
    }
    slow_site.h.state.accounts.set_admin(bob_id, True)
    seen["admin"] = await _can_control(slow_site, run_id, bob)
    assert seen == {
        "visitor": False,
        "another account": False,
        "a session that is not one": False,
        "owner": True,
        "host token": True,
        "admin": True,
    }


async def test_the_owners_session_withdraws_a_run_of_the_study(slow_site: Site) -> None:
    alice, _ = await slow_site.signup()
    bob, _ = await slow_site.signup("bob", KEY_B)
    launched = await _launched(slow_site, alice)
    url = f"{API}/studies/{launched['study_id']}/withdraw"

    by_bob = await slow_site.c.post(url, json={"reason": "not mine"}, headers=bob)
    assert by_bob.status_code == 403
    await _approve(slow_site, alice, launched["run_id"], "withdraw")
    withdrawn = await slow_site.c.post(url, json={"reason": "a mistake in it"}, headers=alice)
    assert withdrawn.status_code == 200, withdrawn.text
    assert withdrawn.json() == {
        "study_id": launched["study_id"],
        "run_id": launched["run_id"],
        "withdrawn": True,
    }
    run = slow_site.h.store.find_run(launched["run_id"])
    assert run is not None and run.read_run().withdrawn is True


async def test_your_runs_lists_the_accounts_own_runs_newest_first(slow_site: Site) -> None:
    alice, _ = await slow_site.signup()
    bob, _ = await slow_site.signup("bob", KEY_B)
    first = await _launched(slow_site, alice)
    second = await _launched(slow_site, alice, config=_study_dict(title="Second study"))
    await _launched(slow_site, bob, config=_study_dict(title="Bob's study"))

    listed = (await slow_site.c.get(f"{API}/me/runs", headers=alice)).json()["runs"]
    assert [
        (r["run_id"], r["study_title"], r["kind"], r["state"], r["open_stops"]) for r in listed
    ] == [
        (second["run_id"], "Second study", "pilot", "created", 0),
        (first["run_id"], "API test study", "pilot", "created", 0),
    ]
    assert (await slow_site.c.get(f"{API}/me/runs")).status_code == 401
