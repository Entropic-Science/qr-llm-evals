"""The open surface of the API: observers, event streams, bundle downloads and the small guards.

Audit findings S-03 (an observer's id used to be all it took to act as that
observer, and the open event stream sent the ids), S-05 (every event stream
polled and every bundle download compressed the study again) and S-08.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
import time
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import test_api_studies
from accounts_helpers import KEY_A, PASSWORD, _app, _error, _settings, _signup
from api_helpers import API
from qr_llm_evals.accounts import UsageEvent
from qr_llm_evals.accounts.passwords import SCRYPT_N, hash_password, needs_rehash, verify_password
from qr_llm_evals.api import create_app
from qr_llm_evals.api.bundles import (
    CACHE_SUPERSEDED_S,
    CACHE_UNUSED_S,
    BundleCache,
    BundleDownloads,
)
from qr_llm_evals.api.deps import sha256_hex
from qr_llm_evals.api.gates import _custom_problem
from qr_llm_evals.api.guards import MAX_BODY_BYTES, KnownClients, resolve_addresses
from qr_llm_evals.api.ratelimit import TokenBucketLimiter
from qr_llm_evals.api.sse import (
    KEEPALIVE_FRAME,
    EventStreams,
    Stream,
    StreamLimitReached,
    event_frames,
)
from qr_llm_evals.cards import load_cards
from qr_llm_evals.config import load_settings
from qr_llm_evals.keys.secrets import SecretBag
from qr_llm_evals.keys.verify import FileKeyVerifier
from qr_llm_evals.models.schema import ModelRef
from qr_llm_evals.runner.events import RunEvent, RunEventBus
from qr_llm_evals.store import Run, Store
from qr_llm_evals.store.bundle import bundle_state, read_bundle
from qr_llm_evals.supervised.groups import is_observer_token, new_observer_token, observer_id_for
from supervised_helpers import CARD_FIXTURES, NOW, ROOT, _study

HOST_TOKEN = "host_secret"
HOST = {"X-Host-Token": HOST_TOKEN}
PRE = {"influence_belief": 4, "calmness": 3, "focus": 5}


# ── S-03: observers ───────────────────────────────────────────────────────────


@pytest.fixture
async def sitting(tmp_path: Path) -> AsyncIterator[SimpleNamespace]:
    """A supervised run with one session: the app, a client, the session and the host's token."""
    key_file = tmp_path / "keys.json"
    key_file.write_text("[]", encoding="utf-8")
    settings = load_settings(
        {
            "QR_EVALS_ALLOW_KEY_LAUNCH": "1",
            "QR_EVALS_DATA_DIR": str(tmp_path / "data"),
            "QR_EVALS_KEYS_FILE": str(key_file),
            "QR_EVALS_VLLM_ORIGIN": "http://stub",
        }
    )
    store = Store(settings.data_dir)
    frozen = store.freeze_study(_study(), "prereg", study_id="study")
    run_store = store.create_run(
        Run(
            run_id="run",
            study_id=frozen.study_id,
            kind="pilot",
            state="created",
            created_at=NOW,
            key_name="test",
            host_token_hash=sha256_hex(HOST_TOKEN),
            prereg_hash="1" * 64,
            config_hash="2" * 64,
        )
    )
    app = create_app(
        settings,
        store=store,
        verifier=FileKeyVerifier(key_file),
        cards=load_cards(CARD_FIXTURES),
        repo_root=ROOT,
        prereg_renderer=lambda _study, _readiness=None: "prereg",
        limiter=TokenBucketLimiter(rate_per_s=1000.0, burst=1000),
    )
    live = app.state.qr.registry.register(run_store, SecretBag())
    events = live.bus.subscribe()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        created = await client.post(
            "/api/runs/run/sessions",
            json={"display": "single", "intention": "gentle coherence"},
            headers=HOST,
        )
        assert created.status_code == 201, created.text
        body = created.json()
        yield SimpleNamespace(
            app=app,
            client=client,
            events=events,
            path=f"/api/sessions/{body['session']['session_id']}",
            join_code=body["join_code"],
            host_observer={"X-Observer-Token": body["observer_token"]},
            host_observer_id=body["session"]["host_observer_id"],
        )


async def _join(sitting: SimpleNamespace, name: str, **headers: str) -> httpx.Response:
    response: httpx.Response = await sitting.client.post(
        sitting.path + "/join",
        json={"join_code": sitting.join_code, "display_name": name, "consent": True},
        headers=headers,
    )
    return response


def test_an_observer_id_is_derived_from_the_token() -> None:
    token = new_observer_token()
    assert is_observer_token(token) and observer_id_for(token) == observer_id_for(token)
    assert observer_id_for(token) != observer_id_for(new_observer_token())
    assert token not in observer_id_for(token)
    for not_a_token in ("", "host", "obst_short", token + "x", "obs_" + token[5:]):
        assert not is_observer_token(not_a_token)


async def test_an_observer_id_alone_opens_nothing(sitting: SimpleNamespace) -> None:
    joined = await _join(sitting, "Ada")
    assert joined.status_code == 201, joined.text
    ada_id = joined.json()["observer"]["observer_id"]
    ada = {"X-Observer-Token": joined.json()["observer_token"]}
    assert ada_id == observer_id_for(ada["X-Observer-Token"])
    answers = {"phase": "pre", "answers": PRE}

    # What the audit did: the id, read from the stream or a bundle, in the id header.
    for headers in ({"X-Observer-Id": ada_id}, {"X-Observer-Token": ada_id}, {}):
        forged = await sitting.client.post(
            sitting.path + "/questionnaire", json=answers, headers=headers
        )
        assert forged.status_code == 401, forged.text
        gone = await sitting.client.post(
            sitting.path + "/presence", json={"left": True}, headers=headers
        )
        assert gone.status_code == 401, gone.text
    # A well-formed token of somebody who never joined is nobody here.
    stranger = {"X-Observer-Token": new_observer_token()}
    refused = await sitting.client.post(
        sitting.path + "/questionnaire", json=answers, headers=stranger
    )
    assert refused.status_code == 403, refused.text

    # Ada is still present and her questionnaire is still hers to give.
    beat = await sitting.client.post(sitting.path + "/presence", json={}, headers=ada)
    assert ada_id in {item["observer_id"] for item in beat.json()["present"]}
    mine = await sitting.client.post(sitting.path + "/questionnaire", json=answers, headers=ada)
    assert mine.status_code == 200 and mine.json()["observer_id"] == ada_id


async def test_a_token_keeps_its_id_and_a_malformed_one_is_refused(
    sitting: SimpleNamespace,
) -> None:
    first = await _join(sitting, "Ada")
    token = first.json()["observer_token"]
    again = await _join(sitting, "Ada L.", **{"X-Observer-Token": token})
    assert again.status_code == 201
    assert again.json()["observer_token"] == token
    assert again.json()["observer"]["observer_id"] == first.json()["observer"]["observer_id"]
    assert (await _join(sitting, "Eve", **{"X-Observer-Token": "host"})).status_code == 401
    wrong_code = await sitting.client.post(
        sitting.path + "/join",
        json={"join_code": "ZZZZZZZZ", "display_name": "Eve", "consent": True},
    )
    assert wrong_code.status_code == 403
    # A client cannot pick its id any more.
    picked = await sitting.client.post(
        sitting.path + "/join",
        json={
            "join_code": sitting.join_code,
            "display_name": "Eve",
            "consent": True,
            "observer_id": sitting.host_observer_id,
        },
    )
    assert picked.status_code == 400, picked.text


async def test_the_host_can_only_mark_an_observer_as_left(sitting: SimpleNamespace) -> None:
    ada = (await _join(sitting, "Ada")).json()
    ada_id = ada["observer"]["observer_id"]
    named = {**HOST, "X-Observer-Id": ada_id}
    keep = await sitting.client.post(sitting.path + "/presence", json={}, headers=named)
    assert keep.status_code == 400, keep.text
    wrong = await sitting.client.post(
        sitting.path + "/presence",
        json={"left": True},
        headers={"X-Host-Token": "wrong", "X-Observer-Id": ada_id},
    )
    assert wrong.status_code == 403
    left = await sitting.client.post(sitting.path + "/presence", json={"left": True}, headers=named)
    assert left.status_code == 200, left.text
    assert ada_id not in {item["observer_id"] for item in left.json()["present"]}
    unknown = await sitting.client.post(
        sitting.path + "/presence",
        json={"left": True},
        headers={**HOST, "X-Observer-Id": "obs_nobody"},
    )
    assert unknown.status_code == 403


async def test_the_event_stream_names_no_observer(sitting: SimpleNamespace) -> None:
    ada = (await _join(sitting, "Ada Lovelace")).json()
    await sitting.client.post(
        sitting.path + "/presence",
        json={"left": True},
        headers={"X-Observer-Token": ada["observer_token"]},
    )
    events = sitting.events.drain()
    presence = [event.data for event in events if event.type == "observer.presence"]
    assert [item["count"] for item in presence] == [1, 2, 1]
    assert all(set(item) == {"session_id", "count"} for item in presence)
    sent = "".join(event.to_sse() for event in events)
    for private in (
        ada["observer"]["observer_id"],
        ada["observer_token"],
        sitting.host_observer_id,
        sitting.host_observer["X-Observer-Token"],
        "Ada Lovelace",
        sitting.join_code,
    ):
        assert private not in sent


async def test_presence_is_announced_when_it_changes_only(sitting: SimpleNamespace) -> None:
    controller = sitting.app.state.qr.sessions.values()[0]
    sitting.events.drain()
    for _ in range(5):  # what the half-second timer does
        controller.presence_changed(now=controller.perf())
    assert not [e for e in sitting.events.drain() if e.type == "observer.presence"]


# ── S-05: event streams ───────────────────────────────────────────────────────


async def _until(condition: Callable[[], bool], what: str, timeout_s: float = 5.0) -> None:
    """Poll the event loop until ``condition`` holds; fail with ``what`` after ``timeout_s``."""
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.005)


async def _frames(response: Any, count: int) -> list[str]:
    out: list[str] = []
    async for frame in response.body_iterator:
        out.append(frame)
        if len(out) == count:
            break
    return out


async def test_a_stream_keeps_alive_resyncs_and_ends() -> None:
    stream = Stream(3)
    frames: list[str] = []

    async def consume() -> None:
        async for frame in event_frames(stream, keepalive_s=0.05):
            frames.append(frame)

    task = asyncio.create_task(consume())
    # Silence: a keep-alive frame comes before any event.
    await _until(lambda: KEEPALIVE_FRAME in frames, "a keep-alive frame")
    assert frames == [KEEPALIVE_FRAME] * len(frames)
    for i in range(5):  # more than the backlog holds: the oldest are dropped
        stream.offer(RunEvent("run.progress", {"i": i}, i + 1))
    await _until(lambda: '"i":4' in "".join(frames), "the last event")
    stream.close()
    await asyncio.wait_for(task, 2.0)
    joined = "".join(frames)
    assert joined.index("event: resync") < joined.index("event: run.progress")
    assert '"dropped":2' in joined and '"i":4' in joined and '"i":0' not in joined


async def test_the_streams_of_a_run_share_one_subscription() -> None:
    bus = RunEventBus()
    bus.emit(RunEvent("run.state", {"state": "running"}))
    streams = EventStreams(poll_s=0.005, keepalive_s=5.0)
    first = streams.open(bus, run_id="run", client="a")
    second = streams.open(bus, run_id="run", client="b")
    headers = await asyncio.gather(_frames(first, 1), _frames(second, 1))
    assert all("event: run.state" in frames[0] for frames in headers)
    # The generation thread fills one queue for the run, however many watch it.
    assert bus.subscriber_count == 1 and len(streams) == 2

    bus.emit(RunEvent("run.progress", {"done": 1}))
    for response in (first, second):
        assert '"done":1' in (await _frames(response, 1))[0]
    # A tab opened later starts with the state, like the first one did.
    late = streams.open(bus, run_id="run", client="c")
    assert "event: run.state" in (await _frames(late, 1))[0]
    assert bus.subscriber_count == 1

    bus.close()
    for response in (first, second, late):
        assert [frame async for frame in response.body_iterator] == []
    await _until(
        lambda: len(streams) == 0 and bus.subscriber_count == 0 and not streams._hubs,
        "the streams and the hub to leave the bus",
    )


async def test_a_hub_leaves_the_bus_with_its_last_stream() -> None:
    bus = RunEventBus()
    streams = EventStreams(poll_s=0.005)
    response = streams.open(bus, run_id="run", client="a")
    bus.emit(RunEvent("run.progress", {"done": 1}))
    await _frames(response, 1)
    assert bus.subscriber_count == 1
    await response.body_iterator.aclose()
    await _until(
        lambda: bus.subscriber_count == 0 and len(streams) == 0, "the closed stream to leave"
    )
    # A response that is dropped before its body is read is released by its background task.
    unread = streams.open(bus, run_id="run", client="a")
    assert len(streams) == 1 and unread.background is not None
    await unread.background()
    await _until(
        lambda: len(streams) == 0 and bus.subscriber_count == 0, "the unread stream to leave"
    )


async def test_open_streams_are_limited() -> None:
    bus, other = RunEventBus(), RunEventBus()
    streams = EventStreams(per_run=2, per_client=3, total=5)
    held = [
        streams.open(bus, run_id="run", client="a"),
        streams.open(bus, run_id="run", client="b"),
    ]
    with pytest.raises(StreamLimitReached, match="on this run"):
        streams.open(bus, run_id="run", client="c")
    held += [streams.open(other, run_id=f"other{i}", client="a") for i in range(2)]
    with pytest.raises(StreamLimitReached, match="from this address"):
        streams.open(RunEventBus(), run_id="third", client="a")
    held.append(streams.open(other, run_id="third", client="z"))
    with pytest.raises(StreamLimitReached, match="on this server"):
        streams.open(RunEventBus(), run_id="fourth", client="y")
    assert len(streams) == 5 and streams.open_on("run") == 2

    async def end(response: Any) -> None:
        await response.body_iterator.aclose()
        await response.background()

    await end(held.pop(0))
    assert streams.open_on("run") == 1
    held.append(streams.open(bus, run_id="run", client="c"))  # the freed place
    for response in held:
        await end(response)
    assert len(streams) == 0


async def test_the_events_route_refuses_a_stream_over_the_limit(sitting: SimpleNamespace) -> None:
    state = sitting.app.state.qr
    state.streams = EventStreams(per_client=1)
    held = state.streams.open(state.registry.get("run").bus, run_id="run", client="127.0.0.1")
    refused = await sitting.client.get("/api/runs/run/events")
    assert refused.status_code == 429, refused.text
    assert refused.headers["Retry-After"] and "this address" in refused.json()["error"]["message"]
    assert held.background is not None
    await held.background()


# ── S-05: bundles ─────────────────────────────────────────────────────────────


def _frozen(tmp_path: Path) -> tuple[Store, str]:
    store = Store(tmp_path / "data")
    study_dir = store.freeze_study(_study(), "# prereg\n", study_id="study")
    return store, study_dir.study_id


def test_a_bundle_is_built_once_for_each_state_of_the_study(tmp_path: Path) -> None:
    store, study_id = _frozen(tmp_path)
    cache = BundleCache(store.root)
    assert cache.current(study_id) is None
    built = cache.build(study_id)
    assert built.is_file() and cache.current(study_id) == built == cache.build(study_id)
    assert f"{study_id}/study.json" in read_bundle(built)
    slim = cache.build(study_id, slim=True)
    assert slim != built and f"{study_id}/SLIM.md" in read_bundle(slim)
    # Built bundles are not part of the study: the next bundle does not hold them.
    assert not [name for name in read_bundle(cache.build(study_id)) if "_cache" in name]

    note = store.root.study(study_id).path / "runs" / "run_x" / "notes.json"
    note.parent.mkdir(parents=True)
    note.write_text('{"kept": true}\n', encoding="utf-8")
    assert cache.current(study_id) is None  # the study changed
    rebuilt = cache.build(study_id)
    assert rebuilt != built and f"{study_id}/runs/run_x/notes.json" in read_bundle(rebuilt)
    # What a download may still be reading stays for a while.
    assert built.is_file() and slim.is_file()


def test_the_bundle_state_follows_the_export_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, study_id = _frozen(tmp_path)
    study_dir = store.root.study(study_id)
    before = bundle_state(study_dir)
    assert before == bundle_state(study_dir)
    # A release that strips another key must not serve a bundle built without that rule.
    monkeypatch.setattr(
        "qr_llm_evals.store.bundle.STRIPPED_KEYS", frozenset({"host_token_hash", "owner_id"})
    )
    assert bundle_state(study_dir) != before


def test_built_bundles_are_pruned(tmp_path: Path) -> None:
    store, study_id = _frozen(tmp_path)
    now = [0.0]
    cache = BundleCache(store.root, clock=lambda: now[0])
    study_json = store.root.study(study_id).study_json

    def build_at(seconds: float) -> Path:
        now[0] = seconds
        study_json.write_text(study_json.read_text(encoding="utf-8") + " ", encoding="utf-8")
        path = cache.build(study_id)
        os.utime(path, (seconds, seconds))  # the file's time is the test clock's
        return path

    first = build_at(1_000.0)
    slim = cache.build(study_id, slim=True)
    os.utime(slim, (1_000.0, 1_000.0))
    second = build_at(1_000.0 + CACHE_SUPERSEDED_S / 2)
    assert first.is_file()  # replaced, and young enough to be mid-download
    third = build_at(1_000.0 + CACHE_SUPERSEDED_S * 2)
    assert not first.is_file() and not second.is_file() and third.is_file()
    # The slim bundle was replaced by nothing; it goes when nobody has asked for it for long.
    assert slim.is_file()
    last = build_at(1_000.0 + CACHE_UNUSED_S * 2)
    assert not slim.is_file() and not third.is_file() and last.is_file()


async def test_parallel_downloads_share_one_build(tmp_path: Path) -> None:
    store, study_id = _frozen(tmp_path)
    release = threading.Event()

    class SlowCache(BundleCache):
        def build(self, study_id: str, *, slim: bool = False) -> Path:
            release.wait(5.0)
            return super().build(study_id, slim=slim)

    downloads = BundleDownloads(SlowCache(store.root))
    waiting = [asyncio.create_task(downloads.path(study_id)) for _ in range(40)]
    await asyncio.sleep(0.2)
    release.set()
    paths = await asyncio.gather(*waiting)
    assert len(set(paths)) == 1 and downloads.built == 1
    assert await downloads.path(study_id) == paths[0] and downloads.built == 1
    assert (await downloads.path(study_id, slim=True)) != paths[0] and downloads.built == 2


async def test_the_bundle_route_serves_the_built_file(tmp_path: Path) -> None:
    store, run, app = test_api_studies._setup(tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        url = f"/api/studies/{run.study_id}/bundle.tar.zst"
        first = await client.get(url)
        assert first.status_code == 200, first.text
        assert int(first.headers["content-length"]) == len(first.content)
        assert f'"{run.study_id}.tar.zst"' in first.headers["content-disposition"]
        members = read_bundle(first.content)
        assert f"{run.study_id}/runs/{run.run_id}/run.json" in members
        assert not [name for name in members if "_cache" in name]
        again = await client.get(url)
        assert again.content == first.content
        downloads = app.state.qr.bundle_downloads()
        assert downloads.built == 1
        part = await client.get(url, headers={"Range": "bytes=0-9"})
        assert part.status_code == 206 and part.content == first.content[:10]
        assert downloads.built == 1
        assert (await client.get("/api/studies/s_nope/bundle.tar.zst")).status_code == 404


async def test_bundle_downloads_are_rate_limited(tmp_path: Path) -> None:
    store, run, app = test_api_studies._setup(tmp_path)
    app.state.qr.limiter = TokenBucketLimiter(rate_per_s=0.001, burst=2)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        url = f"/api/studies/{run.study_id}/bundle.tar.zst?parts=slim"
        statuses = [(await client.get(url)).status_code for _ in range(3)]
        assert statuses == [200, 200, 429]


# ── S-08.1 and S-08.5: the analysis ───────────────────────────────────────────


async def _analyse(client: httpx.AsyncClient, run_id: str) -> httpx.Response:
    return await client.post(
        f"/api/runs/{run_id}/analyse", headers={"X-Host-Token": "host_test_token"}
    )


async def test_analysis_asks_what_a_start_asks_of_the_owner(tmp_path: Path) -> None:
    store, run, app = test_api_studies._setup(tmp_path)
    state = app.state.qr
    owner = state.accounts.get_user(run.owner_id)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        state.accounts.set_disabled(owner.user_id, True)
        disabled = await _analyse(client, run.run_id)
        assert disabled.status_code == 403 and "disabled" in disabled.json()["error"]["message"]
        state.accounts.set_disabled(owner.user_id, False)

        # The summary of this study is written on the engine, which is charged.
        state.accounts.set_quota(owner.user_id, 1)
        state.ledger.record(
            UsageEvent(
                user_id=owner.user_id,
                run_id=run.run_id,
                kind="generation",
                model="qr-llm",
                prompt_tokens=100,
                completion_tokens=40,
                at=datetime(2026, 9, 15, tzinfo=UTC),
                charged=True,
            )
        )
        spent = await _analyse(client, run.run_id)
        assert spent.status_code == 403 and "quota" in spent.json()["error"]["message"]
        assert store.run(run.study_id, run.run_id).read_run().state == "complete"
        state.accounts.set_quota(owner.user_id, None)

        started = await _analyse(client, run.run_id)
        assert started.status_code == 202, started.text
        await test_api_studies._wait_complete(client, run.run_id)


async def test_a_partial_analysis_asks_the_account_but_not_the_quota(tmp_path: Path) -> None:
    """A partial analysis of a run that did not complete writes no summary, so nothing of
    it is charged: a spent quota does not hold it back, a disabled account does, and its
    starts count against the same limit as a full analysis."""
    store, run, app = test_api_studies._setup(tmp_path, state="paused")
    state = app.state.qr
    state.analysis_limiter = TokenBucketLimiter(rate_per_s=0.001, burst=1)
    owner = state.accounts.get_user(run.owner_id)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        state.accounts.set_disabled(owner.user_id, True)
        disabled = await _analyse(client, run.run_id)
        assert disabled.status_code == 403 and "disabled" in disabled.json()["error"]["message"]
        state.accounts.set_disabled(owner.user_id, False)

        state.accounts.set_quota(owner.user_id, 1)
        state.ledger.record(
            UsageEvent(
                user_id=owner.user_id,
                run_id=run.run_id,
                kind="generation",
                model="qr-llm",
                prompt_tokens=100,
                completion_tokens=40,
                at=datetime(2026, 9, 15, tzinfo=UTC),
                charged=True,
            )
        )
        started = await _analyse(client, run.run_id)
        assert started.status_code == 202, started.text
        assert started.json()["partial"] is True
        live = state.live_run(run.run_id)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and live.partial_analysis_running:
            await asyncio.sleep(0.02)
        assert not live.partial_analysis_running
        assert store.run(run.study_id, run.run_id).read_run().state == "paused"

        limited = await _analyse(client, run.run_id)
        assert limited.status_code == 429 and limited.headers["Retry-After"]


async def test_analysis_starts_are_limited_per_run(tmp_path: Path) -> None:
    store, run, app = test_api_studies._setup(tmp_path)
    app.state.qr.analysis_limiter = TokenBucketLimiter(rate_per_s=0.001, burst=2)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        for _ in range(2):
            assert (await _analyse(client, run.run_id)).status_code == 202
            await test_api_studies._wait_complete(client, run.run_id)
        limited = await _analyse(client, run.run_id)
        assert limited.status_code == 429 and limited.headers["Retry-After"]
        assert store.run(run.study_id, run.run_id).read_run().state == "complete"


async def test_provider_keys_are_dropped_when_the_analysis_has_its_summary(tmp_path: Path) -> None:
    store, run, app = test_api_studies._setup(tmp_path)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        live = app.state.qr.live_run(run.run_id)
        live.supply_keys({"anthropic": "sk-ant-" + "api03-hardening-0123456789abcdef"})
        assert live.read().keys_present["anthropic"] is True
        assert (await _analyse(client, run.run_id)).status_code == 202
        # The worker drops the keys before it stores "complete", which is what this waits for.
        await test_api_studies._wait_complete(client, run.run_id)
        assert live.secrets.get("anthropic") is None
        assert not any(live.read().keys_present.values())


async def test_provider_keys_stay_when_the_summary_model_failed(tmp_path: Path) -> None:
    store, run, app = test_api_studies._setup(tmp_path)
    app.state.qr.analysis_transport = httpx.MockTransport(lambda _request: httpx.Response(500))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        live = app.state.qr.live_run(run.run_id)
        live.supply_keys({"anthropic": "sk-ant-" + "api03-hardening-0123456789abcdef"})
        assert (await _analyse(client, run.run_id)).status_code == 202
        # The worker decides on the keys before it stores "complete", which is what this waits for.
        await test_api_studies._wait_complete(client, run.run_id)
        # The host can start the analysis again without typing the key again.
        assert live.secrets.get("anthropic") is not None


# ── S-08.2: login ─────────────────────────────────────────────────────────────


def test_known_clients_are_bounded() -> None:
    known = KnownClients(per_user=2, users=2)
    for address in ("a", "b", "c"):
        known.add("alice", address)
    assert not known.has("alice", "a") and known.has("alice", "b") and known.has("alice", "c")
    known.add("bob", "a")
    known.add("carol", "a")
    assert not known.has("alice", "c") and known.has("bob", "a") and known.has("carol", "a")
    assert not known.has("nobody", "a")


async def test_guesses_in_a_users_name_do_not_lock_the_user_out(tmp_path: Path) -> None:
    app = _app(_settings(tmp_path), limiter=TokenBucketLimiter(rate_per_s=0.001, burst=3))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        home = {"CF-Connecting-IP": "198.51.100.10"}
        resp = await c.post(
            f"{API}/auth/signup",
            json={"username": "alice", "password": PASSWORD, "api_key": KEY_A},
            headers=home,
        )
        assert resp.status_code == 201, resp.text
        # Somebody guesses in her name from other addresses until the name's bucket is empty.
        statuses = []
        for i in range(5):
            guess = await c.post(
                f"{API}/auth/login",
                json={"username": "alice", "password": f"guess-number-{i}"},
                headers={"CF-Connecting-IP": f"203.0.113.{i}"},
            )
            statuses.append(guess.status_code)
        assert statuses == [401, 401, 401, 429, 429]
        # Alice signs in from the address she has used before.
        mine = await c.post(
            f"{API}/auth/login", json={"username": "Alice", "password": PASSWORD}, headers=home
        )
        assert mine.status_code == 200, mine.text
        # From an address the account has never used, the name's bucket still holds.
        elsewhere = await c.post(
            f"{API}/auth/login",
            json={"username": "alice", "password": PASSWORD},
            headers={"CF-Connecting-IP": "192.0.2.77"},
        )
        _error(elsewhere, 429)


# ── S-08.3: password cost ─────────────────────────────────────────────────────


def test_passwords_are_hashed_at_the_recommended_cost() -> None:
    assert SCRYPT_N == 2**17
    stored = hash_password(PASSWORD)
    assert stored.split("$")[1:4] == [str(2**17), "8", "1"]
    assert verify_password(PASSWORD, stored) and not verify_password(PASSWORD + "x", stored)
    # A hash made at the earlier cost still verifies and is stored again at the next login.
    earlier = hash_password(PASSWORD, n=2**14)
    assert verify_password(PASSWORD, earlier) and needs_rehash(earlier) and not needs_rehash(stored)


# ── S-08.4: custom model hosts ────────────────────────────────────────────────


def _custom(base_url: str) -> ModelRef:
    return ModelRef(
        id=f"custom:{base_url}#some-model",
        family="external",
        provider="custom",
        served_name="some-model",
    )


@pytest.mark.parametrize(
    ("addresses", "refused"),
    [
        (["93.184.216.34"], False),
        (["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"], False),
        (["127.0.0.1"], True),
        (["10.0.0.5"], True),
        (["192.168.1.20"], True),
        (["169.254.169.254"], True),
        (["::1"], True),
        (["fe80::1%eth0"], True),
        (["93.184.216.34", "10.0.0.5"], True),  # one private address is enough
        ([], True),
        (["not an address"], True),
    ],
)
def test_a_custom_host_must_resolve_to_public_addresses(
    addresses: list[str], refused: bool
) -> None:
    asked: list[str] = []

    def resolve(host: str) -> list[str]:
        asked.append(host)
        return addresses

    state: Any = SimpleNamespace(
        settings=SimpleNamespace(vllm_origin="http://stub", edge_origin="https://edge.example"),
        resolve_host=resolve,
    )
    problem = _custom_problem(state, _custom("https://models.example.org/v1"))
    assert asked == ["models.example.org"]
    assert (problem is not None) is refused
    if refused:
        assert problem is not None and "private network" in problem


def test_a_custom_host_that_does_not_resolve_is_refused() -> None:
    def resolve(host: str) -> list[str]:
        raise LookupError(f"{host} does not resolve")

    state: Any = SimpleNamespace(
        settings=SimpleNamespace(vllm_origin="http://stub", edge_origin="https://edge.example"),
        resolve_host=resolve,
    )
    problem = _custom_problem(state, _custom("https://models.example.org/v1"))
    assert problem is not None and "must resolve" in problem
    # A literal address is not looked up.
    assert _custom_problem(state, _custom("https://93.184.216.34/v1")) is None
    assert _custom_problem(state, _custom("https://10.0.0.5/v1")) is not None


def test_the_resolver_finds_this_machine_and_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert set(resolve_addresses("localhost")) & {"127.0.0.1", "::1"}

    # A name that does not resolve, without asking a real DNS server.
    def no_such_host(*args: Any, **kwargs: Any) -> Any:
        raise socket.gaierror(11001, "getaddrinfo failed")

    monkeypatch.setattr(socket, "getaddrinfo", no_such_host)
    with pytest.raises(LookupError, match=r"^no-such-host\.invalid does not resolve$"):
        resolve_addresses("no-such-host.invalid")


# ── S-08.6: run ids ───────────────────────────────────────────────────────────


async def test_a_malformed_run_id_is_not_found_without_a_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run, app = test_api_studies._setup(tmp_path)

    def no_scan() -> list[str]:
        raise AssertionError("a malformed run id scanned the studies")

    monkeypatch.setattr(store, "study_ids", no_scan)
    for bad in ("..", "a..b", "run id", "-run", "x" * 200, "run\\x"):
        assert store.find_run(bad) is None
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        for path in ("/api/runs/a..b", "/api/runs/run%20id", "/api/runs/a..b/events"):
            response = await client.get(path)
            assert response.status_code == 404, response.text
            assert response.json()["error"]["type"] == "not_found_error"
        assert (await client.get(f"/api/runs/{run.run_id}")).status_code == 200


# ── S-08.7: request bodies ────────────────────────────────────────────────────


async def test_a_request_body_over_the_limit_is_refused(tmp_path: Path) -> None:
    app = _app(_settings(tmp_path))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        big = json.dumps({"username": "alice", "password": "x" * (MAX_BODY_BYTES + 1)})
        declared = await c.post(
            f"{API}/auth/login", content=big, headers={"Content-Type": "application/json"}
        )
        err = _error(declared, 413)
        assert err["type"] == "invalid_request_error" and "larger than" in err["message"]

        async def chunks() -> AsyncIterator[bytes]:  # no Content-Length: counted as it is read
            data = big.encode()
            for start in range(0, len(data), 65536):
                yield data[start : start + 65536]

        streamed = await c.post(
            f"{API}/auth/login", content=chunks(), headers={"Content-Type": "application/json"}
        )
        _error(streamed, 413)
        # A body of ordinary size is not touched.
        await _signup(c)
        ok = await c.post(f"{API}/auth/login", json={"username": "alice", "password": PASSWORD})
        assert ok.status_code == 200, ok.text


# ── S-08.8: what ships to the browser ─────────────────────────────────────────


def test_the_web_build_ships_no_source_maps() -> None:
    config = (ROOT / "apps" / "web" / "vite.config.ts").read_text(encoding="utf-8")
    assert "sourcemap: false" in config and "sourcemap: true" not in config
