"""One generating run at a time on a backend, and no readiness check beside it.

A run's streams are the limit on requests in flight shared over its arms, so
a second run is refused while another one generates
(``RunRegistry.entering``). A readiness check generates on the engine as
well: one that is made for no run is refused while a run generates or is
being started (``RunRegistry.busy``), and a run is not started while such a
check generates. No reply waits for a card of the entropy server.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import run_check_helpers as h
from api_helpers import (
    ANTHROPIC_SECRET,
    API,
    GOOD_KEY,
    Harness,
    _assert_envelope,
    _auth,
    _study_dict,
)
from qr_llm_evals.api.deps import sha256_hex
from qr_llm_evals.api.host_lock import HostLock
from qr_llm_evals.api.registry import LiveRun, RunRegistry
from qr_llm_evals.config import Settings, load_settings
from qr_llm_evals.keys.secrets import SecretBag
from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.runner import RunControl, RunnerConfig
from qr_llm_evals.runner.control import RunControlError
from qr_llm_evals.runner.events import EventSink
from qr_llm_evals.store import Run, RunStore
from runner_helpers import CONTROL, QUANTUM, designed_study
from stub_engine import StubEngine


def _wait(done: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, "the condition was never met"
        time.sleep(0.005)


# ── which run is in the way ──────────────────────────────────────────────────


class _Generating:
    """A runnable that generates like an orchestrator, as far as the registry can see.

    It keeps one reply in flight until it is paused or told to go on, waits
    while it is paused, and leaves its generation phases when ``judge`` is
    set. An abort ends it.
    """

    def __init__(self, run_store: RunStore, control: RunControl) -> None:
        self.run_store = run_store
        self.control = control
        self.started = threading.Event()
        self.judge = threading.Event()

    def run(self) -> Run:
        self.run_store.update_run(lambda run: run.model_copy(update={"state": "running"}))
        while not self.control.aborted and not self.judge.is_set():
            if self.control.paused:
                time.sleep(0.002)
                continue
            with self.control.starting(), self.control.in_flight():
                self.started.set()
                while not (self.control.paused or self.control.aborted or self.judge.is_set()):
                    time.sleep(0.002)
        if self.judge.is_set():
            self.control.end_generation()
        while not self.control.aborted:
            time.sleep(0.002)
        return self.run_store.update_run(lambda run: run.model_copy(update={"state": "aborted"}))


def _register(tmp_path: Path, registry: RunRegistry, run_id: str) -> tuple[LiveRun, list[Any]]:
    rs = h.run_store(tmp_path / run_id, h.study(), run_id)
    live = registry.register(rs, SecretBag())
    built: list[_Generating] = []
    live.factory = lambda store, bag, control, sink: (  # type: ignore[attr-defined]
        built.append(_Generating(store, control)) or built[-1]
    )
    return live, built


def _enter(registry: RunRegistry, live: LiveRun, action: str) -> None:
    """What ``POST /runs/{id}/control`` does for a start or a resume, without the readiness check."""
    factory: Callable[[RunStore, SecretBag, RunControl, EventSink], Any] = live.factory  # type: ignore[attr-defined]
    with registry.entering(live, action):  # type: ignore[arg-type]
        if action == "start":
            live.start(factory)
        else:
            live.resume(factory)


def test_a_second_run_is_refused_while_another_generates_and_the_refusal_names_it(
    tmp_path: Path,
) -> None:
    registry = RunRegistry()
    first, first_work = _register(tmp_path, registry, "run_first")
    second, second_work = _register(tmp_path, registry, "run_second")
    try:
        _enter(registry, first, "start")
        assert first_work[0].started.wait(5)
        assert first.generating and registry.generating() == ["run_first"]
        assert registry.generating(besides=first) == []

        with pytest.raises(RunControlError) as refused:
            _enter(registry, second, "start")
        assert "run run_first is generating on this backend" in str(refused.value)
        assert "one run generates at a time" in str(refused.value)
        assert "then start this run" in str(refused.value)
        assert not second_work, "no orchestrator was built for the run that was refused"
        assert second.read().state == "created"

        # A pause does not free the backend while a reply of the run is still in flight.
        first_work[0].started.clear()
        first.control.pause()
        _wait(lambda: first.at_rest)
        assert first.thread_alive and not first.generating

        # Paused with nothing in flight: the other run may generate.
        _enter(registry, second, "start")
        assert second_work[0].started.wait(5) and second.generating
        # And now the first cannot go on beside it. Its resume is asked like a start.
        with pytest.raises(RunControlError, match="run run_second is generating") as held:
            _enter(registry, first, "resume")
        assert "then resume this run" in str(held.value)
        assert first.control.paused, "the refused resume lifted no pause"

        # Past its generation (judging, computing) a run is in nobody's way.
        second_work[0].judge.set()
        _wait(lambda: not second.generating)
        assert second.thread_alive
        _enter(registry, first, "resume")
        assert first_work[0].started.wait(5) and first.generating
    finally:
        registry.close_all()


def test_a_run_of_another_instance_on_the_box_is_in_the_way_until_its_generation_ends(
    tmp_path: Path,
) -> None:
    """The main service and a pilot share one engine: a lock file keeps one run generating."""
    lock_file = tmp_path / "lock" / "generating.lock"
    main = RunRegistry(host_lock=HostLock(lock_file, instance="main"))
    pilot = RunRegistry(host_lock=HostLock(lock_file, instance="pilot"))
    canary, canary_work = _register(tmp_path, pilot, "run_canary")
    smoke, smoke_work = _register(tmp_path, main, "run_smoke")
    try:
        _enter(pilot, canary, "start")
        assert canary_work[0].started.wait(5)
        assert pilot.host_lock is not None and pilot.host_lock.held
        assert not pilot.release_host_if_idle(), "a generating run keeps the lock"

        with pytest.raises(
            RunControlError, match="another instance of the backend on this box is generating"
        ):
            _enter(main, smoke, "start")
        assert not smoke_work and smoke.read().state == "created"
        assert main.host_lock is not None and not main.host_lock.held

        canary_work[0].judge.set()
        _wait(lambda: not canary.generating)
        assert pilot.release_host_if_idle() and not pilot.host_lock.held
        _enter(main, smoke, "start")
        assert smoke_work[0].started.wait(5) and main.host_lock.held
    finally:
        pilot.close_all()
        main.close_all()


def test_a_run_that_is_paused_but_still_has_a_reply_in_flight_is_in_the_way(
    tmp_path: Path,
) -> None:
    registry = RunRegistry()
    live = registry.register(h.run_store(tmp_path, h.study()), SecretBag())
    release = threading.Event()

    class _Slow:
        def __init__(self, control: RunControl) -> None:
            self.control = control

        def run(self) -> Run:
            with self.control.in_flight():
                release.wait(10)
            while not self.control.aborted:
                time.sleep(0.002)
            return live.read()

    try:
        live.start(lambda store, bag, control, sink: _Slow(control))
        _wait(lambda: live.control.in_flight_count == 1)
        live.control.pause()
        assert live.generating, "its reply in flight is still finishing"
        release.set()
        _wait(lambda: not live.generating)
    finally:
        release.set()
        registry.close_all()


def test_one_start_or_resume_is_under_way_on_a_backend_at_a_time(tmp_path: Path) -> None:
    registry = RunRegistry()
    first, _ = _register(tmp_path, registry, "run_first")
    second, _ = _register(tmp_path, registry, "run_second")
    with (
        registry.entering(first, "start"),
        pytest.raises(RunControlError, match="run run_first is being started or resumed"),
        registry.entering(second, "start"),
    ):
        pass
    with registry.entering(second, "start"):
        pass  # free again
    # A refusal for the run in the way leaves the backend free as well.
    with (
        pytest.raises(RunControlError, match="already being started or resumed"),
        registry.entering(first, "resume"),
        first.entering(),
    ):
        pass
    with registry.entering(first, "start"):
        pass


def test_the_orchestrator_says_when_its_generation_is_over(tmp_path: Path) -> None:
    config = h.study()
    rs = h.run_store(tmp_path, config)
    control = RunControl()
    seen: list[bool] = []
    engine = StubEngine()

    def watching(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            seen.append(control.generation_over)
        return engine.handle(request)

    orch = h.orchestrator(
        rs,
        config,
        {h.CARD: h.card(judged=True)},
        SimpleNamespace(transport=httpx.MockTransport(watching)),
        control=control,
    )
    assert orch.run().state == "complete"
    assert seen and not any(seen), "no reply is generated after the mark"
    assert control.generation_over

    # A run that a check stopped, or that was aborted, never reached its judge phase.
    stopped = RunControl()
    rs2 = h.run_store(tmp_path / "aborted", config, "run2")
    orch2 = h.orchestrator(rs2, config, {h.CARD: h.card()}, StubEngine(), control=stopped)
    stopped.abort()
    assert orch2.run().state == "aborted" and not stopped.generation_over


# ── what a readiness check must not generate beside ─────────────────────────


def test_busy_names_the_run_that_generates_and_the_run_that_is_being_started(
    tmp_path: Path,
) -> None:
    registry = RunRegistry()
    first, first_work = _register(tmp_path, registry, "run_first")
    second, _ = _register(tmp_path, registry, "run_second")
    try:
        assert registry.busy() == []
        # Being started: its readiness check is made, its thread is not alive yet.
        with registry.entering(first, "start"):
            assert registry.generating() == []
            assert registry.busy() == ["run_first"]
            # The check of that start itself is not in its own way.
            assert registry.busy(besides=first) == []
            assert registry.busy(besides=second) == ["run_first"]
        assert registry.busy() == []
        _enter(registry, first, "start")
        assert first_work[0].started.wait(5)
        assert registry.busy() == ["run_first"] and registry.busy(besides=first) == []
        first.control.pause()
        _wait(lambda: first.at_rest)
        assert registry.busy() == [], "paused with nothing in flight"
    finally:
        registry.close_all()


# ── two runs side by side is what the rule prevents ─────────────────────────


def _smoke_orchestrator(tmp_path: Path, name: str, engine: StubEngine) -> Any:
    # Arm ids of its own: a request is named after its arm, and the stub engine
    # counts the open streams by request.
    data = designed_study(quantum=1, seeds=(1,)).model_dump(mode="json")
    for arm in data["arms"]:
        arm["id"] = f"{arm['id']}_{name}"
    config = StudyConfig.model_validate(data)
    assert engine.token_log_dir is not None
    return h.orchestrator(
        h.run_store(tmp_path / name, config, name),
        config,
        {h.CARD: h.card(judged=False)},
        engine,
        runner_config=RunnerConfig(
            priority=0,
            vllm_origin="http://stub",
            max_inflight=4,
            repo_root=h.FIXTURES,
            token_log_dir=str(engine.token_log_dir),
            token_log_wait_s=0.0,
        ),
        tier0_source="engine_log",
        perf=time.perf_counter,
    )


def test_nothing_in_the_runner_holds_a_second_run_back_so_the_registry_must(
    tmp_path: Path,
) -> None:
    """Two orchestrators at once put twice a run's streams on the engine and the cards."""
    # The first reply of each of the eight streams waits until all eight are open.
    engine = StubEngine(together=8, token_log_dir=tmp_path / "logs")
    runs = [_smoke_orchestrator(tmp_path, name, engine) for name in ("run_a", "run_b")]
    threads = [threading.Thread(target=orch.run, daemon=True) for orch in runs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
        assert not thread.is_alive()
    assert all(orch.run_record.state == "complete" for orch in runs)
    # Each run alone has two quantum streams under its limit of four.
    assert engine.peak_open[QUANTUM] == 4 and engine.peak_open[CONTROL] == 4


# ── through the API ──────────────────────────────────────────────────────────


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    keys = tmp_path / "api-keys.json"
    keys.write_text(
        json.dumps([{"name": "alice", "key_sha256": sha256_hex(GOOD_KEY)}]), encoding="utf-8"
    )
    return load_settings(
        {
            "QR_EVALS_ALLOW_KEY_LAUNCH": "1",
            "QR_EVALS_DATA_DIR": str(tmp_path / "data"),
            "QR_EVALS_KEYS_FILE": str(keys),
            "QR_EVALS_MAX_ACTIVE_RUNS_PER_KEY": "2",
            "QR_EVALS_MAX_INFLIGHT": "2",
            "QR_EVALS_VLLM_ORIGIN": "http://stub",
            "QR_EVALS_TOKEN_LOG_DIR": str(tmp_path / "token-log"),
            "QR_EVALS_SHUTDOWN_DRAIN_S": "0",
        }
    )


async def _launch(client: httpx.AsyncClient, title: str) -> tuple[str, dict[str, str]]:
    payload = {
        "config": _study_dict(title=title),
        "kind": "pilot",
        "provider_keys": {"anthropic": ANTHROPIC_SECRET},
    }
    resp = await client.post(f"{API}/runs", json=payload, headers=_auth())
    assert resp.status_code == 201, resp.text
    data = resp.json()
    return data["run_id"], {"X-Host-Token": data["host_token"]}


async def _control(
    client: httpx.AsyncClient, run_id: str, host: dict[str, str], action: str
) -> httpx.Response:
    return await client.post(f"{API}/runs/{run_id}/control", json={"action": action}, headers=host)


async def test_the_api_refuses_a_second_generating_run_with_409_and_its_id(
    settings: Settings,
) -> None:
    harness = Harness(settings, engine=StubEngine(hold=True))
    async with harness.app.router.lifespan_context(harness.app):
        transport = httpx.ASGITransport(app=harness.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            first, first_host = await _launch(client, "The first study")
            second, second_host = await _launch(client, "The second study")
            assert (await _control(client, first, first_host, "start")).status_code == 200
            live = harness.state.registry.get(first)
            assert live is not None
            _wait(lambda: live.generating)

            refused = await _control(client, second, second_host, "start")
            err = _assert_envelope(refused, 409)
            assert f"run {first} is generating on this backend" in err["message"]
            assert err["param"] == "action"
            view = (await client.get(f"{API}/runs/{second}")).json()
            assert view["run"]["state"] == "created" and view["live"] is False
            sent_before = len(harness.readiness_engine.requests)

            # Nothing of the refused start reached the engine: no readiness check was made.
            again = await _control(client, second, second_host, "start")
            assert again.status_code == 409
            assert len(harness.readiness_engine.requests) == sent_before

            assert (await _control(client, first, first_host, "abort")).status_code == 200
            harness.engine.stop_holding()
            _wait(lambda: not live.thread_alive)
            assert (await _control(client, second, second_host, "start")).status_code == 200


async def test_a_readiness_check_is_refused_beside_a_generating_run_and_sends_nothing(
    settings: Settings,
) -> None:
    # Replies held, so that the run still generates while the checks are refused.
    harness = Harness(settings, engine=StubEngine(hold=True))
    async with harness.app.router.lifespan_context(harness.app):
        transport = httpx.ASGITransport(app=harness.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Nothing generates: the check is made.
            ok = await client.post(
                f"{API}/readiness", json={"config": _study_dict()}, headers=_auth()
            )
            assert ok.status_code == 200, ok.text

            first, first_host = await _launch(client, "The first study")
            assert (await _control(client, first, first_host, "start")).status_code == 200
            live = harness.state.registry.get(first)
            assert live is not None
            _wait(lambda: live.generating)
            sent_before = len(harness.readiness_engine.requests)

            busy = await client.post(
                f"{API}/readiness",
                json={"config": _study_dict(title="Another study")},
                headers=_auth(),
            )
            err = _assert_envelope(busy, 409, "readiness_error")
            assert err["param"] == "engine"
            assert f"run {first} is generating on this backend" in err["message"]
            assert "Make the check when that run is paused or has finished" in err["message"]
            # A launch makes the check itself and is refused the same way.
            launch = await client.post(
                f"{API}/runs",
                json={
                    "config": _study_dict(title="Another study"),
                    "kind": "pilot",
                    "provider_keys": {"anthropic": ANTHROPIC_SECRET},
                },
                headers=_auth(),
            )
            assert launch.status_code == 409 and f"run {first} is generating" in launch.text
            assert len(harness.readiness_engine.requests) == sent_before, "no probe was sent"

            # Once the run generates no more, the check is made again.
            assert (await _control(client, first, first_host, "abort")).status_code == 200
            harness.engine.stop_holding()
            _wait(lambda: not live.thread_alive)
            again = await client.post(
                f"{API}/readiness",
                json={"config": _study_dict(title="Another study")},
                headers=_auth(),
            )
            assert again.status_code == 200, again.text


async def test_a_run_is_not_started_while_a_readiness_check_generates(
    settings: Settings,
) -> None:
    harness = Harness(settings, engine=StubEngine())
    async with harness.app.router.lifespan_context(harness.app):
        transport = httpx.ASGITransport(app=harness.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            run_id, host = await _launch(client, "The first study")
            # A check of another study holds the engine, as `make_report` does.
            engine_lock = harness.state.reports.engine
            assert engine_lock.acquire(blocking=False)
            try:
                refused = await _control(client, run_id, host, "start")
                err = _assert_envelope(refused, 409)
                assert "a readiness check is generating on the engine" in err["message"]
                assert "start this run when the check has ended" in err["message"]
                view = (await client.get(f"{API}/runs/{run_id}")).json()
                assert view["run"]["state"] == "created" and view["live"] is False
            finally:
                engine_lock.release()
            assert (await _control(client, run_id, host, "start")).status_code == 200
            assert not engine_lock.locked(), "the start gave the engine back"
            assert (await _control(client, run_id, host, "abort")).status_code == 200
