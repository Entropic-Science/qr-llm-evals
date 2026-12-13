"""One card gate for the backend, and one generating run at a time.

The entropy server has two cards. The limit of two card-drawing replies in
flight is the backend's and not a run's: every orchestrator and the readiness
check draw through one gate (``AppState.card_gate``), a second run is refused
while another one generates (``RunRegistry.entering``), and a readiness check
made meanwhile stands in the generating run's line for a card.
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
from qr_llm_evals.api.app import create_app
from qr_llm_evals.api.deps import sha256_hex
from qr_llm_evals.api.registry import LiveRun, RunRegistry
from qr_llm_evals.cards.loader import load_cards
from qr_llm_evals.cards.schedule import CARD_STREAMS
from qr_llm_evals.client.card_gate import CardGate, CardsBusy
from qr_llm_evals.client.openai_client import OpenAIClient
from qr_llm_evals.config import Settings, load_settings
from qr_llm_evals.keys.secrets import SecretBag
from qr_llm_evals.keys.verify import FileKeyVerifier
from qr_llm_evals.models.schema import StudyConfig, config_hash
from qr_llm_evals.readiness.check import ReadinessConfig, busy_warning, run_readiness
from qr_llm_evals.readiness.probe import DEFAULT_CARD_WAIT_S, EngineProbe, probe_context
from qr_llm_evals.runner import RunControl, RunnerConfig
from qr_llm_evals.runner.control import RunControlError
from qr_llm_evals.runner.events import EventSink, NullEventSink
from qr_llm_evals.store import Run, RunStore, Store
from stub_engine import StubEngine
from test_api import (
    ANTHROPIC_SECRET,
    API,
    FIXTURES,
    GOOD_KEY,
    Harness,
    _assert_envelope,
    _auth,
    _study_dict,
)
from test_card_gate import CONTROL, QUANTUM, designed_study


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
        assert live.generating, "its set in flight is still finishing"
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


# ── one gate for every run ───────────────────────────────────────────────────


def _smoke_orchestrator(
    tmp_path: Path, name: str, engine: StubEngine, gate: CardGate | None
) -> Any:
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
            vllm_origin="http://stub",
            max_inflight=4,
            repo_root=h.FIXTURES,
            token_log_dir=str(engine.token_log_dir),
            token_log_wait_s=0.0,
        ),
        tier0_source="engine_log",
        perf=time.perf_counter,
        card_gate=gate,
    )


def _run_together(*orchestrators: Any) -> None:
    threads = [threading.Thread(target=orch.run, daemon=True) for orch in orchestrators]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
        assert not thread.is_alive()


def test_two_runs_on_one_gate_never_have_more_than_two_card_replies_in_flight(
    tmp_path: Path,
) -> None:
    """Each run alone keeps two quantum replies in flight; together they still keep two."""
    engine = StubEngine(chunk_delay_s=0.004, token_log_dir=tmp_path / "logs")
    gate = CardGate(CARD_STREAMS)
    first = _smoke_orchestrator(tmp_path, "run_a", engine, gate)
    second = _smoke_orchestrator(tmp_path, "run_b", engine, gate)
    _run_together(first, second)
    assert first.run_record.state == second.run_record.state == "complete"
    assert engine.peak_open[QUANTUM] == CARD_STREAMS
    assert engine.peak_open[CONTROL] >= 1
    assert gate.in_use == 0 and gate.waiting == 0


def test_without_a_shared_gate_two_runs_would_draw_four_streams_from_two_cards(
    tmp_path: Path,
) -> None:
    """What the shared gate prevents: every orchestrator with a gate of its own."""
    engine = StubEngine(chunk_delay_s=0.02, token_log_dir=tmp_path / "logs")
    _run_together(
        _smoke_orchestrator(tmp_path, "run_a", engine, None),
        _smoke_orchestrator(tmp_path, "run_b", engine, None),
    )
    assert engine.peak_open[QUANTUM] > CARD_STREAMS


# ── the readiness check stands in the same line ─────────────────────────────


def _probe(engine: StubEngine, gate: CardGate | None, wait_s: float) -> tuple[EngineProbe, Any]:
    study = designed_study(quantum=1, seeds=(1,))
    probe = EngineProbe(
        OpenAIClient("http://stub", transport=engine.transport),
        {model.id: model for model in study.models},
        conditioning=study.conditioning,
        card_gate=gate,
        card_wait_s=wait_s,
    )
    return probe, {arm.source: arm for arm in study.arms}


def test_a_probe_of_a_quantum_arm_holds_a_card_and_gives_up_when_none_comes_free(
    tmp_path: Path,
) -> None:
    engine = StubEngine(token_log_dir=tmp_path / "logs")
    gate = CardGate(CARD_STREAMS)
    probe, arms = _probe(engine, gate, wait_s=0.05)
    ctx = probe_context("p")

    # A free card: the probe holds it while it is in flight and gives it back.
    held_during: list[int] = []

    def watching(request: httpx.Request) -> httpx.Response:
        held_during.append(gate.in_use)
        return engine.handle(request)

    probe._client = OpenAIClient("http://stub", transport=httpx.MockTransport(watching))
    assert probe.generate(arms["qrng"], ctx, request_id="readiness/q/1").accepted
    assert held_during == [1] and gate.in_use == 0 and probe.card_waits == 0

    # A run holds both cards: a control probe needs none, a quantum probe gets none.
    run_holds = [gate.queue(), gate.queue()]
    assert all(gate.acquire(place, 0.0) for place in run_holds)
    sent = len(held_during)
    assert probe.generate(arms["prng_uniform"], ctx, request_id="readiness/c/1").accepted
    with pytest.raises(CardsBusy, match="no card of the entropy server became free"):
        probe.generate(arms["qrng"], ctx, request_id="readiness/q/2")
    assert len(held_during) == sent + 1, "the quantum probe was never sent"
    assert gate.waiting == 0, "the probe left the line"

    # The run's reply ends meanwhile: the probe waited, was sent, and is counted.
    freed = threading.Timer(0.05, gate.release)
    freed.start()
    patient, _ = _probe(engine, gate, wait_s=10.0)
    assert patient.generate(arms["qrng"], ctx, request_id="readiness/q/3").accepted
    freed.join()
    assert patient.card_waits == 1 and gate.in_use == 1
    gate.release()


def test_a_probe_without_a_gate_is_sent_as_before(tmp_path: Path) -> None:
    probe, arms = _probe(StubEngine(token_log_dir=tmp_path / "logs"), None, wait_s=0.0)
    assert probe.generate(arms["qrng"], probe_context("p"), request_id="readiness/q/1").accepted


def test_a_check_beside_a_generating_run_says_that_its_probes_waited(tmp_path: Path) -> None:
    assert busy_warning(0) is None
    study = designed_study(quantum=1, seeds=(1,))
    engine = StubEngine(token_log_dir=tmp_path / "logs")
    config = ReadinessConfig(
        vllm_origin="http://stub", token_log_dir=str(tmp_path / "logs"), card_wait_s=10.0
    )
    gate = CardGate(CARD_STREAMS)
    quiet = run_readiness(study, config, transport=engine.transport, card_gate=gate)
    assert quiet.arms["qrng_a"].available, quiet.arms["qrng_a"].reason
    assert not [w for w in quiet.warnings if "waited for a card" in w]
    assert gate.in_use == 0

    # A run holds both cards and gives one back a moment later.
    run_holds = [gate.queue(), gate.queue()]
    assert all(gate.acquire(place, 0.0) for place in run_holds)
    freed = threading.Timer(0.1, gate.release)
    freed.start()
    busy = run_readiness(study, config, transport=engine.transport, card_gate=gate)
    freed.join()
    (warning,) = [w for w in busy.warnings if "waited for a card" in w]
    assert "tokens per second are those of an engine that was busy" in warning
    assert busy.arms["qrng_a"].available
    assert gate.in_use == 1
    gate.release()


def test_the_default_wait_for_a_card_is_a_minute() -> None:
    # Below the 100 seconds after which the tunnel in front of the API ends a request.
    assert DEFAULT_CARD_WAIT_S == 60.0
    assert ReadinessConfig(vllm_origin="http://stub").card_wait_s == DEFAULT_CARD_WAIT_S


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
    harness = Harness(settings, engine=StubEngine(chunk_delay_s=0.05))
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
            _wait(lambda: not live.thread_alive)
            assert (await _control(client, second, second_host, "start")).status_code == 200


async def test_a_readiness_check_that_gets_no_card_is_refused_with_409(
    settings: Settings,
) -> None:
    harness = Harness(settings)
    harness.state.card_wait_s = 0.05
    async with harness.app.router.lifespan_context(harness.app):
        transport = httpx.ASGITransport(app=harness.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            gate = harness.state.card_gate
            assert gate.streams == CARD_STREAMS
            # Free cards: the check passes and leaves the gate as it found it.
            ok = await client.post(
                f"{API}/readiness", json={"config": _study_dict()}, headers=_auth()
            )
            assert ok.status_code == 200, ok.text
            assert gate.in_use == 0 and gate.waiting == 0

            # A generating run holds both cards for longer than the check waits.
            run_holds = [gate.queue(), gate.queue()]
            assert all(gate.acquire(place, 0.0) for place in run_holds)
            busy = await client.post(
                f"{API}/readiness", json={"config": _study_dict()}, headers=_auth()
            )
            err = _assert_envelope(busy, 409, "readiness_error")
            assert err["param"] == "cards"
            assert "no card became free within 0 seconds" in err["message"]
            assert "Make the check when that run is paused or has finished" in err["message"]
            assert gate.in_use == 2 and gate.waiting == 0
            # A launch makes the check itself and is refused the same way.
            launch = await client.post(
                f"{API}/runs",
                json={
                    "config": _study_dict(),
                    "kind": "pilot",
                    "provider_keys": {"anthropic": ANTHROPIC_SECRET},
                },
                headers=_auth(),
            )
            assert launch.status_code == 409 and "no card became free" in launch.text
            for _ in run_holds:
                gate.release()


async def test_the_backends_factory_gives_every_orchestrator_the_backends_gate(
    settings: Settings,
) -> None:
    store = Store(settings.data_dir)
    app = create_app(
        settings,
        store=store,
        verifier=FileKeyVerifier(settings.keys_file),
        cards=load_cards(FIXTURES / "evals"),
        repo_root=FIXTURES,
    )
    state = app.state.qr
    config = h.study()
    study_id = store.freeze_study(config, "# prereg" + chr(10)).study_id
    built = []
    for run_id in ("run_a", "run_b"):
        run_store = store.create_run(
            Run(
                run_id=run_id,
                study_id=study_id,
                kind="pilot",
                created_at=h.NOW,
                key_name="test",
                host_token_hash=h.H,
                config_hash=config_hash(config),
            )
        )
        built.append(
            state.orchestrator_factory(run_store, SecretBag(), RunControl(), NullEventSink())
        )
    assert all(watched.orchestrator._card_gate is state.card_gate for watched in built)
    assert state.card_gate.streams == CARD_STREAMS
