"""Helpers shared by test files (moved out of test_api.py; a test file imports no other test file)."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI

from qr_llm_evals.api import create_app
from qr_llm_evals.api.deps import AppState
from qr_llm_evals.api.ratelimit import TokenBucketLimiter
from qr_llm_evals.cards import load_cards
from qr_llm_evals.config import Settings
from qr_llm_evals.keys.secrets import SecretBag
from qr_llm_evals.keys.verify import FileKeyVerifier
from qr_llm_evals.runner import Orchestrator, RunControl, RunnerConfig
from qr_llm_evals.runner.events import EventSink
from qr_llm_evals.store import Store
from qr_llm_evals.store.store import RunStore
from stub_engine import StubEngine, StubJudge

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "registry"


NOW = datetime(2026, 9, 14, 12, 0, tzinfo=UTC)


GOOD_KEY = "qrk_" + "good_key_0123456789abcdef"


ANTHROPIC_SECRET = "sk-ant-" + "api03-supersecret-0123456789"


API = "/api"


def _study_dict(**overrides: Any) -> dict[str, Any]:
    model = {"id": "qr-llm", "family": "qr_llm", "provider": "qr_server", "served_name": "qr-llm"}
    base: dict[str, Any] = {
        "title": "API test study",
        "authors": ["Entropic Science"],
        "contact": "hello@entropic.science",
        "created_at": NOW.isoformat(),
        "models": [model],
        "arms": [
            {"id": "qrng", "model": "qr-llm", "sampling": "creative", "source": "qrng"},
            {
                "id": "prng_seed_7",
                "model": "qr-llm",
                "sampling": "creative",
                "source": "prng_seeded",
                "study_seed": 7,
            },
        ],
        "cards": [{"card_id": "stub_free"}],
        "judge": {"model": "claude-sonnet-4-6"},
        "narrative_model": model,
    }
    base.update(overrides)
    return base


class Harness:
    """One app + the stub services behind it."""

    def __init__(self, settings: Settings, *, engine: StubEngine | None = None, **app: Any) -> None:
        """``app`` goes to ``create_app`` (a ``readiness_checker``, for one)."""
        self.settings = settings
        self.engine = engine or StubEngine()
        assert settings.token_log_dir is not None
        self.engine.token_log_dir = Path(settings.token_log_dir)
        # The readiness check has an engine of its own, so that ``engine.requests``
        # holds what the run generated and nothing else.
        self.readiness_engine = StubEngine(token_log_dir=Path(settings.token_log_dir))
        self.judge = StubJudge()
        self.store = Store(settings.data_dir)
        self.app: FastAPI = create_app(
            settings,
            store=self.store,
            verifier=FileKeyVerifier(settings.keys_file),
            cards=load_cards(FIXTURES / "evals"),
            orchestrator_factory=self.factory,
            limiter=TokenBucketLimiter(rate_per_s=1000.0, burst=1000),
            engine_transport=httpx.MockTransport(self._engine_health),
            readiness_transport=self.readiness_engine.transport,
            judge_transport=self.judge.transport,
            repo_root=FIXTURES,
            **app,
        )

    @property
    def state(self) -> AppState:
        state: AppState = self.app.state.qr
        return state

    def _engine_health(self, request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "ok"})

    def factory(
        self, run_store: RunStore, secrets: SecretBag, control: RunControl, sink: EventSink
    ) -> Orchestrator:
        run = run_store.read_run()
        study = self.store.load_study(run.study_id)
        return Orchestrator(
            study,
            load_cards(FIXTURES / "evals"),
            run_store,
            RunnerConfig(
                vllm_origin="http://stub",
                max_inflight=2,
                repo_root=FIXTURES,
                token_log_dir=self.settings.token_log_dir,
            ),
            secrets=secrets,
            sink=sink,
            control=control,
            transport=self.engine.transport,
            judge_transport=self.judge.transport,
            clock=lambda: NOW,
            perf=lambda: 0.0,
        )


def _auth(key: str = GOOD_KEY) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


async def _at_rest(state: AppState, run_id: str, timeout: float = 15.0) -> None:
    """Wait until no reply of the run is in flight. A run is ``paused`` before the replies
    under way have ended, and a resume is refused until they have (``check_at_rest``)."""
    live = state.registry.get(run_id)
    assert live is not None, f"run {run_id} is not live"
    deadline = time.monotonic() + timeout
    while not live.at_rest:
        assert time.monotonic() < deadline, f"run {run_id} still has replies in flight"
        await asyncio.sleep(0.01)


async def _wait_state(
    client: httpx.AsyncClient, run_id: str, wanted: set[str], timeout: float = 15.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        view = (await client.get(f"{API}/runs/{run_id}")).json()
        if view["run"]["state"] in wanted:
            return view
        await asyncio.sleep(0.02)
    raise AssertionError(f"run {run_id} never reached {wanted}")


def _assert_envelope(resp: httpx.Response, status: int, type_: str | None = None) -> dict[str, Any]:
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert set(body) == {"error"}
    err = body["error"]
    assert set(err) == {"message", "type", "param", "code"}
    assert err["code"] == status
    if type_:
        assert err["type"] == type_
    assert isinstance(err["message"], str) and err["message"]
    return dict(err)
