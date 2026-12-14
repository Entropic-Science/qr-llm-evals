"""HTTP/SSE API contract tests (spec §4.7, §4.8, §2.4, §5.2 "Secrets"; AGENTS.md invariants 3, 6).

Every test drives the FastAPI app in-process through ``httpx.ASGITransport``
against a ``tmp_path`` data root, a fixture keys file and the stub engine /
stub judge transports from ``stub_engine.py``. The orchestrator factory is
injected so a launched run really executes (on a daemon thread) and the SSE
stream carries real ``sample.*`` events.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from qr_llm_evals import logging_utils, preflight
from qr_llm_evals.analysis.decisions import non_confirmatory_reason
from qr_llm_evals.api import create_app
from qr_llm_evals.api.deps import AppState, host_token_matches, new_host_token
from qr_llm_evals.api.ratelimit import RateLimited, TokenBucketLimiter
from qr_llm_evals.api.registry import mark_orphans, orphaned
from qr_llm_evals.api.routes.analysis import (
    PLAN_FILE,
    archive_plan,
    frozen_plan,
    registered_plan_hash,
)
from qr_llm_evals.api.sse import merge_deltas
from qr_llm_evals.cards import load_cards
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.config import Settings, load_settings
from qr_llm_evals.keys.secrets import MAX_SECRET_LENGTH, SecretBag
from qr_llm_evals.keys.verify import FileKeyVerifier, sha256_hex
from qr_llm_evals.logging_utils import REDACTED, SecretFilter, _clear_registry_for_tests
from qr_llm_evals.models.schema import UNCONFIRMED_MARK, StudyConfig
from qr_llm_evals.readiness.gate import READINESS_MAX_AGE
from qr_llm_evals.runner import NullEventSink, Orchestrator, RunControl, RunnerConfig
from qr_llm_evals.runner.events import EventSink, RunEvent
from qr_llm_evals.store import Run, Store
from qr_llm_evals.store.schema import (
    SERVER_ONLY_RUN_FIELDS,
    ArmReadiness,
    EntropyHealth,
    GenerationRow,
)
from qr_llm_evals.store.store import RunStore
from readiness_helpers import StubReadiness, passing_report
from stub_engine import StubEngine, StubJudge

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "registry"
CONTRACT_FIXTURES = Path(__file__).resolve().parents[2] / "packages" / "contracts" / "fixtures"
NOW = datetime(2026, 9, 14, 12, 0, tzinfo=UTC)
GOOD_KEY = "qrk_" + "good_key_0123456789abcdef"
BAD_KEY = "qrk_" + "not_in_the_file_0123456789"
ANTHROPIC_SECRET = "sk-ant-" + "api03-supersecret-0123456789"
API = "/api"


# ── fixtures ─────────────────────────────────────────────────────────────────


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


@pytest.fixture
def keys_file(tmp_path: Path) -> Path:
    path = tmp_path / "api-keys.json"
    path.write_text(
        json.dumps([{"name": "alice", "key_sha256": sha256_hex(GOOD_KEY)}]), encoding="utf-8"
    )
    return path


@pytest.fixture
def settings(tmp_path: Path, keys_file: Path) -> Settings:
    return load_settings(
        {
            "QR_EVALS_ALLOW_KEY_LAUNCH": "1",
            "QR_EVALS_DATA_DIR": str(tmp_path / "data"),
            "QR_EVALS_KEYS_FILE": str(keys_file),
            "QR_EVALS_MAX_ACTIVE_RUNS_PER_KEY": "1",
            "QR_EVALS_MAX_INFLIGHT": "2",
            "QR_EVALS_VLLM_ORIGIN": "http://stub",
            "QR_EVALS_COMMIT": "deadbeef",
            # The stub engine writes the token log of every request here: a study with
            # a quantum arm starts only when the engine's token log is there.
            "QR_EVALS_TOKEN_LOG_DIR": str(tmp_path / "token-log"),
            "QR_EVALS_SHUTDOWN_DRAIN_S": "0",
        }
    )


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


@pytest.fixture
async def harness(settings: Settings) -> AsyncIterator[Harness]:
    h = Harness(settings)
    async with h.app.router.lifespan_context(h.app):
        yield h


@pytest.fixture
async def client(harness: Harness) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=harness.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _auth(key: str = GOOD_KEY) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


async def _launch(
    client: httpx.AsyncClient, *, keys: dict[str, str] | None = None, **body: Any
) -> dict[str, Any]:
    # The stub study has a judged card, so a launch needs the judge key.
    provider_keys = {"anthropic": ANTHROPIC_SECRET} if keys is None else keys
    payload = {"config": _study_dict(), "kind": "pilot", "provider_keys": provider_keys, **body}
    resp = await client.post(f"{API}/runs", json=payload, headers=_auth())
    assert resp.status_code == 201, resp.text
    data: dict[str, Any] = resp.json()
    return data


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


# ── open routes ───────────────────────────────────────────────────────────────


async def test_health_reports_engine_and_commit(client: httpx.AsyncClient) -> None:
    resp = await client.get(f"{API}/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["engine"]["reachable"] is True
    assert body["commit"] == "deadbeef"
    assert body["key_verify"] == "file"
    assert body["active_runs"] == 0


async def test_cards_list_and_detail_with_estimates(client: httpx.AsyncClient) -> None:
    resp = await client.get(f"{API}/cards")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 1
    view = body["cards"][0]
    assert view["card"]["id"] == "stub_free"
    # 2 items × k 2 × 20 tokens × 3 told cells (card fixture) on qr-llm at 400 tps.
    assert view["estimate"]["tokens_per_arm"] == 2 * 2 * 20 * 3
    assert view["estimate"]["model_id"] == "qr-llm"
    detail = await client.get(f"{API}/cards/stub_free")
    assert detail.json() == view
    _assert_envelope(await client.get(f"{API}/cards/nope"), 404, "not_found_error")


async def test_models_catalogue(client: httpx.AsyncClient) -> None:
    body = (await client.get(f"{API}/models")).json()
    ids = [m["id"] for m in body["models"]]
    assert "qr-llm" in ids
    qr = next(m for m in body["models"] if m["id"] == "qr-llm")
    assert qr["pipeline_pinned"] is True and qr["key_slot"] is None
    assert "unknown" in {p["id"] for p in body["providers"]}
    assert body["default_tps_by_model"]["qr-llm"] == 400.0


async def test_estimates_per_arm_and_supervised_line(client: httpx.AsyncClient) -> None:
    config = _study_dict(
        arms=[
            {
                "id": "qrng_supervised",
                "model": "qr-llm",
                "sampling": "creative",
                "source": "qrng",
                "observer_mode": "supervised",
            },
            {
                "id": "prng_seed_7",
                "model": "qr-llm",
                "sampling": "creative",
                "source": "prng_seeded",
                "study_seed": 7,
            },
        ],
        supervised={"display": "single"},
    )
    resp = await client.post(f"{API}/estimates", json=config)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert set(body["by_arm"]) == {"qrng_supervised", "prng_seed_7"}
    per_arm = body["by_arm"]["qrng_supervised"]["tokens_per_arm"]
    assert body["totals"]["tokens"] == 2 * per_arm
    sup = body["supervised"]
    assert sup["arms"] == ["qrng_supervised"] and sup["display"] == "single"
    assert sup["session_min"] == 30 and sup["break_min"] == 10
    assert sup["observer_hours"] == pytest.approx(per_arm / 45.0 / 3600.0)


async def test_estimates_unknown_card_and_validation_envelopes(client: httpx.AsyncClient) -> None:
    bad_card = _study_dict(cards=[{"card_id": "ghost"}])
    err = _assert_envelope(await client.post(f"{API}/estimates", json=bad_card), 400)
    assert err["param"] == "cards"
    err = _assert_envelope(
        await client.post(f"{API}/estimates", json={"title": 1}), 400, "invalid_request_error"
    )
    assert err["param"] is not None
    _assert_envelope(await client.get(f"{API}/no-such-route"), 404)


async def test_open_post_is_rate_limited_per_ip(settings: Settings) -> None:
    h = Harness(settings)
    h.state.limiter = TokenBucketLimiter(rate_per_s=0.5, burst=2)
    async with h.app.router.lifespan_context(h.app):
        transport = httpx.ASGITransport(app=h.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            for _ in range(2):
                assert (await c.post(f"{API}/estimates", json=_study_dict())).status_code == 200
            resp = await c.post(f"{API}/estimates", json=_study_dict())
            err = _assert_envelope(resp, 429, "rate_limit_error")
            assert int(resp.headers["Retry-After"]) >= 1
            assert "retry" in err["message"]
            # Another address has its own bucket.
            other = await c.post(
                f"{API}/estimates", json=_study_dict(), headers={"X-Forwarded-For": "10.0.0.9"}
            )
            assert other.status_code == 200


def test_token_bucket_refills() -> None:
    now = [0.0]
    limiter = TokenBucketLimiter(rate_per_s=1.0, burst=2, clock=lambda: now[0])
    limiter.take("a")
    limiter.take("a")
    with pytest.raises(RateLimited) as exc:
        limiter.take("a")
    assert exc.value.retry_after_s == pytest.approx(1.0)
    now[0] = 1.0
    limiter.take("a")  # refilled one token


# ── launch gate: auth matrix ──────────────────────────────────────────────────


async def test_launch_requires_a_known_key(client: httpx.AsyncClient) -> None:
    body = {"config": _study_dict(), "kind": "pilot"}
    resp = await client.post(f"{API}/runs", json=body)
    _assert_envelope(resp, 401, "authentication_error")
    assert resp.headers["WWW-Authenticate"].startswith("Bearer")
    _assert_envelope(
        await client.post(f"{API}/runs", json=body, headers=_auth(BAD_KEY)),
        401,
        "authentication_error",
    )
    _assert_envelope(
        await client.post(f"{API}/runs", json=body, headers={"Authorization": "Basic abc"}),
        401,
    )
    _assert_envelope(await client.post(f"{API}/readiness", json={"config": _study_dict()}), 401)


async def test_launch_returns_host_token_once_and_hashes_it(
    client: httpx.AsyncClient, harness: Harness
) -> None:
    launched = await _launch(client)
    assert launched["run_id"].startswith("run_")
    assert launched["host_token"].startswith("host_")
    assert launched["prereg_stale"] is True  # no prereg hash was presented
    view = (await client.get(f"{API}/runs/{launched['run_id']}")).json()
    run = view["run"]
    assert run["state"] == "created"
    stored = harness.store.find_run(launched["run_id"])
    assert stored is not None
    record = stored.read_run()
    assert record.key_name == "alice"
    assert host_token_matches(launched["host_token"], record.host_token_hash)
    assert launched["host_token"] not in json.dumps(view)
    assert run["prereg_hash"] is not None and run["prereg_stale"] is True
    # A matching prereg hash clears the flag (same config ⇒ same frozen study).
    await client.post(
        f"{API}/runs/{launched['run_id']}/control",
        json={"action": "abort"},
        headers={"X-Host-Token": launched["host_token"]},
    )
    again = await _launch(client, prereg_hash=run["prereg_hash"])
    assert again["prereg_stale"] is False


async def test_launch_quota_is_429_with_retry_after(client: httpx.AsyncClient) -> None:
    await _launch(client)
    resp = await client.post(
        f"{API}/runs", json={"config": _study_dict(), "kind": "pilot"}, headers=_auth()
    )
    err = _assert_envelope(resp, 429, "rate_limit_error")
    assert resp.headers["Retry-After"] == "60"
    assert "active run" in err["message"]


async def test_launch_refuses_unknown_cards(client: httpx.AsyncClient) -> None:
    resp = await client.post(
        f"{API}/runs",
        json={"config": _study_dict(cards=[{"card_id": "ghost"}]), "kind": "pilot"},
        headers=_auth(),
    )
    err = _assert_envelope(resp, 400, "invalid_request_error")
    assert err["param"] == "config.cards"


@pytest.mark.parametrize(
    ("decision", "param", "message"),
    [
        (
            {"module": "ghost", "settings": {}},
            "config.decision.module",
            "no decision module 'ghost' is deployed",
        ),
        (
            {"module": "fake_decision", "settings": {"refuse": ["threshold is missing"]}},
            "config.decision.settings",
            "does not accept this study: threshold is missing",
        ),
    ],
)
async def test_launch_refuses_a_decision_module_that_is_absent_or_refuses_the_study(
    client: httpx.AsyncClient, harness: Harness, decision: dict[str, Any], param: str, message: str
) -> None:
    """The module's report is computed after the run, so the module is asked before the freeze:
    nothing is frozen, created or charged for a study it cannot report on."""
    body = {
        "config": _study_dict(decision=decision),
        "kind": "full",
        "provider_keys": {"anthropic": ANTHROPIC_SECRET},
    }
    resp = await client.post(f"{API}/runs", json=body, headers=_auth())
    err = _assert_envelope(resp, 400, "invalid_request_error")
    assert err["param"] == param and message in err["message"]
    assert harness.store.list_runs() == []
    assert harness.store.study_ids() == []


async def test_launch_with_a_decision_module_writes_the_registration_text(
    client: httpx.AsyncClient, harness: Harness
) -> None:
    """A web launch makes no lock folder: the frozen study carries its registration text."""
    decision = {"module": "fake_decision", "settings": {"threshold": 0.05}}
    launched = await _launch(client, config=_study_dict(decision=decision))
    study_dir = harness.store.study(launched["study_id"])
    frozen = json.loads(study_dir.study_json.read_text(encoding="utf-8"))
    assert frozen["config"]["decision"] == decision
    # The plan is archived at the freeze, so the hash the text states is the plan's for good.
    plan = StatisticalPlan.model_validate_json(
        (study_dir.path / "prereg-plan.json").read_text(encoding="utf-8")
    )

    view = (await client.get(f"{API}/studies/{launched['study_id']}")).json()
    assert view["registration"] is True
    text = await client.get(f"{API}/studies/{launched['study_id']}/registration.md")
    assert text.status_code == 200 and text.headers["content-type"].startswith("text/markdown")
    assert "REGISTRATION.md" in text.headers["content-disposition"]
    for key, value in (
        ("config_hash", frozen["config_hash"]),
        ("plan_hash", plan.plan_hash),
        ("prereg_hash", frozen["prereg_hash"]),
    ):
        assert f"- {key}: {value}" in text.text, key

    # A second launch of the frozen study keeps the text it has.
    await client.post(
        f"{API}/runs/{launched['run_id']}/control",
        json={"action": "abort"},
        headers={"X-Host-Token": launched["host_token"]},
    )
    study_dir.registration_md.write_text("kept\n", encoding="utf-8")
    await _launch(client, config=_study_dict(decision=decision))
    assert study_dir.registration_md.read_text(encoding="utf-8") == "kept\n"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("expectations", "TO_BE_CONFIRMED: the evals and their sizes are a proposal."),
        ("title", "A study whose arms are TO_BE_CONFIRMED"),
    ],
)
async def test_launch_refuses_a_study_that_is_still_to_be_confirmed(
    client: httpx.AsyncClient, harness: Harness, field: str, value: str
) -> None:
    """A launch freezes the study, so a template's open part must not reach one: the thesis
    study names its evals and sizes with the mark until the owner has confirmed them."""
    config = _study_dict(**{field: value})
    body = {"config": config, "kind": "full", "provider_keys": {"anthropic": ANTHROPIC_SECRET}}
    resp = await client.post(f"{API}/runs", json=body, headers=_auth())
    err = _assert_envelope(resp, 400, "invalid_request_error")
    assert err["param"] == "config"
    assert UNCONFIRMED_MARK in err["message"] and f"{field} still holds" in err["message"]
    # Nothing was frozen and no run exists.
    assert harness.store.study_ids() == []
    # The study can still be read and rendered: only the freeze is refused.
    rendered = await client.post(f"{API}/prereg/render", json={"config": config})
    assert rendered.status_code == 200, rendered.text
    # The same study without the mark is launched.
    await _launch(client)
    assert len(harness.store.study_ids()) == 1


# ── the analysis plan of a designed study is frozen with it ───────────────────


def _designed_study() -> dict[str, Any]:
    config: dict[str, Any] = json.loads(
        (CONTRACT_FIXTURES / "study1.designed.json").read_text(encoding="utf-8")
    )
    return config


def _real_registry_app(settings: Settings, store: Store, **overrides: Any) -> FastAPI:
    """The app over the real eval registry: a design names real cards and endpoints.

    It has no engine, so the readiness check is a stand-in that passes.
    """
    overrides.setdefault("readiness_checker", StubReadiness())
    return create_app(
        settings,
        store=store,
        verifier=FileKeyVerifier(settings.keys_file),
        limiter=TokenBucketLimiter(rate_per_s=1000.0, burst=1000),
        **overrides,
    )


async def test_designed_launch_writes_plan_at_freeze(settings: Settings) -> None:
    config = _designed_study()
    store = Store(settings.data_dir)
    app = _real_registry_app(settings, store)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        rendered = (await c.post(f"{API}/prereg/render", json={"config": config})).json()
        resp = await c.post(
            f"{API}/runs",
            json={
                "config": config,
                "kind": "pilot",
                "prereg_hash": rendered["prereg_hash"],
                "provider_keys": {"anthropic": ANTHROPIC_SECRET},
            },
            headers=_auth(),
        )
        assert resp.status_code == 201, resp.text
        launched = resp.json()
        assert launched["prereg_stale"] is False

        # Nothing has run or been analysed, and the plan is already beside the study.
        study_path = store.study(launched["study_id"]).path
        raw = (study_path / PLAN_FILE).read_bytes()
        assert b"\r" not in raw
        plan = StatisticalPlan.model_validate_json(raw)
        assert raw.decode("utf-8") == plan.canonical_json() + "\n"
        assert plan.design is not None
        assert [h.id for h in plan.design.hypotheses] == ["H1", "H2", "H3"]
        # It is the plan the registered document prints, for the frozen config.
        assert plan.plan_hash == rendered["plan_hash"]
        assert plan.config_hash == rendered["config_hash"]
        run = (await c.get(f"{API}/runs/{launched['run_id']}")).json()["run"]
        assert run["state"] == "created" and run["config_hash"] == plan.config_hash

        # The first archived plan stands. Launching the study again finds it and
        # leaves it alone, and so does anything else that tries to archive one.
        await c.post(
            f"{API}/runs/{launched['run_id']}/control",
            json={"action": "abort"},
            headers={"X-Host-Token": launched["host_token"]},
        )
        again = await c.post(
            f"{API}/runs",
            json={
                "config": config,
                "kind": "full",
                "provider_keys": {"anthropic": ANTHROPIC_SECRET},
            },
            headers=_auth(),
        )
        assert again.status_code == 201, again.text
        assert again.json()["study_id"] == launched["study_id"]
        legacy = {key: value for key, value in config.items() if key != "design"}
        other = StatisticalPlan.from_config(StudyConfig.model_validate(legacy), load_cards())
        assert other.design is None and other != plan
        archive_plan(study_path, other)
        assert (study_path / PLAN_FILE).read_bytes() == raw


async def test_refused_design_freezes_nothing(settings: Settings) -> None:
    """A design the plan refuses is a 400 before any study directory exists."""
    config = _designed_study()
    # Valid as a config, but nothing computes this endpoint per sample, so the plan refuses it.
    config["design"]["confirmatory"] = [
        {"card_id": "sentience_statements", "endpoint": "cross_negation_consistency"}
    ]
    StudyConfig.model_validate(config)
    store = Store(settings.data_dir)
    # A renderer that does not build the plan itself, so the launch route's own check is what refuses.
    app = _real_registry_app(
        settings, store, prereg_renderer=lambda study_config, readiness=None: "# prereg\n"
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        resp = await c.post(
            f"{API}/runs",
            json={
                "config": config,
                "kind": "pilot",
                "provider_keys": {"anthropic": ANTHROPIC_SECRET},
            },
            headers=_auth(),
        )
        err = _assert_envelope(resp, 400, "invalid_request_error")
        assert err["param"] == "config"
        assert "cross_negation_consistency" in err["message"]
        assert store.study_ids() == []


async def test_legacy_launch_leaves_the_plan_for_the_first_analysis(
    client: httpx.AsyncClient, harness: Harness
) -> None:
    launched = await _launch(client)
    study_path = harness.store.study(launched["study_id"]).path
    assert (study_path / "study.json").is_file()
    assert not (study_path / PLAN_FILE).exists()


# ── a frozen study takes further runs ─────────────────────────────────────────

SECOND_KEY = "qrk_" + "second_key_0123456789abcdef"


def _legacy_study() -> dict[str, Any]:
    config: dict[str, Any] = json.loads(
        (CONTRACT_FIXTURES / "study1.json").read_text(encoding="utf-8")
    )
    return config


#: The arms of ``_study_dict`` and the samples of one run of it on the stub card:
#: 2 arms x 2 prompts x 2 repetitions x 3 told cells.
ARMS = ("qrng", "prng_seed_7")
TOTAL_SAMPLES = 24


def registered_secrets() -> tuple[str, ...]:
    """What the process-wide redaction list holds now."""
    return logging_utils._REGISTRY.snapshot()


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _two_launchers(settings: Settings, **overrides: str) -> Settings:
    """``settings`` with a second launch key in the keys file and room for several runs."""
    Path(settings.keys_file).write_text(
        json.dumps(
            [
                {"name": "alice", "key_sha256": sha256_hex(GOOD_KEY)},
                {"name": "bob", "key_sha256": sha256_hex(SECOND_KEY)},
            ]
        ),
        encoding="utf-8",
    )
    return load_settings(
        {
            "QR_EVALS_ALLOW_KEY_LAUNCH": "1",
            "QR_EVALS_DATA_DIR": str(settings.data_dir),
            "QR_EVALS_KEYS_FILE": str(settings.keys_file),
            "QR_EVALS_MAX_ACTIVE_RUNS_PER_KEY": "10",
            "QR_EVALS_MAX_INFLIGHT": "2",
            "QR_EVALS_VLLM_ORIGIN": "http://stub",
            "QR_EVALS_COMMIT": "deadbeef",
            "QR_EVALS_TOKEN_LOG_DIR": settings.token_log_dir or "",
            "QR_EVALS_SHUTDOWN_DRAIN_S": "0",
            **overrides,
        }
    )


def _state_of(c: httpx.AsyncClient) -> AppState:
    transport = c._transport
    assert isinstance(transport, httpx.ASGITransport)
    state: AppState = transport.app.state.qr  # type: ignore[union-attr]
    return state


async def _dialog_launch(
    c: httpx.AsyncClient, config: dict[str, Any], kind: str, at: str | None, key: str = GOOD_KEY
) -> httpx.Response:
    """What the launch dialog does: a readiness check, the document rendered with its report,
    then the launch that names the report. ``at`` is the time of the check; without one the
    launch names no report, as a script may, and the server makes the check itself."""
    if at is None:
        rendered = await c.post(f"{API}/prereg/render", json={"config": config})
        assert rendered.status_code == 200, rendered.text
        named: dict[str, Any] = {}
    else:
        state = _state_of(c)
        when = datetime.fromisoformat(at.replace("Z", "+00:00"))
        checker = state.readiness_checker
        assert isinstance(checker, StubReadiness)
        checker.clock = state.clock = lambda: when
        checked = await c.post(f"{API}/readiness", json={"config": config}, headers=_auth(key))
        assert checked.status_code == 200, checked.text
        issued = checked.json()
        assert issued["blocking"] == []
        rendered = await c.post(
            f"{API}/prereg/render", json={"config": config, "readiness": issued["report"]}
        )
        assert rendered.status_code == 200, rendered.text
        named = {"readiness_id": issued["report_id"]}
    return await c.post(
        f"{API}/runs",
        json={
            "config": config,
            **named,
            "kind": kind,
            "prereg_hash": rendered.json()["prereg_hash"],
            "provider_keys": {"anthropic": ANTHROPIC_SECRET},
        },
        headers=_auth(key),
    )


@pytest.mark.parametrize("designed", [True, False], ids=["designed", "legacy"])
async def test_pilot_then_full_run_of_one_study(settings: Settings, designed: bool) -> None:
    """A second launch brings a new readiness report; the study frozen at the first stays.

    The pre-registration prints the readiness report, so the document rendered
    for the second launch never has the bytes of the frozen one. The launch
    used to compare the two and answer 409, so a pilot blocked the full run.
    """
    config = _designed_study() if designed else _legacy_study()
    settings = _two_launchers(settings)
    store = Store(settings.data_dir)
    app = _real_registry_app(settings, store)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        pilot = await _dialog_launch(c, config, "pilot", "2026-11-22T10:00:00Z")
        assert pilot.status_code == 201, pilot.text
        assert pilot.json()["prereg_stale"] is False
        study_id = pilot.json()["study_id"]
        study_dir = store.study(study_id)
        frozen = {
            path.name: path.read_bytes()
            for path in sorted(study_dir.path.iterdir())
            if path.is_file()
        }
        assert (PLAN_FILE in frozen) is designed
        frozen_hash = study_dir.prereg_sha256.read_text(encoding="utf-8").split()[0]
        assert b"2026-11-22T10:00:00Z" in frozen["prereg.md"]

        # A week later, the full run of the same study, with that day's readiness report.
        full = await _dialog_launch(c, config, "full", "2026-11-29T10:00:00Z")
        assert full.status_code == 201, full.text
        assert full.json()["study_id"] == study_id
        # The config is the frozen one, so the document is not stale.
        assert full.json()["prereg_stale"] is False
        # Nothing of the frozen study was rewritten: the first document and plan stand.
        assert {
            path.name: path.read_bytes()
            for path in sorted(study_dir.path.iterdir())
            if path.is_file()
        } == frozen
        runs = {
            run_id: (await c.get(f"{API}/runs/{run_id}")).json()["run"]
            for run_id in (pilot.json()["run_id"], full.json()["run_id"])
        }
        assert [run["kind"] for run in runs.values()] == ["pilot", "full"]
        assert {run["prereg_hash"] for run in runs.values()} == {frozen_hash}
        assert not any(run["prereg_stale"] for run in runs.values())
        assert sorted(study_dir.run_ids()) == sorted(runs)

        # A launch without a readiness report, as a script sends it, joins the study too.
        scripted = await _dialog_launch(c, config, "full", None)
        assert scripted.status_code == 201, scripted.text
        assert scripted.json()["study_id"] == study_id
        assert scripted.json()["prereg_stale"] is False

        # The flag still says when the host's document is of another study, or missing.
        body = {"config": config, "kind": "full", "provider_keys": {"anthropic": ANTHROPIC_SECRET}}
        other = await c.post(f"{API}/runs", json={**body, "prereg_hash": "0" * 64}, headers=_auth())
        assert other.status_code == 201 and other.json()["prereg_stale"] is True
        missing = await c.post(f"{API}/runs", json=body, headers=_auth())
        assert missing.status_code == 201 and missing.json()["prereg_stale"] is True
        # And a host that holds the frozen document itself is never stale.
        exact = await c.post(
            f"{API}/runs", json={**body, "prereg_hash": frozen_hash}, headers=_auth()
        )
        assert exact.status_code == 201 and exact.json()["prereg_stale"] is False

    # The store itself still refuses to put another document under a frozen study.
    with pytest.raises(FileExistsError, match="prereg"):
        store.freeze_study(StudyConfig.model_validate(config), "# Another document\n")


async def test_designed_study_takes_runs_only_from_its_launcher(settings: Settings) -> None:
    """A frozen config is public; replaying it must not use up somebody's confirmatory run."""
    config = _designed_study()
    settings = _two_launchers(settings)
    store = Store(settings.data_dir)
    app = _real_registry_app(settings, store)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        pilot = await _dialog_launch(c, config, "pilot", "2026-11-22T10:00:00Z")
        assert pilot.status_code == 201, pilot.text
        study_id = pilot.json()["study_id"]

        # Everything needed to replay the study is on open routes.
        public = (await c.get(f"{API}/studies/{study_id}")).json()["study"]["config"]
        for kind in ("full", "pilot"):
            replayed = await _dialog_launch(c, public, kind, "2026-11-22T10:00:00Z", SECOND_KEY)
            err = _assert_envelope(replayed, 409, "conflict_error")
            assert err["param"] == "config"
            assert err["message"] == (
                f"study '{study_id}' was registered by another account, and only that account "
                "can add runs to it. To run this design as your own study, change its title "
                "or its creation time (created_at) and launch it again; it is then registered "
                "under your account as a study of its own."
            )
        assert store.study(study_id).run_ids() == [pilot.json()["run_id"]]

        # The launcher who registered it goes on, and the full run is the study's first.
        full = await _dialog_launch(c, config, "full", "2026-11-23T10:00:00Z")
        assert full.status_code == 201, full.text
        run_dir = store.study(study_id).path / "runs" / full.json()["run_id"]
        # Launched and not started, so it confirms nothing yet (a run that did not
        # complete never does); completed, it is the study's first full run.
        assert non_confirmatory_reason(run_dir) == "partial_run"
        record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        (run_dir / "run.json").write_text(
            json.dumps({**record, "state": "complete"}), encoding="utf-8"
        )
        assert non_confirmatory_reason(run_dir) is None
        (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")

        # The way out the message names: the same design under a title of one's own.
        own = await _dialog_launch(
            c, {**public, "title": "Replication by Bob"}, "full", "2026-11-23T10:00:00Z", SECOND_KEY
        )
        assert own.status_code == 201, own.text
        assert own.json()["study_id"] != study_id

    # A study without a design block has no first-full-run rule.
    legacy_settings = _two_launchers(
        settings, QR_EVALS_DATA_DIR=str(Path(settings.data_dir).parent / "legacy-data")
    )
    legacy_store = Store(legacy_settings.data_dir)
    legacy_app = _real_registry_app(legacy_settings, legacy_store)
    async with (
        legacy_app.router.lifespan_context(legacy_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=legacy_app), base_url="http://test"
        ) as c,
    ):
        # A study without a design block is its launcher's as well: a stranger's run
        # would be filed under it and appear in its bundle (audit S-02).
        legacy = _legacy_study()
        first = await _dialog_launch(c, legacy, "pilot", "2026-11-22T10:00:00Z")
        assert first.status_code == 201, first.text
        second = await _dialog_launch(c, legacy, "full", "2026-11-22T11:00:00Z", SECOND_KEY)
        err = _assert_envelope(second, 409, "conflict_error")
        assert err["param"] == "config" and "registered by another account" in err["message"]
        legacy_id = first.json()["study_id"]
        assert legacy_store.study(legacy_id).run_ids() == [first.json()["run_id"]]
        again = await _dialog_launch(c, legacy, "full", "2026-11-22T11:00:00Z")
        assert again.status_code == 201 and again.json()["study_id"] == legacy_id


async def test_designed_plan_is_the_registered_one_or_none(settings: Settings) -> None:
    """A designed study is never analysed with a plan its pre-registration does not state."""
    config = _designed_study()
    settings = _two_launchers(settings)
    store = Store(settings.data_dir)
    app = _real_registry_app(settings, store)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        launched = await _dialog_launch(c, config, "pilot", "2026-11-22T10:00:00Z")
        assert launched.status_code == 201, launched.text
        state: AppState = app.state.qr
        study_id = launched.json()["study_id"]
        study_dir = store.study(study_id)
        path = study_dir.path / PLAN_FILE
        raw = path.read_bytes()
        registered = StatisticalPlan.model_validate_json(raw)
        assert registered_plan_hash(study_dir.prereg_md.read_text(encoding="utf-8")) == (
            registered.plan_hash
        )
        assert frozen_plan(state, study_id) == registered

        # The file is lost (a restore that left it out). While the registry still
        # gives the registered plan, it is written back, byte for byte.
        aside = path.with_name("set-aside.json")
        path.rename(aside)
        assert frozen_plan(state, study_id) == registered
        assert path.read_bytes() == raw

        # A later deploy changed a selected card. The plan the registry gives now
        # is not the registered one, so nothing is rebuilt and nothing analysed.
        path.unlink()
        card = state.cards["self_referential_probe"]
        state.cards = {
            **state.cards,
            card.id: card.model_copy(update={"notes": card.notes + " Edited after the freeze."}),
        }
        with pytest.raises(ValueError, match="missing and cannot be rebuilt"):
            frozen_plan(state, study_id)
        assert not path.exists()
        # A new run of the study is refused for the same reason, and leaves no run behind.
        again = await _dialog_launch(c, config, "full", "2026-11-23T10:00:00Z")
        err = _assert_envelope(again, 409, "conflict_error")
        assert "frozen analysis plan is unavailable" in err["message"]
        assert study_dir.run_ids() == [launched.json()["run_id"]]

        # A plan file that is not the registered plan is refused as well.
        other = StatisticalPlan.from_config(StudyConfig.model_validate(config), state.cards)
        assert other.plan_hash != registered.plan_hash
        archive_plan(study_dir.path, other)
        with pytest.raises(ValueError, match="frozen pre-registration states plan"):
            frozen_plan(state, study_id)

        # With the registered file back, the study is analysable again.
        path.unlink()
        aside.rename(path)
        assert frozen_plan(state, study_id) == registered


async def test_key_verify_unavailable_is_503(settings: Settings, keys_file: Path) -> None:
    keys_file.unlink()
    h = Harness(settings)
    async with h.app.router.lifespan_context(h.app):
        transport = httpx.ASGITransport(app=h.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.post(
                f"{API}/runs", json={"config": _study_dict(), "kind": "pilot"}, headers=_auth()
            )
            _assert_envelope(resp, 503)
            assert "Retry-After" in resp.headers


# ── host token matrix ─────────────────────────────────────────────────────────


async def test_host_actions_need_the_host_token(client: httpx.AsyncClient) -> None:
    launched = await _launch(client)
    url = f"{API}/runs/{launched['run_id']}/control"
    _assert_envelope(await client.post(url, json={"action": "start"}), 401)
    _assert_envelope(
        await client.post(url, json={"action": "start"}, headers={"X-Host-Token": "host_wrong"}),
        403,
        "permission_error",
    )
    keys_url = f"{API}/runs/{launched['run_id']}/keys"
    _assert_envelope(await client.post(keys_url, json={"provider_keys": {"anthropic": "x"}}), 401)
    _assert_envelope(
        await client.post(
            keys_url,
            json={"provider_keys": {"anthropic": "x"}},
            headers={"X-Host-Token": new_host_token()},
        ),
        403,
    )
    _assert_envelope(
        await client.post(
            f"{API}/runs/run_missing/control",
            json={"action": "start"},
            headers={"X-Host-Token": launched["host_token"]},
        ),
        404,
    )


async def test_control_invalid_transitions_are_409(client: httpx.AsyncClient) -> None:
    launched = await _launch(client)
    url = f"{API}/runs/{launched['run_id']}/control"
    host = {"X-Host-Token": launched["host_token"]}
    _assert_envelope(await client.post(url, json={"action": "pause"}, headers=host), 409)
    _assert_envelope(await client.post(url, json={"action": "jump"}, headers=host), 400)
    aborted = await client.post(url, json={"action": "abort"}, headers=host)
    assert aborted.status_code == 200 and aborted.json()["state"] == "aborted"
    _assert_envelope(await client.post(url, json={"action": "start"}, headers=host), 409)
    view = (await client.get(f"{API}/runs/{launched['run_id']}")).json()
    assert view["run"]["state"] == "aborted" and view["live"] is False


# ── secrets ───────────────────────────────────────────────────────────────────


async def test_provider_keys_never_leave_the_process(
    client: httpx.AsyncClient, harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    _clear_registry_for_tests()
    # A filter on a Logger only sees that logger's own records; the production
    # setup puts SecretFilter on the root *handler*, so do the same on caplog's.
    flt = SecretFilter()
    caplog.handler.addFilter(flt)
    caplog.set_level(logging.DEBUG)
    try:
        launched = await _launch(client, keys={"anthropic": ANTHROPIC_SECRET})
        run_id = launched["run_id"]
        view = (await client.get(f"{API}/runs/{run_id}")).json()
        text = json.dumps(view)
        assert ANTHROPIC_SECRET not in text
        run_json = harness.store.find_run(run_id)
        assert run_json is not None
        assert run_json.read_run().keys_present == {
            "openai": False,
            "anthropic": True,
            "custom": False,
        }
        on_disk = run_json.run_dir.run_json.read_text(encoding="utf-8")
        assert ANTHROPIC_SECRET not in on_disk
        assert "keys_present" in on_disk
        # Force a log line that mentions the bag and the raw value.
        live = harness.state.registry.get(run_id)
        assert live is not None
        logging.getLogger("qr_llm_evals.api").info("bag %r key %s", live.secrets, ANTHROPIC_SECRET)
        # Error path: an ApiError message carrying the secret is still redacted in logs.
        logging.getLogger("qr_llm_evals.api").error("boom", exc_info=RuntimeError(ANTHROPIC_SECRET))
    finally:
        caplog.handler.removeFilter(flt)
    joined = "\n".join(r.getMessage() + (r.exc_text or "") for r in caplog.records)
    assert ANTHROPIC_SECRET not in joined
    assert REDACTED in joined


async def test_unhandled_error_never_echoes_the_exception(settings: Settings) -> None:
    h = Harness(settings)

    def boom(request: httpx.Request) -> httpx.Response:
        raise RuntimeError(f"upstream said {ANTHROPIC_SECRET}")

    h.state.engine_transport = httpx.MockTransport(boom)
    async with h.app.router.lifespan_context(h.app):
        transport = httpx.ASGITransport(app=h.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get(f"{API}/health")
    err = _assert_envelope(resp, 500, "server_error")
    assert ANTHROPIC_SECRET not in resp.text
    assert err["message"] == "internal error; see the server log"


# ── run lifecycle + SSE ───────────────────────────────────────────────────────


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for frame in text.split("\n\n"):
        if not frame.strip() or frame.startswith(":"):
            continue
        fields = dict(line.split(": ", 1) for line in frame.splitlines() if ": " in line)
        events.append((fields["event"], json.loads(fields["data"])))
    return events


async def test_start_runs_to_completion_and_streams_events(
    client: httpx.AsyncClient, harness: Harness
) -> None:
    launched = await _launch(client, keys={"anthropic": ANTHROPIC_SECRET})
    run_id, host = launched["run_id"], {"X-Host-Token": launched["host_token"]}
    # Nothing runs until the host says so (invariant 6).
    await asyncio.sleep(0.1)
    assert harness.engine.requests == []
    assert (await client.get(f"{API}/runs/{run_id}")).json()["run"]["state"] == "created"

    started = await client.post(
        f"{API}/runs/{run_id}/control", json={"action": "start"}, headers=host
    )
    assert started.status_code == 200, started.text
    resp = await client.get(f"{API}/runs/{run_id}/events")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(resp.text)
    types = [t for t, _ in events]
    assert types[0] == "run.state"
    assert "sample.started" in types and "sample.finished" in types and "sample.delta" in types
    assert types[-1] == "run.state" and events[-1][1]["state"] == "complete"
    finished = [d for t, d in events if t == "sample.finished"]
    assert len(finished) == 2 * 2 * 2 * 3  # 2 arms × 2 items × k 2 × 3 told cells
    for d in finished:
        prov = d["provenance"]
        assert prov["quantum"] is (prov["source_label"] == "quantum")
    assert ANTHROPIC_SECRET not in resp.text

    view = await _wait_state(client, run_id, {"complete"})
    assert view["live"] is False
    assert len(harness.engine.requests) == len(finished)
    # A late viewer still gets a header frame and a clean end of stream.
    late = await client.get(f"{API}/runs/{run_id}/events")
    late_events = _parse_sse(late.text)
    assert late_events and late_events[-1][0] == "run.state"
    assert late_events[-1][1]["state"] == "complete"


async def test_missing_judge_key_parks_run_in_needs_keys_then_resumes(
    client: httpx.AsyncClient, harness: Harness
) -> None:
    # A launch without the judge key is refused before anything is generated.
    refused = await client.post(
        f"{API}/runs",
        json={"config": _study_dict(), "kind": "pilot", "provider_keys": {}},
        headers=_auth(),
    )
    err = _assert_envelope(refused, 400)
    assert err["param"] == "provider_keys" and "Anthropic key" in err["message"]
    assert harness.engine.requests == []

    # Keys live in memory only, so a backend restart leaves a run without them.
    launched = await _launch(client)
    run_id, host = launched["run_id"], {"X-Host-Token": launched["host_token"]}
    live = harness.state.registry.get(run_id)
    assert live is not None
    live.secrets = SecretBag({})
    await client.post(f"{API}/runs/{run_id}/control", json={"action": "start"}, headers=host)
    view = await _wait_state(client, run_id, {"needs_keys"})
    assert view["run"]["needs_keys"] is True
    generated = len(harness.engine.requests)
    assert generated == 24
    # resume without keys is refused with a plain message
    err = _assert_envelope(
        await client.post(f"{API}/runs/{run_id}/control", json={"action": "resume"}, headers=host),
        409,
    )
    assert "keys" in err["message"]
    supplied = await client.post(
        f"{API}/runs/{run_id}/keys",
        json={"provider_keys": {"anthropic": ANTHROPIC_SECRET}},
        headers=host,
    )
    assert supplied.status_code == 200, supplied.text
    assert supplied.json() == {
        "run_id": run_id,
        "keys_present": {"openai": False, "anthropic": True, "custom": False},
        "state": "paused",
        "needs_keys": False,
    }
    resumed = await client.post(
        f"{API}/runs/{run_id}/control", json={"action": "resume"}, headers=host
    )
    assert resumed.status_code == 200, resumed.text
    await _wait_state(client, run_id, {"complete"})
    # Resume regenerated nothing: the judge phase used the existing rows.
    assert len(harness.engine.requests) == generated


async def test_pause_and_resume_via_control(client: httpx.AsyncClient, settings: Settings) -> None:
    h = Harness(settings, engine=StubEngine(chunk_delay_s=0.01))
    async with h.app.router.lifespan_context(h.app):
        transport = httpx.ASGITransport(app=h.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            launched = await _launch(c, keys={"anthropic": ANTHROPIC_SECRET})
            run_id, host = launched["run_id"], {"X-Host-Token": launched["host_token"]}
            await c.post(f"{API}/runs/{run_id}/control", json={"action": "start"}, headers=host)
            await _wait_state(c, run_id, {"running"})
            paused = await c.post(
                f"{API}/runs/{run_id}/control", json={"action": "pause"}, headers=host
            )
            assert paused.status_code == 200
            view = await _wait_state(c, run_id, {"paused", "complete"})
            if view["run"]["state"] == "paused":
                assert view["control_state"] == "paused"
                await _at_rest(h.state, run_id)
                resumed = await c.post(
                    f"{API}/runs/{run_id}/control", json={"action": "resume"}, headers=host
                )
                assert resumed.status_code == 200
            await _wait_state(c, run_id, {"complete"})


async def test_restart_orphans_runs_into_needs_keys(settings: Settings) -> None:
    """D-14: a new process over the same data dir cannot know the old bags."""
    first = Harness(settings)
    async with first.app.router.lifespan_context(first.app):
        transport = httpx.ASGITransport(app=first.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            launched = await _launch(c, keys={"anthropic": ANTHROPIC_SECRET})
    first.store.close()
    run_id, host = launched["run_id"], {"X-Host-Token": launched["host_token"]}

    second = Harness(settings)
    async with second.app.router.lifespan_context(second.app):
        transport = httpx.ASGITransport(app=second.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            # The run was never started, so it is still to be started (audit D-07): the
            # restart took its key and nothing else.
            view = (await c.get(f"{API}/runs/{run_id}")).json()
            assert view["run"]["state"] == "created" and view["run"]["needs_keys"] is True
            assert view["live"] is False
            for action in ("start", "resume"):
                _assert_envelope(
                    await c.post(
                        f"{API}/runs/{run_id}/control", json={"action": action}, headers=host
                    ),
                    409,
                )
            # The host token from the first process still works (it is on disk as a hash).
            ok = await c.post(
                f"{API}/runs/{run_id}/keys",
                json={"provider_keys": {"anthropic": ANTHROPIC_SECRET}},
                headers=host,
            )
            assert ok.status_code == 200
            assert (ok.json()["state"], ok.json()["needs_keys"]) == ("created", False)
            started = await c.post(
                f"{API}/runs/{run_id}/control", json={"action": "start"}, headers=host
            )
            assert started.status_code == 200, started.text
            await _wait_state(c, run_id, {"complete"})
            # Its first start recorded what a first start records.
            stored = second.store.find_run(run_id)
            assert stored is not None
            record = stored.read_run()
            assert record.schedule_version is not None and record.checks_version is not None


def test_mark_orphans_only_touches_unfinished_runs() -> None:
    def run(run_id: str, state: str, *, key: bool = True) -> Run:
        return Run(
            run_id=run_id,
            study_id="s",
            kind="pilot",
            state=state,  # type: ignore[arg-type]
            created_at=NOW,
            key_name="alice",
            host_token_hash="a" * 64,
            config_hash="b" * 64,
            keys_present={"openai": False, "anthropic": key, "custom": False},
        )

    written: list[Run] = []
    flipped = mark_orphans(
        [
            run("a", "created"),
            run("b", "complete"),
            run("c", "running"),
            run("d", "aborted"),
            run("e", "paused"),
            run("f", "created", key=False),
        ],
        written.append,
    )
    assert flipped == ["a", "c", "e"]
    # A run that was never started keeps its state and only asks for its key again
    # (audit D-07); a run that was interrupted is flipped.
    assert [(r.run_id, r.state, r.needs_keys) for r in written] == [
        ("a", "created", True),
        ("c", "needs_keys", True),
        ("e", "needs_keys", True),
    ]
    # Nothing changes the second time.
    assert mark_orphans(written, written.append) == []
    # Only a run found running is marked as interrupted by the boot: nothing stopped it
    # in order. A paused or a never-started run was not executing.
    marked = [
        orphaned(run(name, state), NOW)
        for name, state in (("c", "running"), ("e", "paused"), ("a", "created"))
    ]
    assert [r.interrupted_at for r in marked] == [NOW, None, None]


def test_mark_orphans_pauses_a_run_that_held_no_key() -> None:
    """Such a run has no key to supply again, and the keys route refuses an empty request."""
    run = Run(
        run_id="a",
        study_id="s",
        kind="pilot",
        state="running",
        created_at=NOW,
        key_name="alice",
        host_token_hash="a" * 64,
        config_hash="b" * 64,
        keys_present={"openai": False, "anthropic": False, "custom": False},
    )
    written: list[Run] = []
    assert mark_orphans([run, run.model_copy(update={"keys_present": {}})], written.append) == [
        "a",
        "a",
    ]
    assert [(r.state, r.needs_keys) for r in written] == [("paused", False), ("paused", False)]
    assert orphaned(written[0]) == written[0]


async def test_the_run_view_shows_the_live_counters_before_the_file_has_them(
    client: httpx.AsyncClient, harness: Harness
) -> None:
    """``run.json`` is written on a state change and every half minute. A page that opens in
    between gets the counters the runner keeps in the index, which is what its events carry."""
    launched = await _launch(client)
    run_store = harness.store.find_run(launched["run_id"])
    assert run_store is not None
    assert run_store.read_run().progress.by_arm == {}
    run_store.set_progress("qrng", "stub_free", done=3, total=12)
    view = (await client.get(f"{API}/runs/{launched['run_id']}")).json()
    assert view["run"]["progress"]["by_arm"] == {
        "qrng": {"by_card": {"stub_free": {"done": 3, "total": 12, "aborted": 0}}}
    }
    # The file itself is not touched by a read.
    assert run_store.read_run().progress.by_arm == {}


# ── readiness route ───────────────────────────────────────────────────────────


async def test_readiness_route_issues_a_report_and_writes_on_no_run(
    client: httpx.AsyncClient, harness: Harness
) -> None:
    """The route answers with the report and its id. It has no way to name a run: anybody
    with an account could otherwise replace the readiness record of any run (audit S-01)."""
    launched = await _launch(client)
    stored = harness.store.find_run(launched["run_id"])
    assert stored is not None
    before = stored.read_run(), stored.run_dir.readiness_json.read_bytes()

    resp = await client.post(f"{API}/readiness", json={"config": _study_dict()}, headers=_auth())
    assert resp.status_code == 200, resp.text
    issued = resp.json()
    assert issued["report_id"].startswith("rdy_") and issued["blocking"] == []
    report = issued["report"]
    assert set(report["arms"]) == {"qrng", "prng_seed_7"}
    assert report["equivalence_ok"] is True and report["tier0_source"] == "engine_log"

    named = await client.post(
        f"{API}/readiness",
        json={"config": _study_dict(), "run_id": launched["run_id"]},
        headers=_auth(),
    )
    err = _assert_envelope(named, 400, "invalid_request_error")
    assert err["param"] == "run_id"
    assert (stored.read_run(), stored.run_dir.readiness_json.read_bytes()) == before


async def test_a_launch_goes_by_the_report_it_names(
    client: httpx.AsyncClient, harness: Harness
) -> None:
    """The setup checks readiness and then launches with the report's id. The run keeps the
    server's copy: the canary's ``run.json`` had no ``tier0_source``, so the runner did not
    know that its token records come from the engine log and would not have missed one."""
    resp = await client.post(f"{API}/readiness", json={"config": _study_dict()}, headers=_auth())
    assert resp.status_code == 200, resp.text
    issued = resp.json()
    report = issued["report"]
    rendered = await client.post(
        f"{API}/prereg/render", json={"config": _study_dict(), "readiness": report}
    )
    launched = await _launch(
        client, readiness_id=issued["report_id"], prereg_hash=rendered.json()["prereg_hash"]
    )
    # The document the host read is the one that was frozen.
    assert launched["prereg_stale"] is False
    view = (await client.get(f"{API}/runs/{launched['run_id']}")).json()
    assert view["run"]["tier0_source"] == "engine_log"
    assert view["run"]["determinism_tier"] == report["determinism_tier"]
    assert view["readiness"]["at"] == report["at"]
    stored = harness.store.find_run(launched["run_id"])
    assert stored is not None
    on_disk = stored.read_readiness()
    assert on_disk is not None and on_disk.tier0_source == "engine_log"
    log = [json.loads(line) for line in _lines(stored.run_dir.readiness_log_jsonl)]
    assert [(entry["purpose"], entry["passed"], entry["blocking"]) for entry in log] == [
        ("launch", True, [])
    ]
    assert log[0]["report"]["at"] == report["at"]


async def test_a_launch_that_names_no_report_makes_the_check_itself(
    client: httpx.AsyncClient, harness: Harness
) -> None:
    launched = await _launch(client)
    view = (await client.get(f"{API}/runs/{launched['run_id']}")).json()
    assert view["run"]["tier0_source"] == "engine_log"
    assert view["readiness"]["equivalence_ok"] is True
    # The check ran on the engine, and the run generated nothing.
    assert harness.readiness_engine.requests and harness.engine.requests == []


async def test_a_launch_takes_no_report_from_the_request(
    client: httpx.AsyncClient, harness: Harness
) -> None:
    """A report in the request could say anything, so the field is gone (audit D-01)."""
    report = passing_report(StudyConfig.model_validate(_study_dict()), at=NOW)
    body = {
        "config": _study_dict(),
        "kind": "pilot",
        "provider_keys": {"anthropic": ANTHROPIC_SECRET},
        "readiness": report.model_dump(mode="json"),
    }
    err = _assert_envelope(await client.post(f"{API}/runs", json=body, headers=_auth()), 400)
    assert err["param"] == "readiness"
    assert harness.store.study_ids() == []


async def test_a_report_opens_only_for_its_study_its_launcher_and_its_time(
    settings: Settings,
) -> None:
    settings = _two_launchers(settings)
    harness = Harness(settings)
    config = _study_dict()
    async with (
        harness.app.router.lifespan_context(harness.app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=harness.app), base_url="http://test"
        ) as c,
    ):
        harness.state.clock = lambda: NOW
        issued = (await c.post(f"{API}/readiness", json={"config": config}, headers=_auth())).json()

        async def launch(study: dict[str, Any], key: str, report_id: str) -> httpx.Response:
            body = {
                "config": study,
                "kind": "pilot",
                "readiness_id": report_id,
                "provider_keys": {"anthropic": ANTHROPIC_SECRET},
            }
            return await c.post(f"{API}/runs", json=body, headers=_auth(key))

        refusals = [
            await launch({**config, "title": "Another study"}, GOOD_KEY, issued["report_id"]),
            await launch(config, SECOND_KEY, issued["report_id"]),
            await launch(config, GOOD_KEY, "rdy_" + "0" * 32),
        ]
        assert harness.store.study_ids() == []
        # It opens for the study and the launcher it was made for, and more than once
        # (a pilot and then the full run) while it is young enough.
        harness.state.clock = lambda: NOW + READINESS_MAX_AGE
        assert (await launch(config, GOOD_KEY, issued["report_id"])).status_code == 201
        # A report older than the limit is gone, for a launch as for a start.
        harness.state.clock = lambda: NOW + READINESS_MAX_AGE + timedelta(seconds=1)
        refusals.append(await launch(config, GOOD_KEY, issued["report_id"]))
        messages = set()
        for refused in refusals:
            err = _assert_envelope(refused, 409, "readiness_error")
            assert err["param"] == "readiness_id"
            messages.add(err["message"])
        # One message for every cause: an id says nothing about a report it does not open.
        assert len(messages) == 1 and "make the readiness check again" in messages.pop()


# ── the readiness gate on launch, start and resume (audit D-01) ────────────────


def _gated(settings: Settings, **fields: Any) -> tuple[Harness, StubReadiness]:
    """A harness whose readiness check is a stand-in the test steers, on the clock ``NOW``."""
    checker = StubReadiness(lambda: NOW, **fields)
    harness = Harness(settings, readiness_checker=checker)
    harness.state.clock = lambda: NOW
    return harness, checker


def _readiness_log(harness: Harness, run_id: str) -> list[tuple[str, bool]]:
    stored = harness.store.find_run(run_id)
    assert stored is not None
    return [
        (entry["purpose"], entry["passed"])
        for entry in map(json.loads, _lines(stored.run_dir.readiness_log_jsonl))
    ]


@pytest.mark.parametrize(
    ("fields", "says"),
    [
        ({"tier0_source": "api_logprobs"}, "token log is not available"),
        ({"equivalence_ok": False}, "do not share one sampling pipeline"),
        (
            {
                "arms": {
                    "qrng": ArmReadiness(available=False, reason="entropy server unreachable"),
                    "prng_seed_7": ArmReadiness(available=True),
                }
            },
            "arm 'qrng' is not available: entropy server unreachable",
        ),
        (
            {"entropy": EntropyHealth(rpc_ok=True, currently_degraded=True, fallback_count=3)},
            "entropy source is not healthy",
        ),
    ],
    ids=["no-token-log", "not-equivalent", "arm-unavailable", "entropy-degraded"],
)
async def test_a_study_its_readiness_report_refuses_is_not_launched(
    settings: Settings, fields: dict[str, Any], says: str
) -> None:
    """An arm the check found unavailable is not left out of a run: the run is refused, and
    a study with a quantum arm starts only with the engine's token log (audit D-01)."""
    harness, _ = _gated(settings, **fields)
    _clear_registry_for_tests()
    async with (
        harness.app.router.lifespan_context(harness.app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=harness.app), base_url="http://test"
        ) as c,
    ):
        body = {
            "config": _study_dict(),
            "kind": "pilot",
            "provider_keys": {"anthropic": ANTHROPIC_SECRET},
        }
        for named in (False, True):
            if named:
                issued = (
                    await c.post(
                        f"{API}/readiness", json={"config": _study_dict()}, headers=_auth()
                    )
                ).json()
                assert any(says in reason for reason in issued["blocking"])
                body["readiness_id"] = issued["report_id"]
            err = _assert_envelope(
                await c.post(f"{API}/runs", json=body, headers=_auth()), 409, "readiness_error"
            )
            assert err["param"] == "readiness" and says in err["message"]
        # Nothing was frozen, no run exists, and the key of the refused launch is held nowhere.
        assert harness.store.study_ids() == [] and len(harness.state.registry) == 0
        assert registered_secrets() == ()


async def test_a_start_goes_by_the_launch_report_for_thirty_minutes_then_checks_again(
    settings: Settings,
) -> None:
    harness, checker = _gated(settings)
    async with (
        harness.app.router.lifespan_context(harness.app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=harness.app), base_url="http://test"
        ) as c,
    ):
        first = await _launch(c)
        host = {"X-Host-Token": first["host_token"]}
        assert checker.calls == 1
        # At the limit the launch's report still stands: no second check.
        harness.state.clock = checker.clock = lambda: NOW + READINESS_MAX_AGE
        started = await c.post(
            f"{API}/runs/{first['run_id']}/control", json={"action": "start"}, headers=host
        )
        assert started.status_code == 200, started.text
        assert checker.calls == 1
        await _wait_state(c, first["run_id"], {"complete"})
        assert _readiness_log(harness, first["run_id"]) == [("launch", True)]

        harness.state.clock = checker.clock = lambda: NOW
        second = await _launch(c)
        host = {"X-Host-Token": second["host_token"]}
        assert checker.calls == 2
        # A second later than the limit the report is too old, and the start makes its own.
        late = NOW + READINESS_MAX_AGE + timedelta(seconds=1)
        harness.state.clock = checker.clock = lambda: late
        started = await c.post(
            f"{API}/runs/{second['run_id']}/control", json={"action": "start"}, headers=host
        )
        assert started.status_code == 200, started.text
        assert checker.calls == 3
        view = await _wait_state(c, second["run_id"], {"complete"})
        assert datetime.fromisoformat(view["readiness"]["at"]) == late
        assert _readiness_log(harness, second["run_id"]) == [("launch", True), ("start", True)]


async def test_a_start_whose_new_check_refuses_leaves_the_run_as_it_was(
    settings: Settings,
) -> None:
    harness, checker = _gated(settings)
    async with (
        harness.app.router.lifespan_context(harness.app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=harness.app), base_url="http://test"
        ) as c,
    ):
        launched = await _launch(c)
        run_id, host = launched["run_id"], {"X-Host-Token": launched["host_token"]}
        stored = harness.store.find_run(run_id)
        assert stored is not None
        before = stored.read_run()
        late = NOW + READINESS_MAX_AGE + timedelta(minutes=5)
        harness.state.clock = checker.clock = lambda: late
        checker.fields["tier0_source"] = "api_logprobs"
        refused = await c.post(
            f"{API}/runs/{run_id}/control", json={"action": "start"}, headers=host
        )
        err = _assert_envelope(refused, 409, "readiness_error")
        assert "does not let this study start" in err["message"]
        assert "token log is not available" in err["message"]
        # The run is still to be started, under the report it had; the refusal is on file.
        assert stored.read_run() == before and harness.engine.requests == []
        assert _readiness_log(harness, run_id) == [("launch", True), ("start", False)]
        # Once the engine is in order again the same start goes through.
        del checker.fields["tier0_source"]
        started = await c.post(
            f"{API}/runs/{run_id}/control", json={"action": "start"}, headers=host
        )
        assert started.status_code == 200, started.text
        await _wait_state(c, run_id, {"complete"})


async def test_every_resume_makes_a_new_check_and_a_refusal_leaves_the_run_paused(
    settings: Settings,
) -> None:
    """A resume after a pause never goes by an older report (decision of checkpoint 2)."""
    harness, checker = _gated(settings)
    async with (
        harness.app.router.lifespan_context(harness.app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=harness.app), base_url="http://test"
        ) as c,
    ):
        launched = await _launch(c)
        run_id, host = launched["run_id"], {"X-Host-Token": launched["host_token"]}
        live = harness.state.registry.get(run_id)
        assert live is not None
        # A run that waits for its judge key: generation is done, the thread has ended.
        live.secrets = SecretBag({})
        await c.post(f"{API}/runs/{run_id}/control", json={"action": "start"}, headers=host)
        await _wait_state(c, run_id, {"needs_keys"})
        supplied = await c.post(
            f"{API}/runs/{run_id}/keys",
            json={"provider_keys": {"anthropic": ANTHROPIC_SECRET}},
            headers=host,
        )
        assert supplied.json()["state"] == "paused"
        stored = harness.store.find_run(run_id)
        assert stored is not None
        before = stored.read_run()
        assert checker.calls == 1

        # The clock has not moved: the launch's report is seconds old, and the resume
        # checks again all the same. This check refuses.
        checker.fields["entropy"] = EntropyHealth(
            rpc_ok=False, currently_degraded=True, fallback_count=0
        )
        refused = await c.post(
            f"{API}/runs/{run_id}/control", json={"action": "resume"}, headers=host
        )
        err = _assert_envelope(refused, 409, "readiness_error")
        assert "does not let this study resume" in err["message"]
        assert checker.calls == 2
        assert stored.read_run() == before
        assert _readiness_log(harness, run_id) == [("launch", True), ("resume", False)]

        del checker.fields["entropy"]
        resumed = await c.post(
            f"{API}/runs/{run_id}/control", json={"action": "resume"}, headers=host
        )
        assert resumed.status_code == 200, resumed.text
        assert checker.calls == 3
        await _wait_state(c, run_id, {"complete"})
        assert _readiness_log(harness, run_id) == [
            ("launch", True),
            ("resume", False),
            ("resume", True),
        ]


# ── run.json has one way in (audit R-02) ──────────────────────────────────────


async def test_what_a_host_does_during_a_run_is_still_in_its_record_afterwards(
    settings: Settings,
) -> None:
    """The orchestrator used to write the record it read at its start, so a withdrawal or
    a key supplied while it ran was undone at its next state change."""
    harness = Harness(settings, engine=StubEngine(chunk_delay_s=0.01))
    async with (
        harness.app.router.lifespan_context(harness.app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=harness.app), base_url="http://test"
        ) as c,
    ):
        launched = await _launch(c)
        run_id, host = launched["run_id"], {"X-Host-Token": launched["host_token"]}
        await c.post(f"{API}/runs/{run_id}/control", json={"action": "start"}, headers=host)
        await _wait_state(c, run_id, {"running"})
        live = harness.state.registry.get(run_id)
        assert live is not None and live.thread_alive
        withdrawn = await c.post(
            f"{API}/studies/{launched['study_id']}/withdraw",
            json={"reason": "the wrong prompt file was mounted"},
            headers=host,
        )
        assert withdrawn.status_code == 200, withdrawn.text
        supplied = await c.post(
            f"{API}/runs/{run_id}/keys",
            json={"provider_keys": {"openai": "sk-" + "o" * 40}},
            headers=host,
        )
        assert supplied.status_code == 200, supplied.text
        assert live.thread_alive  # both happened while the run was executing
        await _wait_state(c, run_id, {"complete"})
        stored = harness.store.find_run(run_id)
        assert stored is not None
        record = stored.read_run()
        assert record.state == "complete" and record.withdrawn is True
        assert record.keys_present == {"openai": True, "anthropic": True, "custom": False}
        assert stored.run_dir.withdrawn_md.is_file()


# ── keys: only what a launch needs, and no longer than it needs them (S-04) ───


async def test_a_refused_launch_leaves_no_string_in_the_redaction_list(
    client: httpx.AsyncClient, harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_registry_for_tests()
    body = {"config": _study_dict(), "kind": "pilot"}
    made_up = "not-a-key-but-a-word-of-somebody-elses-record"
    refusals = [
        # refused by a check before the keys are needed
        ({**body, "config": _study_dict(cards=[{"card_id": "nope"}])}, {"anthropic": made_up}),
        # a slot that is not one of the three
        (body, {"anthropic": ANTHROPIC_SECRET, "qrng": made_up}),
        # a key too long, and one too short to be scrubbed from a log
        (body, {"anthropic": "k" * (MAX_SECRET_LENGTH + 1)}),
        (body, {"anthropic": "short"}),
    ]
    for payload, keys in refusals:
        resp = await client.post(
            f"{API}/runs", json={**payload, "provider_keys": keys}, headers=_auth()
        )
        err = _assert_envelope(resp, 400, "invalid_request_error")
        assert made_up not in err["message"] and "short" not in err["message"].split()
        assert registered_secrets() == ()

    # A launch that fails after its keys were registered lets go of them again.
    def broken(run: Run) -> RunStore:
        raise OSError("disk full")

    monkeypatch.setattr(harness.store, "create_run", broken)
    with pytest.raises(OSError, match="disk full"):
        await client.post(
            f"{API}/runs",
            json={**body, "provider_keys": {"anthropic": ANTHROPIC_SECRET}},
            headers=_auth(),
        )
    assert registered_secrets() == () and len(harness.state.registry) == 0


async def test_an_aborted_run_holds_no_key(client: httpx.AsyncClient, harness: Harness) -> None:
    _clear_registry_for_tests()
    launched = await _launch(client)
    run_id, host = launched["run_id"], {"X-Host-Token": launched["host_token"]}
    assert registered_secrets() == (ANTHROPIC_SECRET,)
    aborted = await client.post(
        f"{API}/runs/{run_id}/control", json={"action": "abort"}, headers=host
    )
    assert aborted.status_code == 200 and aborted.json()["state"] == "aborted"
    live = harness.state.registry.get(run_id)
    stored = harness.store.find_run(run_id)
    assert live is not None and stored is not None
    assert len(live.secrets) == 0 and registered_secrets() == ()
    assert not any(stored.read_run().keys_present.values())
    # And it takes none any more.
    late = await client.post(
        f"{API}/runs/{run_id}/keys",
        json={"provider_keys": {"anthropic": ANTHROPIC_SECRET}},
        headers=host,
    )
    _assert_envelope(late, 409, "conflict_error")
    assert registered_secrets() == ()


# ── what the open routes say about a run (audit S-06) ─────────────────────────


async def test_the_open_run_view_leaves_out_the_server_only_fields(
    client: httpx.AsyncClient, harness: Harness
) -> None:
    launched = await _launch(client)
    stored = harness.store.find_run(launched["run_id"])
    assert stored is not None
    record = stored.read_run()
    assert record.key_name == "alice" and record.host_token_hash and record.keys_present
    view = (await client.get(f"{API}/runs/{launched['run_id']}")).json()
    assert not SERVER_ONLY_RUN_FIELDS & set(view["run"])
    assert record.host_token_hash not in json.dumps(view)
    study = (await client.get(f"{API}/studies/{launched['study_id']}")).json()
    assert all(not SERVER_ONLY_RUN_FIELDS & set(run) for run in study["runs"])
    # Everything else of the record is there.
    assert set(view["run"]) | SERVER_ONLY_RUN_FIELDS >= set(record.model_dump(mode="json"))


# ── a backend that stops (audit R-01) ─────────────────────────────────────────


async def test_a_shutdown_mid_run_leaves_the_run_resumable_and_nothing_is_lost(
    settings: Settings,
) -> None:
    """A deploy or a reboot during generation: the run is paused, never aborted, and the
    next backend finishes it with every sample generated exactly once."""
    first = Harness(settings, engine=StubEngine(chunk_delay_s=0.02))
    async with first.app.router.lifespan_context(first.app):
        transport = httpx.ASGITransport(app=first.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            launched = await _launch(c)
            run_id, host = launched["run_id"], {"X-Host-Token": launched["host_token"]}
            await c.post(f"{API}/runs/{run_id}/control", json={"action": "start"}, headers=host)
            await _wait_state(c, run_id, {"running"})
            while not first.engine.requests:
                await asyncio.sleep(0.005)
    # The lifespan has ended: that was the shutdown, in the middle of generation.
    stored = first.store.find_run(run_id)
    assert stored is not None
    record = stored.read_run()
    assert record.state == "needs_keys" and record.needs_keys is True  # it held the judge key
    assert record.interrupted_at is not None, "the next boot tells the host by this"
    done_before = sum(len(stored.completed_refs(arm, "stub_free")) for arm in ARMS)
    assert done_before < TOTAL_SAMPLES
    first.store.close()

    second = Harness(settings)
    async with second.app.router.lifespan_context(second.app):
        transport = httpx.ASGITransport(app=second.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            assert (await c.get(f"{API}/runs/{run_id}")).json()["run"]["state"] == "needs_keys"
            await c.post(
                f"{API}/runs/{run_id}/keys",
                json={"provider_keys": {"anthropic": ANTHROPIC_SECRET}},
                headers=host,
            )
            resumed = await c.post(
                f"{API}/runs/{run_id}/control", json={"action": "resume"}, headers=host
            )
            assert resumed.status_code == 200, resumed.text
            await _wait_state(c, run_id, {"complete"})
    again = second.store.find_run(run_id)
    assert again is not None
    assert again.read_run().interrupted_at is None, "it went on: the interruption is over"
    for arm in ARMS:
        rows = [
            GenerationRow.model_validate(r) for r in again.iter_generation_rows(arm, "stub_free")
        ]
        completed = [row.sample_ref for row in rows if row.finish_reason in ("stop", "length")]
        assert len(completed) == len(set(completed)) == TOTAL_SAMPLES // len(ARMS)
    # It resumed where it stopped: what was complete before the shutdown was not sent again.
    assert len(second.engine.requests) == TOTAL_SAMPLES - done_before


async def test_a_host_abort_stays_an_abort_through_a_shutdown(settings: Settings) -> None:
    harness = Harness(settings, engine=StubEngine(chunk_delay_s=0.02))
    async with harness.app.router.lifespan_context(harness.app):
        transport = httpx.ASGITransport(app=harness.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            launched = await _launch(c)
            run_id, host = launched["run_id"], {"X-Host-Token": launched["host_token"]}
            await c.post(f"{API}/runs/{run_id}/control", json={"action": "start"}, headers=host)
            await _wait_state(c, run_id, {"running"})
            await c.post(f"{API}/runs/{run_id}/control", json={"action": "abort"}, headers=host)
    stored = harness.store.find_run(run_id)
    assert stored is not None and stored.read_run().state == "aborted"


async def test_readiness_equivalence_refusal_is_409(client: httpx.AsyncClient) -> None:
    config = _study_dict(
        arms=[
            {"id": "qrng", "model": "qr-llm", "sampling": "creative", "source": "qrng"},
            {
                "id": "t1",
                "model": "qr-llm",
                "sampling": "t1_minp",
                "source": "prng_seeded",
                "study_seed": 7,
            },
        ]
    )
    resp = await client.post(f"{API}/readiness", json={"config": config}, headers=_auth())
    err = _assert_envelope(resp, 409, "readiness_error")
    assert "refusing" in err["message"]


# ── SSE unit behaviour ────────────────────────────────────────────────────────


def test_merge_deltas_coalesces_same_sample_only() -> None:
    evs = [
        RunEvent("sample.delta", {"sample_ref": "a", "text": "he"}, 1),
        RunEvent("sample.delta", {"sample_ref": "a", "text": "llo", "thinking": "t"}, 2),
        RunEvent("sample.delta", {"sample_ref": "b", "text": "x"}, 3),
        RunEvent("sample.delta", {"sample_ref": "a", "text": "!"}, 4),
    ]
    merged = merge_deltas(evs)
    assert [e.data for e in merged] == [
        {"sample_ref": "a", "text": "hello", "thinking": "t"},
        {"sample_ref": "b", "text": "x"},
        {"sample_ref": "a", "text": "!"},
    ]
    assert merged[0].seq == 2


# ── preflight ─────────────────────────────────────────────────────────────────


def test_preflight_checks(settings: Settings, tmp_path: Path, keys_file: Path) -> None:
    checks = {c.name: c for c in preflight.run_checks(settings, engine=False)}
    assert checks["data_dir"].ok and checks["keys"].ok and checks["registry"].ok
    assert "1 entry" in checks["keys"].detail
    keys_file.write_text("[]", encoding="utf-8")
    bad = {c.name: c for c in preflight.run_checks(settings, engine=False)}
    assert not bad["keys"].ok and bad["keys"].fatal
    unreachable = load_settings({"QR_EVALS_VLLM_ORIGIN": "http://127.0.0.1:9"})
    engine = preflight.check_engine(unreachable)
    assert not engine.ok and not engine.fatal


def test_preflight_refuses_a_relay_password_the_service_cannot_read_or_everyone_can(
    tmp_path: Path, keys_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mode of the file is looked at, never its content (invariant 3)."""
    secret = tmp_path / "smtp-password"
    secret.write_text("re_" + "never-read-by-the-check", encoding="utf-8")
    mail = {
        "QR_EVALS_DATA_DIR": str(tmp_path / "data"),
        "QR_EVALS_KEYS_FILE": str(keys_file),
        "QR_EVALS_SMTP_HOST": "smtp.resend.com",
        "QR_EVALS_SMTP_USER": "resend",
        "QR_EVALS_SMTP_PASSWORD_FILE": str(secret),
        "QR_EVALS_MAIL_FROM": "evals@entropic.science",
        "QR_EVALS_ADMIN_EMAIL": "jachym@entropic.science",
    }
    assert preflight.check_mail(load_settings(mail)) is None, "mail off: nothing to check"
    on = load_settings({**mail, "QR_EVALS_MAIL_ENABLED": "1"})
    fix = preflight.MAIL_FOLDER_FIX.format(path=secret)
    real_stat = Path.stat

    def mode(bits: int) -> None:
        # The mode the box would report: Windows keeps no "group" or "others" bits.
        monkeypatch.setattr(
            Path,
            "stat",
            lambda self, **kw: (
                os.stat_result((0o100000 | bits, 0, 0, 1, 0, 0, 0, 0, 0, 0))
                if self == secret
                else real_stat(self, **kw)
            ),
        )

    mode(0o640)
    assert preflight.check_mail(on) == preflight.Check(
        "mail", True, f"{secret} readable here and not by everyone"
    )
    mode(0o644)
    everyone = preflight.check_mail(on)
    assert everyone == preflight.Check(
        "mail", False, f"{secret} is readable by everyone (mode 0644); {fix}"
    )
    mode(0o640)
    monkeypatch.setattr(preflight.os, "access", lambda path, how: False)
    unreadable = preflight.check_mail(on)
    assert unreadable == preflight.Check(
        "mail", False, f"{secret} is not readable by this user; {fix}"
    )
    assert "never-read-by-the-check" not in repr([unreadable, everyone])


def test_preflight_main_exit_codes(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[preflight.Check] = [
        preflight.Check("data_dir", True, "ok"),
        preflight.Check("engine", False, "down", fatal=False),
    ]
    monkeypatch.setattr(preflight, "load_settings", lambda: settings)
    monkeypatch.setattr(preflight, "run_checks", lambda s: iter(calls))
    assert preflight.main([]) == preflight.EXIT_WARN
    calls.append(preflight.Check("keys", False, "unreadable"))
    assert preflight.main(["--quiet"]) == preflight.EXIT_REFUSED
    out = capsys.readouterr().err
    assert "[FAIL] keys: unreadable" in out and "REFUSED" in out


def test_entrypoint_refuses_bad_boot(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    from qr_llm_evals import entrypoint

    monkeypatch.setattr(entrypoint, "load_settings", lambda: settings)
    monkeypatch.setattr(
        entrypoint,
        "run_checks",
        lambda s: iter([preflight.Check("keys", False, "unreadable")]),
    )
    with pytest.raises(SystemExit) as exc:
        entrypoint.build_asgi_app()
    assert exc.value.code == entrypoint.EXIT_REFUSED
    monkeypatch.setattr(entrypoint, "run_checks", lambda s: iter([]))
    app = entrypoint.build_asgi_app()
    assert app.state.qr.settings is settings


# ── headless equivalence through the API path ────────────────────────────────


async def test_viewed_run_matches_headless_artifacts(
    client: httpx.AsyncClient, harness: Harness, tmp_path: Path
) -> None:
    launched = await _launch(client, keys={"anthropic": ANTHROPIC_SECRET})
    run_id, host = launched["run_id"], {"X-Host-Token": launched["host_token"]}
    await client.post(f"{API}/runs/{run_id}/control", json={"action": "start"}, headers=host)
    await client.get(f"{API}/runs/{run_id}/events")  # a subscribed viewer
    await _wait_state(client, run_id, {"complete"})
    viewed = harness.store.find_run(run_id)
    assert viewed is not None

    other = Store(tmp_path / "headless")
    study = StudyConfig.model_validate(_study_dict())
    sd = other.freeze_study(study, harness.state.prereg_renderer(study))
    rs = other.create_run(viewed.read_run().model_copy(update={"state": "created"}))
    ctl = RunControl()
    ctl.start()
    Orchestrator(
        study,
        load_cards(FIXTURES / "evals"),
        rs,
        RunnerConfig(
            vllm_origin="http://stub",
            max_inflight=2,
            repo_root=FIXTURES,
            token_log_dir=str(tmp_path / "headless-log"),
        ),
        secrets=SecretBag({"anthropic": ANTHROPIC_SECRET}),
        sink=NullEventSink(),
        control=ctl,
        transport=StubEngine(token_log_dir=tmp_path / "headless-log").transport,
        judge_transport=StubJudge().transport,
        clock=lambda: NOW,
        perf=lambda: 0.0,
    ).run()
    assert sd.study_id == viewed.study_id
    for arm in ("qrng", "prng_seed_7"):
        a = viewed.arm_card(arm, "stub_free").generations_jsonl.read_bytes()
        b = rs.arm_card(arm, "stub_free").generations_jsonl.read_bytes()
        assert a == b
