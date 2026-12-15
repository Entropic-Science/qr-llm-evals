"""Which sampler and entropy server a study runs against (audit R-09).

The harness reads the engine's own account of itself after the readiness
probes, stores it in the report (and so in ``run.json``), refuses the arms the
engine cannot serve, and says when the components changed under a run.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from qr_llm_evals.models.schema import StudyConfig, config_hash
from qr_llm_evals.readiness import ReadinessConfig, components, run_readiness
from qr_llm_evals.store import Run, RunStore, Store
from qr_llm_evals.store.artifacts import dump_row
from qr_llm_evals.store.schema import ArmReadiness, Components, ReadinessReport
from qr_llm_evals.tier0.acquire import SUPPORTED_LOG_VERSIONS
from stub_engine import StubEngine

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
MODEL = {"id": "qr-llm", "family": "qr_llm", "provider": "qr_server", "served_name": "qr-llm"}
EXTERNAL = {"id": "gpt", "family": "external", "provider": "openai", "served_name": "gpt-4o"}
QRNG = {"id": "qrng", "model": "qr-llm", "sampling": "creative", "source": "qrng"}
UNIFORM = {
    "id": "control_1",
    "model": "qr-llm",
    "sampling": "creative",
    "source": "prng_uniform",
    "study_seed": 1,
}
SEEDED = {
    "id": "seeded_7",
    "model": "qr-llm",
    "sampling": "creative",
    "source": "prng_seeded",
    "study_seed": 7,
}
GREEDY = {"id": "greedy", "model": "qr-llm", "sampling": "greedy", "source": "prng_system"}
PROVIDER = {"id": "gpt", "model": "gpt", "sampling": "creative", "source": "provider"}

HEALTHY = Components(
    sampler_version="0.9.0+stub",
    token_log_version=2,
    entropy_server_version="1.1.0",
    entropy_api_level=2,
)


def _study(arms: list[dict[str, Any]], *, conditioned: bool = True) -> StudyConfig:
    models = [MODEL, EXTERNAL] if any(a["model"] == "gpt" for a in arms) else [MODEL]
    config: dict[str, Any] = {
        "title": "Components test study",
        "authors": ["Entropic Science"],
        "contact": "hello@entropic.science",
        "created_at": NOW.isoformat(),
        "models": models,
        "arms": arms,
        "cards": [{"card_id": "stub_free"}],
        "judge": {"model": "claude-sonnet-4-6"},
        "narrative_model": MODEL,
    }
    if conditioned:
        config["conditioning"] = {}
    return StudyConfig.model_validate(config)


def _config(tmp_path: Path) -> ReadinessConfig:
    return ReadinessConfig(
        vllm_origin="http://stub",
        priority=100,  # research after people, as on the box: no caution
        replays=2,
        replay_tokens=4,
        load_streams=1,
        load_tokens=4,
        token_log_dir=str(tmp_path / "logs"),
        token_log_wait_s=0.0,
    )


def _run(study: StudyConfig, engine: StubEngine, tmp_path: Path, **kw: Any) -> ReadinessReport:
    engine.token_log_dir = tmp_path / "logs"
    return run_readiness(
        study, _config(tmp_path), transport=engine.transport, clock=lambda: NOW, **kw
    )


# ── reading what the engine says ─────────────────────────────────────────────


def test_the_components_are_read_from_the_health_route() -> None:
    body = {
        "rpc_ok": True,
        "sampler_version": "0.1.0.dev190+gc5ede65",
        "token_log_version": 2,
        "entropy_server": {"api_level": 2, "version": "1.1.0"},
    }
    assert components.read_components(body) == Components(
        sampler_version="0.1.0.dev190+gc5ede65",
        token_log_version=2,
        entropy_server_version="1.1.0",
        entropy_api_level=2,
    )


@pytest.mark.parametrize(
    "body",
    [
        {},  # a qr-sampler older than the keys
        {"rpc_ok": True, "entropy_server": None},  # the server has not answered yet
        {"sampler_version": "", "token_log_version": 0, "entropy_server": {}},
        {"sampler_version": 7, "token_log_version": "2", "entropy_server": "1.1.0"},
        {"token_log_version": True, "entropy_server": {"api_level": True, "version": 3}},
        "not an object",
        None,
    ],
)
def test_what_the_engine_does_not_say_is_not_guessed(body: Any) -> None:
    assert components.read_components(body) == Components()


def test_a_server_older_than_the_version_field_still_has_its_level() -> None:
    found = components.read_components({"entropy_server": {"api_level": 2, "version": ""}})
    assert found.entropy_api_level == 2 and found.entropy_server_version is None


def test_an_engine_that_does_not_answer_names_nothing() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    assert components.fetch_components("http://stub", transport=httpx.MockTransport(boom)) == (
        Components()
    )
    down = StubEngine(health_down=True)
    assert components.fetch_components("http://stub", transport=down.transport) == Components()
    up = StubEngine()
    assert components.fetch_components("http://stub", transport=up.transport) == HEALTHY


# ── what the harness requires ────────────────────────────────────────────────


def test_a_healthy_engine_serves_every_arm() -> None:
    study = _study([QRNG, UNIFORM, SEEDED, GREEDY, PROVIDER])
    assert components.unmet(HEALTHY, study) == {}
    assert HEALTHY.token_log_version in SUPPORTED_LOG_VERSIONS


def test_an_engine_whose_logs_this_harness_cannot_read_serves_no_sampled_arm() -> None:
    """Every arm that samples through qr-sampler has its token records built
    from the engine's log. A greedy arm and a provider arm have none."""
    study = _study([QRNG, UNIFORM, SEEDED, GREEDY, PROVIDER])
    old = components.unmet(Components(), study)
    assert set(old) == {"qrng", "control_1", "seeded_7"}
    assert all("older than the layout this harness reads (2)" in why for why in old.values())
    newer = components.unmet(HEALTHY.model_copy(update={"token_log_version": 3}), study)
    assert set(newer) == {"qrng", "control_1", "seeded_7"}
    assert "writes token logs of layout 3; this harness reads 2" in newer["qrng"]
    assert "0.9.0+stub" in newer["qrng"]


@pytest.mark.parametrize(
    ("level", "says"), [(None, "has not reported"), (0, "level 0"), (1, "level 1")]
)
def test_an_arm_that_draws_from_the_entropy_server_needs_its_draw_context(
    level: int | None, says: str
) -> None:
    """Without it a control is not keyed by its seed and a reply does not stay
    on one card. An arm whose bytes are made inside the engine does not care."""
    study = _study([QRNG, UNIFORM, SEEDED, GREEDY])
    found = HEALTHY.model_copy(update={"entropy_api_level": level})
    unmet = components.unmet(found, study)
    assert set(unmet) == {"qrng", "control_1"}
    assert all(says in why for why in unmet.values())


def test_an_unmet_arm_becomes_unavailable_and_keeps_an_earlier_reason() -> None:
    study = _study([QRNG, SEEDED])
    arms = {
        "qrng": ArmReadiness(available=True, resolved_qr_args={"qr_preset": "creative_sampling"}),
        "seeded_7": ArmReadiness(available=False, reason="engine answered 400: nope"),
    }
    out = components.apply(arms, Components(), study)
    assert not out["qrng"].available and "token-log layout" in str(out["qrng"].reason)
    assert out["qrng"].resolved_qr_args == {"qr_preset": "creative_sampling"}
    assert out["seeded_7"].reason == "engine answered 400: nope"
    assert components.apply(arms, HEALTHY, study) == arms


# ── a change under a run ─────────────────────────────────────────────────────


def test_a_change_between_two_checks_is_one_sentence() -> None:
    assert components.drift(HEALTHY, HEALTHY) is None
    assert components.drift(None, HEALTHY) is None  # a report from before the record
    assert components.drift(HEALTHY, None) is None
    assert components.drift(Components(), HEALTHY) is None  # nothing was known before
    after = HEALTHY.model_copy(
        update={"sampler_version": "0.9.1+stub", "entropy_server_version": "1.2.0"}
    )
    sentence = components.drift(HEALTHY, after)
    assert sentence is not None
    assert "qr-sampler 0.9.0+stub → 0.9.1+stub" in sentence
    assert "the entropy server 1.1.0 → 1.2.0" in sentence
    assert "token-log layout" not in sentence  # unchanged, not named
    gone = components.drift(HEALTHY, Components())
    assert gone is not None and "qr-sampler 0.9.0+stub → None" in gone


# ── at readiness ─────────────────────────────────────────────────────────────


def _run_store(root: Path, study: StudyConfig) -> RunStore:
    store = Store(root)
    study_dir = store.freeze_study(study, "# prereg\n")
    return store.create_run(
        Run(
            run_id="run_c",
            study_id=study_dir.study_id,
            kind="pilot",
            created_at=NOW,
            key_name="k",
            host_token_hash="b" * 64,
            config_hash=config_hash(study),
        )
    )


def test_readiness_records_what_it_ran_against(tmp_path: Path) -> None:
    study = _study([QRNG, UNIFORM])
    run_store = _run_store(tmp_path / "data", study)
    engine = StubEngine(n_tokens=4)
    report = _run(study, engine, tmp_path, run_store=run_store)
    assert report.components == HEALTHY
    assert all(arm.available for arm in report.arms.values()), report.arms
    assert report.tier0_source == "engine_log"
    assert report.warnings == []
    # In run.json, with the report, and in readiness.json.
    assert run_store.read_run().readiness == report
    stored = dump_row(run_store.read_run())["readiness"]["components"]
    assert stored == {
        "sampler_version": "0.9.0+stub",
        "token_log_version": 2,
        "entropy_server_version": "1.1.0",
        "entropy_api_level": 2,
    }
    # The engine was asked what it is after the probes had drawn, not before.
    assert engine.health_reads == 2


def test_readiness_refuses_an_engine_with_a_sampler_from_before_the_header(tmp_path: Path) -> None:
    """Its logs have no header: the harness would refuse every sample's records.
    Readiness says so once, before the first reply."""
    study = _study([QRNG, UNIFORM, SEEDED])
    report = _run(study, StubEngine(n_tokens=4, log_version=None), tmp_path)
    assert report.components == Components()
    assert {arm_id for arm_id, arm in report.arms.items() if arm.available} == set()
    assert "Update qr-sampler in the engine" in str(report.arms["qrng"].reason)
    # And the token log it does write is not taken for one this harness reads.
    assert report.tier0_source == "api_logprobs"


def test_readiness_refuses_server_drawn_arms_on_an_entropy_server_without_the_draw_context(
    tmp_path: Path,
) -> None:
    study = _study([QRNG, SEEDED], conditioned=False)
    engine = StubEngine(n_tokens=4, entropy_server={"api_level": 0, "version": ""})
    report = _run(study, engine, tmp_path)
    assert report.components is not None and report.components.entropy_api_level == 0
    assert not report.arms["qrng"].available
    assert "needs level 2" in str(report.arms["qrng"].reason)
    assert report.arms["seeded_7"].available  # its bytes are made inside the engine


def test_a_second_check_of_a_run_says_when_the_components_changed(tmp_path: Path) -> None:
    study = _study([QRNG, UNIFORM])
    run_store = _run_store(tmp_path / "data", study)
    first = _run(study, StubEngine(n_tokens=4), tmp_path, run_store=run_store)
    assert first.warnings == []
    same = _run(study, StubEngine(n_tokens=4), tmp_path, run_store=run_store)
    assert same.warnings == []
    upgraded = StubEngine(n_tokens=4, sampler_version="0.9.1+stub")
    second = _run(study, upgraded, tmp_path, run_store=run_store)
    (warning,) = second.warnings
    assert "qr-sampler 0.9.0+stub → 0.9.1+stub" in warning
    assert all(arm.available for arm in second.arms.values())  # recorded, not refused
    assert run_store.read_run().readiness == second


def test_a_report_without_components_keeps_the_bytes_it_always_had() -> None:
    """A report made before the harness read them, as in every archived run and
    in the readiness snapshot of a pinned pre-registration."""
    report = ReadinessReport(
        at=NOW,
        entropy={"rpc_ok": True, "currently_degraded": False, "fallback_count": 0},
        equivalence_ok=True,
        determinism_tier="none",
        tier0_source="api_logprobs",
        epsilon_supported=False,
    )
    assert "components" not in report.model_dump(mode="json")
    assert "components" not in dump_row(report)
    assert ReadinessReport.model_validate(report.model_dump(mode="json")) == report
    with_them = report.model_copy(update={"components": HEALTHY})
    assert with_them.model_dump(mode="json")["components"]["entropy_api_level"] == 2


def test_a_check_kept_for_a_run_carries_the_change_into_the_record(tmp_path: Path) -> None:
    """The API makes a fresh check before a resume and keeps it on the run
    (``LiveRun.note_readiness``). That is where a redeploy between two sittings
    of a run becomes visible: in the report the run goes on with, and in the
    log of its checks."""
    from qr_llm_evals.api.registry import RunRegistry
    from qr_llm_evals.keys.secrets import SecretBag
    from qr_llm_evals.store.artifacts import iter_jsonl

    study = _study([QRNG, UNIFORM])
    run_store = _run_store(tmp_path / "data", study)
    live = RunRegistry().register(run_store, SecretBag())
    base = ReadinessReport(
        at=NOW,
        entropy={"rpc_ok": True, "currently_degraded": False, "fallback_count": 0},
        equivalence_ok=True,
        determinism_tier="none",
        tier0_source="engine_log",
        epsilon_supported=False,
        components=HEALTHY,
    )
    live.note_readiness(base, purpose="launch", blocking=[])
    assert run_store.read_run().readiness == base

    redeployed = base.model_copy(
        update={"components": HEALTHY.model_copy(update={"entropy_server_version": "1.2.0"})}
    )
    live.note_readiness(redeployed, purpose="resume", blocking=[])
    kept = run_store.read_run().readiness
    assert kept is not None and kept.components == redeployed.components
    (warning,) = kept.warnings
    assert "the entropy server 1.1.0 → 1.2.0" in warning
    log = list(iter_jsonl(run_store.run_dir.readiness_log_jsonl))
    assert log[0]["report"].get("warnings", []) == [] and log[1]["report"]["warnings"] == [warning]

    # The same components again: nothing to say.
    live.note_readiness(redeployed, purpose="resume", blocking=[])
    again = run_store.read_run().readiness
    assert again is not None and again.warnings == []


def test_the_change_is_noted_once() -> None:
    report = ReadinessReport(
        at=NOW,
        entropy={"rpc_ok": True, "currently_degraded": False, "fallback_count": 0},
        equivalence_ok=True,
        determinism_tier="none",
        tier0_source="engine_log",
        epsilon_supported=False,
        components=HEALTHY,
    )
    later = report.model_copy(
        update={"components": HEALTHY.model_copy(update={"sampler_version": "1.0.0"})}
    )
    assert components.note_change(report, None) is report
    assert components.note_change(report, report) is report
    noted = components.note_change(later, report)
    assert len(noted.warnings) == 1 and "qr-sampler 0.9.0+stub → 1.0.0" in noted.warnings[0]
    assert components.note_change(noted, report) is noted
