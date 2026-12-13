"""Readiness checks of the entropy server's route (spec 8.5, 9.3; R55, R58).

Each check runs against ``stub_engine.StubEngine`` with its token log on, once
where the server behaves and once where it does not: the serving control and
its keying, the applied conditioning, the stricter equivalence of a quantum
arm and its same-route controls, the route test, the raw reference and the
in-flight warning.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.readiness import ReadinessConfig, run_readiness
from qr_llm_evals.readiness.server_route import (
    RouteFindings,
    check_equivalence,
    compare_route,
    same_route_violations,
)
from qr_llm_evals.store import Run
from qr_llm_evals.store.artifacts import dump_row
from qr_llm_evals.store.schema import ReadinessReport
from stub_engine import StubEngine, keyed_block

NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
MODEL = {"id": "qr-llm", "family": "qr_llm", "provider": "qr_server", "served_name": "qr-llm"}
QRNG = {"id": "qrng", "model": "qr-llm", "sampling": "creative", "source": "qrng"}


def _uniform(seed: int, **extra: Any) -> dict[str, Any]:
    return {
        "id": f"prng_uniform_{seed}",
        "model": "qr-llm",
        "sampling": "creative",
        "source": "prng_uniform",
        "study_seed": seed,
        **extra,
    }


SEEDED = {
    "id": "prng_seed_7",
    "model": "qr-llm",
    "sampling": "creative",
    "source": "prng_seeded",
    "study_seed": 7,
}
FP0, FP1, FPU = "a" * 64, "b" * 64, "c" * 64
RAW_BLOCK = {
    "mode": "raw",
    "reference": "sliding",
    "window_draws": 4096,
    "fingerprints": {"dragonfly-0": FP0, "dragonfly-1": FP1, "prng_uniform": FPU},
}
FINGERPRINTS = {"dragonfly-0": FP0, "dragonfly-1": FP1, "prng_uniform": FPU}


def _study(arms: list[dict[str, Any]], conditioning: dict[str, Any] | None = None) -> StudyConfig:
    data: dict[str, Any] = {
        "title": "Route readiness study",
        "authors": ["Entropic Science"],
        "contact": "hello@entropic.science",
        "created_at": NOW.isoformat(),
        "models": [MODEL],
        "arms": arms,
        "cards": [{"card_id": "stub_free"}],
        "judge": {"model": "claude-sonnet-4-6"},
        "narrative_model": MODEL,
    }
    if conditioning is not None:
        data["conditioning"] = conditioning
    return StudyConfig.model_validate(data)


def _aes_study() -> StudyConfig:
    return _study([QRNG, _uniform(1), _uniform(7)], {"mode": "aes128"})


def _raw_study() -> StudyConfig:
    return _study([QRNG, _uniform(1), _uniform(7)], RAW_BLOCK)


def _config(log_dir: Path | None, **overrides: Any) -> ReadinessConfig:
    base: dict[str, Any] = {
        "vllm_origin": "http://stub",
        "replays": 2,
        "replay_tokens": 4,
        "load_streams": 2,
        "load_tokens": 4,
        "token_log_wait_s": 0.0,
        "token_log_dir": None if log_dir is None else str(log_dir),
    }
    base.update(overrides)
    return ReadinessConfig(**base)


def _run(study: StudyConfig, engine: StubEngine, log_dir: Path | None, **kw: Any) -> Any:
    return run_readiness(
        study, _config(log_dir, **kw), transport=engine.transport, clock=lambda: NOW
    )


def _checks(report: ReadinessReport, name: str) -> dict[str, Any]:
    return {c.arm_id: c for c in report.checks if c.name == name}


# ── the whole route, healthy ─────────────────────────────────────────────────


def test_an_aes_study_on_a_healthy_server_passes_every_route_check(tmp_path: Path) -> None:
    engine = StubEngine(n_tokens=8, token_log_dir=tmp_path)
    report = _run(_aes_study(), engine, tmp_path)

    assert all(a.available for a in report.arms.values()), report.arms
    control = _checks(report, "server_control")
    assert set(control) == {"prng_uniform_1", "prng_uniform_7"}
    assert all(c.ok for c in control.values())
    assert "keying 'seed'" in control["prng_uniform_1"].detail
    applied = _checks(report, "conditioning_applied")
    assert set(applied) == {"qrng", "prng_uniform_1", "prng_uniform_7"}
    assert all(c.ok and "aes128;" + "0" * 32 + ";88" in c.detail for c in applied.values())
    equivalence = _checks(report, "same_route_equivalence")
    assert set(equivalence) == {"prng_uniform_1", "prng_uniform_7"}
    assert all(c.ok for c in equivalence.values())
    route = _checks(report, "route_test")
    assert set(route) == {"prng_uniform_1", "prng_uniform_7"}
    assert all(c.ok for c in route.values())
    assert "equal at all 8 shared token positions" in route["prng_uniform_1"].detail

    # the route test probes the in-engine and the server source, raw, ideal, the study's draw
    probes = [b for b in engine.requests if "/route/" in b["request_id"]]
    assert [b["vllm_xargs"]["qr_entropy_source_type"] for b in probes] == [
        "seeded_prng",
        "qbert_prng_uniform",
    ]
    assert {b["vllm_xargs"]["qr_seed"] for b in probes} == {probes[0]["vllm_xargs"]["qr_seed"]}
    assert all(b["vllm_xargs"]["qr_conditioning_mode"] == "raw" for b in probes)
    assert all(b["vllm_xargs"].get("qr_reference", "ideal") == "ideal" for b in probes)
    assert all(b["vllm_xargs"]["qr_sample_count"] == 4800 for b in probes)
    assert probes[0]["messages"] == probes[1]["messages"]


def test_a_study_without_server_controls_or_the_block_is_asked_for_the_card_only(
    tmp_path: Path,
) -> None:
    engine = StubEngine(n_tokens=8, token_log_dir=tmp_path)
    report = _run(_study([QRNG, SEEDED]), engine, tmp_path)
    assert [(c.name, c.arm_id, c.ok) for c in report.checks] == [("quantum_card", "qrng", True)]
    assert report.warnings == []
    assert not any("/route/" in rid for rid in engine.request_ids)


# ── server_control ───────────────────────────────────────────────────────────


def test_a_control_served_by_a_card_is_unavailable(tmp_path: Path) -> None:
    engine = StubEngine(
        n_tokens=8, token_log_dir=tmp_path, devices={"qbert_prng_uniform": "dragonfly-0"}
    )
    report = _run(_aes_study(), engine, tmp_path)
    check = _checks(report, "server_control")["prng_uniform_1"]
    assert not check.ok and "expected 'prng_uniform'" in check.detail
    arm = report.arms["prng_uniform_1"]
    assert not arm.available and arm.reason is not None
    assert arm.reason.startswith("server_control: ")
    assert report.arms["qrng"].available


def test_a_control_not_keyed_by_the_seed_is_unavailable(tmp_path: Path) -> None:
    engine = StubEngine(n_tokens=8, token_log_dir=tmp_path, keying="nonce")
    report = _run(_aes_study(), engine, tmp_path)
    check = _checks(report, "server_control")["prng_uniform_7"]
    assert not check.ok and "keying ['nonce']" in check.detail
    assert not report.arms["prng_uniform_7"].available


def test_without_the_token_log_nothing_is_confirmed(tmp_path: Path) -> None:
    engine = StubEngine(n_tokens=8, token_log_dir=tmp_path)
    report = _run(_aes_study(), engine, None)
    assert not any(c.ok for c in report.checks if c.name != "same_route_equivalence")
    for arm_id in ("qrng", "prng_uniform_1", "prng_uniform_7"):
        assert not report.arms[arm_id].available
        assert "QR_EVALS_TOKEN_LOG_DIR is unset" in str(report.arms[arm_id].reason)


# ── conditioning_applied ─────────────────────────────────────────────────────


def test_another_applied_conditioning_makes_the_arms_unavailable(tmp_path: Path) -> None:
    engine = StubEngine(
        n_tokens=8, token_log_dir=tmp_path, conditioning="aes128;" + "0" * 32 + ";64"
    )
    report = _run(_aes_study(), engine, tmp_path)
    check = _checks(report, "conditioning_applied")["qrng"]
    assert not check.ok and "the study registers 'aes128;" in check.detail
    assert not report.arms["qrng"].available


# ── same_route_equivalence ───────────────────────────────────────────────────


def test_same_route_equivalence_allows_source_seed_and_a_pinned_card_only() -> None:
    quantum = {"qr_entropy_source_type": "quantum_grpc", "qr_preset": "p", "qr_reference": "x"}
    control = {**quantum, "qr_entropy_source_type": "qbert_prng_uniform", "qr_seed": 3}
    assert same_route_violations(quantum, control, pinned=False) == []
    pinned = {**quantum, "qr_entropy_card": "dragonfly-1"}
    assert same_route_violations(pinned, control, pinned=True) == []
    assert same_route_violations(pinned, control, pinned=False) == ["qr_entropy_card"]
    other = {**control, "qr_top_p": 0.9}
    assert same_route_violations(quantum, other, pinned=False) == ["qr_top_p"]


def test_a_control_whose_envelope_differs_in_more_fails_equivalence() -> None:
    study = _aes_study()
    envelopes = {
        "qrng": {"qr_entropy_source_type": "quantum_grpc", "qr_sample_count": 4800},
        "prng_uniform_1": {
            "qr_entropy_source_type": "qbert_prng_uniform",
            "qr_seed": 1,
            "qr_sample_count": 4800,
        },
        "prng_uniform_7": {
            "qr_entropy_source_type": "qbert_prng_uniform",
            "qr_seed": 7,
            "qr_sample_count": 10_000,
        },
    }
    findings = RouteFindings()
    check_equivalence(study, envelopes, findings)
    by_arm = {c.arm_id: c for c in findings.checks}
    assert by_arm["prng_uniform_1"].ok
    assert not by_arm["prng_uniform_7"].ok
    assert "['qr_sample_count']" in by_arm["prng_uniform_7"].detail
    assert set(findings.failed) == {"prng_uniform_7"}


def test_a_pinned_raw_quantum_arm_may_differ_from_its_controls_in_the_card(
    tmp_path: Path,
) -> None:
    block = {**RAW_BLOCK, "card": "dragonfly-1"}
    engine = StubEngine(n_tokens=8, token_log_dir=tmp_path, fingerprints=FINGERPRINTS)
    report = _run(_study([QRNG, _uniform(1), _uniform(7)], block), engine, tmp_path)
    assert report.arms["qrng"].resolved_qr_args["qr_entropy_card"] == "dragonfly-1"
    assert all(c.ok for c in _checks(report, "same_route_equivalence").values())


# ── route_test (spec 8.5) ────────────────────────────────────────────────────


def test_the_stub_draws_the_keyed_generator_on_both_routes() -> None:
    engine = StubEngine()
    common = {"qr_seed": 99, "qr_sample_count": 4800, "qr_conditioning_mode": "raw"}
    in_engine = engine.token_row({**common, "qr_entropy_source_type": "seeded_prng"}, 3)
    server = engine.token_row({**common, "qr_entropy_source_type": "qbert_prng_uniform"}, 3)
    assert in_engine["sample_mean"] == server["sample_mean"]
    assert in_engine["u_value"] == server["u_value"]
    assert server["keying"] == "seed" and server["entropy_device"] == "prng_uniform"
    assert in_engine["entropy_device"] is None
    block = keyed_block(99, 3, 4800)
    assert in_engine["sample_mean"] == sum(block) / len(block)


def test_a_route_that_draws_other_bytes_fails_the_route_test(tmp_path: Path) -> None:
    engine = StubEngine(n_tokens=8, token_log_dir=tmp_path, route_broken=True)
    report = _run(_aes_study(), engine, tmp_path)
    route = _checks(report, "route_test")
    assert set(route) == {"prng_uniform_1", "prng_uniform_7"}
    assert not any(c.ok for c in route.values())
    assert "sample_mean differs at token 0" in route["prng_uniform_1"].detail
    assert not report.arms["prng_uniform_1"].available
    assert "route_test: " in str(report.arms["prng_uniform_1"].reason)
    assert report.arms["qrng"].available
    # the control itself still reports pseudo-random bytes keyed by the seed
    assert all(c.ok for c in _checks(report, "server_control").values())


def test_compare_route_reads_every_shared_position() -> None:
    rows = [{"token_index": i, "sample_mean": 127.0 + i, "u_value": 0.5} for i in range(4)]
    server = [{**r, "keying": "seed", "entropy_device": "prng_uniform"} for r in rows]
    assert compare_route(rows, server[:2], control="prng_uniform") == []
    changed = [*server[:3], {**server[3], "u_value": 0.6}]
    assert compare_route(rows, changed, control="prng_uniform") == [
        "u_value differs at token 3: 0.5 in the engine, 0.6 on the server"
    ]
    unkeyed = [{**server[0], "keying": "reply"}, *server[1:]]
    problems = compare_route(rows, unkeyed, control="prng_uniform")
    assert problems and "keying 'reply'" in problems[0]


# ── raw_reference ────────────────────────────────────────────────────────────


def test_a_raw_study_whose_server_reports_the_registered_reference_passes(
    tmp_path: Path,
) -> None:
    engine = StubEngine(n_tokens=8, token_log_dir=tmp_path, fingerprints=FINGERPRINTS)
    report = _run(_raw_study(), engine, tmp_path)
    raw = _checks(report, "raw_reference")
    assert set(raw) == {"qrng", "prng_uniform_1", "prng_uniform_7"}
    assert all(c.ok for c in raw.values()), raw
    assert "dragonfly-0, dragonfly-1" in raw["qrng"].detail
    assert all(a.available for a in report.arms.values())
    # one pinned probe per registered card
    pins = [
        b["vllm_xargs"].get("qr_entropy_card")
        for b in engine.requests
        if b["request_id"].startswith("readiness/qrng/raw_reference/")
    ]
    assert pins == ["dragonfly-0", "dragonfly-1"]
    # a raw study has no conditioned arm
    assert _checks(report, "conditioning_applied") == {}


def test_a_card_with_another_fingerprint_makes_the_raw_arm_unavailable(tmp_path: Path) -> None:
    engine = StubEngine(
        n_tokens=8,
        token_log_dir=tmp_path,
        fingerprints={**FINGERPRINTS, "dragonfly-1": "d" * 64},
    )
    report = _run(_raw_study(), engine, tmp_path)
    check = _checks(report, "raw_reference")["qrng"]
    assert not check.ok
    assert check.detail.startswith("dragonfly-1: ref_fingerprint")
    assert not report.arms["qrng"].available
    assert all(c.ok for k, c in _checks(report, "raw_reference").items() if k != "qrng")


def test_another_window_makes_the_raw_arm_unavailable(tmp_path: Path) -> None:
    engine = StubEngine(
        n_tokens=8, token_log_dir=tmp_path, fingerprints=FINGERPRINTS, window_draws=1024
    )
    report = _run(_raw_study(), engine, tmp_path)
    check = _checks(report, "raw_reference")["prng_uniform_1"]
    assert not check.ok and "ref_window [1024]" in check.detail
    assert not report.arms["prng_uniform_1"].available


# ── max_inflight ─────────────────────────────────────────────────────────────


def test_max_inflight_below_what_a_matched_set_needs_is_said_in_the_report(tmp_path: Path) -> None:
    """One quantum arm and two controls under the pair rule: a set is one part of three."""
    engine = StubEngine(n_tokens=8, token_log_dir=tmp_path)
    report = _run(_aes_study(), engine, tmp_path, max_inflight=2)
    assert len(report.warnings) == 1
    assert report.warnings[0].startswith("a run of this study will not start: the limit on")
    assert "(QR_EVALS_MAX_INFLIGHT) is 2" in report.warnings[0]
    assert (
        "the largest part of a matched set of this study's 3 arms needs 3 in flight"
        in report.warnings[0]
    )
    assert all(a.available for a in report.arms.values())

    # One part at a time: the run starts, and the report says that a card stands idle.
    engine = StubEngine(n_tokens=8, token_log_dir=tmp_path)
    report = _run(_aes_study(), engine, tmp_path, max_inflight=3)
    (advice,) = report.warnings
    assert "will not start" not in advice and "the run is valid and slower" in advice
    assert "1 of the entropy server's 2 cards stands idle" in advice and "to 6 or more" in advice

    # A part for each card: nothing to say.
    engine = StubEngine(n_tokens=8, token_log_dir=tmp_path)
    assert _run(_aes_study(), engine, tmp_path, max_inflight=6).warnings == []


# ── the report on disk ───────────────────────────────────────────────────────


def test_the_route_checks_are_written_and_absent_when_there_are_none(tmp_path: Path) -> None:
    healthy = _run(
        _aes_study(), StubEngine(n_tokens=8, token_log_dir=tmp_path), tmp_path, max_inflight=1
    )
    data = dump_row(healthy)
    assert {c["name"] for c in data["checks"]} >= {"server_control", "route_test"}
    assert data["warnings"] and ReadinessReport.model_validate(data) == healthy

    legacy = _run(_study([QRNG, SEEDED]), StubEngine(n_tokens=8), None)
    legacy_data = dump_row(legacy)
    assert "checks" not in legacy_data and "warnings" not in legacy_data
    # nested in a run record the empty fields are left out too, so run.json keeps its bytes
    run = Run(
        run_id="r1",
        study_id="s1",
        kind="pilot",
        created_at=NOW,
        key_name="test",
        host_token_hash="b" * 64,
        config_hash="c" * 64,
        readiness=ReadinessReport.model_validate(json.loads(json.dumps(legacy_data))),
    )
    assert "checks" not in dump_row(run)["readiness"]


# ── quantum_card ─────────────────────────────────────────────────────────────


def test_a_quantum_arm_served_by_a_card_passes_and_the_report_names_the_card(
    tmp_path: Path,
) -> None:
    report = _run(_aes_study(), StubEngine(n_tokens=8, token_log_dir=tmp_path), tmp_path)
    check = _checks(report, "quantum_card")
    assert set(check) == {"qrng"}, "only a quantum arm is asked for a card"
    assert check["qrng"].ok
    assert "name the card ['dragonfly-0'] and carry no keying" in check["qrng"].detail

    # A study without a conditioning block is checked too: the label is the same.
    legacy = _run(_study([QRNG, SEEDED]), StubEngine(n_tokens=8, token_log_dir=tmp_path), tmp_path)
    assert _checks(legacy, "quantum_card")["qrng"].ok and legacy.arms["qrng"].available


def test_a_quantum_lane_bound_to_a_pseudo_random_source_makes_the_arm_unavailable(
    tmp_path: Path,
) -> None:
    """Audit D-14: the rows say ``is_fallback: false``, and nothing else looked at the device."""
    engine = StubEngine(
        n_tokens=8, token_log_dir=tmp_path, devices={"quantum_grpc": "prng_uniform"}
    )
    report = _run(_aes_study(), engine, tmp_path)
    check = _checks(report, "quantum_card")["qrng"]
    assert not check.ok
    assert "name no card of the entropy server" in check.detail
    assert "entropy_device ['prng_uniform']" in check.detail
    arm = report.arms["qrng"]
    assert not arm.available and arm.reason is not None and "quantum_card:" in arm.reason
    # The controls are served as they should be and stay available.
    assert report.arms["prng_uniform_1"].available


def test_without_the_token_log_a_quantum_arm_cannot_be_confirmed(tmp_path: Path) -> None:
    report = _run(_aes_study(), StubEngine(n_tokens=8), None)
    check = _checks(report, "quantum_card")["qrng"]
    assert not check.ok and "QR_EVALS_TOKEN_LOG_DIR is unset" in check.detail
    assert not report.arms["qrng"].available

    # A study without a conditioning block, where no token log is read, is checked as it
    # always was: nothing on such a deployment says what served a draw.
    legacy = _run(_study([QRNG, SEEDED]), StubEngine(n_tokens=8), None)
    assert legacy.checks == [] and legacy.arms["qrng"].available


# ── the limit on requests in flight ──────────────────────────────────────────


def test_the_report_says_when_the_limit_does_not_carry_a_matched_set(tmp_path: Path) -> None:
    quantum = [{**QRNG, "id": f"qrng_{name}"} for name in "abc"]
    study = _study([*quantum, _uniform(1), _uniform(7), _uniform(42)], {"mode": "aes128"})
    engine = StubEngine(n_tokens=8, token_log_dir=tmp_path)
    # The pair rule: a quantum arm and a control start together, so a part needs two.
    below = _run(study, engine, tmp_path, max_inflight=1)
    (warning,) = below.warnings
    assert warning.startswith("a run of this study will not start: the limit on requests")
    assert "is 1" in warning and "needs 2 in flight" in warning and "to 4 or more" in warning
    # Two or three carry one pair: the run starts, and one card stands idle.
    (advice,) = _run(study, engine, tmp_path, max_inflight=3).warnings
    assert "will not start" not in advice and "valid and slower" in advice
    assert "to 4 or more" in advice
    # A pair for each card, and nothing is said. Six arms are never asked for.
    assert _run(study, engine, tmp_path, max_inflight=4).warnings == []
    assert _run(study, engine, tmp_path, max_inflight=None).warnings == []


def test_readiness_opens_no_more_quantum_streams_than_there_are_cards(tmp_path: Path) -> None:
    """The check's own load and throughput probes keep the rule of a run: one reply a card."""
    engine = StubEngine(n_tokens=8, token_log_dir=tmp_path, chunk_delay_s=0.01)
    report = _run(
        _aes_study(),
        engine,
        tmp_path,
        load_streams=4,
        throughput_probe=True,
        throughput_streams=4,
        throughput_tokens=8,
    )
    assert all(a.available for a in report.arms.values()) and report.measured_tps is not None
    load = [rid for rid in engine.request_ids if "/qrng/load/" in rid]
    throughput = [rid for rid in engine.request_ids if "/qrng/throughput/" in rid]
    assert len(load) == 2 and len(throughput) == 2
    assert engine.peak_open["quantum_grpc"] <= 2
