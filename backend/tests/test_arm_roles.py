"""Arm roles: which arm is whose control (spec 9.1, 9.2, 9.6; R53, R54, R66, R67).

``cards/arm_roles.py`` is the one place the plan, the design rules, the
runner's taints and the stop rules ask. These tests pin its answers on both
paths and in both observer modes, the contrasts of the built-in plan it feeds,
the envelope of a same-route control, its provenance label and its taints.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

import run_check_helpers as h
from qr_llm_evals.cards import arm_roles, design, load_cards
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.models.envelope import SampleContext, build_envelope
from qr_llm_evals.models.provenance import provenance_fields
from qr_llm_evals.models.schema import (
    CONDITIONED_SOURCES,
    SOURCE_LABELS,
    Arm,
    Conditioning,
    ModelRef,
    StudyConfig,
    read_draft,
)
from qr_llm_evals.models.seeds import derive_seed
from qr_llm_evals.store.schema import Provenance
from stub_engine import StubEngine

FIXTURES = Path(__file__).resolve().parents[2] / "packages" / "contracts" / "fixtures"
AES = Conditioning().model_dump(mode="json")
RAW = {**AES, "mode": "raw", "reference": "ideal"}


def _arm(arm_id: str, source: str, **kw: Any) -> dict[str, Any]:
    return {
        "id": arm_id,
        "model": "qr-llm",
        "sampling": "creative",
        "source": source,
        "study_seed": None,
        "observer_mode": "unsupervised",
        "availability": "available",
        **kw,
    }


QUANTUM = _arm("q", "qrng")
QUANTUM_RAW = _arm("q_raw", "qrng", entropy="raw")
UNIFORM = [_arm(f"u{s}", "prng_uniform", study_seed=s) for s in (1, 7)]
RESAMPLE = [_arm(f"r{s}", "prng_resample", study_seed=s, entropy="raw") for s in (1, 7)]
SEEDED = [_arm(f"s{s}", "prng_seeded", study_seed=s) for s in (1, 7)]


def _ids(arms: list[Any]) -> list[str]:
    return [a["id"] for a in arms]


# ── the module ───────────────────────────────────────────────────────────────


def test_the_server_drawn_sources_are_the_conditioned_sources_of_the_schema() -> None:
    assert arm_roles.SERVER_DRAWN == CONDITIONED_SOURCES
    assert set(SOURCE_LABELS) >= arm_roles.SERVER_DRAWN | arm_roles.IN_ENGINE


@pytest.mark.parametrize(
    ("arm", "conditioning", "path"),
    [
        (QUANTUM, AES, "conditioned"),
        (UNIFORM[0], AES, "conditioned"),
        (QUANTUM_RAW, AES, "raw"),
        (RESAMPLE[0], AES, "raw"),
        (QUANTUM, RAW, "raw"),
        (UNIFORM[0], RAW, "raw"),
        # A study without the block draws raw bytes against the ideal byte, as it always did.
        (QUANTUM, None, "raw"),
        (SEEDED[0], AES, "engine"),
        (_arm("e", "prng_epsilon", study_seed=1001, epsilon=0.1), AES, "engine"),
        (_arm("sys", "prng_system"), AES, "engine"),
        (_arm("p", "provider"), AES, None),
    ],
)
def test_path_of(arm: dict[str, Any], conditioning: Any, path: str | None) -> None:
    assert arm_roles.path_of(arm, conditioning) == path
    assert arm_roles.server_drawn(arm) == (path in ("conditioned", "raw"))


def test_controls_of_takes_the_same_route_controls_of_the_quantum_arm_s_path() -> None:
    arms = [QUANTUM, QUANTUM_RAW, *UNIFORM, *RESAMPLE, *SEEDED]
    assert _ids(arm_roles.controls_of(QUANTUM, arms, AES)) == ["u1", "u7"]
    assert _ids(arm_roles.controls_of(QUANTUM_RAW, arms, AES)) == ["r1", "r7"]
    assert arm_roles.has_same_route_controls(QUANTUM, arms, AES)


def test_controls_of_falls_back_to_the_unsupervised_seeded_arms_of_the_cell() -> None:
    other_cell = _arm("s_other", "prng_seeded", study_seed=1, sampling="t1_minp")
    supervised = _arm("s_sup", "prng_seeded", study_seed=7, observer_mode="supervised")
    arms = [QUANTUM, *SEEDED, other_cell, supervised]
    assert _ids(arm_roles.controls_of(QUANTUM, arms, AES)) == ["s1", "s7"]
    assert not arm_roles.has_same_route_controls(QUANTUM, arms, AES)
    # A raw quantum arm with no raw control falls back the same way.
    assert _ids(arm_roles.controls_of(QUANTUM_RAW, [QUANTUM_RAW, *UNIFORM, *SEEDED], AES)) == [
        "s1",
        "s7",
    ]


def test_controls_of_matches_the_observer_mode() -> None:
    supervised_q = {**QUANTUM, "observer_mode": "supervised"}
    supervised_u = [{**u, "observer_mode": "supervised"} for u in UNIFORM]
    arms = [QUANTUM, supervised_q, *UNIFORM, *supervised_u]
    assert _ids(arm_roles.controls_of(supervised_q, arms, AES)) == _ids(supervised_u)
    assert _ids(arm_roles.controls_of(QUANTUM, arms, AES)) == _ids(UNIFORM)


def test_a_seedless_or_unavailable_control_is_no_one_s_control() -> None:
    seedless = _arm("r_none", "prng_resample", entropy="raw")
    off = {**UNIFORM[0], "availability": "unavailable", "unavailable_reason": "off"}
    assert arm_roles.controls_of(QUANTUM_RAW, [QUANTUM_RAW, seedless], AES) == []
    assert _ids(arm_roles.controls_of(QUANTUM, [QUANTUM, off, UNIFORM[1]], AES)) == ["u7"]


def test_control_pairs_are_one_kind_path_and_mode_on_different_seeds() -> None:
    twin = _arm("u1_again", "prng_uniform", study_seed=1)
    supervised = _arm("u42_sup", "prng_uniform", study_seed=42, observer_mode="supervised")
    arms = [QUANTUM, *UNIFORM, *RESAMPLE, twin, supervised, *SEEDED]
    pairs = [(a["id"], b["id"]) for a, b in arm_roles.control_pairs(arms, AES)]
    assert pairs == [("u1", "u7"), ("u7", "u1_again"), ("r1", "r7")]
    # The seeded arms' pairs are the plan's own, as they always were.
    assert arm_roles.control_pairs(SEEDED, AES) == []


# ── the built-in plan ────────────────────────────────────────────────────────


def _study(arms: list[dict[str, Any]], conditioning: Any = AES, **kw: Any) -> StudyConfig:
    model = {"id": "qr-llm", "family": "qr_llm", "provider": "qr_server", "served_name": "qr-llm"}
    seeds = sorted({a["study_seed"] for a in arms if a.get("study_seed") is not None}) or [1]
    raw: dict[str, Any] = {
        "title": "Arm roles",
        "authors": ["Entropic Science"],
        "contact": "hello@entropic.science",
        "created_at": "2026-12-11T00:00:00+00:00",
        "models": [model],
        "arms": arms,
        "seeds": seeds,
        "cards": [{"card_id": "tier0_pit_residuals"}],
        "judge": {"model": "claude-sonnet-4-6"},
        "narrative_model": model,
        **kw,
    }
    if conditioning is not None:
        raw["conditioning"] = conditioning
    return StudyConfig.model_validate(raw)


def _contrasts(study: StudyConfig) -> list[tuple[str, tuple[str, ...], tuple[str, ...]]]:
    plan = StatisticalPlan.from_config(study, load_cards())
    return [(c.kind, c.a, c.b) for c in plan.contrasts]


def test_the_built_in_plan_compares_each_path_with_its_own_controls() -> None:
    study = _study([QUANTUM, *UNIFORM, QUANTUM_RAW, *RESAMPLE], {**AES, "reference": "sliding"})
    assert _contrasts(study) == [
        ("source", ("q",), ("u1", "u7")),
        ("source", ("q_raw",), ("r1", "r7")),
        ("seed_vs_seed", ("u1",), ("u7",)),
        ("seed_vs_seed", ("r1",), ("r7",)),
    ]


def test_the_study_with_intent_has_the_same_contrasts_among_supervised_arms() -> None:
    """R67: the same file with the quantum arm and its same-route controls supervised."""
    data = _designed()
    del data["design"]
    data["arms"] = [a for a in data["arms"] if a["id"] != "qrng_supervised"]
    without = StudyConfig.model_validate(data)
    intent = copy.deepcopy(data)
    for arm in intent["arms"]:
        if arm["source"] in ("qrng", "prng_uniform"):
            arm["observer_mode"] = "supervised"
    with_intent = StudyConfig.model_validate(intent)
    changed = [
        (a["id"], key)
        for a, b in zip(without.model_dump(mode="json")["arms"], intent["arms"], strict=True)
        for key in a
        if a[key] != b[key]
    ]
    assert changed == [
        ("qrng_unsupervised", "observer_mode"),
        ("prng_uniform_1", "observer_mode"),
        ("prng_uniform_7", "observer_mode"),
        ("prng_uniform_42", "observer_mode"),
    ]
    assert _contrasts(with_intent) == _contrasts(without)


def test_seeded_arms_are_compared_as_they_always_were() -> None:
    assert _contrasts(_study([QUANTUM, *SEEDED])) == [
        ("source", ("q",), ("s1", "s7")),
        ("seed_vs_seed", ("s1",), ("s7",)),
    ]


def test_a_biased_arm_without_seeded_arms_is_held_against_the_quantum_arm_s_controls() -> None:
    biased = _arm("e", "prng_epsilon", study_seed=1001, epsilon=0.1)
    plan = StatisticalPlan.from_config(_study([QUANTUM, *UNIFORM, biased]), load_cards())
    (positive,) = [c for c in plan.contrasts if c.kind == "epsilon"]
    assert (positive.a, positive.b) == (("e",), ("u1", "u7"))


def test_the_designed_template_compares_with_same_route_controls() -> None:
    raw = json.loads((FIXTURES / "study1.designed.json").read_text(encoding="utf-8"))
    plan = StatisticalPlan.from_config(StudyConfig.model_validate(raw), load_cards())
    assert plan.design is not None
    for hypothesis in plan.design.hypotheses:
        source = plan.contrasts[hypothesis.contrast]
        assert source.b == ("prng_uniform_1", "prng_uniform_7", "prng_uniform_42")
        assert len(hypothesis.negative_controls) == 3
    assert design.follows_control_recommendation(raw, ("qr-llm", "creative"))


# ── the design rules ─────────────────────────────────────────────────────────


def _designed() -> dict[str, Any]:
    return json.loads((FIXTURES / "study1.designed.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _codes(data: dict[str, Any]) -> list[str]:
    return [p["code"] for p in design.problems(data, load_cards())]


def test_a_cell_with_in_engine_controls_only_is_warned() -> None:
    data = _designed()
    for arm in data["arms"]:
        if arm["source"] == "prng_uniform":
            arm["source"] = "prng_seeded"
    StudyConfig.model_validate(data)
    assert "compare.in_engine_control" in _codes(data)
    assert "compare.in_engine_control" not in _codes(_designed())


def test_a_designed_cell_holds_one_path() -> None:
    data = _designed()
    data["arms"].append({**data["arms"][1], "id": "qrng_raw", "entropy": "raw"})
    codes = _codes(data)
    assert "compare.mixed_paths" in codes and "compare.reference_missing" in codes
    _, problems = read_draft(data)
    assert any("holds one path per cell" in problem for problem in problems)
    assert any("conditioning.reference is required" in problem for problem in problems)


def test_the_control_rule_counts_controls_of_one_kind() -> None:
    data = _designed()
    data["arms"] = [a for a in data["arms"] if a["id"] not in ("prng_uniform_7", "prng_uniform_42")]
    data["arms"].append({**data["arms"][-1], "id": "s7", "source": "prng_seeded", "study_seed": 7})
    data["arms"][-1].update(epsilon=None, availability="available", unavailable_reason=None)
    data["arms"].append({**data["arms"][-1], "id": "s42", "study_seed": 42})
    # One same-route control comes first: the two seeded arms are not the quantum arm's
    # controls, so the comparison has one arm on each side and no replicate arms.
    codes = _codes(data)
    assert "compare.no_replicates" in codes and "compare.too_few_seeds" not in codes
    found = [p for p in design.problems(data, load_cards()) if p["code"] == "compare.no_replicates"]
    assert [p["severity"] for p in found] == ["warning"]
    # It is a valid study: one control is enough to run, and the document says what follows.
    plan = StatisticalPlan.from_config(StudyConfig.model_validate(data), load_cards())
    assert plan.design is not None
    assert all(h.negative_controls == () for h in plan.design.hypotheses)
    source = next(c for c in plan.contrasts if c.kind == "source")
    assert source.b == ("prng_uniform_1",)
    # Two controls of one kind on one seed are one reply twice, not two replicates.
    twice = copy.deepcopy(data)
    twice["arms"].append(
        {**next(a for a in twice["arms"] if a["id"] == "prng_uniform_1"), "id": "prng_uniform_1b"}
    )
    with pytest.raises(ValueError, match="control arms of one kind .* must run on distinct seeds"):
        StudyConfig.model_validate(twice)


def test_a_biased_arm_may_not_share_a_same_route_control_s_seed() -> None:
    data = _designed()
    next(a for a in data["arms"] if a["source"] == "prng_epsilon").update(
        study_seed=42, availability="available", unavailable_reason=None
    )
    data["design"].update(claim="difference_or_equivalence", sensitivity_epsilon=0.03)
    with pytest.raises(ValueError, match="shares study_seed 42 with a prng_uniform arm"):
        StudyConfig.model_validate(data)
    assert "design.epsilon_seed_shared" in _codes(data)


# ── the same-route envelope, its label and its taints ────────────────────────

CTX = SampleContext(card_id="creative_diversity", prompt_id="p0001", epoch=2, max_tokens=512)
QR_LLM = ModelRef(id="qr-llm", family="qr_llm", provider="qr_server", served_name="qr-llm")


@pytest.mark.parametrize(
    "conditioning", [Conditioning(), Conditioning(mode="raw", reference="ideal")]
)
def test_a_same_route_envelope_differs_from_the_quantum_one_in_source_and_seed_alone(
    conditioning: Conditioning,
) -> None:
    quantum = build_envelope(Arm.model_validate(QUANTUM), CTX, conditioning=conditioning)
    control = build_envelope(Arm.model_validate(UNIFORM[1]), CTX, conditioning=conditioning)
    differing = sorted(
        k for k in quantum.keys() | control.keys() if quantum.get(k) != control.get(k)
    )
    assert differing == ["qr_entropy_source_type", "qr_seed"]
    assert control["qr_entropy_source_type"] == "qbert_prng_uniform"
    assert control["qr_seed"] == derive_seed(7, CTX.card_id, CTX.prompt_id, CTX.epoch)
    assert "qr_seed" not in quantum


def test_a_pinned_raw_quantum_arm_also_differs_in_its_card() -> None:
    conditioning = Conditioning(mode="raw", reference="frozen", card="dragonfly-0")
    quantum = build_envelope(Arm.model_validate(QUANTUM), CTX, conditioning=conditioning)
    control = build_envelope(Arm.model_validate(UNIFORM[1]), CTX, conditioning=conditioning)
    differing = sorted(
        k for k in quantum.keys() | control.keys() if quantum.get(k) != control.get(k)
    )
    assert differing == ["qr_entropy_card", "qr_entropy_source_type", "qr_seed"]


@pytest.mark.parametrize("source", ["prng_uniform", "prng_markov", "prng_resample"])
def test_a_same_route_control_is_never_quantum(source: str) -> None:
    arm = Arm.model_validate(_arm("c", source, study_seed=7))
    envelope = build_envelope(arm, CTX, conditioning=Conditioning())
    fields = provenance_fields(
        arm, QR_LLM, envelope, qr_seed=envelope["qr_seed"], pipeline_pinned=True
    )
    assert fields["quantum"] is False
    assert Provenance.model_validate(fields).source_label == SOURCE_LABELS[source]
    with pytest.raises(ValueError, match="quantum=true is impossible"):
        Provenance.model_validate({**fields, "quantum": True})


def _same_route_study() -> StudyConfig:
    config = h.study(seeded=0)
    data = config.model_dump(mode="json")
    data["arms"].append(
        {
            **copy.deepcopy(data["arms"][0]),
            "id": "uniform_7",
            "source": "prng_uniform",
            "study_seed": 7,
        }
    )
    data["conditioning"] = Conditioning().model_dump(mode="json")
    return StudyConfig.model_validate(data)


def test_a_fallback_token_row_taints_the_same_route_control_as_the_quantum_arm(
    tmp_path: Path,
) -> None:
    """Acceptance 15: the engine fell back on one token of each arm, in every reply of the sample.

    One token of six is over the share of the fallback rule, so each sample
    gets its three replies and is tainted for the last: the control exactly
    as the quantum arm.
    """
    fell = {f"{arm}/{h.CARD}/p1/1/told_nothing" for arm in ("qrng", "uniform_7")}
    engine = StubEngine()
    log_dir = tmp_path / "token-log"

    def rows_for(request_id: str) -> list[dict[str, Any]]:
        rows = [h.log_row(i) for i in range(engine.n_tokens)]
        if request_id.split("@")[0] in fell:
            rows[2]["entropy_is_fallback"] = True
        return rows

    h.engine_writes_logs(engine, log_dir, rows_for)
    config = _same_route_study()
    rs = h.run_store(tmp_path / "data", config)
    orch = h.orchestrator(
        rs,
        config,
        {h.CARD: h.card()},
        engine,
        runner_config=h.log_config(log_dir),
        tier0_source="engine_log",
    )
    assert orch.run().state == "complete"
    assert {(t.sample_ref, t.kind) for t in rs.taints()} == {
        (ref, "engine_fallback") for ref in fell
    }
    for arm_id in ("qrng", "uniform_7"):
        aside = list(rs.iter_set_aside_rows(arm_id, h.CARD))
        assert [(row["sample_ref"] in fell, row["attempt"]) for row in aside] == [
            (True, 1),
            (True, 2),
        ]
        (stored,) = [r for r in rs.generations(arm_id, h.CARD) if r.sample_ref in fell]
        assert stored.attempt == 3 and stored.provenance.quantum is False
    control = {r.sample_ref: r for r in rs.generations("uniform_7", h.CARD)}
    assert control and all(not r.provenance.quantum for r in control.values())
    assert all(r.provenance.source_label == "server_uniform_prng" for r in control.values())


def test_an_entropy_server_outage_taints_both_sides_alike(tmp_path: Path) -> None:
    degraded = {f"{arm}/{h.CARD}/p2/0/told_nothing" for arm in ("qrng", "uniform_7")}
    engine = StubEngine(degrade_refs=degraded)
    config = _same_route_study()
    rs = h.run_store(tmp_path / "data", config)
    # A study that registers its entropy is started only with the engine's token log found.
    orch = h.orchestrator(rs, config, {h.CARD: h.card()}, engine, tier0_source="engine_log")
    assert orch.run().state == "complete"
    taints = {(t.sample_ref, t.kind): t for t in rs.taints()}
    for ref in degraded:
        taint = taints[(ref, "qrng_degraded")]
        assert "entropy server" in taint.detail


def test_the_breaker_watches_every_server_drawn_arm(tmp_path: Path) -> None:
    config = _same_route_study()
    rs = h.run_store(tmp_path / "data", config)
    orch = h.orchestrator(rs, config, {h.CARD: h.card()}, StubEngine())
    assert orch._breaker._server_arms == frozenset({"qrng", "uniform_7"})


# ── several quantum arms of one comparison ───────────────────────────────────


def _cell(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [a for a in data["arms"] if (a["model"], a["sampling"]) == ("qr-llm", "creative")]


def test_quantum_arms_that_share_their_controls_are_one_comparison() -> None:
    data = _designed()
    quantum = next(a for a in data["arms"] if a["id"] == "qrng_unsupervised")
    data["arms"] += [{**quantum, "id": "qrng_b"}, {**quantum, "id": "qrng_c"}]
    found = arm_roles.comparisons(_cell(data), data["conditioning"])
    assert [([a["id"] for a in q], [c["id"] for c in controls]) for q, controls in found] == [
        (
            ["qrng_unsupervised", "qrng_b", "qrng_c"],
            ["prng_uniform_1", "prng_uniform_7", "prng_uniform_42"],
        )
    ]
    # The observed quantum arm is in no comparison while an unobserved one exists.
    assert "qrng_supervised" not in {a["id"] for q, _ in found for a in q}


def test_quantum_arms_on_two_paths_are_two_comparisons() -> None:
    data = _designed()
    quantum = next(a for a in data["arms"] if a["id"] == "qrng_unsupervised")
    control = next(a for a in data["arms"] if a["id"] == "prng_uniform_1")
    data["arms"] += [
        {**quantum, "id": "qrng_raw", "entropy": "raw"},
        {**control, "id": "resample_1", "source": "prng_resample", "entropy": "raw"},
        {
            **control,
            "id": "resample_7",
            "source": "prng_resample",
            "entropy": "raw",
            "study_seed": 7,
        },
    ]
    found = arm_roles.comparisons(_cell(data), data["conditioning"])
    assert [([a["id"] for a in q], [c["id"] for c in controls]) for q, controls in found] == [
        (["qrng_unsupervised"], ["prng_uniform_1", "prng_uniform_7", "prng_uniform_42"]),
        (["qrng_raw"], ["resample_1", "resample_7"]),
    ]


def test_a_cell_of_observed_quantum_arms_compares_those() -> None:
    data = _designed()
    data["arms"] = [a for a in data["arms"] if a["id"] != "qrng_unsupervised"]
    for arm in data["arms"]:
        if arm["source"] == "prng_uniform":
            arm["observer_mode"] = "supervised"
    found = arm_roles.comparisons(_cell(data), data["conditioning"])
    assert [[a["id"] for a in q] for q, _ in found] == [["qrng_supervised"]]
    assert [len(controls) for _, controls in found] == [3]
    # An arm that is switched off is in no comparison.
    for arm in data["arms"]:
        if arm["id"] == "qrng_supervised":
            arm.update(availability="unavailable", unavailable_reason="off")
    assert arm_roles.comparisons(_cell(data), data["conditioning"]) == []
