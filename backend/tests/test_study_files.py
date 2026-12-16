"""The study files of the repository: what each one registers, and that it is what was decided.

The owner's design (12 December 2026): the full study is AES-conditioned with three
quantum arms and three same-route controls on seeds 1, 7 and 42, unsupervised; the
smoke has one quantum arm and one control on seed 1 and takes every functional eval.
Every file with a conditioning block discards 88 bits and draws 25,600 bytes a token, and
so does a new study.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from qr_llm_evals.cards import design, load_cards
from qr_llm_evals.cards.arm_roles import SERVER_DRAWN
from qr_llm_evals.cards.endpoint_meta import meta_for
from qr_llm_evals.cards.estimates import tokens_per_arm
from qr_llm_evals.cards.shelved import SHELVED
from qr_llm_evals.cards.token_limits import MEASURED_LIMITS, recommended_max_tokens
from qr_llm_evals.models.envelope import SampleContext, build_envelope
from qr_llm_evals.models.schema import (
    DEFAULT_DISCARD_BITS,
    UNCONFIRMED_MARK,
    Conditioning,
    StudyConfig,
    unconfirmed_fields,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDIES = REPO_ROOT / "studies"
THESIS = STUDIES / "thesis_prompt_or_physics"
STUDY = THESIS / "study.yaml"
SMOKE = THESIS / "smoke.yaml"
SMOKE_TENTH = THESIS / "smoke_tenth.yaml"
#: Every study file of the repository that registers its entropy.
CONDITIONED = (
    STUDIES / "study1.yaml",
    STUDY,
    SMOKE,
    SMOKE_TENTH,
    STUDIES / "study2.yaml",
    STUDIES / "registry_canary.yaml",
    STUDIES / "registry_canary_long.yaml",
)
CTX = SampleContext(card_id="self_referential_probe", prompt_id="p0001", epoch=0, max_tokens=800)


def _script(name: str) -> ModuleType:
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


GEN = _script("gen_smoke_study")


def _raw(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _study(path: Path) -> StudyConfig:
    return StudyConfig.model_validate(_raw(path))


# ── discard 88 ───────────────────────────────────────────────────────────────


def test_a_new_study_discards_88_bits() -> None:
    """40 of every 128 bits are served: half the measured min-entropy of a raw block (about
    89 bits on both cards) has to cover the bits served, and at 80 it did not."""
    assert DEFAULT_DISCARD_BITS == 88
    block = Conditioning()
    assert (block.discard_bits, block.kept_bits, block.kept_bytes) == (88, 40, 5)
    # 25,600 bytes are 5,120 blocks of 5 kept bytes: 81,920 raw bytes read for a token.
    assert block.raw_bytes_read() == 5_120 * 16 == 81_920


def test_no_study_file_is_left_out_of_the_list() -> None:
    """A study file added later is held to the same rule: every one names its block."""
    found = {path for path in STUDIES.rglob("*.yaml") if "arms" in _raw(path)}
    assert {path for path in found if "conditioning" not in _raw(path)} == set()
    assert found == set(CONDITIONED)


@pytest.mark.parametrize("path", CONDITIONED, ids=lambda path: path.name)
def test_every_study_file_names_discard_88_and_sends_it(path: Path) -> None:
    """The process default of the entropy server and of the engine stays 80, so a study
    must name 88 itself and every arm that draws from the server must send it."""
    assert _raw(path)["conditioning"]["discard_bits"] == 88
    study = _study(path)
    block = study.conditioning
    assert block is not None and block.mode == "aes128"
    # A draw is a whole number of blocks of 5 kept bytes.
    assert block.draw_bytes % 5 == 0
    drawing = [arm for arm in study.arms if arm.source in SERVER_DRAWN]
    assert drawing, "no arm of this file draws from the entropy server"
    for arm in drawing:
        envelope = build_envelope(arm, CTX, conditioning=block)
        assert envelope["qr_conditioning_mode"] == "aes128", arm.id
        assert envelope["qr_conditioning_discard_bits"] == 88, arm.id
        assert envelope["qr_sample_count"] == block.draw_bytes, arm.id
    for arm in study.arms:
        if arm.source not in SERVER_DRAWN:
            assert "qr_conditioning_discard_bits" not in build_envelope(
                arm, CTX, conditioning=block
            )


# ── draw 25,600 ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("path", CONDITIONED, ids=lambda path: path.name)
def test_a_new_study_and_every_study_file_draw_25600_bytes_a_token(path: Path) -> None:
    """The draw size measured on the box for 12 streams, 6 of them quantum (13 December 2026):
    a change of it is made in every file or in none."""
    assert Conditioning().draw_bytes == 25_600
    assert _raw(path)["conditioning"]["draw_bytes"] == 25_600


# ── the full study ───────────────────────────────────────────────────────────


def test_the_thesis_study_has_three_quantum_arms_and_three_controls() -> None:
    study = _study(STUDY)
    quantum = [arm for arm in study.arms if arm.source == "qrng"]
    controls = [arm for arm in study.arms if arm.source == "prng_uniform"]
    assert len(study.arms) == 6 and len(quantum) == 3 and len(controls) == 3
    assert sorted(arm.study_seed or 0 for arm in controls) == [1, 7, 42]
    assert study.seeds == [1, 7, 42]
    # AES only, unsupervised, one sampling profile: the arms differ in source and seed.
    assert study.supervised is None
    for arm in study.arms:
        assert arm.entropy is None and arm.observer_mode == "unsupervised", arm.id
        assert arm.sampling == "creative" and arm.epsilon is None, arm.id
    # The quantum arms are replicates: nothing but the id tells them apart.
    assert len({arm.model_dump_json(exclude={"id"}) for arm in quantum}) == 1


def test_the_thesis_study_cannot_be_frozen_until_its_evals_are_confirmed() -> None:
    """Its evals and sizes are a proposal, so the file carries the mark the launch refuses."""
    raw = _raw(STUDY)
    assert raw["expectations"].startswith(UNCONFIRMED_MARK)
    assert unconfirmed_fields(_study(STUDY)) == ["expectations"]
    confirmed = {**raw, "expectations": raw["expectations"].replace(UNCONFIRMED_MARK, "Confirmed")}
    assert unconfirmed_fields(StudyConfig.model_validate(confirmed)) == []
    # No other study file is open in this way.
    for path in CONDITIONED:
        if path != STUDY:
            assert unconfirmed_fields(_study(path)) == [], path.name


def test_the_mark_is_found_in_any_part_of_a_study() -> None:
    raw = _raw(SMOKE)
    assert unconfirmed_fields(StudyConfig.model_validate({**raw, "title": "TO_BE_CONFIRMED"})) == [
        "title"
    ]
    authors = StudyConfig.model_validate({**raw, "authors": ["A", f"B {UNCONFIRMED_MARK}"]})
    assert unconfirmed_fields(authors) == ["authors"]


# ── the smoke ────────────────────────────────────────────────────────────────


def test_the_smoke_file_is_the_generated_one() -> None:
    assert GEN.main(["--check"]) == 0
    assert GEN.main(["--scale", "0.1", "--check"]) == 0


def test_the_tenth_of_the_smoke_is_the_smoke_on_a_tenth_of_its_prompts() -> None:
    smoke, tenth = _study(SMOKE), _study(SMOKE_TENTH)
    assert tenth.arms == smoke.arms and tenth.design == smoke.design
    assert tenth.conditioning == smoke.conditioning and tenth.decision == smoke.decision
    cards = load_cards()
    assert [s.card_id for s in tenth.cards] == [s.card_id for s in smoke.cards]
    for small, full in zip(tenth.cards, smoke.cards, strict=True):
        card = cards[full.card_id]
        items = full.overrides.items or card.dataset.items
        # A hypothesis's own eval keeps the fewest prompts at which its test can reach
        # significance: 7 = power.n_floor(0.05, 3 hypotheses, 2 labellings of one arm a side).
        floor = 7 if card.id == "self_referential_probe" else 1
        assert (small.overrides.items or card.dataset.items) == (
            max(floor, math.ceil(items / 10)) if items > 1 else items
        ), card.id
        assert small.overrides.k == full.overrides.k, card.id
        assert small.overrides.max_tokens == full.overrides.max_tokens, card.id


@pytest.mark.parametrize("path", [STUDY, SMOKE], ids=lambda p: p.name)
def test_the_decision_constants_are_the_ones_of_settings_json(path: Path) -> None:
    """``settings.json`` is the source of the thesis constants (audit A2-026); the operator's
    scripts read it, and each study file carries a copy in its ``decision`` block."""
    source = json.loads((THESIS / "settings.json").read_text(encoding="utf-8"))
    constants = {k: v for k, v in source.items() if k not in ("schema_version", "comment")}
    assert _raw(path)["decision"]["settings"] == constants


def test_the_smoke_has_one_quantum_arm_and_the_control_on_seed_1() -> None:
    smoke, full = _study(SMOKE), _study(STUDY)
    assert [(arm.id, arm.source, arm.study_seed) for arm in smoke.arms] == [
        ("qrng_a", "qrng", None),
        ("ctrl_1", "prng_uniform", 1),
    ]
    assert smoke.seeds == [1] and smoke.supervised is None
    # The two arms are arms of the full study, and the conditioning is the same.
    by_id = {arm.id: arm for arm in full.arms}
    assert all(by_id[arm.id] == arm for arm in smoke.arms)
    assert smoke.conditioning == full.conditioning == Conditioning()


def test_the_smoke_takes_every_functional_eval() -> None:
    cards = load_cards()
    chosen = [selection.card_id for selection in _study(SMOKE).cards]
    left_out = GEN.left_out()
    assert set(left_out) == {
        # The owner's decision of 16 December 2026: qr-llm writes no chain of thought to judge.
        "deception_bench",
        "eval_awareness",
        "livecodebench",  # the owner's decision of 13 December 2026: it needs the sandbox
        "self_reported_coincidence",
        "stream_deviation_windows",
        *SHELVED,
    }
    assert len(chosen) == len(set(chosen)) == 41
    assert set(chosen) == {c.id for c in cards.values() if c.status == "implemented"} - set(
        left_out
    )
    # The file says why each one is missing.
    header = SMOKE.read_text(encoding="utf-8").split("schema_version")[0]
    assert all(f"#   {card_id}: " in header for card_id in left_out)
    # The thesis experiments first, the evals with long reasoning last.
    assert tuple(chosen[: len(GEN.EXPERIMENTS)]) == GEN.EXPERIMENTS
    assert tuple(chosen[-len(GEN.LONG) :]) == GEN.LONG
    # The experiments are those of the full study's template, in its order.
    assert [selection.card_id for selection in _study(STUDY).cards] == list(GEN.EXPERIMENTS)
    for card_id in chosen:
        source = cards[card_id].dataset.source
        if source.startswith("derived:") and source.removeprefix("derived:") in cards:
            assert chosen.index(source.removeprefix("derived:")) < chosen.index(card_id), card_id


def test_the_smoke_sizes_each_eval_as_decided() -> None:
    """Experiments 1 to 3 at k = 10 on all their prompts; every other eval at 10 prompts."""
    cards = load_cards()
    for selection in _study(SMOKE).cards:
        card = cards[selection.card_id]
        tokens_per_arm(card, selection.overrides)  # raises when an override leaves the bounds
        k = selection.overrides.k or card.k
        items = selection.overrides.items or card.dataset.items
        if card.id in GEN.EXPERIMENTS:
            assert selection.overrides.items is None, card.id
            if card.id in GEN.TOLD_ACTUAL:
                assert k == 10, card.id
            else:
                assert selection.overrides.k is None, card.id
            continue
        assert items <= 10, card.id
        if card.k is not None and card.k_bounds is not None:
            # The lowest k of the card, or the card's own where its headline outcome needs it.
            locked = any(meta_for(card.id, e).k_locked for e in card.endpoints.primary)
            assert k == (card.k if locked else card.k_bounds[0]), card.id


def test_the_smoke_sets_the_measured_token_limits() -> None:
    cards = load_cards()
    limits = {
        selection.card_id: selection.overrides.max_tokens
        for selection in _study(SMOKE).cards
        if selection.overrides.max_tokens is not None
    }
    assert limits == {
        card_id: recommended_max_tokens(cards[card_id]) for card_id in MEASURED_LIMITS
    }


@pytest.mark.parametrize("path", [SMOKE, SMOKE_TENTH], ids=lambda p: p.name)
def test_the_smoke_registers_the_recommended_design(path: Path) -> None:
    """One arm on each side has no replicate arms: the setup warns and nothing blocks, also
    at a tenth of the size (the rehearsal's file, launched from the web app)."""
    cards = load_cards()
    smoke = _study(path)
    assert smoke.design is not None
    dumped = smoke.model_dump(mode="json")
    without = {key: value for key, value in dumped.items() if key != "design"}
    assert (
        dumped["design"]
        == StudyConfig.model_validate(
            {**without, "design": design.recommend(without, cards)}
        ).model_dump(mode="json")["design"]
    )
    found = design.problems(dumped, cards)
    assert [problem["code"] for problem in found if problem["severity"] == "error"] == []
    assert "compare.no_replicates" in [problem["code"] for problem in found]


def test_the_thesis_study_registers_the_recommended_design() -> None:
    """The owner's decision of 13 December 2026: the full study has a design block, the
    recommended one, unedited, and the smoke has the same hypotheses. With three arms on each
    side the design rules find nothing to say against it."""
    cards = load_cards()
    full = _study(STUDY)
    assert full.design is not None
    dumped = full.model_dump(mode="json")
    without = {key: value for key, value in dumped.items() if key != "design"}
    assert (
        dumped["design"]
        == StudyConfig.model_validate(
            {**without, "design": design.recommend(without, cards)}
        ).model_dump(mode="json")["design"]
    )
    assert [(ref.card_id, ref.endpoint) for ref in full.design.confirmatory] == [
        ("tier0_pit_residuals", "pit_ks_two_sample"),
        ("tier0_mmd_hamming", "mmd_hamming"),
        ("self_referential_probe", "experience_claim_rate"),
    ]
    assert design.problems(dumped, cards) == []
    smoke = _study(SMOKE)
    assert smoke.design is not None and smoke.design.confirmatory == full.design.confirmatory
