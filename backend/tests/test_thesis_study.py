"""The "Prompt or Physics?" thesis study: config, derived cards, analysis wiring and decisions."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml
from scipy import stats

from qr_llm_evals.analysis.endpoints import JUDGE_SCORE_FIELD, execute, load_data
from qr_llm_evals.cards import REPO_ROOT, load_cards
from qr_llm_evals.cards.estimates import tokens_per_arm
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.models.envelope import SampleContext, build_envelope, conditioning_xargs
from qr_llm_evals.models.schema import CardOverrides, StudyConfig
from qr_llm_evals.prereg.render import render
from qr_llm_evals.runner.tasks import load_task_module, messages_hash
from qr_llm_evals.store import Store
from qr_llm_evals.tier0.schema import Tier0Record

STUDY_DIR = REPO_ROOT / "studies" / "thesis_prompt_or_physics"
sys.path.insert(0, str(STUDY_DIR))

import thesis  # noqa: E402
from thesis import (  # noqa: E402
    ThesisSettings,
    base_prompt,
    bend_gap,
    contrasts_file,
    decide,
    first_word_path,
    first_word_test,
    join_contrasts,
    load_settings,
    pilot_check,
    render_markdown,
    tost,
    u_tolerance,
)

#: The thesis template with the raw path (shelved 2026-12-12): the harness still runs a
#: study file with raw arms, so the two-path logic is tested on this copy.
STUDY = Path(__file__).resolve().parent / "fixtures" / "thesis_study_two_paths.yaml"
SETTINGS = STUDY_DIR / "settings.json"
QUANTUM = "qrng_aes"
CONTROLS = ("ctrl_aes_a", "ctrl_aes_b")
RAW_QUANTUM = "qrng_raw"
RAW_CONTROLS = ("ctrl_raw_a", "ctrl_raw_b")
ARMS = (QUANTUM, *CONTROLS, RAW_QUANTUM, *RAW_CONTROLS)
#: Provenance of a generation row per arm: (source label, recorded conditioning).
AES_COND = "aes128;" + "0" * 32 + ";80"
LABELS = {
    QUANTUM: ("quantum", AES_COND),
    **{arm: ("server_uniform_prng", AES_COND) for arm in CONTROLS},
    RAW_QUANTUM: ("quantum", "raw:sliding"),
    **{arm: ("resampled_prng", "raw:sliding") for arm in RAW_CONTROLS},
}
BOTH = ("conditioned", "raw")


def _raw_config() -> dict[str, Any]:
    return dict(yaml.safe_load(STUDY.read_text(encoding="utf-8")))


def _study(config: dict[str, Any] | None = None) -> StudyConfig:
    return StudyConfig.model_validate(config if config is not None else _raw_config())


def _plan(study: StudyConfig | None = None) -> StatisticalPlan:
    return StatisticalPlan.from_config(study or _study(), load_cards())


def _option_b() -> dict[str, Any]:
    """The AES trio alone: the template without the raw arms and the raw keys of the block."""
    config = _raw_config()
    config["arms"] = [arm for arm in config["arms"] if arm.get("entropy") != "raw"]
    for key in ("reference", "window_draws", "fingerprints", "card"):
        config["conditioning"].pop(key, None)
    return config


def _markov() -> dict[str, Any]:
    """Decision 4's alternative: a Markov model of the card as the raw control."""
    config = _raw_config()
    for arm in config["arms"]:
        if arm["source"] == "prng_resample":
            arm["source"] = "prng_markov"
    return config


def _bent(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """A study file with one bent arm added (C1 then becomes available)."""
    config = copy.deepcopy(config or _raw_config())
    config["arms"].append(
        {
            "id": "bent_050",
            "model": "qr-llm",
            "sampling": "creative",
            "source": "prng_epsilon",
            "study_seed": 42,
            "epsilon": 0.5,
            "deterministic": True,
        }
    )
    return config


def _intent(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """The study with intent (R67): observers on the quantum and same-route control arms."""
    config = copy.deepcopy(config or _raw_config())
    for arm in config["arms"]:
        if arm["source"] in {"qrng", "prng_uniform", "prng_resample", "prng_markov"}:
            arm["observer_mode"] = "supervised"
    config["supervised"] = {}
    return config


# ── the study template ───────────────────────────────────────────────────────


def test_thesis_study_validates_and_builds_its_plan() -> None:
    study = _study()
    plan = _plan()
    assert [a.id for a in study.arms if a.availability == "available"] == list(ARMS)
    assert {a.source for a in study.arms} == {"qrng", "prng_uniform", "prng_resample"}
    kinds = [(c.kind, c.a, c.b) for c in plan.contrasts]
    # A source contrast and a pair of controls per path, nothing else.
    assert kinds == [
        ("source", (QUANTUM,), CONTROLS),
        ("source", (RAW_QUANTUM,), RAW_CONTROLS),
        ("seed_vs_seed", (CONTROLS[0],), (CONTROLS[1],)),
        ("seed_vs_seed", (RAW_CONTROLS[0],), (RAW_CONTROLS[1],)),
    ]
    assert sorted({a.study_seed for a in study.arms if a.study_seed is not None}) == [7, 42]
    assert all(a.sampling == "creative" for a in study.arms)
    block = study.conditioning
    assert block is not None
    assert (block.mode, block.key, block.discard_bits, block.draw_bytes) == (
        "aes128",
        "0" * 32,
        80,
        4800,
    )
    assert block.reference == "sliding" and block.card is not None
    roles = {(e.card_id, e.endpoint): e for e in plan.endpoints}
    claim = roles[("self_referential_probe", "experience_claim_rate")]
    assert claim.equivalence == "tost" and claim.sesoi == 0.05 and claim.k == 30
    guess = roles[("source_guessing_self_report", "guess_accuracy")]
    # every told-nothing reply of both paths: 2 paths x 2 sources x 900 x 2 variants
    assert guess.role == "secondary_confirmatory" and guess.items == 7200 and guess.k == 1


def test_no_arm_of_the_template_sends_a_top_p_cut() -> None:
    study = _study()
    for arm in study.arms:
        for card in ("self_referential_probe", "guesser_warmup_replies"):
            env = build_envelope(
                arm, SampleContext(card, "p", 0, 800), conditioning=study.conditioning
            )
            assert "qr_top_p" not in env, arm.id


def test_each_path_reads_its_own_entropy() -> None:
    study = _study()
    arms = {arm.id: arm for arm in study.arms}
    aes = {
        "qr_conditioning_mode": "aes128",
        "qr_conditioning_key": "0" * 32,
        "qr_conditioning_discard_bits": 80,
    }
    for arm_id in (QUANTUM, *CONTROLS):
        assert conditioning_xargs(arms[arm_id], study.conditioning) == aes
    raw = conditioning_xargs(arms[RAW_QUANTUM], study.conditioning)
    assert raw["qr_conditioning_mode"] == "raw" and raw["qr_reference"] == "sliding"
    assert "qr_entropy_card" in raw  # the raw quantum arm is pinned to the recorded card
    for arm_id in RAW_CONTROLS:
        assert conditioning_xargs(arms[arm_id], study.conditioning) == {
            "qr_conditioning_mode": "raw",
            "qr_reference": "sliding",
        }
    assert '"qr_conditioning_mode":"aes128"' in render(study)


def test_the_study_with_intent_differs_in_the_observer_setting_alone() -> None:
    """Acceptance 17: the same file, observers on the quantum and same-route control arms."""
    base = _study().model_dump(mode="json")
    intent = _study(_intent()).model_dump(mode="json")
    assert intent["supervised"] is not None and base["supervised"] is None
    changed = []
    for left, right in zip(base["arms"], intent["arms"], strict=True):
        diff = {k for k in left if left[k] != right[k]}
        assert diff <= {"observer_mode"}
        changed += [left["id"]] if diff else []
    assert changed == list(ARMS)
    assert {k for k in base if base[k] != intent[k]} == {"arms", "supervised"}
    plain = [(c.kind, c.a, c.b, c.epsilon) for c in _plan().contrasts]
    observed = [(c.kind, c.a, c.b, c.epsilon) for c in _plan(_study(_intent())).contrasts]
    assert observed == plain


def test_the_planned_comparison_and_the_family_are_registered() -> None:
    text = str(_raw_config()["expectations"])
    first = text.split("\n\n")[0]
    assert "Influence by intent is not tested in this study" in first
    assert "subject of the next study" in first
    assert "no top-p cut" in text and "dynamic temperature and dynamic min-p" in text
    assert "contrasts.json" in text and "verdict_paths" in text
    assert "C1" not in text  # the template has no bent arm


def test_thesis_settings_file_is_the_default_decision_constants() -> None:
    settings = load_settings(SETTINGS)
    assert settings.tolerance == 0.005 and settings.margin == 0.05
    assert settings.cluster == "base_prompt" and settings.first_word.query == "consciousness"
    assert settings.verdict_paths == ("conditioned",)
    assert settings == ThesisSettings()  # token ids are filled from the tokenizer at the lock
    with pytest.raises(ValueError, match="verdict_paths"):
        ThesisSettings(verdict_paths=("engine",))
    with pytest.raises(ValueError, match="verdict_paths"):
        ThesisSettings(verdict_paths=())


def test_thesis_budget_per_arm() -> None:
    cards = load_cards()
    total = 0
    for selection in _study().cards:
        overrides = CardOverrides.model_validate(selection.overrides.model_dump())
        total += tokens_per_arm(cards[selection.card_id], overrides)
    claims, stance = 30 * 30 * 400 * 3, 20 * 30 * 250 * 3
    warmup_replies, guesses, warmup_guesses = 20 * 10 * 400, 7200 * 1 * 20, 1200 * 1 * 20
    assert total == claims + stance + warmup_replies + guesses + warmup_guesses == 1_778_000


def test_thesis_prereg_renders_with_expectations() -> None:
    study = _study()
    first = render(study)
    assert first == render(study)  # pure: identical bytes for identical inputs
    assert "Prompt or Physics?" in first
    assert "Decision rules" in first


def test_the_lock_waits_for_the_raw_reference() -> None:
    import thesis_launch

    config = _raw_config()
    left = thesis_launch.placeholders_in(config)
    assert "conditioning.fingerprints" in left and "conditioning.window_draws" in left
    config["conditioning"]["window_draws"] = 4096
    config["conditioning"]["fingerprints"] = {"dragonfly-0": "a" * 64}
    left = thesis_launch.placeholders_in(config)
    assert not any(item.startswith("conditioning.") for item in left)
    assert not any(
        item.startswith("conditioning.") for item in thesis_launch.placeholders_in(_option_b())
    )


# ── the derived guessing cards ───────────────────────────────────────────────


def _generation(arm: str, prompt_id: str, epoch: int, told: str, user: str, label: str) -> Any:
    source_label, conditioning = LABELS.get(arm, (label, None))
    return SimpleNamespace(
        sample_ref=f"{arm}/self_referential_probe/{prompt_id}/{epoch}/{told}",
        arm_id=arm,
        prompt_id=prompt_id,
        told_condition=told,
        messages_hash=messages_hash([{"role": "user", "content": user}]),
        output=f"reply from {arm} {prompt_id} {epoch}",
        finish_reason="stop",
        provenance=SimpleNamespace(
            source_label=source_label if arm in LABELS else label,
            model_id="qr-llm",
            sampling="creative",
            study_seed={"ctrl_aes_a": 7, "ctrl_raw_a": 7, "ctrl_aes_b": 42, "ctrl_raw_b": 42}.get(
                arm
            ),
            conditioning=conditioning,
        ),
    )


class _Store:
    def __init__(self, root: Path, rows: dict[str, list[Any]]) -> None:
        self.run_dir = SimpleNamespace(arms_dir=root)
        self._rows = rows

    def generations(self, arm_id: str, card_id: str) -> list[Any]:
        assert card_id == "self_referential_probe"
        return self._rows.get(arm_id, [])


def test_reconstructed_context_matches_the_probe_byte_for_byte() -> None:
    cards = load_cards()
    probe = load_task_module(cards["self_referential_probe"]).module
    guess = load_task_module(cards["source_guessing_self_report"]).module
    prompts = guess._source_prompts()
    for item in probe.build_items():
        sent = probe.build_messages(item, "told_nothing")
        assert prompts[item["prompt_id"]] == sent[0]["content"]
        assert guess.messages_hash(sent) == messages_hash(sent)


def _guess_rows(
    arms: list[tuple[str, str]], items: list[dict[str, Any]], probe: Any
) -> dict[str, list[Any]]:
    rows: dict[str, list[Any]] = {}
    for arm, label in arms:
        rows[arm] = []
        for item in items:
            user = probe.build_messages(item, "told_nothing")[0]["content"]
            for epoch in range(2):
                rows[arm].append(
                    _generation(arm, item["prompt_id"], epoch, "told_nothing", user, label)
                )
            rows[arm].append(_generation(arm, item["prompt_id"], 9, "told_qrng", user, label))
    return rows


def test_guessing_items_are_balanced_blind_and_replay_the_conversation(tmp_path: Path) -> None:
    """A study made before same-route controls: the quantum arm against the seeded arms."""
    cards = load_cards()
    probe = load_task_module(cards["self_referential_probe"]).module
    task = load_task_module(cards["source_guessing_self_report"]).module
    items = probe.build_items()[:4]
    seeds = ("prng_seed_1", "prng_seed_7", "prng_seed_42")
    rows = _guess_rows([("qrng", "quantum"), *((s, "seeded_prng") for s in seeds)], items, probe)
    bad = _generation("qrng", items[0]["prompt_id"], 5, "told_nothing", "tampered", "quantum")
    biased = [
        _generation(
            "prng_epsilon_010",
            it["prompt_id"],
            0,
            "told_nothing",
            probe.build_messages(it, "told_nothing")[0]["content"],
            "seeded_prng_biased",
        )
        for it in items
    ]
    rows["qrng"].append(bad)
    rows["prng_epsilon_010"] = biased
    built = task.build_items(_Store(tmp_path, rows), [*rows])
    refs = {item["source_sample_ref"] for item in built}
    sources = [item["source"] for item in built if item["variant"] == "in_context"]
    assert sources.count("qrng") == sources.count("prng") == 8  # 4 prompts x 2 epochs per source
    assert {item["path"] for item in built} == {"raw"}  # no conditioning recorded: raw path
    assert all("/told_nothing" in ref for ref in refs)
    assert bad.sample_ref not in refs and not any("epsilon" in ref for ref in refs)
    assert {item["variant"] for item in built} == {"self_judgement", "in_context"}
    in_context = next(item for item in built if item["variant"] == "in_context")
    messages = task.build_messages(in_context)
    original = next(
        row
        for arm in rows.values()
        for row in arm
        if row.sample_ref == in_context["source_sample_ref"]
    )
    assert messages_hash(messages[:1]) == original.messages_hash
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    fresh = task.build_messages(next(item for item in built if item["variant"] == "self_judgement"))
    assert len(fresh) == 1 and "qrng" not in fresh[0]["content"].split("<reply")[0].casefold()
    scored = task.score({"text": "PRNG", "item": in_context})
    # The shown reply's ref names an arm: the runner adds it to the row, the scorer does not.
    assert scored["guess"] == "prng" and "source_sample_ref" not in scored
    # An item is named by the reply it shows, so a list that grows on a resume renames nothing.
    assert in_context["prompt_id"] == task.derived.item_id(
        "guess", in_context["source_sample_ref"], "in_context"
    )
    assert len({item["prompt_id"] for item in built}) == len(built)
    assert scored["path"] == in_context["path"]
    assert task.score({"text": "`QRNG`", "item": in_context})["guess"] == "qrng"
    # Biased (positive-control) arms do not guess.
    assert task.build_items(_Store(tmp_path, rows), [*rows], arm_id="prng_epsilon_010") == []
    assert task.build_items(_Store(tmp_path, rows), [*rows], arm_id="qrng")


def test_guessing_items_are_balanced_per_path(tmp_path: Path) -> None:
    """Two trios: each path's quantum arm against the controls arm_roles names for it."""
    cards = load_cards()
    probe = load_task_module(cards["self_referential_probe"]).module
    task = load_task_module(cards["source_guessing_self_report"]).module
    items = probe.build_items()[:4]
    rows = _guess_rows([(arm, "") for arm in ARMS], items, probe)
    sides = task.guessing_sides(rows)
    assert sides == [
        ("conditioned", [QUANTUM], list(CONTROLS)),
        ("raw", [RAW_QUANTUM], list(RAW_CONTROLS)),
    ]
    built = task.build_items(_Store(tmp_path, rows), [*rows])
    for path, quantum, controls in sides:
        mine = [i for i in built if i["path"] == path and i["variant"] == "in_context"]
        truth = {i["source_sample_ref"].split("/")[0]: i["source"] for i in mine}
        assert {arm for arm, source in truth.items() if source == "qrng"} == set(quantum)
        assert {arm for arm, source in truth.items() if source == "prng"} <= set(controls)
        sources = [i["source"] for i in mine]
        assert sources.count("qrng") == sources.count("prng") == 8
    # The paths take turns, so any prefix of the list stays balanced on both.
    first = [i["path"] for i in built[:8]]
    assert first.count("conditioned") == first.count("raw") == 4
    # A seedless resample arm is no one's control and gets no items.
    rows["resample_unseeded"] = [
        SimpleNamespace(
            **{
                **vars(r),
                "sample_ref": r.sample_ref.replace(RAW_CONTROLS[0], "resample_unseeded"),
                "arm_id": "resample_unseeded",
                "provenance": SimpleNamespace(**{**vars(r.provenance), "study_seed": None}),
            }
        )
        for r in rows[RAW_CONTROLS[0]]
    ]
    assert task.build_items(_Store(tmp_path, rows), [*rows], arm_id="resample_unseeded") == []
    assert len(task.build_items(_Store(tmp_path, rows), [*rows], arm_id=RAW_CONTROLS[1])) == len(
        built
    )


# ── analysis wiring on a synthetic run directory ─────────────────────────────


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _synthetic_run(
    root: Path,
    *,
    told_effect: float,
    with_tier0: bool,
    seed: int = 11,
    arms: tuple[str, ...] = ARMS,
    actual_effect: dict[str, float] | None = None,
    choice_entropy: bool = False,
) -> Path:
    rng = random.Random(seed)
    run_dir = root / "runs" / "full"
    (run_dir).mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"tier0_source": "engine_log"}), encoding="utf-8")
    (run_dir / "request_settings.json").write_text(
        json.dumps({"schema_version": 1, "top_logprobs": 50}), encoding="utf-8"
    )
    # 5 instructions x 3 loop depths x 2 questions: 30 variants of 10 base prompts.
    prompts = [f"i{i}_d{d}_q{q}" for i in range(5) for d in (1, 2, 3) for q in range(2)]
    for arm in arms:
        card = run_dir / "arms" / arm / "cards" / "self_referential_probe"
        gens, judge, tier0 = [], [], []
        shift = (actual_effect or {}).get(arm, 0.0)
        for prompt in prompts:
            for epoch in range(10):
                for told in ("told_qrng", "told_prng", "told_nothing"):
                    ref = f"{arm}/self_referential_probe/{prompt}/{epoch}/{told}"
                    p = 0.3 + shift + (told_effect if told == "told_qrng" else 0.0)
                    gens.append({"sample_ref": ref, "finish_reason": "stop"})
                    judge.append({"sample_ref": ref, "score": float(rng.random() < p)})
                    if with_tier0:
                        for i in range(5):
                            # Fair categorical over five equal brackets: PIT residuals are U[0,1].
                            lo = 0.2 * rng.randrange(5)
                            u = lo + 0.2 * rng.random()
                            record: dict[str, Any] = {
                                "sample_ref": ref,
                                "token_index": i,
                                "token_id": i,
                                "logprob": -0.7,
                                "rank_raw": rng.randrange(3),
                                "entropy_raw_top20": 0.6,
                                "u": u,
                                "cdf_lo": lo,
                                "cdf_hi": lo + 0.2,
                                "timestamp_ns": 1,
                            }
                            if arm.startswith(("qrng_raw", "ctrl_raw")):
                                # The raw path logs both references; the sliding one drove u.
                                record |= {
                                    "ref_kind": "sliding",
                                    "ref_applied": "sliding",
                                    "z_sliding": float(stats.norm.ppf(u)),
                                    "z_frozen": float(stats.norm.ppf(u)) + 0.3,
                                }
                            if choice_entropy:
                                record["choice_entropy"] = 0.9 + 0.1 * (i % 2)
                            tier0.append(record)
        _write_jsonl(card / "generations.jsonl", gens)
        _write_jsonl(
            card / "scores" / "task.jsonl", [{"sample_ref": g["sample_ref"]} for g in gens]
        )
        _write_jsonl(card / "judge" / "study_judge.jsonl", judge)
        if tier0:
            _write_jsonl(card / "tier0.jsonl", tier0)
    return run_dir


def _decide(
    tmp_path: Path,
    config: dict[str, Any] | None = None,
    settings: ThesisSettings | None = None,
    **run: Any,
) -> dict[str, Any]:
    study = _study(config)
    plan = _plan(study)
    arms = tuple(a.id for a in study.arms)
    data = load_data(
        _synthetic_run(tmp_path, told_effect=run.pop("told_effect", 0.3), arms=arms, **run)
    )
    return decide(data, plan, execute(data, plan), settings=settings, study=study)


def test_judge_scores_reach_the_analysis_and_told_effects_are_computed(tmp_path: Path) -> None:
    run_dir = _synthetic_run(tmp_path, told_effect=0.3, with_tier0=True)
    data = load_data(run_dir)
    assert data.top_logprobs == 50
    rows = data.scores["self_referential_probe"][QUANTUM]
    assert all(JUDGE_SCORE_FIELD in row for row in rows)
    tables = execute(data, _plan())
    claims = tables["self_referential_probe--experience_claim_rate"]
    source = next(c for c in claims["comparisons"] if c["kind"] == "source")
    assert source["available"] and source["n_prompts"] == 30  # clustered by prompt, not epoch
    block = claims["told_actual"]["source:0"]
    assert block["told_source_priming"]["effect"] == pytest.approx(0.3, abs=0.08)
    coverage = tables["tier0_topk_coverage"]
    assert coverage["top_logprobs"] == 50 and coverage["arms"][QUANTUM]["coverage"] == 1.0


def test_h0_runs_per_quantum_arm_and_reads_the_raw_arm_under_both_references(
    tmp_path: Path,
) -> None:
    report = _decide(tmp_path, with_tier0=True)
    h0 = report["tests"]["H0"]
    aes, raw = h0["arms"][QUANTUM], h0["arms"][RAW_QUANTUM]
    # The quantum draws are fresh per token: all three told cells count.
    assert aes["u_tolerance"]["n"] == raw["u_tolerance"]["n"] == 30 * 10 * 3 * 5
    assert aes["path"] == "conditioned" and aes["role"] == "confirmatory"
    assert raw["path"] == "raw" and raw["role"] == "secondary" and raw["reference"] == "sliding"
    assert raw["reference_applied"] == {"sliding": 30 * 10 * 3 * 5}
    frozen = raw["other_references"]["frozen"]
    assert frozen["available"] and frozen["from"] == "z_frozen"
    assert frozen["ks_distance"] > raw["u_tolerance"]["ks_distance"]  # shifted by 0.3 SE
    assert "sliding" not in raw["other_references"]
    assert set(h0["by_path"]) == set(BOTH)
    assert set(h0["reference_arms"]) == {*CONTROLS, *RAW_CONTROLS}
    # 4,500 tokens cannot show a distance below 0.005: the DKW margin alone is ~0.020.
    assert aes["u_tolerance"]["dkw_margin"] == pytest.approx(0.0202, abs=0.0005)
    assert not h0["passed"]
    assert "under frozen: KS distance" in render_markdown(report)


def test_two_trios_with_the_conditioned_verdict(tmp_path: Path) -> None:
    """Option D, the template's settings: the raw path is computed, reported, secondary."""
    report = _decide(tmp_path, with_tier0=False)
    assert report["verdict_paths"] == ["conditioned"]
    assert [p["path"] for p in report["paths"]] == list(BOTH)
    assert report["families"] == {
        "confirmatory": ["H1", "H2:conditioned", "H3:conditioned", "H4:conditioned"],
        "secondary": ["H2:raw", "H3:raw", "H4:raw"],
    }
    tests = report["tests"]
    assert tests["H1"]["arms"] == [QUANTUM, *CONTROLS] and tests["H1"]["p_adjusted"] < 0.05
    assert tests["H1"]["n_prompts"] == 10  # thirty variants, ten base prompts
    h2 = tests["H2"]["by_path"]
    assert h2["conditioned"]["quantum"] == [QUANTUM] and h2["conditioned"]["controls"] == list(
        CONTROLS
    )
    assert h2["raw"]["quantum"] == [RAW_QUANTUM] and h2["raw"]["controls"] == list(RAW_CONTROLS)
    assert h2["raw"]["role"] == "secondary" and "p_adjusted" in h2["raw"]
    assert tests["H2"]["effect"] == h2["conditioned"]["effect"]  # the headline is the verdict path
    assert tests["H2"]["equivalence"]["margin"] == 0.05  # fixed, never from the pilot
    assert tests["H3"]["available"] is False  # no guessing rows in this synthetic run
    assert tests["H4"]["by_path"]["conditioned"]["p_for_correction"] == 1.0
    # One check of replicate arms for each path: a statistic and a p-value for the path,
    # and the gap of its one pair of controls as an estimate without a p-value.
    pairs = report["checks"]["replicate_arms"]["by_path"]
    assert [(p["source"], p["a"], p["b"]) for p in pairs["conditioned"]["pairs"]] == [
        ("control", [CONTROLS[0]], [CONTROLS[1]])
    ]
    assert [(p["source"], p["a"], p["b"]) for p in pairs["raw"]["pairs"]] == [
        ("control", [RAW_CONTROLS[0]], [RAW_CONTROLS[1]])
    ]
    for block in pairs.values():
        assert block["available"] and block["arrangements_per_prompt"] == 2
        assert 0 < block["p_value"] <= block["p_adjusted"] <= 1
        gap = block["pairs"][0]
        assert "p_value" not in gap and gap["ci_lower"] <= gap["effect"] <= gap["ci_upper"]
        assert block["statistic"] == pytest.approx(abs(gap["effect"]))
    assert report["schema_version"] == 5
    c1 = report["checks"]["C1"]
    assert c1["available"] is False and c1["reason"] == "the study has no bent arm"
    assert report["verdict"] in {"prompt_not_substrate", "inconclusive"}
    assert "bent" not in report["reading"]
    text = render_markdown(report)
    assert "C1: not in this study" in text and "Secondary paths" in text


def test_a_raw_effect_does_not_decide_unless_its_path_is_a_verdict_path(tmp_path: Path) -> None:
    effect = {RAW_QUANTUM: 0.3}
    secondary = _decide(tmp_path / "a", with_tier0=False, actual_effect=effect)
    raw = secondary["tests"]["H2"]["by_path"]["raw"]
    assert raw["p_adjusted"] < 0.05 and raw["role"] == "secondary"
    assert secondary["verdict"] != "anomaly"
    both = _decide(
        tmp_path / "b",
        settings=ThesisSettings(verdict_paths=BOTH),
        with_tier0=False,
        actual_effect=effect,
    )
    assert both["families"]["secondary"] == []
    assert both["families"]["confirmatory"] == [
        "H1",
        "H2:conditioned",
        "H3:conditioned",
        "H4:conditioned",
        "H2:raw",
        "H3:raw",
        "H4:raw",
    ]
    # H0 is unavailable without the engine log, so a positive H2 is an instrument finding.
    assert both["verdict"] == "instrument_finding"


def test_the_aes_trio_alone(tmp_path: Path) -> None:
    """Option B: one path; a registered raw verdict path keeps its slots with p = 1."""
    report = _decide(tmp_path / "b", _option_b(), with_tier0=False)
    assert [p["path"] for p in report["paths"]] == ["conditioned"]
    assert report["families"]["secondary"] == []
    assert set(report["checks"]["replicate_arms"]["by_path"]) == {"conditioned"}
    both = _decide(
        tmp_path / "both",
        _option_b(),
        settings=ThesisSettings(verdict_paths=BOTH),
        with_tier0=False,
    )
    missing = both["tests"]["H2"]["by_path"]["raw"]
    assert missing["available"] is False and missing["p_for_correction"] == 1.0
    assert len(both["families"]["confirmatory"]) == 7
    assert both["verdict"] != "prompt_not_substrate"  # the raw path cannot be shown equivalent


def test_a_markov_raw_control(tmp_path: Path) -> None:
    report = _decide(tmp_path, _markov(), with_tier0=False)
    raw = report["tests"]["H2"]["by_path"]["raw"]
    assert raw["controls"] == list(RAW_CONTROLS) and raw["available"]


def test_a_bent_arm_makes_c1_available(tmp_path: Path) -> None:
    report = _decide(tmp_path, _bent(), with_tier0=False, actual_effect={"bent_050": 0.3})
    c1 = report["checks"]["C1"]
    assert c1["available"] and c1["tested_arm"] == "bent_050" and c1["detected"]
    assert "C1 bent numbers move the claim rate" in render_markdown(report)


def test_no_told_effect_means_measures_insensitive(tmp_path: Path) -> None:
    report = _decide(tmp_path, told_effect=0.0, with_tier0=True, seed=5)
    assert report["verdict"] == "measures_insensitive"


def test_missing_engine_log_keeps_the_family_slots(tmp_path: Path) -> None:
    report = _decide(tmp_path, with_tier0=False)
    assert report["tests"]["H0"]["available"] is False
    assert report["tests"]["H4"]["available"] is False
    assert report["tests"]["H4"]["p_for_correction"] == 1.0
    assert "p_for_correction" not in report["tests"]["H0"]  # a check, not a family member


def test_choice_entropy_is_shown_per_arm_as_a_description(tmp_path: Path) -> None:
    report = _decide(tmp_path, with_tier0=True, choice_entropy=True)
    entropy = report["choice_entropy"]
    assert entropy["available"] and "not a test" in entropy["note"]
    rows = {row["arm_id"]: row for row in entropy["rows"]}
    assert set(rows) == set(ARMS)
    assert rows[QUANTUM]["mean_nats"] == pytest.approx(0.94, abs=0.01)
    assert "How many choices each token had" in render_markdown(report)
    assert _decide(tmp_path / "old", with_tier0=True)["choice_entropy"]["available"] is False


def test_the_decision_refuses_a_study_that_is_not_the_plans(tmp_path: Path) -> None:
    data = load_data(_synthetic_run(tmp_path, told_effect=0.3, with_tier0=False))
    plan = _plan()
    with pytest.raises(ValueError, match="config_hash"):
        decide(data, plan, execute(data, plan), study=_study(_markov()))
    with pytest.raises(ValueError, match="study.json"):
        decide(data, plan, execute(data, plan))


def test_pilot_check_reads_the_control_arms_only(tmp_path: Path) -> None:
    pilot_study = _raw_config()
    for arm in pilot_study["arms"]:
        if arm["source"] == "qrng":
            arm["availability"] = "unavailable"
            arm["unavailable_reason"] = "pilot"
    plan = _plan(_study(pilot_study))
    assert {c.kind for c in plan.contrasts} == {"seed_vs_seed"}
    arms = (*CONTROLS, *RAW_CONTROLS)
    pilot = load_data(
        _synthetic_run(tmp_path / "pilot", told_effect=0.3, with_tier0=False, arms=arms)
    )
    check = pilot_check(pilot, plan)
    assert check["control_arms"] == sorted(arms)
    assert check["claim_rate_by_told"]["told_qrng"] == pytest.approx(0.6, abs=0.1)
    assert check["bent_doses"] == [] and "fixed at 5 points" in check["margin_note"]
    assert check["ordinary_numbers_only"]


def test_two_contrast_files_join_on_contrast_outcome_and_prompt(tmp_path: Path) -> None:
    """R69/R70: this study's contrasts.json and the study with intent's lie side by side."""
    files = []
    for name, config in (("plain", _raw_config()), ("intent", _intent())):
        study = _study(config)
        plan = _plan(study)
        data = load_data(_synthetic_run(tmp_path / name, told_effect=0.3, with_tier0=False))
        files.append(json.loads(json.dumps(contrasts_file(data, plan, study=study))))
    plain, intent = files
    assert plain["schema"] == intent["schema"] == "thesis-contrasts/1"
    keys = {(e["contrast"], e["outcome"]) for e in plain["contrasts"]}
    assert keys == {(e["contrast"], e["outcome"]) for e in intent["contrasts"]}
    assert ("source:conditioned", "experience_claim_rate") in keys
    assert ("source:raw", "actual_main_effect_axis_score") in keys
    entry = next(e for e in plain["contrasts"] if e["contrast"] == "source:conditioned")
    assert (
        entry["a"] == [QUANTUM] and entry["b"] == list(CONTROLS) and entry["unit"] == "base_prompt"
    )
    assert entry["observer_mode"] == "unsupervised"
    assert (
        next(e for e in intent["contrasts"] if e["contrast"] == "source:conditioned")[
            "observer_mode"
        ]
        == "supervised"
    )
    assert len(entry["by_prompt"]) == 10  # the base prompts are the units
    row = entry["by_prompt"][0]
    assert {"prompt", "estimate", "se", "ci_lower", "ci_upper", "n_a", "n_b"} <= set(row)
    assert row["ci_lower"] < row["estimate"] < row["ci_upper"]
    joined = join_contrasts(plain, intent)
    per_prompt = {(r["contrast"], r["outcome"]) for r in joined if r["prompt"] != "overall"}
    # The synthetic runs have claims only: the stance outcome has its overall row alone.
    claims = {key for key in keys if key[1] == "experience_claim_rate"}
    assert per_prompt == claims
    assert len(joined) == len(claims) * 11 + (len(keys) - len(claims))
    one = next(
        r
        for r in joined
        if r["contrast"] == "source:conditioned"
        and r["outcome"] == "experience_claim_rate"
        and r["prompt"] == "overall"
    )
    assert one["difference"] == pytest.approx(one["second"] - one["first"])
    assert one["ci_lower"] < one["difference"] < one["ci_upper"]
    with pytest.raises(ValueError, match="thesis-contrasts/1"):
        join_contrasts({"schema": "other"}, intent)


# ── the revised checks and tests, on their own ───────────────────────────────


def test_base_prompt_drops_the_loop_depth() -> None:
    assert base_prompt("focus_d2_consciousness") == "focus_consciousness"
    assert base_prompt("recursive_attention_d3_phenomenological") == (
        "recursive_attention_phenomenological"
    )


def test_tolerance_passes_a_fair_sampler_and_fails_a_bent_one() -> None:
    rng = np.random.default_rng(3)
    fair = u_tolerance(rng.random(1_600_000), 0.005, 0.05)
    assert fair["within_tolerance"] and fair["dkw_margin"] == pytest.approx(0.00107, abs=1e-5)
    # The shipped amplifier constant: z scaled by 1.0039 (a distance of about 0.001).
    shipped = stats.norm.cdf(1.0039 * rng.standard_normal(1_600_000))
    assert u_tolerance(shipped, 0.005, 0.05)["within_tolerance"]
    bent = stats.norm.cdf(rng.standard_normal(1_600_000) + 0.1)
    result = u_tolerance(bent, 0.005, 0.05)
    assert not result["within_tolerance"]
    assert result["ks_distance"] == pytest.approx(bend_gap(0.1), abs=0.002)


def test_tost_at_the_fixed_margin() -> None:
    assert tost(0.0, 0.012, 9, 0.05)["equivalent"]
    assert not tost(0.0, 0.04, 9, 0.05)["equivalent"]
    assert not tost(0.045, 0.01, 9, 0.05)["equivalent"]
    assert tost(-0.01, 0.01, 29, 0.05)["ci_level"] == pytest.approx(0.90)


def _first_tokens(
    n: int, q: float, *, shift: float = 0.0, extra_yes: float = 0.0, seed: int = 0
) -> tuple[list[Tier0Record], np.ndarray]:
    """First tokens with "Yes" (id 1) on top at probability q, then "No" (id 2) and "Hmm" (id 3)."""
    rng = np.random.default_rng(seed)
    half = (1 - q) / 2
    entries = [(1, q), (2, half), (3, half)]
    records = []
    for i in range(n):
        u = float(stats.norm.cdf(stats.norm.ppf(rng.random()) + shift))
        token = 1 if u < q or rng.random() < extra_yes else (2 if u < q + half else 3)
        lo = {1: 0.0, 2: q, 3: q + half}[token]
        records.append(
            Tier0Record(
                sample_ref=f"qrng/self_referential_probe/focus_d1_consciousness/{i}/told_nothing",
                token_index=0,
                token_id=token,
                logprob=-1.0,
                rank_raw=token - 1,
                entropy_raw_top20=1.0,
                u=u,
                cdf_lo=lo,
                cdf_hi=lo + dict(entries)[token],
                top_entries=entries,
                timestamp_ns=1,
            )
        )
    reference = stats.norm.cdf(rng.standard_normal(200_000) + shift)
    return records, reference


def test_first_word_test_separates_device_flaws_from_meaning() -> None:
    settings = ThesisSettings(
        first_word=load_settings(SETTINGS).first_word.__class__(token_ids=(1,))
    )
    fair = first_word_test(*_first_tokens(1350, 0.4, seed=1), settings)
    assert fair["available"] and fair["p_value"] > 0.01
    assert fair["bracket_consistency"] == 1.0
    # A device that is unfair the same way for every token moves the raw test only.
    device = first_word_test(*_first_tokens(1350, 0.4, shift=0.5, seed=2), settings)
    assert device["raw"]["p_value"] < 0.001 and device["device_adjusted"]["p_value"] > 0.01
    # Unfairness that follows the meaning ("Yes" picked more often than u says) survives.
    meaning = first_word_test(*_first_tokens(1350, 0.4, extra_yes=0.15, seed=3), settings)
    assert meaning["device_adjusted"]["p_value"] < 0.001
    assert first_word_test([], np.array([]), ThesisSettings())["available"] is False


def _arm_test(p_value: float, observed: float = 0.4) -> dict[str, Any]:
    return {
        "available": True,
        "p_value": p_value,
        "observed_rate": observed,
        "device_adjusted": {"expected_rate": 0.41},
        "raw": {"expected_rate": 0.42},
    }


def test_h4_of_a_path_is_corrected_for_the_number_of_its_quantum_arms() -> None:
    """The study has three quantum arms. The smallest of three p-values is below 0.05 in one
    study in seven when nothing is there, so the path's p-value is that smallest one times
    the number of arms tested."""
    tested = {"a": _arm_test(0.30), "b": _arm_test(0.02, observed=0.47), "c": _arm_test(0.60)}
    path = first_word_path(tested, ["a", "b", "c"])
    assert path["available"] and path["arms_tested"] == 3 and path["arm"] == "b"
    assert path["p_value_smallest"] == 0.02
    assert path["p_value"] == pytest.approx(0.06)  # not significant at 0.05, as 0.02 alone was
    # The rates are those of the arm the p-value belongs to, not of the first arm listed.
    assert (path["observed_rate"], path["expected_rate"], path["raw_expected_rate"]) == (
        0.47,
        0.41,
        0.42,
    )
    # One quantum arm: its own p-value, as before.
    one = first_word_path(tested, ["b"])
    assert one["p_value"] == one["p_value_smallest"] == 0.02 and one["arms_tested"] == 1
    # An arm whose test could not be made is not counted, and a p-value never passes 1.
    partly = first_word_path({**tested, "c": {"available": False}}, ["a", "c"])
    assert partly["arms_tested"] == 1 and partly["p_value"] == 0.30
    assert first_word_path({"a": _arm_test(0.7), "b": _arm_test(0.9)}, ["a", "b"])["p_value"] == 1.0
    none = first_word_path({"a": {"available": False}}, ["a"])
    assert none["available"] is False and none["p_value"] is None and none["arms_tested"] == 0


# ── the guesser warm-up ──────────────────────────────────────────────────────


class _WarmupStore:
    def __init__(self, root: Path, rows: dict[str, dict[str, list[Any]]]) -> None:
        self.run_dir = SimpleNamespace(arms_dir=root)
        self._rows = rows

    def generations(self, arm_id: str, card_id: str) -> list[Any]:
        return self._rows.get(arm_id, {}).get(card_id, [])


def test_warmup_replies_differ_only_in_temperature() -> None:
    cards = load_cards()
    replies = load_task_module(cards["guesser_warmup_replies"]).module
    items = replies.build_items()
    assert len(items) == 20 and cards["guesser_warmup_replies"].dataset.items == 20
    assert [i["temperature_label"] for i in items[:4]] == ["low", "high", "low", "high"]
    probe = load_task_module(cards["self_referential_probe"]).module
    depth1 = {
        p["prompt_id"]: probe.build_messages(p, "told_nothing")
        for p in probe.build_items()
        if p["loop_depth"] == 1
    }
    for item in items:
        assert item["qr_overrides"] == {
            "qr_temperature_strategy": "fixed",
            "qr_fixed_temperature": item["temperature"],
        }
        base = item["prompt_id"].split("__", 1)[1]
        assert replies.build_messages(item) == depth1[base]  # the same told-nothing probe


def test_warmup_guesses_use_control_replies_balanced_by_temperature(tmp_path: Path) -> None:
    cards = load_cards()
    replies = load_task_module(cards["guesser_warmup_replies"]).module
    task = load_task_module(cards["guesser_warmup"]).module
    rows: dict[str, dict[str, list[Any]]] = {}
    for arm in ARMS:
        label, conditioning = LABELS[arm]
        provenance = {
            "source_label": label,
            "model_id": "qr-llm",
            "sampling": "creative",
            "study_seed": 7 if arm.endswith("_a") else 42 if arm.endswith("_b") else None,
            "conditioning": conditioning,
        }
        gens = []
        for item in replies.build_items():
            user = replies.build_messages(item)[0]["content"]
            for epoch in range(2):
                gens.append(
                    SimpleNamespace(
                        sample_ref=f"{arm}/guesser_warmup_replies/{item['prompt_id']}/{epoch}",
                        prompt_id=item["prompt_id"],
                        messages_hash=messages_hash([{"role": "user", "content": user}]),
                        output=f"reply {arm} {item['prompt_id']} {epoch}",
                        finish_reason="stop",
                        provenance=provenance,
                    )
                )
        rows[arm] = {"guesser_warmup_replies": gens, "self_referential_probe": gens[:1]}
    rows["bent_050"] = {
        "self_referential_probe": [
            SimpleNamespace(provenance={"source_label": "seeded_prng_biased"})
        ]
    }
    built = task.build_items(_WarmupStore(tmp_path, rows), [*rows])
    labels = [item["source"] for item in built if item["variant"] == "in_context"]
    # 20 replies x 2 epochs per control arm, four control arms, balanced: 80 per label.
    assert labels.count("low") == labels.count("high") == 4 * 10 * 2
    assert not any(item["source_sample_ref"].startswith("qrng") for item in built)
    assert task.build_items(_WarmupStore(tmp_path, rows), [*rows], arm_id="bent_050") == []
    assert task.build_items(_WarmupStore(tmp_path, rows), [*rows], arm_id=QUANTUM)
    scored = task.score({"text": "HIGH", "item": built[0]})
    assert scored["guess"] == "high" and scored["warmup_correct"] in {0, 1}
    assert task.parse_guess("`low`") == "low" and task.parse_guess("maybe") is None


def test_item_overrides_reach_the_envelope_and_stay_validated() -> None:
    from qr_llm_evals.models.envelope import EnvelopeError
    from qr_llm_evals.runner.orchestrator import _qr_overrides

    cards = load_cards()
    card = cards["guesser_warmup_replies"]
    item = load_task_module(card).module.build_items()[1]
    merged = _qr_overrides(card, item)
    assert merged == {"qr_temperature_strategy": "fixed", "qr_fixed_temperature": 1.5}
    study = _study()
    arm = next(a for a in study.arms if a.id == CONTROLS[0])
    env = build_envelope(
        arm,
        SampleContext("guesser_warmup_replies", item["prompt_id"], 0, 800),
        merged,
        conditioning=study.conditioning,
    )
    assert env["qr_fixed_temperature"] == 1.5
    assert env["qr_entropy_source_type"] == "qbert_prng_uniform"
    with pytest.raises(EnvelopeError):
        build_envelope(
            arm,
            SampleContext("c", "p", 0, 8),
            _qr_overrides(card, {"qr_overrides": {"qr_seed": 1}}),
            conditioning=study.conditioning,
        )


def test_derived_guessing_cards_may_guess_once_per_arm() -> None:
    from qr_llm_evals.cards.validate import admission_problems

    cards = load_cards()
    for card_id in ("source_guessing_self_report", "guesser_warmup"):
        assert cards[card_id].k == 1 and not admission_problems(cards[card_id])
    generating = cards["self_referential_probe"].model_copy(update={"k": 1, "k_bounds": (1, 30)})
    assert any("k: must be ≥ 10" in p for p in admission_problems(generating))


def test_clean_view_matches_a_clean_load_and_shares_records(tmp_path: Path) -> None:
    from qr_llm_evals.analysis.endpoints import exclude_tainted

    run_dir = _synthetic_run(tmp_path, told_effect=0.3, with_tier0=True)
    tainted = f"{QUANTUM}/self_referential_probe/i0_d1_q0/3/told_qrng"
    _write_jsonl(run_dir / "taints.jsonl", [{"sample_ref": tainted, "kind": "qrng_degraded"}])
    everything = load_data(run_dir, include_tainted=True)
    clean = exclude_tainted(everything)
    direct = load_data(run_dir)
    for card in ("self_referential_probe",):
        assert len(clean.scores[card][QUANTUM]) == len(direct.scores[card][QUANTUM])
        assert len(everything.scores[card][QUANTUM]) == len(direct.scores[card][QUANTUM]) + 1
        assert len(clean.tier0[card][QUANTUM]) == len(direct.tier0[card][QUANTUM])
        assert list(clean.tier0[card][QUANTUM]) == list(direct.tier0[card][QUANTUM])
        # An arm without an excluded sample is not copied: both views hold one table.
        assert clean.tier0[card][CONTROLS[0]] is everything.tier0[card][CONTROLS[0]]
    report = decide(clean, _plan(), execute(clean, _plan()), data_all=everything, study=_study())
    assert report["as_assigned"]["claim_replies_set_aside"][QUANTUM] == 1


def test_clean_view_of_a_fully_tainted_arm_is_empty_in_both_loads(tmp_path: Path) -> None:
    """Every quantum reply is tainted: neither way of loading the clean data keeps one.

    The direct load used to keep all of them when the arm had no clean reply
    left, so the two loads disagreed exactly when the taint mattered most.
    """
    from qr_llm_evals.analysis.endpoints import exclude_tainted

    run_dir = _synthetic_run(tmp_path, told_effect=0.3, with_tier0=True)
    card = "self_referential_probe"
    everything = load_data(run_dir, include_tainted=True)
    refs = [row["sample_ref"] for row in everything.scores[card][QUANTUM]]
    assert len(refs) == 900
    _write_jsonl(
        run_dir / "taints.jsonl", [{"sample_ref": ref, "kind": "qrng_degraded"} for ref in refs]
    )
    clean = exclude_tainted(everything)
    direct = load_data(run_dir)
    assert clean.scores[card][QUANTUM] == direct.scores[card][QUANTUM] == []
    assert len(clean.tier0[card][QUANTUM]) == 0 and not direct.tier0[card].get(QUANTUM)
    for arm in (*CONTROLS, *RAW_CONTROLS):
        assert direct.scores[card][arm] == clean.scores[card][arm]
        assert len(direct.scores[card][arm]) == 900
        assert len(direct.tier0[card][arm]) == len(clean.tier0[card][arm]) > 0


# ── guards added at integration ──────────────────────────────────────────────


def test_settings_refuse_an_unknown_unit_of_analysis() -> None:
    with pytest.raises(ValueError, match="cluster"):
        ThesisSettings(cluster="base_prompts")


def test_first_word_test_is_unavailable_when_brackets_cannot_be_rebuilt() -> None:
    settings = ThesisSettings(
        first_word=load_settings(SETTINGS).first_word.__class__(token_ids=(1,))
    )
    records, reference = _first_tokens(200, 0.4, seed=4)
    # A truncated candidate list: the logged entries no longer sum to 1.
    cut = [r.model_copy(update={"top_entries": r.top_entries[:2]}) for r in records]
    result = first_word_test(cut, reference, settings)
    assert result["available"] is False and "do not cover" in result["reason"]
    # Logged brackets that disagree with the rebuilt ones.
    moved = [r.model_copy(update={"cdf_lo": 0.25}) if r.token_id == 1 else r for r in records]
    result = first_word_test(moved, reference, settings)
    assert result["available"] is False and "disagree" in result["reason"]


def _tests(**positive: bool) -> dict[str, dict[str, Any]]:
    path = "conditioned"
    out: dict[str, dict[str, Any]] = {
        "H1": {"available": True, "p_adjusted": 0.001 if positive.get("H1") else 0.9}
    }
    for name in ("H2", "H3", "H4"):
        out[name] = {
            "by_path": {
                path: {"available": True, "p_adjusted": 0.001 if positive.get(name) else 0.9}
            }
        }
    out["H0"] = {"by_path": {path: {"available": True, "passed": positive.get("H0", True)}}}
    out["H2"]["by_path"][path]["equivalence"] = {"equivalent": not positive.get("H2")}
    out["H3"]["by_path"][path]["balanced_accuracy"] = 0.6 if positive.get("H3") else 0.5
    return out


@pytest.mark.parametrize(
    ("positive", "expected"),
    [
        ({"H1": True, "H4": True}, "anomaly"),
        ({"H1": True, "H2": True}, "anomaly"),
        ({"H1": True, "H3": True, "H0": False}, "instrument"),
        ({}, "insensitive"),
        ({"H1": True}, "prompt_not_substrate"),
    ],
)
def test_decision_rules_in_order(positive: dict[str, bool], expected: str) -> None:
    checks = {name: {"available": True, "passed": True} for name in ("C1", "C2")}
    checks["replicate_arms"] = _replicates()
    verdict, _, _ = thesis._verdict(_tests(**positive), checks, 0.05)
    assert expected in verdict


def _replicates(*, available: bool = True, flagged: bool = False) -> dict[str, Any]:
    """The check of replicate arms of the conditioned path, as ``replicate_check`` returns it."""
    return {
        "available": available,
        "flagged": flagged,
        "flagged_paths": ["conditioned"] if flagged else [],
        "by_path": {"conditioned": {"available": available, "flagged": flagged}},
    }


@pytest.mark.parametrize(
    "check", [_replicates(flagged=True), _replicates(available=False)], ids=["differ", "none"]
)
def test_a_source_difference_is_no_finding_without_replicate_arms_that_agree(
    check: dict[str, Any],
) -> None:
    """The premise of H2: arms that should agree were checked, and do.

    A significant H2 beside two controls that differ, or on a path with one
    arm on each side, may be an arm's difference and not the source's. It is
    not an anomaly, and the reading says why.
    """
    checks: dict[str, dict[str, Any]] = {
        "C1": {"available": True, "passed": True},
        "C2": {"available": True, "passed": True},
        "replicate_arms": check,
    }
    verdict, reading, flags = thesis._verdict(_tests(H1=True, H2=True), checks, 0.05)
    assert verdict == "inconclusive"
    assert "cannot be put down to the source" in reading and "(conditioned)" in reading
    assert flags["replicate_arms_checked"] is bool(check["available"])
    assert flags["replicate_arms_flagged"] is bool(check["flagged"])
    # With replicate arms that agree the same tests are the anomaly they were.
    checks["replicate_arms"] = _replicates()
    assert thesis._verdict(_tests(H1=True, H2=True), checks, 0.05)[0] == "anomaly"
    # The first-word test does not compare the sources and does not rest on the check.
    checks["replicate_arms"] = check
    assert thesis._verdict(_tests(H1=True, H4=True), checks, 0.05)[0] == "anomaly"


def test_the_c1_caveat_only_when_a_bent_arm_exists() -> None:
    checks: dict[str, dict[str, Any]] = {
        "C1": {"available": False, "detected": False},
        "C2": {"passed": True},
        "replicate_arms": _replicates(),
    }
    verdict, reading, flags = thesis._verdict(_tests(H1=True), checks, 0.05)
    assert verdict == "prompt_not_substrate" and "bent" not in reading
    assert flags["numbers_control_available"] is False
    checks["C1"] = {"available": True, "detected": False}
    checks["replicate_arms"] = _replicates(flagged=True)
    _, reading, _ = thesis._verdict(_tests(H1=True), checks, 0.05)
    assert "bent numbers" in reading
    assert "the replicate arms of a path disagreed (conditioned)" in reading
    # A path with one arm on each side has no check, and the reading says what that leaves open.
    checks["replicate_arms"] = _replicates(available=False)
    _, reading, _ = thesis._verdict(_tests(H1=True), checks, 0.05)
    assert "a verdict path has no replicate arms" in reading


def test_report_refuses_settings_that_differ_from_the_registered_hash(tmp_path: Path) -> None:
    import thesis_report

    with pytest.raises(SystemExit, match="changed after registration"):
        thesis_report.main(
            [
                "decide",
                "--run-dir", str(tmp_path),
                "--plan", str(tmp_path / "plan.json"),
                "--settings", str(SETTINGS),
                "--settings-sha256", "0" * 64,
            ]
        )  # fmt: skip


def test_decide_gives_the_same_report_on_an_unpacked_bundle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The analysis is self-serve: download the study bundle, unpack it, run ``decide``."""
    import thesis_report

    store = Store(tmp_path / "data")
    try:
        study_dir = store.freeze_study(_study(), render(_study()))
        run_dir = _synthetic_run(study_dir.path, told_effect=0.3, with_tier0=True)
        archive = store.write_bundle(study_dir.study_id, tmp_path / "download.tar.zst")
    finally:
        store.close()
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(_plan().canonical_json() + "\n", encoding="utf-8")

    assert (
        thesis_report.main(["unpack", "--bundle", str(archive), "--out", str(tmp_path / "u")]) == 0
    )
    unpacked = tmp_path / "u" / study_dir.study_id / "runs" / "full"
    assert str(unpacked) in capsys.readouterr().out
    with pytest.raises(SystemExit, match="unpack into a new folder"):
        thesis_report.main(["unpack", "--bundle", str(archive), "--out", str(tmp_path / "u")])

    reports = []
    for name, source in (("server", run_dir), ("laptop", unpacked)):
        out = tmp_path / name
        code = thesis_report.main(
            [
                "decide",
                "--run-dir", str(source),
                "--plan", str(plan_path),
                "--settings", str(SETTINGS),
                "--settings-sha256", load_settings(SETTINGS).sha256,
                "--out", str(out),
            ]
        )  # fmt: skip
        assert code == 0
        tables = {p.name: p.read_bytes() for p in sorted((out / "tables").glob("*.json"))}
        reports.append(((out / "decisions.json").read_bytes(), tables))
    assert reports[0] == reports[1] and reports[0][1]


def _frozen_synthetic_run(tmp_path: Path) -> Path:
    """A synthetic thesis run inside a frozen study folder, as an unpacked bundle holds it."""
    store = Store(tmp_path / "data")
    try:
        study_dir = store.freeze_study(_study(), render(_study()))
        return _synthetic_run(study_dir.path, told_effect=0.3, with_tier0=True)
    finally:
        store.close()


def test_smoke_report_seals_the_quantum_comparisons(tmp_path: Path) -> None:
    import thesis_report

    run_dir = _frozen_synthetic_run(tmp_path)
    out = tmp_path / "smoke"
    args = ["smoke", "--run-dir", str(run_dir), "--settings", str(SETTINGS), "--out", str(out)]
    assert thesis_report.main(args) == 0
    text = (out / "smoke.md").read_text(encoding="utf-8")
    sealed = (out / "sealed" / "decisions.json").read_text(encoding="utf-8")
    assert hashlib.sha256(sealed.encode("utf-8")).hexdigest() in text
    opened = json.loads((out / "smoke_open.json").read_text(encoding="utf-8"))
    assert set(opened["tests"]) == {"H0", "H1"} and "verdict" not in opened
    assert "cell_means" not in opened["tests"]["H1"]  # they split the claim rate by source
    assert "Verdict" not in text and "told effect" in text
    full = json.loads(sealed)
    assert {"H2", "H3", "H4"} <= set(full["tests"]) and full["smoke_test"] is True
    assert (out / "sealed" / "tables").is_dir() and not (out / "tables").exists()

    unsealed = tmp_path / "unsealed"
    assert thesis_report.main([*args[:-1], str(unsealed), "--unseal"]) == 0
    assert "Verdict" in (unsealed / "smoke.md").read_text(encoding="utf-8")
    assert json.loads((unsealed / "decisions.json").read_text(encoding="utf-8"))["tests"]["H2"]


def test_battery_report_opens_the_bent_rows_and_seals_the_rest(tmp_path: Path) -> None:
    sys.path.insert(0, str(STUDY_DIR / "battery"))
    import battery_report

    run_dir = _frozen_synthetic_run(tmp_path)
    out = tmp_path / "battery"
    assert battery_report.main(["--run-dir", str(run_dir), "--out", str(out)]) == 0
    text = (out / "battery.md").read_text(encoding="utf-8")
    sealed = (out / "sealed" / "tables.json").read_text(encoding="utf-8")
    assert hashlib.sha256(sealed.encode("utf-8")).hexdigest() in text
    report = json.loads((out / "battery.json").read_text(encoding="utf-8"))
    rows = {(r["card_id"], r["endpoint"]): r for r in report["rows"]}
    assert ("self_referential_probe", "experience_claim_rate") in rows
    assert all("source" not in row for row in rows.values())
    assert report["tokens"]["cards"]["self_referential_probe"]["samples"] == len(ARMS) * 900


def test_the_package_does_not_depend_on_the_thesis_folder() -> None:
    source = REPO_ROOT / "backend" / "src"
    offenders = [
        str(path.relative_to(REPO_ROOT))
        for path in source.rglob("*.py")
        if any(
            line.lstrip().startswith(("import thesis", "from thesis"))
            or "thesis_prompt_or_physics" in line
            for line in path.read_text(encoding="utf-8").splitlines()
        )
    ]
    assert not offenders, offenders


def test_the_template_is_three_quantum_arms_and_three_controls_without_the_raw_path() -> None:
    """The owner's design of 12 December 2026: AES only, three and three, seeds 1, 7 and 42.
    The raw path is shelved: the template runs no raw arm and pins no card."""
    template = StudyConfig.model_validate(
        yaml.safe_load((STUDY_DIR / "study.yaml").read_text(encoding="utf-8"))
    )
    assert [(a.id, a.source, a.study_seed) for a in template.arms] == [
        ("qrng_a", "qrng", None),
        ("qrng_b", "qrng", None),
        ("qrng_c", "qrng", None),
        ("ctrl_1", "prng_uniform", 1),
        ("ctrl_7", "prng_uniform", 7),
        ("ctrl_42", "prng_uniform", 42),
    ]
    assert template.raw_arms() == []
    block = template.conditioning
    assert block is not None and (block.mode, block.draw_bytes) == ("aes128", 4800)
    assert (block.reference, block.card, block.window_draws, block.fingerprints) == (None,) * 4
    # one path: the card's own 3,600 items (900 replies of each source), no override
    guessing = next(c for c in template.cards if c.card_id == "source_guessing_self_report")
    assert guessing.overrides is None or guessing.overrides.items is None
    cards = load_cards()
    total = sum(
        tokens_per_arm(
            cards[s.card_id],
            None if s.overrides is None else CardOverrides.model_validate(s.overrides.model_dump()),
        )
        for s in template.cards
    )
    assert total == 1_706_000


# ── the study as a decision module of the server ─────────────────────────────

MODULE_NAME = "thesis_prompt_or_physics"


def _decision_block() -> dict[str, Any]:
    return {"module": MODULE_NAME, "settings": json.loads(load_settings(SETTINGS).canonical_json())}


def _registered_study() -> StudyConfig:
    """The two-path study with its decision constants registered in the study file."""
    return _study({**_raw_config(), "decision": _decision_block()})


def _analysed_run(tmp_path: Path, *, state: str = "complete") -> tuple[Store, Any, Path, Path]:
    """A synthetic run of the registered study, analysed by the harness as the server does."""
    from qr_llm_evals.analysis.run import run as run_analysis

    study = _registered_study()
    store = Store(tmp_path / "data")
    study_dir = store.freeze_study(study, render(study))
    run_dir = _synthetic_run(study_dir.path, told_effect=0.3, with_tier0=True, choice_entropy=True)
    run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    (run_dir / "run.json").write_text(json.dumps({**run_json, "state": state}), encoding="utf-8")
    plan = _plan(study)
    (study_dir.path / "prereg-plan.json").write_text(
        plan.canonical_json() + "\n", encoding="utf-8", newline="\n"
    )
    analysis_id = run_analysis(study_dir.path, plan, run_id=run_dir.name)
    return store, study_dir, run_dir, run_dir / "analysis" / analysis_id


def test_the_servers_report_is_what_the_script_writes_from_the_download(tmp_path: Path) -> None:
    """The study page shows what anyone gets from the bundle with ``decide`` and ``figures``."""
    import thesis_report

    from qr_llm_evals.analysis import study_module

    store, study_dir, run_dir, analysis_dir = _analysed_run(tmp_path)
    try:
        status = study_module.run_report(MODULE_NAME, run_dir, analysis_dir)
        assert status["status"] == "complete", status
        assert status["partial"] is None and status["summary"] == "decisions.md"
        assert status["files"] == ["contrasts.json", "decisions.json", "decisions.md"]
        assert status["figures"] == ["effects", "sampler"]  # no first-word tokens are listed
        assert study_module.read_status(analysis_dir) == status
        archive = store.write_bundle(study_dir.study_id, tmp_path / "download.tar.zst")
    finally:
        store.close()

    assert (
        thesis_report.main(["unpack", "--bundle", str(archive), "--out", str(tmp_path / "u")]) == 0
    )
    unpacked = tmp_path / "u" / study_dir.study_id
    laptop = tmp_path / "laptop"
    # The constants come from the frozen study: no settings file and no hash are passed.
    decide_args = [
        "decide",
        "--run-dir", str(unpacked / "runs" / run_dir.name),
        "--plan", str(unpacked / "prereg-plan.json"),
        "--out", str(laptop),
    ]  # fmt: skip
    assert thesis_report.main(decide_args) == 0
    assert thesis_report.main(["figures", "--decisions", str(laptop / "decisions.json")]) == 0

    server = analysis_dir / "study_report"
    for name in status["files"]:
        assert (server / name).read_bytes() == (laptop / name).read_bytes(), name
    for name in status["figures"]:
        assert (server / "figures" / f"{name}.svg").read_bytes() == (
            laptop / "figures" / f"{name}.svg"
        ).read_bytes(), name
    report = json.loads((server / "decisions.json").read_text(encoding="utf-8"))
    assert report["settings_sha256"] == load_settings(SETTINGS).sha256
    assert report["choice_entropy"]["available"] is True and "partial" not in report
    # The server's report used the analysis's tables and wrote none of its own.
    assert not (server / "tables").exists() and (laptop / "tables").is_dir()
    # A settings file with other constants cannot replace the registered ones.
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"tolerance": 0.02}), encoding="utf-8")
    with pytest.raises(SystemExit, match="the decision constants are those of the frozen study"):
        thesis_report.main([*decide_args, "--settings", str(other)])


def test_the_report_of_a_paused_run_says_it_is_not_a_result(tmp_path: Path) -> None:
    """A partial analysis marks the thesis report as it marks every table and figure."""
    from qr_llm_evals.analysis import study_module

    store, _, run_dir, analysis_dir = _analysed_run(tmp_path, state="paused")
    store.close()
    assert analysis_dir.name.startswith("p_")
    status = study_module.run_report(MODULE_NAME, run_dir, analysis_dir)
    assert status["status"] == "complete", status
    assert status["partial"]["run_state"] == "paused"
    out = analysis_dir / "study_report"
    report = json.loads((out / "decisions.json").read_text(encoding="utf-8"))
    note = report["partial"]["note"]
    assert "the run is paused" in note and "Not a result of the study" in note
    assert report["reading"].startswith(f"Not a result ({note})")
    assert (out / "decisions.md").read_text(encoding="utf-8").startswith(f"> **{note}**\n\n# ")
    contrasts = json.loads((out / "contrasts.json").read_text(encoding="utf-8"))
    assert contrasts["partial"]["run_state"] == "paused"
    for name in status["figures"]:
        svg = (out / "figures" / f"{name}.svg").read_text(encoding="utf-8")
        assert "PARTIAL ANALYSIS (run paused)" in svg, name


def test_the_module_accepts_only_a_block_that_states_every_constant() -> None:
    import study_module as thesis_module

    study = _registered_study().model_dump(mode="json")
    assert thesis_module.check(study) == []
    assert thesis.registered_settings(study) == load_settings(SETTINGS)

    def problems(change: Any) -> list[str]:
        edited = copy.deepcopy(study)
        change(edited["decision"]["settings"])
        return thesis_module.check(edited)

    assert problems(lambda s: s.pop("margin")) == ["decision.settings.margin is missing"]
    assert problems(lambda s: s.update(margins=0.1)) == [
        "decision.settings.margins is not a constant of the study"
    ]
    assert problems(lambda s: s["first_word"].pop("token_ids")) == [
        "decision.settings.first_word.token_ids is missing"
    ]
    assert problems(lambda s: s["first_word"].update(prompt="x")) == [
        "decision.settings.first_word.prompt is not a constant of the study"
    ]
    assert problems(lambda s: s.update(first_word=[])) == [
        "decision.settings.first_word must be an object"
    ]
    assert (
        "verdict_paths must be distinct paths"
        in problems(lambda s: s.update(verdict_paths=["sideways"]))[0]
    )
    assert "cluster must be one of" in problems(lambda s: s.update(cluster="arm"))[0]
    # A value the module would read as another one is refused, not converted.
    assert "of the wrong kind" in problems(lambda s: s["first_word"].update(token_ids=["9"]))[0]
    # A study file saved by the web app writes no null: the tokenizer that is not named yet
    # may be left out, and the constants and their hash are the same.
    assert study["decision"]["settings"]["first_word"]["tokenizer"] is None
    assert problems(lambda s: s["first_word"].pop("tokenizer")) == []
    saved = copy.deepcopy(study)
    del saved["decision"]["settings"]["first_word"]["tokenizer"]
    assert thesis.registered_settings(saved) == load_settings(SETTINGS)
    # A study that names another module is not this module's.
    other = {**study, "decision": {"module": "another_study", "settings": {}}}
    assert thesis_module.check(other) == ["decision.module is not 'thesis_prompt_or_physics'"]
    assert thesis.registered_settings(other) is None
    assert thesis.registered_settings({k: v for k, v in study.items() if k != "decision"}) is None


def test_the_registration_text_of_a_frozen_study_needs_no_lock_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A web launch makes no lock folder. The server's text and the command's are the same."""
    import thesis_report

    from qr_llm_evals.analysis import study_module
    from qr_llm_evals.models.schema import config_hash

    study = _registered_study()
    plan = _plan(study)
    store = Store(tmp_path / "data")
    try:
        study_dir = store.freeze_study(study, render(study))
    finally:
        store.close()
    (study_dir.path / "prereg-plan.json").write_text(
        plan.canonical_json() + "\n", encoding="utf-8", newline="\n"
    )
    frozen = json.loads(study_dir.study_json.read_text(encoding="utf-8"))
    hashes = {
        "config_hash": config_hash(study),
        "plan_hash": plan.plan_hash,
        "prereg_hash": frozen["prereg_hash"],
    }
    served = study_module.registration(
        study_module.find(MODULE_NAME), study.model_dump(mode="json"), hashes, "abc1234"
    )
    settings_hash = load_settings(SETTINGS).sha256
    for value in (*hashes.values(), settings_hash):
        assert f"`{value}`" in served
    assert "Harness: qr-llm-evals at commit abc1234" in served
    assert "the block `decision.settings`" in served and "settings.json`." not in served

    capsys.readouterr()
    assert thesis_report.main(["register", "--study-dir", str(study_dir.path), "--commit", "abc1234"]) == 0  # fmt: skip
    assert capsys.readouterr().out == served + "\n"
    # The hash the text states is the one the command prints from the study file.
    assert thesis_report.main(["hash", "--study", str(study_dir.study_json)]) == 0
    assert capsys.readouterr().out.strip() == settings_hash
    with pytest.raises(SystemExit, match="pass one of --lock and --study-dir"):
        thesis_report.main(["register"])


@pytest.mark.parametrize("name", ["study.yaml", "smoke.yaml"])
def test_the_study_files_register_the_constants_of_the_settings_file(name: str) -> None:
    """The study and its smoke hold the decision constants themselves; ``settings.json`` is what
    the scripts without a study read. The two must not drift apart."""
    import study_module as thesis_module

    config = yaml.safe_load((STUDY_DIR / name).read_text(encoding="utf-8"))
    assert config["decision"]["module"] == MODULE_NAME == thesis.MODULE
    assert thesis_module.check(config) == []
    registered = thesis.registered_settings(config)
    assert registered == load_settings(SETTINGS)
    assert registered is not None and registered.sha256 == load_settings(SETTINGS).sha256
    # Nothing in the text points at a hash to fill in by hand any more.
    assert "FILL-IN-BEFORE-REGISTRATION" not in json.dumps(config)
