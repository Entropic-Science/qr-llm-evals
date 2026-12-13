"""Several quantum arms against several controls: the tests and what the analysis writes.

A study with a ``design`` or a ``conditioning`` block compares all the quantum
arms of a comparison with all its controls (``docs/ANALYSIS_PLAN.md``, "Several
quantum arms and several controls"). These tests hold the three pieces to what
that section says of them:

- the source test permutes the arm labels within a prompt, is exact under the
  null hypothesis (checked against the full enumeration of the labellings and
  on a skewed outcome), and is the sign flip with one arm on each side;
- a binary outcome is tested the same way, where the McNemar test turned the
  mean of several controls into true or false (audit D-03);
- the negative control is one check of replicate arms, the largest gap between
  two arms of one source: it finds one odd arm, does not react to a difference
  between the sources, and the gap of a pair carries no p-value;
- a missing value moves with its arm and lets no difference between prompts in;
- completeness counts the arm with the fewest values;
- the tables that set replies aside (frozen replies, replies with a fallback
  token) leave out an outcome that is one value over several replies (audit
  R-14);
- the time report shows the late wave of a matched set on both sides.
"""

from __future__ import annotations

import itertools
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from qr_llm_evals.analysis import (
    endpoints,
    fallback_report,
    freeze_report,
    schedule_report,
    stats,
)
from qr_llm_evals.analysis.endpoints import AnalysisData, execute, load_data
from qr_llm_evals.analysis.told_actual import decompose
from qr_llm_evals.cards import load_cards, schedule
from qr_llm_evals.cards.design_schema import DecisionsTable
from qr_llm_evals.cards.statistical_plan import REPLICATE_KINDS, StatisticalPlan
from qr_llm_evals.models.schema import StudyConfig

FIXTURES = Path(__file__).resolve().parents[2] / "packages" / "contracts" / "fixtures"
CARD = "self_referential_probe"
ENDPOINT = "experience_claim_rate"
TOLD = ("told_qrng", "told_prng", "told_nothing")
QUANTUM = ("qrng_unsupervised", "qrng_unsupervised_2", "qrng_unsupervised_3")
CONTROLS = ("prng_uniform_1", "prng_uniform_7", "prng_uniform_42")

Config = dict[str, Any]


def _case(name: str) -> Config:
    cases = json.loads((FIXTURES / "design.json").read_text(encoding="utf-8"))["cases"]
    return next(case["config"] for case in cases if case["name"] == name)  # type: ignore[no-any-return]


def _plan(config: Config) -> StatisticalPlan:
    return StatisticalPlan.from_config(StudyConfig.model_validate(config), load_cards())


@pytest.fixture(scope="module")
def three_and_three() -> StatisticalPlan:
    """The shape of the full study, cut down to the probe: three quantum arms, three controls."""
    config = _case("three_quantum_arms")
    config["cards"] = [{"card_id": CARD, "overrides": {"k": None, "items": 12}}]
    config["design"]["confirmatory"] = [{"card_id": CARD, "endpoint": ENDPOINT}]
    return _plan(config)


def _probe_rows(arm: str, values: dict[tuple[int, int, str], float]) -> list[dict[str, Any]]:
    return [
        {"sample_ref": f"{arm}/{CARD}/p{prompt:02d}/{epoch}/{told}", "judge_score": value}
        for (prompt, epoch, told), value in values.items()
    ]


def _probe_data(
    tmp_path: Path, by_arm: dict[str, dict[tuple[int, int, str], float]]
) -> AnalysisData:
    return AnalysisData(
        run_dir=tmp_path,
        tier0_source=None,
        scores={CARD: {arm: _probe_rows(arm, values) for arm, values in by_arm.items()}},
        tier0={},
        questionnaires=[],
    )


def _draws(
    rng: np.random.Generator, arms: tuple[str, ...], *, prompts: int = 12, epochs: int = 20
) -> dict[str, dict[tuple[int, int, str], float]]:
    """Values in [0, 1] that share a prompt effect and nothing else."""
    level = rng.uniform(0.2, 0.8, size=prompts)
    return {
        arm: {
            (prompt, epoch, told): float(np.clip(level[prompt] + rng.normal(0, 0.15), 0, 1))
            for prompt in range(prompts)
            for epoch in range(epochs)
            for told in TOLD
        }
        for arm in arms
    }


# ── the source test: exact, and the sign flip with one arm on each side ───────


def _exact_label_p(values: np.ndarray, prompts: np.ndarray, n_left: int) -> float:
    """The p-value of the label permutation by enumerating every labelling of every prompt."""
    n_arms = values.shape[1]
    labellings = list(itertools.combinations(range(n_arms), n_left))
    ids = sorted(set(prompts.tolist()))

    def statistic(choice: tuple[tuple[int, ...], ...]) -> float:
        total, count = 0.0, 0
        for prompt, left in zip(ids, choice, strict=True):
            right = [arm for arm in range(n_arms) if arm not in left]
            for row in values[prompts == prompt]:
                a = [row[i] for i in left if not math.isnan(row[i])]
                b = [row[i] for i in right if not math.isnan(row[i])]
                if a and b:
                    total += float(np.mean(a) - np.mean(b))
                    count += 1
        return total / count if count else 0.0

    observed = statistic(tuple(labellings[0] for _ in ids))
    null = [statistic(choice) for choice in itertools.product(labellings, repeat=len(ids))]
    return float(np.mean([abs(value) >= abs(observed) - 1e-12 for value in null]))


@pytest.mark.parametrize(("n_left", "n_right", "missing"), [(2, 2, 0), (1, 3, 0), (2, 2, 5)])
def test_the_label_permutation_agrees_with_the_enumeration_of_every_labelling(
    n_left: int, n_right: int, missing: int
) -> None:
    rng = np.random.default_rng(20261213)
    prompts = np.repeat(np.arange(4), 3)
    values = rng.exponential(1.0, size=(prompts.size, n_left + n_right))
    values[:, :n_left] += 0.6  # a difference large enough to put p well inside (0, 1)
    for row, column in zip(
        rng.integers(0, prompts.size, missing),
        rng.integers(0, n_left + n_right, missing),
        strict=True,
    ):
        values[row, column] = np.nan
    exact = _exact_label_p(values, prompts, n_left)
    assert 0.01 < exact < 0.9
    result = stats.label_permutation_test(values, prompts, n_left, n_permutations=40_000, seed=7)
    # 40 000 draws: the Monte Carlo error of a proportion near `exact` is below 0.004.
    assert result["p_value"] == pytest.approx(exact, abs=0.012)
    assert result["labellings_per_prompt"] == math.comb(n_left + n_right, n_left)


def test_the_label_permutation_keeps_its_level_on_a_skewed_outcome() -> None:
    """One quantum arm against three controls on an exponential outcome, no difference.

    The sign flip of "the arm minus the mean of three controls" is not exact
    here: that difference is skewed. Relabelling is, so the share of p-values
    below 0.05 stays at 0.05 (audit T-04).
    """
    rng = np.random.default_rng(4)
    rejected = 0
    runs = 400
    for run in range(runs):
        prompts = np.repeat(np.arange(8), 2)
        values = rng.exponential(1.0, size=(prompts.size, 4)) + rng.normal(0, 2, size=(16, 1))
        result = stats.label_permutation_test(values, prompts, 1, n_permutations=499, seed=run)
        rejected += result["p_value"] < 0.05
    # 400 runs at a true level of 0.05: three standard errors are 0.033.
    assert 0.02 <= rejected / runs <= 0.083


def test_one_arm_on_each_side_is_the_sign_flip_test() -> None:
    rng = np.random.default_rng(1)
    prompts = np.repeat(np.arange(15), 4)
    values = rng.normal(0, 1, size=(prompts.size, 2)) + rng.normal(0, 2, size=(prompts.size, 1))
    values[:, 0] += 0.25
    label = stats.label_permutation_test(values, prompts, 1, n_permutations=5000, seed=3, ci=0.9)
    flip = stats.paired_permutation_test(
        values[:, 0], values[:, 1], prompts, n_permutations=5000, seed=3, ci=0.9
    )
    for name in ("mean_diff", "se_clustered", "ci_lower", "ci_upper", "p_value", "n_pairs"):
        assert label[name] == pytest.approx(flip[name]), name
    assert label["labellings_per_prompt"] == 2


def test_a_set_is_analysed_when_each_side_has_a_value_and_a_missing_value_moves_with_its_arm() -> (
    None
):
    nan = float("nan")
    values = np.array(
        [
            [1.0, 3.0, 0.0, 2.0],  # both sides complete: 2 - 1
            [nan, 5.0, 1.0, nan],  # one arm of each side: 5 - 1
            [4.0, 6.0, nan, nan],  # no control: not analysed
            [nan, nan, 2.0, 2.0],  # no quantum arm: not analysed
            [2.0, nan, 0.0, 4.0],  # 2 - 2
        ]
    )
    left, right, analysed = stats.side_values(values, 2)
    assert analysed.tolist() == [True, True, False, False, True]
    assert left[analysed].tolist() == [2.0, 5.0, 2.0]
    assert right[analysed].tolist() == [1.0, 1.0, 2.0]
    prompts = np.array(["a", "b", "b", "c", "c"])
    result = stats.label_permutation_test(values, prompts, 2, n_permutations=2000, seed=0)
    assert result["n_pairs"] == 3 and result["n_prompts"] == 3
    assert result["mean_diff"] == pytest.approx((1 + 4 + 0) / 3)
    with pytest.raises(ValueError, match="fewer than two matched sets"):
        stats.label_permutation_test(values[[2, 3]], prompts[[2, 3]], 2)
    with pytest.raises(ValueError, match="each side needs at least one arm"):
        stats.label_permutation_test(values, prompts, 4)


# ── a binary outcome (audit D-03) ────────────────────────────────────────────


def test_a_binary_outcome_with_several_controls_is_not_turned_into_true_or_false(
    tmp_path: Path,
) -> None:
    """A true rate of one half in every arm: no difference, and the test must not find one.

    The built-in plan of a study without a design or a conditioning block uses
    the McNemar test on "the mean of the three controls is not zero", which is
    true in seven sets of eight while the quantum arm is true in four. A study
    with either block compares the means of the two sides by permutation.
    """
    config = _case("study1_designed")
    del config["design"]
    config["cards"] = [{"card_id": "guesser_warmup", "overrides": {"k": None, "items": None}}]
    symmetric = _plan(config)
    builtin_config = json.loads(json.dumps(config))
    del builtin_config["conditioning"]
    builtin = _plan(builtin_config)
    assert symmetric.comparison_version == 2 and builtin.comparison_version is None
    assert [e.test for e in symmetric.endpoints] == ["paired_permutation"]
    assert [e.test for e in builtin.endpoints] == ["paired_binomial"]

    rng = np.random.default_rng(11)
    arms = ("qrng_unsupervised", *CONTROLS)
    rows = {
        arm: [
            {
                "sample_ref": f"{arm}/guesser_warmup/item{item:03d}/0",
                "warmup_correct": bool(rng.random() < 0.5),
            }
            for item in range(400)
        ]
        for arm in arms
    }
    data = AnalysisData(
        run_dir=tmp_path,
        tier0_source=None,
        scores={"guesser_warmup": rows},
        tier0={},
        questionnaires=[],
    )

    def source(plan: StatisticalPlan) -> dict[str, Any]:
        contrast = next(c for c in plan.contrasts if c.kind == "source")
        assert (contrast.a, contrast.b) == (("qrng_unsupervised",), CONTROLS)
        return endpoints._score_contrast(data, plan.endpoints[0], contrast, plan)

    wrong, right = source(builtin), source(symmetric)
    # Both report the same honest effect, near zero.
    assert wrong["effect"] == pytest.approx(right["effect"]) and abs(right["effect"]) < 0.06
    # The McNemar test of the built-in plan sees a control side that is "true" far
    # more often, and calls it a difference; the permutation of the means does not.
    assert wrong["p_value"] < 1e-10
    assert right["p_value"] > 0.05
    assert "table" in wrong and "table" not in right
    assert right["labellings_per_prompt"] == 4


# ── the check of replicate arms ──────────────────────────────────────────────


def _exact_gap_p(values: np.ndarray, prompts: np.ndarray, groups: list[list[int]]) -> float:
    """The p-value of the largest gap by enumerating every relabelling within the groups."""
    ids = sorted(set(prompts.tolist()))
    per_prompt = list(itertools.product(*(list(itertools.permutations(group)) for group in groups)))

    def largest(choice: tuple[Any, ...]) -> float:
        best = 0.0
        for g, group in enumerate(groups):
            for i, j in itertools.combinations(range(len(group)), 2):
                deltas = []
                for prompt, arrangement in zip(ids, choice, strict=True):
                    a, b = arrangement[g][i], arrangement[g][j]
                    for row in values[prompts == prompt]:
                        if not (math.isnan(row[a]) or math.isnan(row[b])):
                            deltas.append(row[a] - row[b])
                if deltas:
                    best = max(best, abs(float(np.mean(deltas))))
        return best

    identity = tuple(tuple(tuple(group) for group in groups) for _ in ids)
    observed = largest(identity)
    null = [largest(choice) for choice in itertools.product(per_prompt, repeat=len(ids))]
    return float(np.mean([value >= observed - 1e-12 for value in null]))


@pytest.mark.parametrize("missing", [0, 3])
def test_the_replicate_check_agrees_with_the_enumeration_of_every_relabelling(
    missing: int,
) -> None:
    rng = np.random.default_rng(5)
    prompts = np.repeat(np.arange(3), 2)
    values = rng.normal(0, 1, size=(prompts.size, 5))
    values[:, 2] += 0.9  # one odd arm in the first group
    for row, column in zip(
        rng.integers(0, prompts.size, missing), rng.integers(0, 5, missing), strict=True
    ):
        values[row, column] = np.nan
    groups = [[0, 1, 2], [3, 4]]
    exact = _exact_gap_p(values, prompts, groups)
    result = stats.replicate_gap_test(values, prompts, groups, n_permutations=40_000, seed=9)
    assert result["arrangements_per_prompt"] == 12
    # The same relabelling of every prompt leaves the statistic as it is, so no
    # p-value is below 12 of the 12**3 relabellings.
    assert exact >= 12 / 12**3
    assert result["p_value"] == pytest.approx(exact, abs=0.012)
    assert [(pair["a"], pair["b"], pair["group"]) for pair in result["pairs"]] == [
        (0, 1, 0),
        (0, 2, 0),
        (1, 2, 0),
        (3, 4, 1),
    ]
    assert result["statistic"] == max(abs(pair["gap"]) for pair in result["pairs"])


def test_the_replicate_check_finds_one_odd_arm_and_not_a_difference_between_the_sources() -> None:
    rng = np.random.default_rng(2)
    prompts = np.repeat(np.arange(12), 6)
    base = rng.normal(0, 1, size=(prompts.size, 6)) + rng.normal(0, 3, size=(prompts.size, 1))
    groups = [[0, 1, 2], [3, 4, 5]]

    # The quantum side is half a unit above the control side, and every arm agrees with
    # the others of its source: nothing for the check to find.
    shifted = base.copy()
    shifted[:, :3] += 0.5
    agree = stats.replicate_gap_test(shifted, prompts, groups, n_permutations=4000, seed=1)
    assert agree["p_value"] > 0.05
    assert stats.label_permutation_test(shifted, prompts, 3, n_permutations=4000)["p_value"] < (
        0.01
    )
    # One control that is a whole unit off: the check finds it, and the gaps name it.
    odd = base.copy()
    odd[:, 5] += 1.0
    found = stats.replicate_gap_test(odd, prompts, groups, n_permutations=4000, seed=1)
    assert found["p_value"] < 0.01
    by_pair = {(pair["a"], pair["b"]): pair["gap"] for pair in found["pairs"]}
    assert abs(by_pair[(3, 5)]) > 0.7 and abs(by_pair[(4, 5)]) > 0.7
    assert abs(by_pair[(3, 4)]) < 0.3 and abs(by_pair[(0, 1)]) < 0.3


def test_a_missing_value_lets_no_difference_between_prompts_into_a_gap() -> None:
    """Prompts differ by a hundred, the arms not at all, and half of one arm is missing."""
    prompts = np.repeat(np.arange(10), 2)
    level = np.repeat(np.arange(10) * 100.0, 2)[:, None]
    values = level + np.zeros((prompts.size, 3))
    values[prompts < 5, 0] = np.nan  # the arm has values on the high prompts only
    result = stats.replicate_gap_test(values, prompts, [[0, 1, 2]], n_permutations=500, seed=0)
    # A difference of arm means would be 250; a gap is taken within a matched set.
    assert result["statistic"] == 0.0
    assert [pair["n_sets"] for pair in result["pairs"]] == [10, 10, 20]
    with pytest.raises(ValueError, match="no group has two arms"):
        stats.replicate_gap_test(values, prompts, [[0], [1]])


def test_the_executor_writes_one_check_and_gaps_without_p_values(
    three_and_three: StatisticalPlan, tmp_path: Path
) -> None:
    plan = three_and_three
    assert plan.design is not None
    probe = plan.design.hypotheses[0]
    source = plan.contrasts[probe.contrast]
    assert (source.a, source.b) == (QUANTUM, CONTROLS)
    by_arm = _draws(np.random.default_rng(8), (*QUANTUM, *CONTROLS))
    tables = execute(_probe_data(tmp_path, by_arm), plan)
    table = tables[f"{CARD}--{ENDPOINT}"]
    rows = table["comparisons"]

    # The source row: all six arms, the labellings of a prompt, a count for every arm.
    row = rows[probe.contrast]
    assert (row["arms_a"], row["arms_b"]) == (list(QUANTUM), list(CONTROLS))
    assert row["labellings_per_prompt"] == 20 and row["n_prompts"] == 12
    assert row["n_values_by_arm"] == dict.fromkeys((*QUANTUM, *CONTROLS), 12 * 20 * 3)
    assert row["n_pairs"] == probe.planned_pairs == 720
    # Six pairs of replicate arms: an estimate and its interval, and no test.
    pairs = [rows[i] for i in probe.negative_controls]
    assert [pair["kind"] for pair in pairs] == ["seed_vs_seed"] * 3 + ["quantum_vs_quantum"] * 3
    for pair in pairs:
        assert pair["available"] and pair["ci_lower"] < pair["effect"] < pair["ci_upper"]
        assert not {"p_value", "n_permutations", "equivalence"} & set(pair)
    assert {row["kind"] for row in rows if "p_value" not in row} <= REPLICATE_KINDS | {"supervised"}

    # One check for the hypothesis, keyed by its source contrast.
    check = table["replicate_checks"][str(probe.contrast)]
    assert (check["kind"], check["n_pairs"], check["arrangements_per_prompt"]) == (
        "largest_gap",
        6,
        36,
    )
    assert check["n_prompts"] == 12 and check["n_permutations"] == plan.permutations
    assert check["statistic"] == pytest.approx(max(abs(pair["effect"]) for pair in pairs))
    assert [(p["source"], p["arm_a"], p["arm_b"]) for p in check["pairs"]][3] == (
        "quantum",
        QUANTUM[0],
        QUANTUM[1],
    )
    assert [p["gap"] for p in check["pairs"]] == [pair["effect"] for pair in pairs]
    assert check["p_value"] > 0.05

    decided = DecisionsTable.model_validate(tables["decisions"]).rows[0]
    assert decided.negative_control.passed and decided.negative_control.can_fail
    assert decided.negative_control.p_value == check["p_value"]
    assert len(decided.negative_control.gaps) == 6
    assert decided.completeness == 1.0
    assert decided.verdict == "inconclusive"


def test_one_odd_quantum_arm_invalidates_the_hypothesis(
    three_and_three: StatisticalPlan, tmp_path: Path
) -> None:
    """Two quantum arms agree with the controls and the third does not: not an effect."""
    plan = three_and_three
    by_arm = _draws(np.random.default_rng(8), (*QUANTUM, *CONTROLS))
    by_arm[QUANTUM[2]] = {key: min(1.0, value + 0.2) for key, value in by_arm[QUANTUM[2]].items()}
    tables = execute(_probe_data(tmp_path, by_arm), plan)
    row = DecisionsTable.model_validate(tables["decisions"]).rows[0]
    # The three quantum arms together are above the controls, and the test says so.
    assert row.p_adjusted is not None and row.p_adjusted < 0.05
    # But the quantum arms do not agree with one another, so the arms of a prompt were
    # not exchangeable and the difference means nothing.
    assert row.negative_control.p_adjusted is not None and row.negative_control.p_adjusted < 0.05
    assert (row.verdict, row.reason) == ("invalid", "negative_control")
    gaps = {(gap.arm_a, gap.arm_b): gap for gap in row.negative_control.gaps}
    assert abs(gaps[(QUANTUM[0], QUANTUM[2])].gap or 0) > 0.1
    assert abs(gaps[(QUANTUM[0], QUANTUM[1])].gap or 0) < 0.05
    assert gaps[(QUANTUM[0], QUANTUM[2])].source == "quantum"
    assert row.above_replicate_gaps is False


def test_completeness_counts_the_arm_with_the_fewest_values(
    three_and_three: StatisticalPlan, tmp_path: Path
) -> None:
    plan = three_and_three
    rng = np.random.default_rng(3)
    by_arm = _draws(rng, (*QUANTUM, *CONTROLS))
    keys = sorted(by_arm[QUANTUM[0]])
    # Every arm loses another 4% of its values: together a fifth of the sets has a hole,
    # and no arm is below 90%.
    for index, arm in enumerate((*QUANTUM, *CONTROLS)):
        for key in keys[index::25]:
            del by_arm[arm][key]
    tables = execute(_probe_data(tmp_path, by_arm), plan)
    row = DecisionsTable.model_validate(tables["decisions"]).rows[0]
    assert row.completeness == pytest.approx(1 - 29 / 720, abs=0.002)
    assert row.reason != "incomplete"
    source = tables[f"{CARD}--{ENDPOINT}"]["comparisons"][0]
    # Every set still has a value on each side, so every set is analysed.
    assert source["n_pairs"] == 720

    # One arm that lost more than a tenth fails the gate by itself.
    for key in keys[::8]:
        by_arm[CONTROLS[1]].pop(key, None)
    tables = execute(_probe_data(tmp_path, by_arm), plan)
    row = DecisionsTable.model_validate(tables["decisions"]).rows[0]
    assert row.completeness is not None and row.completeness < 0.9
    assert (row.verdict, row.reason) == ("invalid", "incomplete")


def test_the_check_of_a_token_stream_hypothesis_is_built_from_its_pairs(
    tmp_path: Path,
) -> None:
    """KS and MMD: the smallest pair p-value times the number of pairs, and every pair computed."""
    plan = _plan(_case("three_quantum_arms"))
    assert plan.design is not None
    ks = plan.design.hypotheses[0]
    assert ks.test == "ks_two_sample" and len(ks.negative_controls) == 6
    data = AnalysisData(run_dir=tmp_path, tier0_source=None, scores={}, tier0={}, questionnaires=[])
    endpoint = next(e for e in plan.endpoints if e.endpoint == ks.endpoint)
    rows: list[dict[str, Any]] = [{"available": False} for _ in plan.contrasts]
    for step, index in enumerate(ks.negative_controls):
        rows[index] = {"available": True, "effect": 0.01 * (step + 1), "p_value": 0.02 * (step + 1)}
    check = endpoints._replicate_check(data, endpoint, plan, ks, rows)
    assert check["available"] and check["kind"] == "smallest_pair_p"
    assert check["p_value"] == pytest.approx(6 * 0.02) and check["statistic"] == 0.06
    assert [pair["gap"] for pair in check["pairs"]] == [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
    assert "n_prompts" not in check
    # Never above 1, and a pair that could not be compared leaves the check missing.
    rows[ks.negative_controls[0]]["p_value"] = 0.4
    for index in ks.negative_controls[1:]:
        rows[index]["p_value"] = 0.9
    assert endpoints._replicate_check(data, endpoint, plan, ks, rows)["p_value"] == 1.0
    rows[ks.negative_controls[2]] = {"available": False, "reason": "no residuals"}
    missing = endpoints._replicate_check(data, endpoint, plan, ks, rows)
    assert missing["available"] is False and "could not be compared" in missing["reason"]


def test_the_told_actual_effects_that_compare_the_sources_are_tested_by_relabelling() -> None:
    rng = np.random.default_rng(6)
    arms = (*QUANTUM[:2], *CONTROLS)
    by_arm = _draws(rng, arms, prompts=10, epochs=2)
    rows = {arm: _probe_rows(arm, values) for arm, values in by_arm.items()}
    settings: dict[str, Any] = {"n_permutations": 2000, "seed": 42, "ci": 0.95}
    flipped = decompose(rows, "judge_score", QUANTUM[:2], CONTROLS, **settings)
    relabelled = decompose(
        rows, "judge_score", QUANTUM[:2], CONTROLS, label_permutation=True, **settings
    )
    for effect in ("actual_source_main_effect", "told_by_actual_interaction"):
        assert relabelled[effect]["available"]
        assert relabelled[effect]["effect"] == pytest.approx(flipped[effect]["effect"])
        assert relabelled[effect]["labellings_per_prompt"] == 10
        assert "labellings_per_prompt" not in flipped[effect]
        assert "arm labels permuted within a prompt" in relabelled[effect]["comparison"]
    # The told effects compare told cells within an arm: the same test either way.
    assert relabelled["told_source_priming"] == flipped["told_source_priming"]


# ── the tables that set replies aside (audit R-14) ───────────────────────────


@pytest.mark.parametrize(
    "table_name",
    [freeze_report.FREEZE_SENSITIVITY_TABLE, fallback_report.FALLBACK_SENSITIVITY_TABLE],
)
def test_a_table_that_sets_replies_aside_leaves_out_an_outcome_over_several_replies(
    tmp_path: Path, table_name: str
) -> None:
    study1 = json.loads((FIXTURES / "study1.json").read_text(encoding="utf-8"))
    plan = _plan(study1)
    assert plan.comparison_version is None
    endpoint = next(e for e in plan.endpoints if e.endpoint == "ks100_pass_rate")
    assert endpoint.role == "primary"
    arms = sorted({arm for c in plan.contrasts for arm in (*c.a, *c.b)})
    rng = np.random.default_rng(0)
    # One value for each prompt, on the row of the group's first reply.
    scores = {
        "unpredictabench": {
            arm: [
                {
                    "sample_ref": f"{arm}/unpredictabench/p{prompt:03d}/0",
                    "ks100_pass_rate": float(rng.random() < 0.6),
                }
                for prompt in range(30)
            ]
            for arm in arms
        }
    }
    frozen = {f"{arms[0]}/unpredictabench/p000/0", f"{arms[0]}/unpredictabench/p004/37"}

    def table(group_fields: dict[str, frozenset[str]]) -> dict[str, Any]:
        data = AnalysisData(
            run_dir=tmp_path,
            tier0_source=None,
            scores=scores,
            tier0={},
            questionnaires=[],
            group_fields=group_fields,
        )
        result = endpoints._without(data, plan, frozen, table_name)
        assert (result["endpoint"], result["n_set_aside"]) == (table_name, 2)
        return result

    name = "unpredictabench--ks100_pass_rate"
    left_out = table({"unpredictabench": frozenset({"ks100_pass_rate"})})
    assert left_out["group_outcomes_left_out"] == [name]
    entry = next(e for e in left_out["endpoints"] if e["name"] == name)
    assert entry["comparisons"]
    assert all(
        (row["available"], row["reason"]) == (False, endpoints.GROUP_VALUE_REASON)
        for row in entry["comparisons"]
    )
    # The same value stored per reply is recomputed without the frozen replies.
    per_reply = table({})
    assert per_reply["group_outcomes_left_out"] == []
    entry = next(e for e in per_reply["endpoints"] if e["name"] == name)
    assert any(row["available"] for row in entry["comparisons"])


def test_the_load_remembers_which_values_the_group_phase_stored(tmp_path: Path) -> None:
    card_dir = tmp_path / "arms" / "arm_a" / "cards" / "unpredictabench"
    (card_dir / "scores").mkdir(parents=True)
    ref = "arm_a/unpredictabench/p000/0"
    (card_dir / "generations.jsonl").write_text(
        json.dumps({"sample_ref": ref, "finish_reason": "stop"}) + "\n", encoding="utf-8"
    )
    (card_dir / "scores" / "thin.jsonl").write_text(
        json.dumps({"sample_ref": ref, "answer_length": 12}) + "\n", encoding="utf-8"
    )
    (card_dir / "scores" / "group.jsonl").write_text(
        json.dumps({"sample_ref": ref, "group_incomplete": None, "ks100_pass_rate": 1.0}) + "\n",
        encoding="utf-8",
    )
    data = load_data(tmp_path)
    assert data.group_fields == {"unpredictabench": frozenset({"ks100_pass_rate"})}
    assert data.scores["unpredictabench"]["arm_a"][0]["answer_length"] == 12


# ── the late wave in the time report ─────────────────────────────────────────

PLAN_HASH = "c" * 64
CONFIG_HASH = "d" * 64
START = datetime(2026, 12, 13, 9, 0, tzinfo=UTC)


def _scheduled_run(root: Path, *, held_back: bool) -> Path:
    """A run of three quantum arms and three controls, sent in waves.

    ``held_back`` says whether the control of a late wave started with the
    quantum arm of its wave (as the runner sends it) or with the first wave.
    """
    arms = [
        {"id": arm, "source": "qrng" if arm in QUANTUM else "prng_uniform"}
        for arm in (*QUANTUM, *CONTROLS)
    ]
    study = root / "studies" / "s_1"
    run_dir = study / "runs" / "run_1"
    run_dir.mkdir(parents=True)
    (study / "study.json").write_text(json.dumps({"config": {"arms": arms}}), encoding="utf-8")
    (study / "prereg.md").write_text(f"- **plan_hash:** {PLAN_HASH}\n", encoding="utf-8")
    (run_dir / "run.json").write_text(
        json.dumps({"schedule_version": 1, "config_hash": CONFIG_HASH, "sittings": []}),
        encoding="utf-8",
    )
    key = schedule.schedule_key(CONFIG_HASH, PLAN_HASH)
    rows: dict[str, list[dict[str, Any]]] = {arm["id"]: [] for arm in arms}
    for prompt in range(60):
        sid = schedule.set_id(f"p{prompt}", 0)
        order = schedule.order_arms(key, CARD, sid, rows)
        late = schedule.late_arms(order, set(QUANTUM))
        begin = START + timedelta(minutes=prompt)
        for arm in order:
            waited = arm in late and (arm in QUANTUM or held_back)
            started = begin + timedelta(seconds=20 if waited else 0)
            rows[arm].append(
                {
                    "sample_ref": f"{arm}/{CARD}/p{prompt}/0",
                    "arm_id": arm,
                    "card_id": CARD,
                    "prompt_id": f"p{prompt}",
                    "epoch": 0,
                    "finish_reason": "stop",
                    "timing": {
                        "started": started.isoformat(),
                        "finished": (started + timedelta(seconds=25)).isoformat(),
                    },
                    **({"card_wait_ms": 20_000} if waited else {}),
                }
            )
    for arm, arm_rows in rows.items():
        path = run_dir / "arms" / arm / "cards" / CARD / "generations.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in arm_rows), encoding="utf-8")
    return run_dir


def test_the_time_report_shows_the_late_wave_on_both_sides(tmp_path: Path) -> None:
    report = schedule_report.build(_scheduled_run(tmp_path, held_back=True))
    assert report is not None
    late = report["late"]
    assert late["available"]
    by_side = {row["side"]: row for row in late["by_side"]}
    for side in ("quantum", "control"):
        row = by_side[side]
        # One arm in three of each source is in the late wave of every set.
        assert (row["n_arms"], row["n_replies"], row["n_late"]) == (3, 180, 60)
        assert row["share_late"] == pytest.approx(1 / 3, abs=0.001)
        assert row["late_start_after_first"] == {"median_s": 20.0, "p90_s": 20.0, "max_s": 20.0}
        assert row["start_after_first"]["median_s"] == 0.0
        assert row["start_after_first"]["max_s"] == 20.0
    # Which arm is late differs from set to set: every arm is late in some sets, none in all.
    assert sorted(row["arm_id"] for row in late["by_arm"]) == sorted((*QUANTUM, *CONTROLS))
    assert all(0 < row["n_late"] < row["n_replies"] == 60 for row in late["by_arm"])
    assert sum(row["n_late"] for row in late["by_arm"]) == 120
    # The wait a reply's row records, per arm.
    waits = {row["arm_id"]: row for row in report["card_waits"]}
    assert set(waits) == {*QUANTUM, *CONTROLS}
    assert all(row["wait"]["median_s"] == 20.0 for row in waits.values())
    assert sum(row["n_waited"] for row in waits.values()) == 120


def test_the_time_report_shows_a_run_that_did_not_hold_the_controls_back(tmp_path: Path) -> None:
    """The shares are equal by construction; the measured times are what proves the balance."""
    report = schedule_report.build(_scheduled_run(tmp_path, held_back=False))
    assert report is not None
    by_side = {row["side"]: row for row in report["late"]["by_side"]}
    assert by_side["quantum"]["share_late"] == by_side["control"]["share_late"]
    assert by_side["quantum"]["late_start_after_first"]["median_s"] == 20.0
    # A control of the late wave that started with the first wave shows as not late in time.
    assert by_side["control"]["late_start_after_first"]["median_s"] == 0.0
    assert {row["arm_id"] for row in report["card_waits"]} == set(QUANTUM)


def test_the_time_report_names_what_it_could_not_read(tmp_path: Path) -> None:
    run_dir = _scheduled_run(tmp_path, held_back=True)
    (run_dir.parent.parent / "study.json").unlink()
    report = schedule_report.build(run_dir)
    assert report is not None and report["by_arm"]
    assert report["late"] == {
        "available": False,
        "reason": "the frozen study or its registered hashes could not be read",
    }
    # The plan under analysis names the schedule where the document states no plan hash.
    run_dir = _scheduled_run(tmp_path / "other", held_back=True)
    (run_dir.parent.parent / "prereg.md").write_text("# no hash here\n", encoding="utf-8")
    assert schedule_report.build(run_dir)["late"]["available"] is False  # type: ignore[index]
    with_plan = schedule_report.build(run_dir, PLAN_HASH)
    assert with_plan is not None and with_plan["late"]["available"]
    assert {row["share_late"] for row in with_plan["late"]["by_side"]} == {0.333}
