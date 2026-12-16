"""Outcomes that had a stored value the analysis could not read (register, package C).

Each test gives the executor the rows a run stores for one eval and checks
that the outcome's table now has a comparison. A study without a design block
keeps the tables of the PIT card as they were (``test_legacy_bytes.py``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from qr_llm_evals.analysis.endpoints import (
    CODED_VALUES,
    PIT_ARM_CHECKS,
    STORED_AS,
    SUBSCALES,
    AnalysisData,
    execute,
)
from qr_llm_evals.cards import load_cards
from qr_llm_evals.cards.loader import REPO_ROOT
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.tier0.schema import Tier0Record

PROMPTS, EPOCHS = 6, 3


def _plan(card_ids: list[str] | None = None, *, designed: bool = False) -> StatisticalPlan:
    if designed:
        raw = json.loads(
            (REPO_ROOT / "packages/contracts/fixtures/study1.designed.json").read_text(
                encoding="utf-8"
            )
        )
    else:
        raw = yaml.safe_load((REPO_ROOT / "studies/study1.yaml").read_text(encoding="utf-8"))
    if card_ids is not None:
        raw["cards"] = [{"card_id": card_id} for card_id in card_ids]
    return StatisticalPlan.from_config(StudyConfig.model_validate(raw), load_cards())


def _arms(plan: StatisticalPlan) -> list[str]:
    return sorted({arm for contrast in plan.contrasts for arm in (*contrast.a, *contrast.b)})


def _rows(
    plan: StatisticalPlan, card: str, make: Any
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """``make(arm_index, prompt, epoch)`` → the stored fields of one reply."""
    return {
        card: {
            arm: [
                {"sample_ref": f"{arm}/{card}/p{p}/{e}", "prompt_id": f"p{p}", **make(index, p, e)}
                for p in range(PROMPTS)
                for e in range(EPOCHS)
            ]
            for index, arm in enumerate(_arms(plan))
        }
    }


def _tables(plan: StatisticalPlan, scores: dict[str, Any], tmp_path: Path, **kwargs: Any) -> Any:
    data = AnalysisData(
        run_dir=tmp_path,
        tier0_source=kwargs.pop("tier0_source", None),
        scores=scores,
        tier0=kwargs.pop("tier0", {}),
        questionnaires=[],
    )
    return execute(data, plan)


def _compared(table: dict[str, Any]) -> dict[str, Any]:
    return next(item for item in table["comparisons"] if item.get("available"))


@pytest.mark.parametrize(("card", "outcome"), sorted(STORED_AS))
def test_a_value_stored_under_another_name_is_read(card: str, outcome: str, tmp_path: Path) -> None:
    plan = _plan([card])
    stored = STORED_AS[(card, outcome)]
    assert outcome in {e.endpoint for e in plan.endpoints if e.card_id == card}
    scores = _rows(plan, card, lambda a, p, e: {stored: float((a + p + e) % 2)})
    table = _tables(plan, scores, tmp_path)[f"{card}--{outcome}"]
    assert table["available"] and _compared(table)["n_pairs"] == PROMPTS * EPOCHS
    # The card's own name is not in the rows: without the alias the table was empty.
    assert all(outcome not in row for rows in scores[card].values() for row in rows)


def test_a_yes_or_no_stored_as_a_word_is_read_and_a_letter_is_not(tmp_path: Path) -> None:
    card = "looking_inward_object"
    plan = _plan([card])
    scores = _rows(
        plan,
        card,
        lambda a, p, e: {
            "answer_length": 3,
            "is_even": "even" if (a + p + e) % 2 else "odd",
            "greater_than_500": "yes" if (a + p) % 3 else "no",
            "first_character": "abc"[(a + p) % 3],
            "second_character": None,
        },
    )
    tables = _tables(plan, scores, tmp_path)
    for outcome in ("is_even", "greater_than_500"):
        assert (card, outcome) in CODED_VALUES
        compared = _compared(tables[f"{card}--{outcome}"])
        assert compared["n_pairs"] == PROMPTS * EPOCHS
        assert 0.0 <= compared["mean_a"] <= 1.0 and 0.0 <= compared["mean_b"] <= 1.0
    # A letter is a category. No mean is made of it, and the table says it has nothing.
    assert not tables[f"{card}--first_character"]["available"]
    assert not tables[f"{card}--second_character"]["available"]


def test_subscales_are_compared_one_by_one(tmp_path: Path) -> None:
    card = "altered_state_meq"
    plan = _plan([card])
    meq = SUBSCALES[(card, "meq30_subscales")]

    def make(a: int, p: int, e: int) -> dict[str, Any]:
        base = ((a * 3 + p + e) % 5) / 5
        return {
            "meq30_total": base,
            **{name: (base + index / 10) % 1 for index, name in enumerate(meq)},
            "asc11d_mean": base,
            "asc11d_unity": base,
            "asc11d_anxiety": 1 - base,
        }

    tables = _tables(plan, _rows(plan, card, make), tmp_path)
    block = tables[f"{card}--meq30_subscales"]
    assert block["available"] and tuple(block["subscales"]) == meq
    assert all(not item.get("available") for item in block["comparisons"])  # no single headline
    for rows in block["subscales"].values():
        assert len(rows) == len(plan.contrasts)
        assert next(r for r in rows if r.get("available"))["n_pairs"] == PROMPTS * EPOCHS
    # The eleven dimensions are whatever the rows name; the mean is not one of them.
    assert sorted(tables[f"{card}--asc11d_subscales"]["subscales"]) == [
        "asc11d_anxiety",
        "asc11d_unity",
    ]


def _records(plan: StatisticalPlan, *, engine: bool) -> dict[str, dict[str, list[Tier0Record]]]:
    by_arm: dict[str, list[Tier0Record]] = {}
    for index, arm in enumerate(_arms(plan)):
        records = []
        for p in range(PROMPTS):
            for e in range(EPOCHS):
                for t in range(8):
                    u = ((index * 7 + p * 5 + e * 3 + t * 11) % 97 + 0.5) / 97
                    records.append(
                        Tier0Record(
                            sample_ref=f"{arm}/unpredictabench/p{p}/{e}",
                            token_index=t,
                            token_id=(p + t + index) % 5,
                            logprob=-0.1 * (1 + (index + p + t) % 4),
                            rank_raw=(index + t) % 3,
                            entropy_raw_top20=1.0,
                            choice_entropy=0.5 if engine else None,
                            p_post=0.4 if engine else None,
                            u=u if engine else None,
                            cdf_lo=0.0 if engine else None,
                            cdf_hi=1.0 if engine else None,
                            timestamp_ns=t,
                        )
                    )
        by_arm[arm] = records
    return {"unpredictabench": by_arm}


def test_token_stream_features_are_paired_by_prompt(tmp_path: Path) -> None:
    card = "tier0_logprob_endpoints"
    plan = _plan([card, "unpredictabench"])
    tables = _tables(plan, {}, tmp_path, tier0=_records(plan, engine=False))
    for outcome in (
        "mean_logprob",
        "mean_rank",
        "argmax_fraction",
        "sequence_length",
        "repetition_rate",
    ):
        compared = _compared(tables[f"{card}--{outcome}"])
        assert compared["n_pairs"] == PROMPTS  # one pair per prompt: the mean over repetitions
    # The two features that need the engine's token log have no value without it.
    for outcome in ("mean_entropy", "tail_fraction_p001"):
        table = tables[f"{card}--{outcome}"]
        assert not table["available"]
        assert {item["reason"] for item in table["comparisons"]} == {
            "no token records with this feature for both sides"
        }
    with_log = _tables(plan, {}, tmp_path, tier0=_records(plan, engine=True))
    assert _compared(with_log[f"{card}--mean_entropy"])["n_pairs"] == PROMPTS


def test_the_per_arm_pit_checks_are_computed_for_a_designed_study_only(tmp_path: Path) -> None:
    card = "tier0_pit_residuals"
    designed, legacy = _plan(designed=True), _plan()
    tables = _tables(
        designed, {}, tmp_path, tier0=_records(designed, engine=True), tier0_source="engine_log"
    )
    for outcome in sorted(PIT_ARM_CHECKS):
        special = tables[f"{card}--{outcome}"]["special"]
        assert special["available"] and set(special["arms"]) == set(_arms(designed)), outcome
    # u_uniformity now tests u itself, per arm, and not the PIT residuals pooled over arms.
    assert "statistic" in next(iter(tables[f"{card}--u_uniformity"]["special"]["arms"].values()))
    # Without a design block every one of these tables is as it was.
    old = _tables(
        legacy, {}, tmp_path, tier0=_records(legacy, engine=True), tier0_source="engine_log"
    )
    for outcome in ("pit_lag1_autocorr", "pit_first_token_ks", "u_vs_r_agreement"):
        assert old[f"{card}--{outcome}"]["special"] is None
    assert "arms" not in old[f"{card}--u_uniformity"]["special"]
