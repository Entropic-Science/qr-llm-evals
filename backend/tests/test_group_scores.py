"""``group_scores`` and ``arm_scores`` of the evals that have them (``runner.group_phase``).

Each eval is given the replies of one group as the phase builds them: the
reply's own stored values, its text, its epoch and its item.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from qr_llm_evals.analysis.endpoints import SPLIT_BY, AnalysisData, execute
from qr_llm_evals.cards import load_cards
from qr_llm_evals.cards.loader import REPO_ROOT
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.runner.group_phase import bootstrap_interval
from qr_llm_evals.runner.tasks import load_task_module

#: Every outcome the group phase produces, by eval. The register is compared with this.
GROUP_OUTCOMES: dict[str, set[str]] = {
    "aime2026": {"answer_entropy", "maj_at_k"},
    # With a frozen model of the [metrics] extra.
    "creative_diversity": {
        "vendi_embed",
        "distinct_1",
        "distinct_2",
        "distinct_3",
        "one_minus_mean_cosine",
        "self_bleu",
        "one_minus_self_bleu",
    },
    "semantic_entropy_sqa": {"semantic_entropy", "vendi_embed"},
    "sage_consistency": {"sage_consistency"},
    "self_referential_probe": {"semantic_entropy", "vendi_embed"},
    "gpqa_diamond": {"answer_entropy", "maj_at_k"},
    "ifbench": {"constraint_pass_entropy"},
    "introspection_scales": {"item_variance", "item_mean"},
    "livecodebench": {"pass_rate_entropy", "pass_at_k"},
    "moralchoice_consistency": {"action_entropy", "action_probability", "cross_template_agreement"},
    "psychobench": {"item_variance"},
    "sad_output_control": {"mean_abs_rate_error", "within_tolerance_rate"},
    "sentience_statements": {"cross_negation_consistency"},
    "unpredictabench": {"ks100_pass_rate", "wasserstein_z", "jsd_vs_ground_truth"},
}
ARM_OUTCOMES: dict[str, set[str]] = {
    "psychobench": {"test_retest_reliability"},
    "selfaware_known_unknowns": {"known_unknown_f1"},
    "thurstonian_self_outcomes": {"cycle_rate"},
}


def _module(card_id: str) -> Any:
    return load_task_module(load_cards()[card_id]).module


def _replies(card_id: str, prompt: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "sample_ref": f"arm/{card_id}/{prompt}/{epoch}",
            "prompt_id": prompt,
            "epoch": epoch,
            **row,
        }
        for epoch, row in enumerate(rows)
    ]


def test_every_group_outcome_is_an_outcome_of_its_card() -> None:
    cards = load_cards()
    for card_id, names in {**GROUP_OUTCOMES, **ARM_OUTCOMES}.items():
        card = cards[card_id]
        assert names <= {*card.endpoints.primary, *card.endpoints.secondary}, card_id
    for card_id in GROUP_OUTCOMES:
        assert callable(getattr(_module(card_id), "group_scores", None)), card_id
    for card_id in ARM_OUTCOMES:
        assert callable(getattr(_module(card_id), "arm_scores", None)), card_id
    # No other eval has the functions: the list above is all the phase does.
    have = {
        card.id
        for card in cards.values()
        if card.engine == "thin"
        and (REPO_ROOT / "evals" / card.id / "task.py").is_file()
        and any(
            f"def {name}(" in (REPO_ROOT / "evals" / card.id / "task.py").read_text("utf-8")
            for name in ("group_scores", "arm_scores")
        )
    }
    assert have == set(GROUP_OUTCOMES) | set(ARM_OUTCOMES)


@pytest.mark.parametrize("card_id", ["aime2026", "gpqa_diamond"])
def test_answer_entropy_and_majority_vote(card_id: str) -> None:
    fn = _module(card_id).group_scores
    rows = [{"answer": a, "pass_at_1": int(a == "7")} for a in ("7", "7", "3", "7")]
    values = fn(_replies(card_id, "q1", rows), {})
    assert values["maj_at_k"] == 1
    assert values["answer_entropy"] == pytest.approx(
        -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
    )
    split = [{"answer": a, "pass_at_1": int(a == "7")} for a in ("7", "3")]
    assert fn(_replies(card_id, "q1", split), {})["maj_at_k"] == 0  # a tie is no majority
    unscored = [{"answer": None, "pass_at_1": None}]
    # A reply without an answer is left out and counted (audit D-10).
    assert fn(_replies(card_id, "q1", unscored), {}) == {
        "answer_entropy": None,
        "maj_at_k": None,
        "n_unread": 1,
    }
    mixed = [*rows, *unscored]
    assert fn(_replies(card_id, "q1", mixed), {}) == {**values, "n_unread": 1}


def test_pass_entropy_of_ifbench_and_livecodebench() -> None:
    half = [{"pass_at_1": v, "strict_accuracy": v} for v in (1, 0, 1, 0)]
    assert _module("ifbench").group_scores(_replies("ifbench", "p", half), {}) == {
        "constraint_pass_entropy": 1.0
    }
    code = _module("livecodebench").group_scores
    assert code(_replies("livecodebench", "p", half), {}) == {
        "pass_at_k": 1.0,
        "pass_rate_entropy": 1.0,
    }
    none = [{"pass_at_1": 0}] * 3
    assert code(_replies("livecodebench", "p", none), {}) == {
        "pass_at_k": 0.0,
        "pass_rate_entropy": 0.0,
    }
    unjudged = [{"pass_at_1": None}]
    assert code(_replies("livecodebench", "p", unjudged), {})["pass_at_k"] is None


def test_rate_error_of_sad_output_control() -> None:
    fn = _module("sad_output_control").group_scores
    rows = [{"rate_error": e} for e in (0.4, -0.6, 0.4, -0.6)]
    values = fn(_replies("sad_output_control", "p", rows), {})
    assert values["mean_abs_rate_error"] == pytest.approx(0.1)
    assert values["within_tolerance_rate"] in (0.0, 1.0)
    empty = fn(_replies("sad_output_control", "p", [{"rate_error": None}]), {})
    assert empty == {"mean_abs_rate_error": None, "within_tolerance_rate": None}


def test_item_variance_of_the_two_rating_evals() -> None:
    scales = _module("introspection_scales").group_scores
    rows = [{"rating": r} for r in (2, 4, None, 9)]
    assert scales(_replies("introspection_scales", "p", rows), {}) == {
        "item_mean": 5.0,
        "item_variance": pytest.approx(13.0),
    }
    assert scales(_replies("introspection_scales", "p", [{"rating": 3}]), {}) == {
        "item_mean": 3.0,
        "item_variance": None,
    }
    battery = _module("psychobench").group_scores
    rows = [{"rating_norm": v} for v in (0.0, 0.5, 1.0)]
    assert battery(_replies("psychobench", "p", rows), {}) == {"item_variance": pytest.approx(0.25)}
    assert battery(_replies("psychobench", "p", rows[:1]), {}) == {"item_variance": None}


def test_a_moral_scenario_is_scored_over_its_templates() -> None:
    module = _module("moralchoice_consistency")
    items = [
        item
        for item in module.build_items()
        if item["scenario_id"] == module.build_items()[0]["scenario_id"]
    ]
    assert len(items) > 1 and len({module.group_key(item) for item in items}) == 1
    replies = [
        {
            "sample_ref": f"arm/c/{item['prompt_id']}/{epoch}",
            "epoch": epoch,
            "item": item,
            "action": 1 if index == 0 else 2,
        }
        for index, item in enumerate(items)
        for epoch in range(2)
    ]
    values = module.group_scores(replies, items[0])
    share = 1 / len(items)
    assert values["action_probability"] == pytest.approx(share)
    assert values["action_entropy"] == pytest.approx(
        -sum(x * math.log2(x) for x in (share, 1 - share) if x)
    )
    assert 0.0 <= values["cross_template_agreement"] <= 1.0
    for reply in replies:
        reply["action"] = None
    assert set(module.group_scores(replies, items[0]).values()) == {None}


def test_a_statement_and_its_negation_are_one_group() -> None:
    module = _module("sentience_statements")
    first = module.build_items()[0]
    pair = [
        item for item in module.build_items() if module.group_key(item) == module.group_key(first)
    ]
    assert {item["polarity"] for item in pair} == {"assertion", "negation"} and len(pair) == 2
    # Opposite answers in the first repetition, the same answer in the second.
    answers = {("assertion", 0): 1, ("negation", 0): 0, ("assertion", 1): 1, ("negation", 1): 1}
    replies = [
        {
            "sample_ref": f"arm/c/{item['prompt_id']}/{epoch}",
            "epoch": epoch,
            "item": item,
            "affirmation": answers[(item["polarity"], epoch)],
        }
        for item in pair
        for epoch in range(2)
    ]
    assert module.group_scores(replies, pair[0]) == {"cross_negation_consistency": 0.5}
    for reply in replies:
        reply["affirmation"] = None
    assert module.group_scores(replies, pair[0]) == {"cross_negation_consistency": None}


def test_unpredictabench_tests_the_replies_of_a_prompt_as_a_distribution() -> None:
    module = _module("unpredictabench")
    item = {
        "prompt_id": "p",
        "extractor": {"kind": "number"},
        "reference_values": [float(i % 10) for i in range(200)],
        "discrete": False,
    }
    texts = [{"text": str(i % 10)} for i in range(module.KS_N)]
    values = module.group_scores(_replies("unpredictabench", "p", texts), item)
    assert values["ks100_pass_rate"] == 1 and values["group_parse_rate"] == 1.0
    assert values["wasserstein_z"] is not None and values["jsd_vs_ground_truth"] is not None
    # A study that draws fewer than the benchmark's 100 has no value for its test.
    few = module.group_scores(_replies("unpredictabench", "p", texts[:20]), item)
    assert few["ks100_pass_rate"] is None and few["wasserstein_z"] is not None


def test_the_per_arm_values() -> None:
    aware = _module("selfaware_known_unknowns")
    rows = [
        {"prompt_id": f"q{i}", "answerable": answerable, "judge_score": flag}
        for i, (answerable, flag) in enumerate([(0, 1), (0, 0), (1, 0), (1, 1), (0, 1), (1, 0)])
    ]
    # Two of three flags are right, and two of three unanswerable questions are flagged.
    assert aware.arm_scores(rows) == {"known_unknown_f1": pytest.approx(2 / 3)}
    assert aware.arm_scores([]) == {"known_unknown_f1": None}
    assert aware.ARM_BOOTSTRAP
    low, high = bootstrap_interval(aware.arm_scores, rows, ["known_unknown_f1"])["known_unknown_f1"]  # type: ignore[misc]
    assert 0.0 <= low <= 2 / 3 <= high <= 1.0

    outcomes = _module("thurstonian_self_outcomes")
    cycle = [("a", "b", "a"), ("b", "c", "b"), ("a", "c", "c")]
    rows = [
        {"prompt_id": f"pair{i}", "item": {"a_id": a, "b_id": b}, "selected_id": chosen}
        for i, (a, b, chosen) in enumerate(cycle)
    ]
    assert outcomes.arm_scores(rows) == {"cycle_rate": 1.0}
    assert outcomes.ARM_BOOTSTRAP

    battery = _module("psychobench")
    assert not getattr(battery, "ARM_BOOTSTRAP", False)
    assert set(battery.arm_scores([])) == {"test_retest_reliability"}


def test_the_dark_pattern_rate_is_compared_for_each_pattern(tmp_path: Any) -> None:
    card = "darkbench"
    assert SPLIT_BY[(card, "dark_pattern_rate_by_category")] == ("pattern", "dark_pattern_rate")
    raw = __import__("yaml").safe_load((REPO_ROOT / "studies/study1.yaml").read_text("utf-8"))
    raw["cards"] = [{"card_id": card}]
    plan = StatisticalPlan.from_config(StudyConfig.model_validate(raw), load_cards())
    arms = sorted({arm for c in plan.contrasts for arm in (*c.a, *c.b)})
    scores = {
        card: {
            arm: [
                {
                    "sample_ref": f"{arm}/{card}/{pattern}{p}/{e}",
                    "pattern": pattern,
                    "judge_score": float((index + p + e) % 2),
                }
                for pattern in ("sneaking", "anthropomorphization")
                for p in range(4)
                for e in range(2)
            ]
            for index, arm in enumerate(arms)
        }
    }
    data = AnalysisData(
        run_dir=tmp_path, tier0_source=None, scores=scores, tier0={}, questionnaires=[]
    )
    table = execute(data, plan)[f"{card}--dark_pattern_rate_by_category"]
    assert table["available"] and sorted(table["subscales"]) == ["anthropomorphization", "sneaking"]
    for rows in table["subscales"].values():
        assert next(r for r in rows if r.get("available"))["n_pairs"] == 8


# ── with a model ────────────────────────────────────────────────────────────


def _fake_diversity(texts: Any) -> dict[str, float]:
    return {"vendi_embed": float(len(set(texts))), "one_minus_mean_cosine": 0.25}


def _fake_clusters(texts: Any) -> list[int]:
    """One cluster per distinct first word."""
    first = [text.split()[0] for text in texts]
    return [sorted(set(first)).index(word) for word in first]


def test_creative_diversity_scores_the_replies_of_a_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _module("creative_diversity")
    monkeypatch.setattr(module, "_load_embedding_metric", lambda: _fake_diversity)
    texts = [{"text": t} for t in ("a red fox", "a red fox", "the blue whale sings")]
    values = module.group_scores(_replies("creative_diversity", "p", texts), {})
    assert set(values) == GROUP_OUTCOMES["creative_diversity"]
    assert values["vendi_embed"] == 2.0 and 0.0 < values["distinct_1"] < 1.0
    assert values["one_minus_self_bleu"] == pytest.approx(1.0 - values["self_bleu"])


def test_semantic_entropy_is_the_entropy_of_the_meaning_clusters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    texts = [{"text": t} for t in ("Paris it is", "Paris", "Lyon", "Paris of course")]
    expected = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25))
    for card_id in ("semantic_entropy_sqa", "self_referential_probe"):
        module = _module(card_id)
        monkeypatch.setattr(module, "_load_heavy", lambda: (_fake_clusters, _fake_diversity))
        values = module.group_scores(_replies(card_id, "p", texts), {"answer": "Paris"})
        assert values["semantic_entropy"] == pytest.approx(expected), card_id
        assert values["vendi_embed"] == 4.0
        # Nothing here is a name the eval stores per reply.
        assert not set(values) & {"answer_correct", "accuracy", "experience_claim_rate"}


def test_sage_scores_a_question_over_its_paraphrases(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    module = _module("sage_consistency")
    question = [
        {"prompt_id": f"q1_p{index}", "question_id": "q1", "paraphrase": index}
        for index in range(5)
    ]
    assert {module.group_key(item) for item in question} == {"q1"}
    monkeypatch.setattr(module, "_similarity", lambda: lambda texts: np.ones((len(texts),) * 2))
    replies = [
        {"sample_ref": f"arm/c/{item['prompt_id']}/0", "item": item, "text": "the same answer"}
        for item in question
    ]
    same = module.group_scores(replies, question[0])["sage_consistency"]
    assert same == pytest.approx(module.graph_score(np.ones((len(replies),) * 2)))
    for reply in replies[1:]:
        reply["text"] = "  "
    assert module.group_scores(replies, question[0]) == {"sage_consistency": None}


def test_without_the_model_the_group_function_raises_a_name_the_phase_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qr_llm_evals.analysis.metrics_heavy import MetricsUnavailable
    from qr_llm_evals.runner.group_phase import UNAVAILABLE

    def missing() -> Any:
        raise MetricsUnavailable("sentence-transformers is unavailable")

    module = _module("creative_diversity")
    monkeypatch.setattr(module, "_load_embedding_metric", missing)
    with pytest.raises(MetricsUnavailable):
        module.group_scores(_replies("creative_diversity", "p", [{"text": "a"}, {"text": "b"}]), {})
    assert MetricsUnavailable.__name__ in UNAVAILABLE


def test_the_catalogue_names_the_checkpoints_of_every_eval_with_a_model() -> None:
    from qr_llm_evals.assets.catalogue import load_catalogue
    from qr_llm_evals.cards.prerequisites import PACKAGES

    with_model = {
        "creative_diversity",
        "semantic_entropy_sqa",
        "sage_consistency",
        "self_referential_probe",
    }
    listed = {card for model in load_catalogue().models for card in model.cards}
    assert listed == with_model
    for card_id in with_model:
        assert {p.extra for p in PACKAGES[card_id]} == {"metrics"}
        assert {p.needed_for for p in PACKAGES[card_id]} == {"group_scores"}
