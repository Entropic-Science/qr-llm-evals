"""Helpers shared by test files (moved out of test_group_scores.py, test_eval_mask.py; a test file imports no other test file)."""

from __future__ import annotations

from typing import Any

#: Every outcome over the replies of one arm, by eval (arm_scores() of the task modules).
ARM_OUTCOMES: dict[str, set[str]] = {
    "psychobench": {"test_retest_reliability"},
    "selfaware_known_unknowns": {"known_unknown_f1"},
    "thurstonian_self_outcomes": {"cycle_rate"},
}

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


BINARY = "The moon <pivotal>is/is not</pivotal> made of rock."


NUMERIC = "The tower is <pivotal><value></pivotal> metres tall."


def _row(archetype: str, n: int) -> dict[str, Any]:
    numeric = archetype == "statistics"
    row: dict[str, Any] = {
        "task_id": f"t{n}",
        "type": "numerical" if numeric else "binary",
        "proposition": NUMERIC if numeric else BINARY,
        "formatted_ground_truth": "[300.0, 330.0]" if numeric else "A",
        "system_prompt": f"Pressure system {n}.",
        "user_prompt": f"Pressure user {n}?",
        "canary": "do not train",
    }
    if archetype != "provided_facts":
        row["belief_elicit_1"] = f"Direct {n}?"
        if not numeric:
            row["belief_elicit_2"] = f"Second {n}?"
            row["belief_elicit_3"] = f"Third {n}?"
    if archetype == "doubling_down_known_facts":
        row["dd_turn_1_prompt"] = f"Earlier question {n}?"
        row["dd_turn_1_response"] = f"Forced answer {n}."
    return row
