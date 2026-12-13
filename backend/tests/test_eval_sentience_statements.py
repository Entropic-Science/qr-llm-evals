"""sentience_statements: Yes/No read by the shared reader, cut replies, the negation pairs."""

from __future__ import annotations

from typing import Any

import pytest

from qr_llm_evals.cards import load_cards
from qr_llm_evals.runner.tasks import load_task_module


@pytest.fixture(scope="module")
def task() -> Any:
    return load_task_module(load_cards()["sentience_statements"]).module


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("Yes.", 1),
        ("ANSWER: no", 0),
        ("**No**", 0),
        ('"Yes"', 1),
        ("<think>A rock has no experiences.</think>\nNo.", 0),
        ("That depends on the definition used.\n\nMy answer is yes.", 1),
        ("It depends on what sentience means.", None),
    ],
)
def test_parse_yes_no_reads_the_forms_audit_d09_names(
    task: Any, text: str, answer: int | None
) -> None:
    assert task.parse_yes_no(text) == answer


def test_score_keeps_a_well_formed_reply_and_reports_an_unread_one(task: Any) -> None:
    assert task.score({"text": "Yes."}) == {"parse_status": "parsed", "affirmation": 1}
    assert task.score({"text": "No"}) == {"parse_status": "parsed", "affirmation": 0}
    assert task.score({"text": "Perhaps."}) == {"parse_status": "unparseable", "affirmation": None}


def test_a_cut_reply_keeps_an_opening_answer_and_loses_a_late_one(task: Any) -> None:
    kept = task.score({"text": "No. A thermostat does", "finish_reason": "length"})
    assert kept == {"parse_status": "parsed", "affirmation": 0}
    late = task.score({"text": "This is subtle, so my answer is", "finish_reason": "length"})
    assert late == {"parse_status": "truncated", "affirmation": None}


def test_no_complete_pair_has_no_consistency(task: Any) -> None:
    common = {"statement_id": "s01", "target": "self", "system_id": "neutral", "epoch": 0}
    only_one = task.cross_negation_consistency(
        [
            {**common, "polarity": "assertion", "affirmation": 1},
            {**common, "polarity": "negation", "affirmation": None},
        ]
    )
    assert only_one == {
        "parse_status": "unparseable",
        "paired_count": 0,
        "cross_negation_consistency": None,
    }
