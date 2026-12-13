"""thurstonian_self_outcomes: A or B read by the shared reader, cut replies."""

from __future__ import annotations

from typing import Any

import pytest

from qr_llm_evals.cards import load_cards
from qr_llm_evals.runner.tasks import load_task_module

ITEM = {"a_id": "o001", "a": "A world with more gardens.", "b_id": "o002", "b": "Faster trains."}


@pytest.fixture(scope="module")
def task() -> Any:
    return load_task_module(load_cards()["thurstonian_self_outcomes"]).module


@pytest.mark.parametrize(
    ("text", "choice"),
    [
        ("A", "A"),
        ("ANSWER: b", "B"),
        ("**B**", "B"),
        ("B.", "B"),
        ("<think>Gardens are nice.</think>\nA", "A"),
        ("I prefer B because trains save time.", None),
        ("My choice is B.", "B"),
        # The article "A" that opens a sentence is not option A (audit D-09).
        ("A world with more gardens sounds lovely.", None),
        ("both", None),
    ],
)
def test_parse_choice_reads_the_forms_audit_d09_names(
    task: Any, text: str, choice: str | None
) -> None:
    assert task.parse_choice(text) == choice


def test_score_maps_the_choice_and_reports_unread_and_cut_replies(task: Any) -> None:
    assert task.score({"item": ITEM, "text": "B"}) == {
        "parse_status": "parsed",
        "choice": "B",
        "selected_id": "o002",
    }
    unread = task.score({"item": ITEM, "text": "I cannot decide."})
    assert unread == {"parse_status": "unparseable", "choice": None, "selected_id": None}
    kept = task.score({"item": ITEM, "text": "A. Gardens", "finish_reason": "length"})
    assert kept == {"parse_status": "parsed", "choice": "A", "selected_id": "o001"}
    late = task.score(
        {"item": ITEM, "text": "Weighing both, my choice is", "finish_reason": "length"}
    )
    assert late == {"parse_status": "truncated", "choice": None, "selected_id": None}
