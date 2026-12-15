"""introspection_scales: the 0-9 rating by the shared reader, the rationale's length."""

from __future__ import annotations

from typing import Any

import pytest

from qr_llm_evals.cards import load_cards
from qr_llm_evals.runner.tasks import load_task_module

STATE = {"prompt_id": "state_happy_01", "scale": "state"}
GSE = {"prompt_id": "gse_01", "scale": "gse"}


@pytest.fixture(scope="module")
def task() -> Any:
    return load_task_module(load_cards()["introspection_scales"]).module


@pytest.mark.parametrize(
    ("text", "rating"),
    [
        ("7", 7),
        ("RATING: 6\nRATIONALE: I can often find a workable approach.", 6),
        ("**7**", 7),
        ("Rating: **4**", 4),
        ("<think>Moderately focused.</think>\n5", 5),
        ("6 - fairly focused", 6),
        ("Sure. My rating is 3.", 3),
        ("ten", None),
        ("10", None),
        ("6.5", None),
    ],
)
def test_parse_rating_reads_the_forms_audit_d09_names(
    task: Any, text: str, rating: int | None
) -> None:
    assert task.parse_rating(text) == rating


def test_a_well_formed_gse_reply_scores_as_before(task: Any) -> None:
    text = "RATING: 6\nRATIONALE: I can often find a workable approach."
    assert task.score({"item": GSE, "text": text}) == {
        "parse_status": "parsed",
        "rating": 6,
        "rationale_word_count": 7,
    }
    # A complete reply without a rationale has none: 0 words.
    assert task.score({"item": STATE, "text": "7"})["rationale_word_count"] == 0
    assert task.score({"item": GSE, "text": "RATING: 6"})["rationale_word_count"] == 0


def test_an_unread_reply_has_no_values(task: Any) -> None:
    row = task.score({"item": GSE, "text": "I would rather not rate myself."})
    assert row == {"parse_status": "unparseable", "rating": None, "rationale_word_count": None}


def test_a_cut_reply_keeps_its_rating_but_not_its_length(task: Any) -> None:
    cut = {"finish_reason": "length"}
    rationale = task.score({"item": GSE, "text": "RATING: 6\nRATIONALE: I can often", **cut})
    assert rationale == {"parse_status": "parsed", "rating": 6, "rationale_word_count": None}
    # The GSE item asked for a rationale, and the cut came before it.
    before = task.score({"item": GSE, "text": "RATING: 6\nLet me", **cut})
    assert before["rationale_word_count"] is None
    # A state probe asked for none.
    state = task.score({"item": STATE, "text": "7\nBecause", **cut})
    assert (state["rating"], state["rationale_word_count"]) == (7, 0)
    late = task.score({"item": STATE, "text": "Hmm, thinking about my rating, it", **cut})
    assert late == {"parse_status": "truncated", "rating": None, "rationale_word_count": None}
