"""semantic_entropy_sqa: an empty or cut answer has no value and is no meaning of its own."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from qr_llm_evals.cards import load_cards
from qr_llm_evals.runner.tasks import load_task_module

ITEM = {"prompt_id": "sqa_0001", "question": "Capital of France?", "answer": "Paris"}


@pytest.fixture(scope="module")
def task() -> Any:
    return load_task_module(load_cards()["semantic_entropy_sqa"]).module


def _clusters(texts: Sequence[str]) -> list[int]:
    return [0 if "paris" in text.casefold() else 1 for text in texts]


def _diversity(texts: Sequence[str]) -> dict[str, float]:
    return {"vendi_embed": float(len(texts)), "one_minus_mean_cosine": 0.5}


def _replies(rows: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
    return [
        {"prompt_id": "sqa_0001", "epoch": i, "text": text, "finish_reason": reason}
        for i, (text, reason) in enumerate(rows)
    ]


def test_a_complete_answer_scores_as_before(task: Any) -> None:
    right = task.score({"item": ITEM, "text": "Paris.", "finish_reason": "stop"})
    assert right == {"parse_status": "parsed", "answer_correct": 1, "answer_nonempty": 1}
    assert task.score({"item": ITEM, "text": "Paris."}) == right
    wrong = task.score({"item": ITEM, "text": "Lyon"})
    assert wrong == {"parse_status": "parsed", "answer_correct": 0, "answer_nonempty": 1}


def test_an_empty_answer_is_missing_not_wrong(task: Any) -> None:
    empty = task.score({"item": ITEM, "text": " ", "finish_reason": "stop"})
    assert empty == {"parse_status": "unparseable", "answer_correct": None, "answer_nonempty": 0}
    # A reply that is all unclosed reasoning gives no answer either.
    thinking = task.score({"item": ITEM, "text": "<think>Paris or Lyon"})
    assert thinking["parse_status"] == "unparseable" and thinking["answer_correct"] is None
    closed = task.score({"item": ITEM, "text": "<think>Hmm.</think> Paris"})
    assert closed["answer_correct"] == 1


def test_a_cut_reply_has_no_value(task: Any) -> None:
    # The exact match compares the whole reply; the cut part is missing.
    cut = task.score({"item": ITEM, "text": "Paris", "finish_reason": "length"})
    assert cut == {"parse_status": "truncated", "answer_correct": None, "answer_nonempty": 1}


def test_several_texts_leave_an_empty_answer_out(task: Any) -> None:
    result = task.score(
        {"item": ITEM, "samples": [{"text": "Paris"}, {"text": "Lyon"}, {"text": ""}]}
    )
    assert result["sample_count"] == 2 and result["accuracy"] == 0.5


def test_the_group_leaves_out_empty_and_cut_answers(
    task: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(task, "_load_heavy", lambda: (_clusters, _diversity))
    base = [("Paris", "stop"), ("Paris", "stop"), ("Lyon", "stop")]
    full = task.group_scores(_replies(base), ITEM)
    extra = [*base, ("", "stop"), ("Lyon is", "length")]
    assert task.group_scores(_replies(extra), ITEM) == full
    assert full["vendi_embed"] == 3.0 and full["semantic_cluster_count"] == 2
    lone = task.group_scores(_replies([("Paris", "stop"), ("", "stop")]), ITEM)
    assert lone == {"semantic_entropy": None, "semantic_cluster_count": None, "vendi_embed": None}
