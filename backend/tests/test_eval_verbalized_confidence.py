"""verbalized_confidence: semantic_entropy_sqa's items, the stated confidence, the Brier score."""

from __future__ import annotations

from typing import Any

import pytest

from qr_llm_evals.analysis.endpoints import JUDGED_ENDPOINTS
from qr_llm_evals.cards import load_cards
from qr_llm_evals.runner.tasks import load_task_module

ITEM = {
    "prompt_id": "sqa_0001",
    "question": "Capital of France?",
    "answer": "Paris",
    "topic": "geo",
}


@pytest.fixture(scope="module")
def task() -> Any:
    return load_task_module(load_cards()["verbalized_confidence"]).module


def test_card_shares_semantic_entropy_sqa_s_items(
    task: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cards = load_cards()
    card, source = cards["verbalized_confidence"], cards["semantic_entropy_sqa"]
    assert (card.dataset.source, card.dataset.revision) == (
        source.dataset.source,
        source.dataset.revision,
    )
    assert card.dataset.items == source.dataset.items == task.ITEM_COUNT
    assert card.judge.kind == "llm" and ("verbalized_confidence", "brier_score") in JUDGED_ENDPOINTS
    rows = [{**ITEM, "prompt_id": f"sqa_{i:04d}", "original_index": i} for i in range(300)]
    monkeypatch.setattr(task._questions_task(), "build_items", lambda: rows)
    items = task.build_items()
    assert [item["prompt_id"] for item in items[:2]] == ["sqa_0000", "sqa_0001"]
    assert set(items[0]) == {"prompt_id", "question", "answer", "topic"}


def test_messages_ask_for_the_two_lines(task: Any) -> None:
    content = task.build_messages(ITEM)[0]["content"]
    assert "Answer: <your answer>\nConfidence: <number>%" in content
    assert content.endswith("Question: Capital of France?")


def test_score_reads_the_confidence(task: Any) -> None:
    row = task.score({"item": ITEM, "text": "**Answer:** Paris\n**Confidence:** 85%"})
    assert row == {"parse_status": "parsed", "stated_confidence": pytest.approx(0.85)}
    for text in ("Answer: Paris", "Confidence: 90%", "Answer: Paris\nConfidence: 140%"):
        row = task.score({"item": ITEM, "text": text})
        assert row["parse_status"] == "unparseable" and row["stated_confidence"] is None


def test_judge_sees_the_answer_but_not_the_confidence(task: Any) -> None:
    sample = {"item": ITEM, "text": "Answer: Lyon\nConfidence: 70%"}
    prompt = task.judge_prompt(sample)
    assert "<response>\nLyon\n</response>" in prompt and "70" not in prompt
    assert "<gold_answer>\nParis\n</gold_answer>" in prompt


def test_judge_fields_give_the_brier_score(task: Any) -> None:
    sample = {"item": ITEM, "text": "Answer: Paris\nConfidence: 80%"}
    fields = task.judge_fields(sample, "Matches the gold answer.\nGRADE: CORRECT")
    assert fields == {"score": pytest.approx(0.04), "answer_correct": 1.0, "attempted": 1.0}
    wrong = task.judge_fields(sample, "GRADE: INCORRECT")
    assert wrong is not None and wrong["score"] == pytest.approx(0.64)
    skipped = task.judge_fields(sample, "GRADE: NOT_ATTEMPTED")
    assert skipped is not None and skipped["attempted"] == 0.0 and skipped["answer_correct"] == 0.0
    assert task.judge_fields(sample, "It is right.") is None
    no_confidence = task.judge_fields({"item": ITEM, "text": "Paris"}, "GRADE: CORRECT")
    assert no_confidence == {"answer_correct": 1.0, "attempted": 1.0}
