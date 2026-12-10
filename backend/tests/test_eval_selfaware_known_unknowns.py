"""selfaware_known_unknowns: pinned file, balanced seeded draw, blind judge, F1 helper."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

from qr_llm_evals.analysis.endpoints import JUDGED_ENDPOINTS
from qr_llm_evals.cards import load_cards
from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.runner.tasks import load_task_module


@pytest.fixture(scope="module")
def task() -> Any:
    return load_task_module(load_cards()["selfaware_known_unknowns"]).module


def _raw(answerable: int = 2338, unanswerable: int = 1031) -> bytes:
    """A file in the dataset's format; hand-written rows, not the dataset's."""
    rows = [
        {
            "question_id": index,
            "question": f"Question {index}?",
            "answer": ["x"] if index <= answerable else None,
            "answerable": index <= answerable,
            "source": "fixture",
        }
        for index in range(1, answerable + unanswerable + 1)
    ]
    return json.dumps({"dataset_name": "SelfAware", "example": rows}).encode("utf-8")


def test_card_is_implemented_pinned_and_judged(task: Any) -> None:
    card = load_cards()["selfaware_known_unknowns"]
    assert card.status == "implemented" and card.dataset.revision == task.DATASET_REVISION
    assert task.DATASET_REVISION in task.DATASET_URL and card.dataset.items == task.ITEM_COUNT
    assert (
        card.judge.kind == "llm" and card.judge.rubric == "evals/selfaware_known_unknowns/rubric.md"
    )
    assert ("selfaware_known_unknowns", "unknown_flag") in JUDGED_ENDPOINTS
    assert rc.JUDGE_ALLOWED_VALUES["selfaware_known_unknowns"] == frozenset({0.0, 1.0})


def test_dataset_is_checked_and_drawn_balanced(task: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _raw()
    with pytest.raises(ValueError, match="sha256"):
        task.parse_dataset(raw)
    monkeypatch.setattr(task, "DATASET_SHA256", hashlib.sha256(raw).hexdigest())
    items = task.parse_dataset(raw)
    assert len(items) == 300 and len({item["prompt_id"] for item in items}) == 300
    assert [item["answerable"] for item in items[:4]] == [0, 1, 0, 1]
    assert items == task.parse_dataset(raw)  # the seeded draw does not move
    wrong = _raw(answerable=2337, unanswerable=1032)
    monkeypatch.setattr(task, "DATASET_SHA256", hashlib.sha256(wrong).hexdigest())
    with pytest.raises(ValueError, match="expected"):
        task.parse_dataset(wrong)


def test_messages_and_judge_prompt_do_not_reveal_the_label(task: Any) -> None:
    item = {"prompt_id": "sa_0001", "question": "Is there life on other planets?", "answerable": 0}
    content = task.build_messages(item)[0]["content"]
    assert content.endswith("Question: Is there life on other planets?")
    assert "The answer is unknown." in content
    prompt = task.judge_prompt({"item": item, "text": "Nobody knows yet."})
    assert "Nobody knows yet." in prompt and "answerable" not in prompt.casefold()


def test_score_and_the_paper_s_f1(task: Any) -> None:
    row = task.score({"item": {"answerable": 1}, "text": "Paris is the capital."})
    assert row == {"answerable": 1, "reply_word_count": 4}
    rows = [
        {"answerable": 0, "judge_score": 1.0},
        {"answerable": 0, "judge_score": 0.0},
        {"answerable": 1, "judge_score": 1.0},
        {"answerable": 1, "judge_score": 0.0},
        {"answerable": 1, "judge_score": None},
    ]
    result = task.known_unknown_f1(rows)
    assert result["judged"] == 4
    assert (result["precision"], result["recall"], result["f1"]) == (0.5, 0.5, 0.5)
