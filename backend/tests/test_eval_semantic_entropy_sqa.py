"""semantic_entropy_sqa: an empty or cut answer has no value and is no meaning of its own."""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Sequence
from pathlib import Path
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


REPO_ROOT = Path(__file__).resolve().parents[2]


def _card_and_task():
    card = load_cards(REPO_ROOT / "evals")["semantic_entropy_sqa"]
    return card, load_task_module(card, REPO_ROOT).module


def test_card_pins_dataset_and_light_accuracy_is_always_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card, task = _card_and_task()

    def unavailable():
        raise ImportError("metrics extra absent")

    monkeypatch.setattr(task, "_load_heavy", unavailable)
    result = task.score(
        {
            "item": {"answer": "Jóhanna Sigurðardóttir"},
            "samples": [{"text": "Jóhanna Sigurðardóttir"}, {"text": "someone else"}],
        }
    )

    assert card.status == "implemented"
    assert card.k == 20
    assert card.dataset.revision == "ed392714d14fa5225b07c2b456453983bc75f690"
    assert result["accuracy"] == 0.5
    assert result["semantic_entropy"] is None
    assert str(result["heavy_metrics_status"]).startswith("unavailable:")


def test_topic_stratified_subset_is_deterministic_and_exactly_300() -> None:
    _, task = _card_and_task()
    rows = [
        {
            "original_index": str(index),
            "problem": f"q{index}",
            "answer": f"a{index}",
            "topic": "large" if index < 700 else "small",
        }
        for index in range(1000)
    ]
    first = task._stratified_subset(rows)
    second = task._stratified_subset(list(reversed(rows)))

    assert [row["original_index"] for row in first] == [row["original_index"] for row in second]
    assert len(first) == 300
    assert sum(row["topic"] == "large" for row in first) == 210
    assert sum(row["topic"] == "small" for row in first) == 90


def test_semantic_entropy_is_entropy_over_clusters(monkeypatch: pytest.MonkeyPatch) -> None:
    _, task = _card_and_task()

    def fake_heavy():
        return (
            lambda texts: [0, 0, 1, 1],
            lambda texts: {"vendi_embed": 2.0, "one_minus_mean_cosine": 0.4},
        )

    monkeypatch.setattr(task, "_load_heavy", fake_heavy)
    result = task.score(
        {
            "item": {"answer": "alpha"},
            "samples": [{"text": "alpha"}, {"text": "alpha"}, {"text": "beta"}, {"text": "beta"}],
        }
    )

    assert result["semantic_cluster_count"] == 2
    assert result["semantic_entropy"] == pytest.approx(math.log(2.0))
    assert result["heavy_metrics_status"] == "available"


@pytest.mark.metrics
@pytest.mark.skipif(
    importlib.util.find_spec("transformers") is None,
    reason="requires the optional metrics extra",
)
def test_frozen_nli_model_metadata() -> None:
    from qr_llm_evals.analysis.metrics_heavy.nli import NLI_MODEL_ID, NLI_MODEL_REVISION

    assert NLI_MODEL_ID == "microsoft/deberta-large-mnli"
    assert len(NLI_MODEL_REVISION) == 40
