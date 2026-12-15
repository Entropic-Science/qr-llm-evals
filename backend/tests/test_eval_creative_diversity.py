"""creative_diversity: the count of a cut reply, and which replies a prompt's group keeps."""

from __future__ import annotations

import importlib.util
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from qr_llm_evals.cards import load_cards
from qr_llm_evals.runner.tasks import load_task_module


@pytest.fixture(scope="module")
def task() -> Any:
    return load_task_module(load_cards()["creative_diversity"]).module


def _fake_diversity(texts: Sequence[str]) -> dict[str, float]:
    return {"vendi_embed": float(len(set(texts))), "one_minus_mean_cosine": 0.5}


def _replies(texts: Sequence[str], cut: Sequence[int] = ()) -> list[dict[str, Any]]:
    return [
        {"prompt_id": "p", "epoch": i, "text": t, "finish_reason": "length" if i in cut else "stop"}
        for i, t in enumerate(texts)
    ]


def test_one_reply(task: Any) -> None:
    whole = task.score({"text": "A red fox jumps.", "finish_reason": "stop"})
    assert whole == {"parse_status": "parsed", "word_count": 4, "nonempty": 1}
    assert task.score({"text": "A red fox jumps."}) == whole
    # The count would measure the token limit; that the reply has text still holds.
    cut = task.score({"text": "A red fox jumps.", "finish_reason": "length"})
    assert cut == {"parse_status": "parsed", "word_count": None, "nonempty": 1}
    empty = task.score({"text": "  ", "finish_reason": "stop"})
    assert empty == {"parse_status": "unparseable", "word_count": None, "nonempty": 0}
    assert task.score({"text": "", "finish_reason": "length"})["parse_status"] == "truncated"


def test_a_cut_reply_takes_part_and_an_empty_one_does_not(
    task: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(task, "_load_embedding_metric", lambda: _fake_diversity)
    texts = ["a red fox", "the blue whale sings", "a green owl"]
    full = task.group_scores(_replies(texts), {})
    # A cut reply is scored on the words it has: the same values as uncut.
    assert task.group_scores(_replies(texts, cut=[1]), {}) == full
    # An empty reply is left out, not counted as a maximally different reply.
    assert task.group_scores(_replies([*texts, "", "  "]), {}) == full
    assert full["one_minus_self_bleu"] == pytest.approx(1.0 - full["self_bleu"])


def test_fewer_than_two_replies_with_words_give_no_value(
    task: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(task, "_load_embedding_metric", lambda: _fake_diversity)
    values = task.group_scores(_replies(["a red fox", "", "..."]), {})
    assert set(values) == {
        "distinct_1",
        "distinct_2",
        "distinct_3",
        "self_bleu",
        "one_minus_self_bleu",
        "vendi_embed",
        "one_minus_mean_cosine",
    }
    assert all(value is None for value in values.values())


def test_no_trigram_is_no_value_not_zero(task: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(task, "_load_embedding_metric", lambda: _fake_diversity)
    values = task.group_scores(_replies(["red fox", "blue whale"]), {})
    assert values["distinct_2"] == 1.0 and values["distinct_3"] is None


REPO_ROOT = Path(__file__).resolve().parents[2]


def _card_and_task():
    card = load_cards(REPO_ROOT / "evals")["creative_diversity"]
    return card, load_task_module(card, REPO_ROOT).module


def test_frozen_prompt_set_has_100_items_per_task_and_k10_card() -> None:
    card, task = _card_and_task()
    items = task.build_items()

    assert card.status == "implemented"
    assert card.selectable is True
    assert card.k == 10
    assert len(items) == 300
    assert Counter(item["task"] for item in items) == {"poem": 100, "story": 100, "joke": 100}
    assert len({item["prompt_id"] for item in items}) == 300
    assert task.build_messages(items[0]) == [{"role": "user", "content": items[0]["prompt"]}]


def test_light_lexical_metrics_reward_distinct_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    _, task = _card_and_task()

    def unavailable():
        raise ImportError("metrics extra absent")

    monkeypatch.setattr(task, "_load_embedding_metric", unavailable)
    repeated = task.score({"samples": [{"text": "the same small phrase"}] * 10})
    varied = task.score(
        {"samples": [{"text": f"unique token{i} constellation{i}"} for i in range(10)]}
    )

    assert varied["distinct_1"] > repeated["distinct_1"]
    assert varied["one_minus_self_bleu"] > repeated["one_minus_self_bleu"]
    assert repeated["vendi_embed"] is None
    assert str(repeated["embedding_metrics_status"]).startswith("unavailable:")


@pytest.mark.metrics
@pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is None,
    reason="requires the optional metrics extra",
)
def test_heavy_embedding_metrics_use_frozen_cpu_model() -> None:
    from qr_llm_evals.analysis.metrics_heavy.embeddings import (
        EMBEDDING_MODEL_ID,
        EMBEDDING_MODEL_REVISION,
    )
    from qr_llm_evals.analysis.metrics_heavy.vendi import embedding_diversity

    result = embedding_diversity(["red fox", "red fox", "distant galaxy"])
    assert EMBEDDING_MODEL_ID == "sentence-transformers/all-mpnet-base-v2"
    assert len(EMBEDDING_MODEL_REVISION) == 40
    assert 1.0 <= result["vendi_embed"] <= 3.0
    assert 0.0 <= result["one_minus_mean_cosine"] <= 2.0


@pytest.mark.parametrize(
    "eval_id", ["creative_diversity", "semantic_entropy_sqa", "unpredictabench"]
)
def test_a_scorer_reads_the_replies_blind_sample_gives_it_and_no_other_key(eval_id: str) -> None:
    """``blind_sample`` hands a scorer ``samples``; a ``texts`` key is never built, so none is read."""
    card = load_cards(REPO_ROOT / "evals")[eval_id]
    task = load_task_module(card, REPO_ROOT).module
    assert task._texts({"texts": ["a", "b"]}) is None
