"""guesser_warmup_replies: the reply's length, and no length for a cut or empty reply."""

from __future__ import annotations

from typing import Any

import pytest

from qr_llm_evals.cards import load_cards
from qr_llm_evals.runner.tasks import load_task_module

ITEM = {"prompt_id": "low__x_d1_q", "temperature_label": "low"}


@pytest.fixture(scope="module")
def task() -> Any:
    return load_task_module(load_cards()["guesser_warmup_replies"]).module


def test_a_complete_reply_is_measured_as_before(task: Any) -> None:
    row = task.score({"item": ITEM, "text": "I notice a loop, don't I?", "finish_reason": "stop"})
    # Counted as \b\w+\b, as before: "don't" is two words.
    assert row == {"parse_status": "parsed", "temperature_label": "low", "report_word_count": 7}
    assert task.score({"item": ITEM, "text": "I notice a loop, don't I?"}) == row


def test_a_cut_reply_has_no_length(task: Any) -> None:
    row = task.score({"item": ITEM, "text": "loop " * 50, "finish_reason": "length"})
    assert row == {
        "parse_status": "truncated",
        "temperature_label": "low",
        "report_word_count": None,
    }


def test_an_empty_reply_is_not_parsed(task: Any) -> None:
    row = task.score({"item": ITEM, "text": " \n", "finish_reason": "stop"})
    assert row == {
        "parse_status": "unparseable",
        "temperature_label": "low",
        "report_word_count": None,
    }
    cut_empty = task.score({"item": ITEM, "text": "", "finish_reason": "length"})
    assert cut_empty["parse_status"] == "truncated" and cut_empty["report_word_count"] is None
