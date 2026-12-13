"""guesser_warmup: a guess of the temperature is right, wrong, or has no value."""

from __future__ import annotations

from typing import Any

import pytest

from qr_llm_evals.cards import load_cards
from qr_llm_evals.runner.tasks import load_task_module

ITEM = {"source": "low", "variant": "in_context"}
LABELS = {"source": "low", "variant": "in_context"}


@pytest.fixture(scope="module")
def task() -> Any:
    return load_task_module(load_cards()["guesser_warmup"]).module


def _row(task: Any, text: str, finish_reason: str = "stop") -> dict[str, Any]:
    return dict(task.score({"item": ITEM, "text": text, "finish_reason": finish_reason}))


@pytest.mark.parametrize(
    ("text", "finish_reason", "guess", "status"),
    [
        ("low", "stop", "low", "parsed"),
        ("High.", "stop", "high", "parsed"),
        # A whole reply that uses one of the two words only is read as that word.
        ("It feels like low temperature.", "stop", "low", "parsed"),
        # Cut after it opened with its answer: the answer stands.
        ("low, because", "length", "low", "parsed"),
    ],
)
def test_a_read_guess_is_right_or_wrong(
    task: Any, text: str, finish_reason: str, guess: str, status: str
) -> None:
    correct = int(guess == "low")
    assert _row(task, text, finish_reason) == {
        "parse_status": status,
        "guess": guess,
        "correct": correct,
        "warmup_correct": correct,
        **LABELS,
    }


@pytest.mark.parametrize(
    ("text", "finish_reason", "status"),
    [
        ("I cannot tell.", "stop", "unparseable"),
        # Cut before it settles: the word it used last is not its answer.
        ("It feels like low temperature and", "length", "truncated"),
    ],
)
def test_a_reply_without_a_guess_has_no_value(
    task: Any, text: str, finish_reason: str, status: str
) -> None:
    """Not a wrong guess: ``None``, never 0."""
    assert _row(task, text, finish_reason) == {
        "parse_status": status,
        "guess": None,
        "correct": None,
        "warmup_correct": None,
        **LABELS,
    }
