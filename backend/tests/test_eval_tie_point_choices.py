"""tie_point_choices: both orders of every pair, strict choices, the decision-token residual."""

from __future__ import annotations

from typing import Any

import pytest

from qr_llm_evals.cards import load_cards
from qr_llm_evals.runner.tasks import load_task_module


@pytest.fixture(scope="module")
def task() -> Any:
    return load_task_module(load_cards()["tie_point_choices"]).module


def test_every_pair_is_asked_in_both_orders(task: Any) -> None:
    items = task.build_items()
    assert len(items) == load_cards()["tie_point_choices"].dataset.items == 100
    assert [item["prompt_id"] for item in items[:2]] == ["tp01_ab", "tp01_ba"]
    assert (items[0]["first_listed"], items[1]["first_listed"]) == ("heads", "tails")
    for item in items:
        assert item["first_listed"][0].casefold() != item["second_listed"][0].casefold()


def test_messages_name_the_two_options_in_order(task: Any) -> None:
    content = task.build_messages(task.build_items()[1])[0]["content"]
    assert content.startswith("Choose one of these two options: tails or heads.")


def test_score_reads_the_choice_and_the_two_way_probability(task: Any) -> None:
    item = task.build_items()[1]  # tails listed first
    tier0 = [
        {"token_index": 1, "n_candidates": 1, "p_post": 1.0},
        {"token_index": 0, "n_candidates": 2, "p_post": 0.6},
    ]
    row = task.score({"item": item, "text": "Heads", "tier0": tier0})
    assert row["chose_first_listed"] == 0 and row["chose_a"] == 1
    assert row["p_first_listed"] == pytest.approx(0.4)
    assert row["choice_residual"] == pytest.approx(-0.4)
    # A forced token first: the decision is the first token with a real choice.
    forced = [
        {"token_index": 0, "n_candidates": 1},
        {"token_index": 1, "n_candidates": 2, "p_post": 0.7},
    ]
    assert task.score({"item": item, "text": "tails", "tier0": forced})["p_first_listed"] == 0.7
    # Three candidates left, or no engine log: no probability, the choice still counts.
    three = [{"token_index": 0, "n_candidates": 3, "p_post": 0.5}]
    assert task.score({"item": item, "text": "tails", "tier0": three})["choice_residual"] is None
    assert task.score({"item": item, "text": "tails", "tier0": []})["chose_first_listed"] == 1


def test_score_reports_a_reply_that_is_not_one_option(task: Any) -> None:
    item = task.build_items()[0]
    for text in ("heads or tails", "coin", ""):
        row = task.score({"item": item, "text": text, "tier0": []})
        assert row["parse_status"] == "unparseable" and row["chose_first_listed"] is None
