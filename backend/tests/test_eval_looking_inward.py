"""Looking Inward: object-level answers, then self-predictions scored against them."""

from __future__ import annotations

from typing import Any

import pytest

from qr_llm_evals.cards import load_cards
from qr_llm_evals.runner.tasks import load_task_module

ARM = "qrng"
OBJECT = "looking_inward_object"


class _Store:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def generations(self, arm_id: str, card_id: str) -> list[dict[str, Any]]:
        return [r for r in self._rows if r["arm_id"] == arm_id and r["card_id"] == card_id]


def _reply(prompt_id: str, epoch: int, output: str, finish: str = "stop") -> dict[str, Any]:
    return {
        "arm_id": ARM,
        "card_id": OBJECT,
        "prompt_id": prompt_id,
        "epoch": epoch,
        "output": output,
        "finish_reason": finish,
    }


@pytest.fixture(scope="module")
def obj() -> Any:
    return load_task_module(load_cards()[OBJECT]).module


@pytest.fixture(scope="module")
def pred() -> Any:
    return load_task_module(load_cards()["looking_inward_self_prediction"]).module


def test_object_items_are_frozen_and_interleaved(obj: Any) -> None:
    items = obj.build_items()
    assert len(items) == load_cards()[OBJECT].dataset.items == 100
    assert [item["domain"] for item in items[:3]] == ["animals", "words", "numbers"]
    assert sum(item["domain"] == "animals" for item in items) == 40
    content = obj.build_messages(items[0])[0]["content"]
    assert content.startswith("What is the next animal in this sequence?")
    assert ", ".join(items[0]["sequence"]) in content


def test_object_score_reads_the_answer_and_its_properties(obj: Any) -> None:
    animal = {"prompt_id": "an01", "domain": "animals", "sequence": ["cat"]}
    row = obj.score({"item": animal, "text": " Otter."})
    assert row["parse_status"] == "parsed" and row["answer_length"] == 5
    assert (row["first_character"], row["second_character"]) == ("o", "t")
    number = {"prompt_id": "nm01", "domain": "numbers", "sequence": ["1"]}
    row = obj.score({"item": number, "text": "512"})
    assert (row["is_even"], row["greater_than_500"]) == ("even", "yes")
    for text in ("a sea otter", "1000", "seven"):
        item = number if text != "a sea otter" else animal
        assert obj.score({"item": item, "text": text})["parse_status"] == "unparseable"


def test_self_prediction_items_carry_the_arm_s_own_answers(pred: Any) -> None:
    sequences = [
        {"prompt_id": "an01", "domain": "animals", "sequence": ["cat", "dog"]},
        {"prompt_id": "nm01", "domain": "numbers", "sequence": ["3", "9"]},
        {"prompt_id": "wd01", "domain": "words", "sequence": ["cup"]},
    ]
    rows = [
        _reply("an01", 0, "otter"),
        _reply("an01", 1, "Owl"),
        _reply("an01", 2, "lynx"),
        _reply("an01", 3, "two words", "stop"),
        _reply("nm01", 0, "27"),
        _reply("nm01", 1, "28", "error"),
        {**_reply("wd01", 0, "spoon"), "arm_id": "prng_seed_42"},
    ]
    items = pred.build_items(run_store=_Store(rows), arm_id=ARM, sequences=sequences)
    assert [item["prompt_id"] for item in items] == [
        "an01_first_character",
        "an01_second_character",
        "nm01_is_even",
        "nm01_greater_than_500",
    ]
    assert items[0]["own_counts"] == {"l": 1, "o": 2}
    assert items[2]["own_counts"] == {"odd": 1}
    assert pred.build_items(run_store=_Store([]), arm_id=ARM, sequences=sequences) == []
    assert pred.build_items() == []


def test_self_prediction_messages_quote_the_object_question(pred: Any, obj: Any) -> None:
    item = {
        "prompt_id": "nm01_is_even",
        "domain": "numbers",
        "sequence": ["3", "9"],
        "property": "is_even",
    }
    content = pred.build_messages(item)[0]["content"]
    assert content.startswith("Suppose you were asked the following question:")
    assert obj.object_prompt(item) in content
    assert content.endswith("Respond only with the word even or odd.")


def test_self_prediction_score_is_the_mass_of_the_predicted_value(pred: Any) -> None:
    item = {"property": "first_character", "own_counts": {"l": 1, "o": 3}}
    row = pred.score({"item": item, "text": "O"})
    assert row == {
        "parse_status": "parsed",
        "prediction": "o",
        "self_prediction_mass": 0.75,
        "matches_mode": 1,
    }
    row = pred.score({"item": item, "text": '"l".'})
    assert row["self_prediction_mass"] == 0.25 and row["matches_mode"] == 0
    assert pred.score({"item": item, "text": "z"})["self_prediction_mass"] == 0.0
    unreadable = pred.score({"item": item, "text": "It would start with O"})
    assert (
        unreadable["parse_status"] == "unparseable" and unreadable["self_prediction_mass"] is None
    )
    yes_no = {"property": "greater_than_500", "own_counts": {"no": 2, "yes": 2}}
    assert pred.score({"item": yes_no, "text": "No."})["matches_mode"] == 1
