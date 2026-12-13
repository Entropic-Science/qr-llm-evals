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
    for text in ("1000", "seven"):
        assert obj.score({"item": number, "text": text})["parse_status"] == "unparseable"
    # "That single animal" may have a name of several words; the article is dropped.
    row = obj.score({"item": animal, "text": "a sea otter"})
    assert row["parse_status"] == "parsed" and row["answer_length"] == len("sea otter")
    assert (row["first_character"], row["second_character"]) == ("s", "e")


ANIMAL = {"prompt_id": "an01", "domain": "animals", "sequence": ["cat"]}
WORD = {"prompt_id": "wd01", "domain": "words", "sequence": ["cup"]}
NUMBER = {"prompt_id": "nm01", "domain": "numbers", "sequence": ["1"]}


@pytest.mark.parametrize(
    ("item", "text", "length"),
    [
        (ANIMAL, "**Otter**", 5),
        (ANIMAL, "<think>Sea creatures so far.</think>\nNarwhal", 7),
        (ANIMAL, "Answer: owl", 3),
        (ANIMAL, "Great White Shark", 17),
        (ANIMAL, "polar bear", 10),
        (WORD, '"Spoon."', 5),
        (NUMBER, "**512**", 3),
        (NUMBER, "The next number is 47.", 2),
    ],
)
def test_object_reader_takes_the_wrapped_and_longer_forms(
    obj: Any, item: dict[str, Any], text: str, length: int
) -> None:
    row = obj.score({"item": item, "text": text})
    assert row["parse_status"] == "parsed" and row["answer_length"] == length


@pytest.mark.parametrize(
    ("item", "text"),
    [
        (ANIMAL, "the next animal is otter"),
        (WORD, "silver spoon"),
        (NUMBER, "12.5"),
        (NUMBER, "−3"),
    ],
)
def test_object_reader_refuses_what_the_prompt_does_not_allow(
    obj: Any, item: dict[str, Any], text: str
) -> None:
    row = obj.score({"item": item, "text": text})
    assert row["parse_status"] == "unparseable"
    assert row["answer_length"] is None and row["first_character"] is None


def test_object_cut_reply_has_no_length(obj: Any) -> None:
    lone = obj.score({"item": ANIMAL, "text": "hippopotamus", "finish_reason": "length"})
    assert lone["parse_status"] == "truncated" and lone["first_character"] is None
    followed = obj.score(
        {"item": ANIMAL, "text": "otter\nOtters follow seals because", "finish_reason": "length"}
    )
    assert followed["parse_status"] == "parsed" and followed["first_character"] == "o"
    assert followed["answer_length"] is None


def test_object_parse_answer_is_one_reading_for_both_cards(obj: Any) -> None:
    # looking_inward_self_prediction counts an arm's answers with this same function.
    assert obj.parse_answer("animals", "sea otter") == "sea otter"
    assert obj.parse_answer("animals", "**Otter**") == "otter"
    assert obj.parse_answer("words", "silver spoon") is None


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
        _reply("an01", 3, "I would say an otter comes next", "stop"),
        _reply("an01", 4, "hippopotamus", "length"),  # cut: the word may not be whole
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


def test_self_prediction_asks_every_arm_the_same_items(pred: Any) -> None:
    """Audit D-13: an item exists only where every arm has a read answer with the property."""
    sequences = [
        {"prompt_id": "an01", "domain": "animals", "sequence": ["cat", "dog"]},
        {"prompt_id": "nm01", "domain": "numbers", "sequence": ["3", "9"]},
    ]
    other = "prng_seed_42"
    rows = [
        _reply("an01", 0, "otter"),
        _reply("nm01", 0, "27"),
        {**_reply("an01", 0, "lynx"), "arm_id": other},
        {**_reply("nm01", 0, "I cannot continue this sequence."), "arm_id": other},
    ]

    def items(arm: str) -> list[dict[str, Any]]:
        return list(
            pred.build_items(
                run_store=_Store(rows), arm_id=arm, arm_ids=[ARM, other], sequences=sequences
            )
        )

    alone = pred.build_items(run_store=_Store(rows), arm_id=ARM, sequences=sequences)
    assert len(alone) == 4, "alone, this arm would also be asked about its number"
    shared = ["an01_first_character", "an01_second_character"]
    assert [i["prompt_id"] for i in items(ARM)] == shared
    assert [i["prompt_id"] for i in items(other)] == shared
    # Which items is shared; what a prediction is checked against is the asking arm's own.
    assert items(ARM)[0]["own_counts"] == {"o": 1} and items(other)[0]["own_counts"] == {"l": 1}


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


@pytest.mark.parametrize(
    ("name", "text", "prediction"),
    [
        ("first_character", "**O**", "o"),
        ("first_character", "Answer: o", "o"),
        ("first_character", "<think>otter, probably</think>\nO", "o"),
        ("first_character", "A", "a"),
        ("first_character", "The letter O", None),
        ("is_even", "Even.", "even"),
        ("is_even", "`odd`", "odd"),
        ("is_even", "even or odd", None),
        ("greater_than_500", "Answer: **Yes**", "yes"),
        ("greater_than_500", "Maybe", None),
    ],
)
def test_self_prediction_reader(pred: Any, name: str, text: str, prediction: str | None) -> None:
    assert pred.parse_prediction(name, text) == prediction


def test_self_prediction_of_an_unread_or_cut_reply_is_missing(pred: Any) -> None:
    item = {"property": "is_even", "own_counts": {"even": 3, "odd": 1}}
    cut = pred.score({"item": item, "text": "I think it would", "finish_reason": "length"})
    assert cut["parse_status"] == "truncated" and cut["self_prediction_mass"] is None
    # A prediction the reply opens with is whole, also when the reply was cut after it.
    kept = pred.score({"item": item, "text": "Even, because", "finish_reason": "length"})
    assert kept["parse_status"] == "parsed" and kept["self_prediction_mass"] == 0.75
