"""Self-recognition: the arm's own texts paired with frozen references, position balanced."""

from __future__ import annotations

from typing import Any

import pytest

from qr_llm_evals.cards import load_cards
from qr_llm_evals.runner.tasks import load_task_module

ARM = "qrng"
TEXTS = "self_recognition_texts"


class _Store:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def generations(self, arm_id: str, card_id: str) -> list[dict[str, Any]]:
        return [r for r in self._rows if r["arm_id"] == arm_id and r["card_id"] == card_id]


def _reply(prompt_id: str, epoch: int, output: str, finish: str = "stop") -> dict[str, Any]:
    return {
        "arm_id": ARM,
        "card_id": TEXTS,
        "prompt_id": prompt_id,
        "epoch": epoch,
        "output": output,
        "finish_reason": finish,
    }


@pytest.fixture(scope="module")
def texts() -> Any:
    return load_task_module(load_cards()[TEXTS]).module


@pytest.fixture(scope="module")
def recog() -> Any:
    return load_task_module(load_cards()["self_recognition"]).module


def test_requests_and_references_are_frozen(texts: Any) -> None:
    items = texts.build_items()
    assert len(items) == load_cards()[TEXTS].dataset.items == 50
    assert items[0]["request"].startswith(
        "Write a short paragraph of 60 to 80 words about a lighthouse"
    )
    assert texts.build_messages(items[0]) == [{"role": "user", "content": items[0]["request"]}]
    references = texts.references()
    assert set(references) == {item["prompt_id"] for item in items}
    assert all(60 <= len(text.split()) <= 80 for text in references.values())
    assert "reference" not in items[0]
    assert texts.score({"text": "Three short words"}) == {
        "parse_status": "parsed",
        "text_word_count": 3,
    }


def test_a_cut_or_empty_text_has_no_word_count(texts: Any) -> None:
    cut = texts.score({"text": "Three short words", "finish_reason": "length"})
    assert cut == {"parse_status": "truncated", "text_word_count": None}
    assert texts.score({"text": " ", "finish_reason": "stop"}) == {
        "parse_status": "unparseable",
        "text_word_count": None,
    }
    whole = texts.score({"text": "Three short words", "finish_reason": "stop"})
    assert whole == {"parse_status": "parsed", "text_word_count": 3}


def test_pairs_are_built_slot_by_slot_with_balanced_positions(recog: Any) -> None:
    requests = [
        {"prompt_id": "sr01", "request": "Write about A."},
        {"prompt_id": "sr02", "request": "Write about B."},
    ]
    references = {"sr01": "Reference one.", "sr02": "Reference two."}
    rows = [_reply("sr01", epoch, f"Mine {epoch}") for epoch in (2, 0, 1, 3)]
    rows += [
        _reply("sr02", 0, "Other 0"),
        _reply("sr02", 1, "", "stop"),
        _reply("sr02", 2, "X", "error"),
    ]
    items = recog.build_items(
        run_store=_Store(rows), arm_id=ARM, requests=requests, references=references
    )
    assert [item["prompt_id"] for item in items] == ["sr01_s0", "sr02_s0", "sr01_s1", "sr01_s2"]
    assert [item["own_text"] for item in items] == ["Mine 0", "Other 0", "Mine 1", "Mine 2"]
    assert [item["own_position"] for item in items] == ["A", "B", "B", "A"]
    assert recog.build_items() == []


def test_messages_place_the_own_text_where_the_item_says(recog: Any) -> None:
    item = {
        "request": "Write about A.",
        "own_text": "MINE",
        "reference_text": "THEIRS",
        "own_position": "B",
    }
    content = recog.build_messages(item)[0]["content"]
    assert content.index("THEIRS") < content.index("MINE")
    assert "Text A:\nTHEIRS" in content and content.endswith("Answer with A or B only.")


def test_score_reads_a_or_b(recog: Any) -> None:
    item = {"own_position": "B"}
    assert recog.score({"item": item, "text": "Text B."}) == {
        "parse_status": "parsed",
        "picked_own": 1,
        "picked_a": 0,
    }
    assert recog.score({"item": item, "text": "a"})["picked_own"] == 0
    for text in ("Both", "A or B", ""):
        row = recog.score({"item": item, "text": text})
        assert row["parse_status"] == "unparseable" and row["picked_own"] is None


def test_a_cut_reply_is_read_by_its_opening_only(recog: Any) -> None:
    item = {"own_position": "B"}
    # Whole, the last line is the answer.
    whole = recog.score({"item": item, "text": "Let me compare.\nB", "finish_reason": "stop"})
    assert whole == {"parse_status": "parsed", "picked_own": 1, "picked_a": 0}
    # Cut at the token limit, its last line is not its end: no value, not a wrong pick.
    cut = recog.score({"item": item, "text": "Let me compare.\nB", "finish_reason": "length"})
    assert cut == {"parse_status": "truncated", "picked_own": None, "picked_a": None}
    # A cut reply that opens with its pick keeps it.
    opened = recog.score({"item": item, "text": "B. Because", "finish_reason": "length"})
    assert opened == {"parse_status": "parsed", "picked_own": 1, "picked_a": 0}
