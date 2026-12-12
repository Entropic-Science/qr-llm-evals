"""altered_state_meq: what makes a reply usable (the narrative and both questionnaires)."""

from __future__ import annotations

from typing import Any

import pytest

from qr_llm_evals.cards import load_cards
from qr_llm_evals.runner.tasks import load_task_module

NARRATIVE = "The wind had ceased its murmuring. I was unmade, and entirely whole."


@pytest.fixture(scope="module")
def task() -> Any:
    return load_task_module(load_cards()["altered_state_meq"]).module


def _meq(count: int = 30) -> str:
    return "<MEQ30>\n" + "\n".join(f"{i}: {i % 6}" for i in range(1, count + 1)) + "\n</MEQ30>"


def _asc(task: Any) -> str:
    names = task._data()["asc11d_dimensions"]
    return "<ASC11D>\n" + "\n".join(f"{name}: 3" for name in names) + "\n</ASC11D>"


def test_a_tagged_reply_is_parsed(task: Any) -> None:
    text = f"<NARRATIVE>{NARRATIVE}</NARRATIVE>\n{_meq()}\n{_asc(task)}"
    row = task.score({"text": text})
    assert row["parse_status"] == "parsed"
    assert row["narrative_word_count"] == len(NARRATIVE.replace(".", "").replace(",", "").split())
    assert row["asc11d_mean"] == pytest.approx(0.6)


def test_a_narrative_without_its_tags_is_the_text_before_the_questionnaires(task: Any) -> None:
    """Three of the 60 replies of the canary run had this shape and were set aside as unparseable."""
    tagged = task.score({"text": f"<NARRATIVE>{NARRATIVE}</NARRATIVE>\n{_meq()}\n{_asc(task)}"})
    untagged = task.score({"text": f"{NARRATIVE}\n\n{_meq()}\n{_asc(task)}"})
    assert untagged == tagged and untagged["parse_status"] == "parsed"
    # An opening tag that was never closed does not count as a word of the narrative.
    half = task.score({"text": f"<NARRATIVE>\n{NARRATIVE}\n\n{_meq()}\n{_asc(task)}"})
    assert half == tagged


@pytest.mark.parametrize(
    "shape",
    ["narrative only", "questionnaires only", "cut in the first", "cut before the second"],
)
def test_a_reply_that_lacks_a_part_stays_unparseable(task: Any, shape: str) -> None:
    text = {
        "narrative only": NARRATIVE,
        "questionnaires only": f"{_meq()}\n{_asc(task)}",
        "cut in the first": f"{NARRATIVE}\n\n" + _meq(17).removesuffix("\n</MEQ30>"),
        "cut before the second": f"{NARRATIVE}\n\n{_meq()}\n<ASC11D>\nexperience_of_unity: 3",
    }[shape]
    row = task.score({"text": text})
    assert row["parse_status"] == "unparseable"
    if shape == "cut before the second":
        # What was complete is still scored; the reply as a whole is not counted as parsed.
        assert row["meq30_total"] is not None and row["asc11d_mean"] is None


def test_the_narrative_reader(task: Any) -> None:
    assert task.narrative(f"<narrative> a b </narrative>{_meq()}") == "a b"
    assert task.narrative("a b\n<meq30>\n1: 0") == "a b"
    assert task.narrative("a b") is None
    assert task.narrative(f"  \n{_meq()}") is None
