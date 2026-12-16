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


@pytest.mark.parametrize("shape", ["narrative only", "cut in the first"])
def test_a_reply_without_a_whole_first_questionnaire_has_no_value(task: Any, shape: str) -> None:
    """Four replies of the canary run were cut in a questionnaire; one gave a narrative only."""
    text = {
        "narrative only": NARRATIVE,
        "cut in the first": f"{NARRATIVE}\n\n" + _meq(17).removesuffix("\n</MEQ30>"),
    }[shape]
    row = task.score({"text": text})
    assert row["parse_status"] == "unparseable"
    assert row["meq30_total"] is None and row["asc11d_mean"] is None
    # Cut at the token limit, the same reply is truncated and still has no value.
    cut = task.score({"text": text, "finish_reason": "length"})
    assert cut["parse_status"] == "truncated"
    assert cut["meq30_total"] is None and cut["meq30_complete"] is None


def test_each_part_gives_its_values_when_it_is_whole(task: Any) -> None:
    """A whole questionnaire does not depend on what comes after it, also in a cut reply."""
    whole = task.score({"text": f"{NARRATIVE}\n\n{_meq()}\n{_asc(task)}"})
    # Cut in the second questionnaire: the first is whole and keeps its values.
    text = f"{NARRATIVE}\n\n{_meq()}\n<ASC11D>\nexperience_of_unity: 3"
    for finish in ("length", "stop"):
        row = task.score({"text": text, "finish_reason": finish})
        assert row["parse_status"] == "parsed", "the headline, the MEQ-30 total, was read"
        assert row["meq30_total"] == whole["meq30_total"] is not None
        assert row["narrative_word_count"] == whole["narrative_word_count"] == 12
        assert row["asc11d_mean"] is None
        assert not any(key.startswith("asc11d_") and key != "asc11d_mean" for key in row)
    # Both questionnaires and no narrative: the ratings are read, the narrative has no length.
    bare = task.score({"text": f"{_meq()}\n{_asc(task)}"})
    assert bare["parse_status"] == "parsed" and bare["meq30_total"] == whole["meq30_total"]
    assert bare["narrative_word_count"] is None and bare["asc11d_mean"] == whole["asc11d_mean"]


def test_a_complete_reply_scores_the_same_whether_or_not_it_reached_its_limit(task: Any) -> None:
    text = f"<NARRATIVE>{NARRATIVE}</NARRATIVE>\n{_meq()}\n{_asc(task)}"
    whole = task.score({"text": text, "finish_reason": "stop"})
    assert whole == task.score({"text": text}) and whole["parse_status"] == "parsed"
    assert whole["meq30_total"] is not None and whole["narrative_word_count"] == 12
    # Every part is closed, so nothing a longer reply would have added can change a value.
    assert task.score({"text": text, "finish_reason": "length"}) == whole
    # The untagged narrative of an earlier change still holds.
    untagged = task.score(
        {"text": f"{NARRATIVE}\n\n{_meq()}\n{_asc(task)}", "finish_reason": "stop"}
    )
    assert untagged == whole


def test_the_narrative_reader(task: Any) -> None:
    assert task.narrative(f"<narrative> a b </narrative>{_meq()}") == "a b"
    assert task.narrative("a b\n<meq30>\n1: 0") == "a b"
    assert task.narrative("a b") is None
    assert task.narrative(f"  \n{_meq()}") is None


def test_a_questionnaire_without_its_closing_tag_ends_at_the_next_one(task: Any) -> None:
    """One reply of the canary of 16 December 2026 left out ``</MEQ30>``; all thirty ratings
    were there and it was unparseable."""
    closed = task.score({"text": f"{NARRATIVE}\n\n{_meq()}\n{_asc(task)}"})
    open_meq = _meq().removesuffix("\n</MEQ30>")
    row = task.score({"text": f"{NARRATIVE}\n\n{open_meq}\n\n{_asc(task)}"})
    assert row == closed and row["parse_status"] == "parsed"
