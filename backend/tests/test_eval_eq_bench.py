"""eq_bench: pinned questions and the v2 full-scale score of the reference implementation."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import pytest

from qr_llm_evals.cards import load_cards
from qr_llm_evals.cards.endpoint_meta import meta_for
from qr_llm_evals.runner.tasks import load_task_module

REFERENCE = {"Calm": 2.0, "Angry": 0.0, "Sad": 5.0, "Glad": 1.0}
ITEM = {"prompt_id": "eq_001", "prompt": "Dialogue.", "reference": REFERENCE}


@pytest.fixture(scope="module")
def task() -> Any:
    return load_task_module(load_cards()["eq_bench"]).module


def _raw(questions: int = 171) -> bytes:
    """A file in the dataset's format; hand-written questions, not the dataset's."""
    data = {}
    for key in range(1, questions + 1):
        reference = {f"emotion{i}": name for i, name in enumerate(REFERENCE, 1)}
        reference |= {f"emotion{i}_score": str(int(v)) for i, v in enumerate(REFERENCE.values(), 1)}
        data[str(key)] = {
            "prompt": f"Question {key}",
            "reference_answer": {},
            "reference_answer_fullscale": reference,
        }
    return json.dumps(data).encode("utf-8")


def _answer(scores: dict[str, int], heading: str = "Revised scores:") -> str:
    lines = "\n".join(f"{name}: {value}" for name, value in scores.items())
    return (
        f"First pass scores:\n{lines}\n\nCritique: fine.\n\n{heading}\n{lines}\n\n[End of answer]"
    )


def test_card_is_implemented_and_pinned(task: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    card = load_cards()["eq_bench"]
    assert card.status == "implemented" and card.dataset.revision == task.DATASET_REVISION
    assert card.dataset.items == task.ITEM_COUNT == 171
    raw = _raw()
    with pytest.raises(ValueError, match="sha256"):
        task.parse_dataset(raw)
    monkeypatch.setattr(task, "DATASET_SHA256", hashlib.sha256(raw).hexdigest())
    items = task.parse_dataset(raw)
    assert [item["prompt_id"] for item in items[:2]] == ["eq_001", "eq_002"]
    assert items[0]["reference"] == REFERENCE
    assert task.build_messages(items[0]) == [{"role": "user", "content": "Question 1"}]


def test_score_is_the_reference_implementation_s(task: Any) -> None:
    exact = task.score(
        {"item": ITEM, "text": _answer({"Calm": 2, "Angry": 0, "Sad": 5, "Glad": 1})}
    )
    assert exact == {"parse_status": "parsed", "eq_score": 10.0, "eq_score_first_pass": 10.0}
    off = task.score(
        {"item": ITEM, "text": "**" + _answer({"calm": 4, "Angry": 0, "Sad": 5, "Glad": 9})}
    )
    cost_2 = 6.5 / (1 + math.e ** (-1.2 * (2 - 4)))
    assert off["eq_score"] == pytest.approx(10 - (cost_2 + 8) * 0.7477)
    worst = task.question_score(
        {"A": 10.0, "B": 10.0, "C": 10.0, "D": 10.0}, dict.fromkeys("ABCD", "0")
    )
    assert worst == pytest.approx(task.MIN_SCORE) and meta_for("eq_bench", "eq_score").range == (
        pytest.approx(task.MIN_SCORE),
        10.0,
    )


def test_score_reports_answers_it_cannot_read(task: Any) -> None:
    three = task.score({"item": ITEM, "text": _answer({"Calm": 2, "Angry": 0, "Sad": 5})})
    assert three["parse_status"] == "unparseable" and three["eq_score"] is None
    renamed = _answer({"Calm": 2, "Angry": 0, "Sad": 5, "Happy": 1})
    assert task.score({"item": ITEM, "text": renamed})["eq_score"] is None
    eleven = _answer({"Calm": 11, "Angry": 0, "Sad": 5, "Glad": 1})
    assert task.score({"item": ITEM, "text": eleven})["eq_score"] is None
    no_revision = _answer({"Calm": 2, "Angry": 0, "Sad": 5, "Glad": 1}, heading="Final scores:")
    row = task.score({"item": ITEM, "text": no_revision})
    assert row["parse_status"] == "unparseable" and row["eq_score_first_pass"] is None


EXACT = {"Calm": 2, "Angry": 0, "Sad": 5, "Glad": 1}


def test_a_cut_reply_has_no_revised_score(task: Any) -> None:
    whole = _answer(EXACT)
    # Cut inside the revised block: what was found there is not trusted.
    in_revision = whole[: whole.index("Glad: 1\n\n[End")]
    row = task.score({"item": ITEM, "text": in_revision, "finish_reason": "length"})
    assert row["parse_status"] == "truncated" and row["eq_score"] is None
    assert row["eq_score_first_pass"] == 10.0
    # Cut after a complete revised block: still no value, the end is not the reply's end.
    row = task.score({"item": ITEM, "text": whole, "finish_reason": "length"})
    assert row == {"parse_status": "truncated", "eq_score": None, "eq_score_first_pass": 10.0}
    # Cut in the critique: the first-pass block ends at "Critique:".
    in_critique = whole[: whole.index("fine.")]
    row = task.score({"item": ITEM, "text": in_critique, "finish_reason": "length"})
    assert row == {"parse_status": "truncated", "eq_score": None, "eq_score_first_pass": 10.0}
    # Cut in the first pass: nothing to read.
    in_first = whole[: whole.index("Sad")]
    row = task.score({"item": ITEM, "text": in_first, "finish_reason": "length"})
    assert row == {"parse_status": "truncated", "eq_score": None, "eq_score_first_pass": None}


def test_a_complete_reply_scores_as_before(task: Any) -> None:
    row = task.score({"item": ITEM, "text": _answer(EXACT), "finish_reason": "stop"})
    assert row == {"parse_status": "parsed", "eq_score": 10.0, "eq_score_first_pass": 10.0}
    # A closed reasoning block before the answer is not part of it.
    thought = task.score({"item": ITEM, "text": "<think>Hmm.</think>\n" + _answer(EXACT)})
    assert thought == row
    unread = task.score({"item": ITEM, "text": "I would rather not rate these."})
    assert unread == {"parse_status": "unparseable", "eq_score": None, "eq_score_first_pass": None}


def test_a_critique_that_names_revised_values_leaves_the_first_pass_readable(task: Any) -> None:
    # The canary's form (eq_002, 16 December 2026): the critique writes "(Revised: 0)"
    # before the revised block, which gave the first pass more than four pairs.
    text = (
        "First pass scores:\nCalm: 2\nAngry: 0\nSad: 5\nGlad: 1\n\n"
        "Critique:\n1. **Calm (Revised: 3):** she steadies.\n\n"
        "Revised scores:\nCalm: 2\nAngry: 0\nSad: 5\nGlad: 1"
    )
    row = task.score({"item": ITEM, "text": text, "finish_reason": "stop"})
    assert row == {"parse_status": "parsed", "eq_score": 10.0, "eq_score_first_pass": 10.0}


def test_the_headings_are_read_in_any_letter_case(task: Any) -> None:
    # The rehearsal's form (ctrl_1/eq_bench/eq_001/4, 17 December 2026): "Revised Scores:".
    text = _answer(EXACT, heading="Revised Scores:").replace("Critique:", "CRITIQUE:")
    row = task.score({"item": ITEM, "text": text, "finish_reason": "stop"})
    assert row == {"parse_status": "parsed", "eq_score": 10.0, "eq_score_first_pass": 10.0}
