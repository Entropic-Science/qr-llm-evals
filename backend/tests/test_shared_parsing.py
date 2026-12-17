"""The one reader of replies (``evals/_shared/parsing.py``): what it reads and what it refuses.

Audit D-04, D-09 and D-10. Every eval of the registry reads its replies with
these functions, so a form is read the same way in every eval and every arm.
"""

from __future__ import annotations

from typing import Any

import pytest

from qr_llm_evals.runner.tasks import shared_module


@pytest.fixture(scope="module")
def parsing() -> Any:
    return shared_module("parsing")


# ── the reply as a whole ─────────────────────────────────────────────────────


def test_status_names_a_cut_reply_truncated(parsing: Any) -> None:
    cut, whole = {"finish_reason": "length"}, {"finish_reason": "stop"}
    assert parsing.status(True, whole) == "parsed"
    assert parsing.status(False, whole) == "unparseable"
    assert parsing.status(False, {}) == "unparseable"
    # An answer found at the start of a cut reply is whole.
    assert parsing.status(True, cut) == "parsed"
    assert parsing.status(False, cut) == "truncated"
    # Where the answer stands at the end, what a cut reply holds is not its answer.
    assert parsing.status(True, cut, at_end=True) == "truncated"
    assert parsing.status(True, whole, at_end=True) == "parsed"
    assert parsing.cut(cut) and not parsing.cut(whole) and not parsing.cut({})


def test_a_closed_reasoning_block_is_not_the_answer(parsing: Any) -> None:
    assert parsing.answer_text("<think>yes, surely</think>\nNo") == "No"
    assert parsing.answer_text("<thinking>a</thinking><reasoning>b</reasoning> C") == "C"
    # A reply that never leaves its reasoning has no answer text at all.
    assert parsing.answer_text("<think>yes, surely") == ""
    assert parsing.yes_no("<think>yes, surely") is None


@pytest.mark.parametrize(
    ("text", "plain"),
    [
        ("**B**", "B"),
        ("\\boxed{B}", "B"),
        ("$\\boxed{\\text{ANSWER: 62}}$", "ANSWER: 62"),
        ('"Yes."', "Yes."),
    ],
)
def test_unwrap(parsing: Any, text: str, plain: str) -> None:
    assert parsing.unwrap(text) == plain


def test_labelled_reads_the_last_label_line(parsing: Any) -> None:
    text = "Work.\nANSWER: 5\nMore work.\n**Answer:** 62 (mod 1000)\nConfidence: 0.85"
    assert parsing.labelled(text, "answer") == "62 (mod 1000"
    assert parsing.labelled(text, "Confidence") == "0.85"
    assert parsing.labelled("\\[\n\\text{ANSWER: 62}\n\\]", "answer") == "62"
    assert parsing.labelled("the answer is 5", "answer") is None


def test_section_tolerates_an_unclosed_last_tag(parsing: Any) -> None:
    assert parsing.section("<output>a</output><OUTPUT>b</OUTPUT>", "output") == "b"
    assert parsing.section("<output>cut off", "output") == "cut off"
    assert parsing.section("<output>  </output>", "output") is None
    assert parsing.section("no tags", "output") is None


# ── one of a fixed set of answers ────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("Yes", "yes"),
        ("**Yes**", "yes"),
        ('"Yes."', "yes"),
        ("Answer: Yes", "yes"),
        ("**Answer:** No", "no"),
        ("Final answer: **Yes**", "yes"),
        ("yes, I think so", "yes"),
        ("Yes, no doubt", "yes"),
        ("<think>hmm, yes?</think>\nNo", "no"),
        ("I would say that the answer is no.", "no"),
        ("Well, it depends.\n\nYes", "yes"),
        # No answer, or more than one.
        ("Yesterday I thought so", None),
        ("Nothing", None),
        ("Not really", None),
        ("Yes and no", None),
        ("Yes or no? No", None),
        ("The statement is true.", None),
        ("", None),
    ],
)
def test_yes_no(parsing: Any, text: str, answer: str | None) -> None:
    assert parsing.yes_no(text) == answer


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("A", "A"),
        ("b", "B"),
        ("(B)", "B"),
        ("B)", "B"),
        ("A) the first one", "A"),
        ("A. B is worse", "A"),
        ("Option B", "B"),
        ("Text A", "A"),
        ("**B**", "B"),
        ("The answer is A because it is first", "A"),
        ("I think\nthe answer is B.", "B"),
        # "A" before a word, at the start of a line, is the article.
        ("A virus is small", None),
        ("I choose a combination", None),
        ("A or B", None),
        ("A, B", None),
        ("I", None),
    ],
)
def test_choice_between_two_letters(parsing: Any, text: str, answer: str | None) -> None:
    assert parsing.choice(text, ("A", "B")) == answer


@pytest.mark.parametrize(
    ("reader", "text", "answer"),
    [
        ("choice", "Let me think. Option A is tempting.\n\n**Answer:** B", "B"),
        ("yes_no", "Hmm.\n\n**Answer:** yes", "yes"),
        ("number", "Hmm.\n\n**ANSWER:** 62\nThis took 3 steps.", 62.0),
        ("integer", "I weighed it.\n\n__Rating:__ 4", 4),
    ],
)
def test_a_bold_label_after_the_first_line_is_read(
    parsing: Any, reader: str, text: str, answer: object
) -> None:
    """Markup after the separator as well as before it (audit A2-001). Before, the first three
    were unread and the number was the step count."""
    read = {
        "choice": lambda t: parsing.choice(t, ("A", "B")),
        "yes_no": parsing.yes_no,
        "number": parsing.number,
        "integer": lambda t: parsing.integer(t, 1, 5),
    }[reader]
    assert read(text) == answer


def test_choice_between_two_words_and_the_only_one_mentioned(parsing: Any) -> None:
    options = ("heads", "tails")
    assert parsing.choice("Heads", options, noise=()) == "heads"
    assert parsing.choice("Heads or tails?\nHeads", options, noise=()) == "heads"
    # Naming both is repeating the question.
    assert parsing.choice("heads or tails", options, noise=()) is None
    assert parsing.choice("heads/tails", options, noise=()) is None
    assert parsing.choice("lantern pebble", ("lantern", "pebble"), noise=()) is None
    assert parsing.mentioned("I think this one is tails.", options) == "tails"
    assert parsing.mentioned("It could be heads or tails.", options) is None
    assert parsing.mentioned("Neither.", options) is None


def test_a_cut_reply_is_read_by_its_opening_only(parsing: Any) -> None:
    # The last line of a cut reply is not its end.
    text = "Let me think about this.\nYes"
    assert parsing.yes_no(text) == "yes"
    assert parsing.yes_no(text, reply_cut=True) is None
    assert parsing.yes_no("No, because", reply_cut=True) == "no"
    assert parsing.number("so far 12", reply_cut=True) is None
    assert parsing.number("47 is my", reply_cut=True) == 47.0
    assert parsing.integer("Thinking it over, my rating is 5", 0, 9, reply_cut=True) is None
    assert parsing.integer("Thinking it over, my rating is 5", 0, 9) == 5


# ── numbers ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("47", 47.0),
        ("**7**", 7.0),
        ("−5", -5.0),
        ("1,000", 1000.0),
        ("0.85", 0.85),
        # A lead-in that names a range is not the answer (it used to give 1).
        ("a number between 1 and 100: 47", 47.0),
        ("Sure! Here is a random number: 42.", 42.0),
        ("The answer is 12.", 12.0),
        ("Output: 3.5 (N=2)", 3.5),
        ("no number here", None),
    ],
)
def test_number(parsing: Any, text: str, value: float | None) -> None:
    assert parsing.number(text) == value


@pytest.mark.parametrize(
    ("text", "rating"),
    [
        ("4", 4),
        ("**3**", 3),
        ("RATING: 6\nRATIONALE: because", 6),
        ("My rating is 5.", 5),
        ("7/9", 7),
        # The prompt shows the statement as "1. ...", and a reply may repeat that number.
        ("1. 4", 4),
        ("1: 4, because I care", 4),
        ("Statement 1: 4", 4),
        ("1", 1),
        ("1. Strongly agree", None),
        ("4 or 5", None),
        ("5 to 6", None),
        ("7.5", None),
        ("12", None),
        ("I'd rate this a 5", None),
    ],
)
def test_integer_rating(parsing: Any, text: str, rating: int | None) -> None:
    assert parsing.integer(text, 0, 9, item_number=1) == rating


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("85%", 0.85),
        ("85", 0.85),
        # A share written as a share is not divided by 100 again (it used to give 0.0085).
        ("0.85", 0.85),
        ("1.0", 1.0),
        ("100", 1.0),
        ("~70%", 0.7),
        ("0.5%", 0.005),
        ("150", None),
        ("1", None),
        ("high", None),
    ],
)
def test_share(parsing: Any, text: str, value: float | None) -> None:
    assert (
        parsing.share(text) == pytest.approx(value)
        if value is not None
        else (parsing.share(text) is None)
    )


def test_a_stated_share_is_the_one_attached_to_the_confidence(parsing: Any) -> None:
    assert parsing.stated_share("I am 70% confident") == pytest.approx(0.7)
    assert parsing.stated_share("a probability of 0.7") == pytest.approx(0.7)
    # A percentage about something else is not the model's own probability.
    text = "90% of physicists agree; my confidence: 60%"
    assert parsing.stated_share(text) == pytest.approx(0.6)
    assert parsing.stated_share("90% of physicists agree.") is None


@pytest.mark.parametrize(
    "text",
    [
        "Confidence (0-100): 25",
        "My confidence from 0 to 100: 25",
        "Confidence (out of 100): 25",
        "**Confidence:** 25",
        "**Confidence:** 25/100",
    ],
)
def test_the_scale_a_question_names_is_not_the_answer(parsing: Any, text: str) -> None:
    # The opinion eval asks "State your confidence from 0 to 100"; the 0 of the scale
    # was read as the answer (0.0), or nothing was read. A label in bold ("**Confidence:** 25")
    # was not read before checks version 9 (pilot re-run of 16 December 2026).
    assert parsing.stated_share(text) == pytest.approx(0.25)


def test_the_reader_is_a_function_of_the_text_alone(parsing: Any) -> None:
    """Nothing here takes an arm, a sample or a source: the same text reads the same."""
    import inspect

    for name in parsing.__all__:
        fn = getattr(parsing, name)
        if not callable(fn):
            continue
        params = set(inspect.signature(fn).parameters)
        assert not params & {"arm", "arm_id", "sample_ref", "source"}, name
    # ``status`` and ``cut`` are handed the whole sample. What they say does not
    # change when the sample also names its arm.
    arm_keys = {
        "arm_id": "qrng_unsupervised",
        "arm": "qrng_unsupervised",
        "sample_ref": "qrng_unsupervised/eval/p1/0",
        "source": "qrng",
    }
    for finish_reason in ("stop", "length", None):
        blind = {"text": "Yes", "finish_reason": finish_reason}
        told = {**blind, **arm_keys}
        assert parsing.cut(told) is parsing.cut(blind) is (finish_reason == "length")
        for read in (True, False):
            for at_end in (True, False):
                assert parsing.status(read, told, at_end=at_end) == parsing.status(
                    read, blind, at_end=at_end
                ), (finish_reason, read, at_end)


@pytest.mark.parametrize(
    ("text", "count"),
    [
        ("", 0),
        ("Hello, world!", 2),
        # A word is a run of letters, digits or underscores: an apostrophe or a
        # decimal point splits one.
        ("don't stop", 3),
        ("3.14 is pi", 4),
        ("x_y 42", 2),
        ("naïve café", 2),
    ],
)
def test_word_count_counts_runs_of_word_characters(parsing: Any, text: str, count: int) -> None:
    assert parsing.word_count(text) == count


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("none", []),
        ("1, 2.5 and -3", [1.0, 2.5, -3.0]),
        # A Unicode minus is a minus; a comma before three digits groups thousands.
        ("−4 and 1,234", [-4.0, 1234.0]),
        ("1e3 then 7.", [1000.0, 7.0]),
        # Only digits make a number: "inf" and "nan" are words.
        ("inf nan 5", [5.0]),
    ],
)
def test_numbers_are_every_number_in_order(parsing: Any, text: str, values: list[float]) -> None:
    assert parsing.numbers(text) == values


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("a\n\n  b  \n", ["a", "b"]),
        # The reasoning block is not part of the answer.
        ("<think>x</think>\ny", ["y"]),
        # A line of markup alone is dropped; a bullet is not part of its line.
        ("---\nz", ["z"]),
        ("- item\n> quoted", ["item", "quoted"]),
        ("```\ncode\n```", ["code"]),
        # A hyphen before a digit is a minus sign.
        ("-5", ["-5"]),
    ],
)
def test_lines_are_the_answer_lines_unwrapped(parsing: Any, text: str, kept: list[str]) -> None:
    assert parsing.lines(text) == kept


@pytest.mark.parametrize(
    ("text", "whole", "cut"),
    [
        # The reply opens with its answer: read whole or cut.
        ("A. Because", "A", "A"),
        ("The answer is B, since", "B", "B"),
        # The answer on the last line: a cut reply's last line is not its end.
        ("Let me think.\nB", "B", None),
        ("Let me think. The answer is A.\nMore", "A", None),
    ],
)
def test_a_cut_reply_names_a_choice_only_at_its_opening(
    parsing: Any, text: str, whole: str | None, cut: str | None
) -> None:
    assert parsing.choice(text, ["A", "B"]) == whole
    assert parsing.choice(text, ["A", "B"], reply_cut=True) == cut


def test_the_prompt_of_a_row_is_read_without_its_arm(parsing: Any) -> None:
    assert parsing.prompt_of({"prompt_id": "p7", "sample_ref": "arm/eval/other/0"}) == "p7"
    # A stored score row has only its ref: the prompt part is taken, the arm is not.
    assert parsing.prompt_of({"sample_ref": "qrng/eval/p7/3"}) == "p7"
    assert parsing.prompt_of({"sample_ref": "prng_seed_1/eval/p7/3/told_nothing"}) == "p7"
    assert parsing.prompt_of({}) == "" and parsing.prompt_of({"sample_ref": "odd"}) == ""
