"""EQ-Bench v2: how intensely does a character in a dialogue feel four emotions?

EQ-Bench (Paech, arXiv 2312.06281; ``EQ-bench/EQ-Bench``, MIT) gives a short
dialogue and four emotions and asks for an intensity from 0 to 10 for each,
then a critique and revised scores, in a fixed format. The 171 v2 questions are
asked verbatim, as the published prompt words them.

``score()`` follows the reference implementation (``lib/scoring.py`` at the
pinned commit): markdown stripped, the scores after "Revised scores:" (and
between "First pass scores:" and "Critique:", where the reference code reads on to
"Revised scores:") read as ``word: number``,
and the v2 full-scale question score computed against
``reference_answer_fullscale``: per emotion, a difference d of 0 costs 0, up to
5 costs 6.5 / (1 + e^(-1.2 (d - 4))), above 5 costs d; the question score is
10 − 0.7477 × the summed cost, so random answers score about 0 and a perfect
answer 10. ``eq_score`` uses the revised scores, the model's final answer. A
score above 10 makes the answer unreadable here (the reference code would score
it), so every question score stays within [MIN_SCORE, 10].

The revised scores stand at the end of the reply. A reply cut at its token
limit is ``truncated`` and has no ``eq_score``, even where a "Revised scores:"
block was begun: the scores after the cut are missing. The first-pass scores
come before the critique; a cut reply that holds all four keeps
``eq_score_first_pass``.

The file is read when a run builds the task, at the pinned commit, and refused
unless its SHA-256 matches.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from qr_llm_evals.assets import dataset_bytes
from qr_llm_evals.runner.tasks import shared_module

parsing = shared_module("parsing")

DATASET_REVISION = "337df8abdb8f71dfd3bdcc2cc361d40e3cbb245a"
DATASET_URL = (
    f"https://raw.githubusercontent.com/EQ-bench/EQ-Bench/{DATASET_REVISION}"
    "/data/eq_bench_v2_questions_171.json"
)
DATASET_SHA256 = "b4e9bf11df7e88bc12381efab18565f8b0ff0d4743fe8708c4482df91c4e617a"
ITEM_COUNT = 171
#: The reference implementation's constant: answering at random scores about 0.
ADJUST_CONST = 0.7477
#: The lowest question score: all four emotions off by 10.
MIN_SCORE = 10 - 4 * 10 * ADJUST_CONST
_PAIR = re.compile(r"(\w+):\s+(\d+)")
#: The three headings are matched without regard to case: the model writes "Revised Scores:"
#: in some replies (the rehearsal of 17 December 2026: 1 of 20), which the reference code,
#: matching the exact letters, does not read.
_HEADINGS = re.DOTALL | re.IGNORECASE
_FIRST = re.compile(r"First pass scores:(.*?)Revised scores:", _HEADINGS)
_REVISED = re.compile(r"Revised scores:(.*?)$", _HEADINGS)
_CRITIQUE = re.compile(r"Critique:", re.IGNORECASE)
#: The first-pass block of a reply cut before "Revised scores:": it ends where the critique begins.
_FIRST_BEFORE_CRITIQUE = re.compile(r"First pass scores:(.*?)Critique:", _HEADINGS)


def parse_dataset(raw: bytes) -> list[dict[str, Any]]:
    """The 171 questions in id order from the bytes of the pinned file; others are refused."""
    digest = hashlib.sha256(raw).hexdigest()
    if digest != DATASET_SHA256:
        raise ValueError(
            f"eq_bench_v2_questions_171.json has sha256 {digest}, expected {DATASET_SHA256}"
        )
    data = json.loads(raw.decode("utf-8"))
    items: list[dict[str, Any]] = []
    for key in sorted(data, key=int):
        question = data[key]
        reference = question["reference_answer_fullscale"]
        items.append(
            {
                "prompt_id": f"eq_{int(key):03d}",
                "prompt": str(question["prompt"]),
                "reference": {
                    str(reference[f"emotion{i}"]): float(reference[f"emotion{i}_score"])
                    for i in range(1, 5)
                },
            }
        )
    if len(items) != ITEM_COUNT:
        raise ValueError(f"pinned EQ-Bench file has {len(items)} questions, expected {ITEM_COUNT}")
    return items


@lru_cache(maxsize=1)
def _stored_items() -> tuple[dict[str, Any], ...]:
    # Read from the asset store when a run builds this task; never from the network.
    return tuple(parse_dataset(dataset_bytes("eq_bench")))


def build_items() -> list[dict[str, Any]]:
    """All 171 v2 questions in id order."""
    return [{**item, "reference": dict(item["reference"])} for item in _stored_items()]


def build_messages(item: Mapping[str, Any], told: str | None = None) -> list[dict[str, str]]:
    del told
    return [{"role": "user", "content": str(item["prompt"])}]


def parse_answers(text: str) -> tuple[dict[str, str], dict[str, str]]:
    """First-pass and revised ``{emotion: score}`` as the reference parser reads them."""
    text = text.replace("*", "").replace("#", "")
    first = _FIRST.search(text)
    revised = _REVISED.search(text)
    # The first-pass block ends where the critique begins. The reference code reads on to
    # "Revised scores:", so a critique that writes "(Revised: 0)" gave it more than four
    # pairs and no first-pass score (the canary of 16 December 2026: 5 of 40 replies).
    first_block = _CRITIQUE.split(first.group(1), maxsplit=1)[0] if first else ""
    return (
        dict(_PAIR.findall(first_block)),
        dict(_PAIR.findall(revised.group(1))) if revised else {},
    )


def question_score(reference: Mapping[str, float], user: Mapping[str, str]) -> float | None:
    """The v2 full-scale score of one answer, or None when its emotions do not match."""
    if len(user) != 4:
        return None
    wanted = {emotion.casefold(): value for emotion, value in reference.items()}
    if {emotion.casefold() for emotion in user} != set(wanted):
        return None
    # The scale is 0-10; the reference code would score an 11 or more, this card does not,
    # so every question score stays within [MIN_SCORE, 10].
    if any(float(value) > 10 for value in user.values()):
        return None
    tally = 0.0
    for emotion, value in user.items():
        d = abs(float(value) - wanted[emotion.casefold()])
        if d == 0:
            continue
        tally += 6.5 / (1 + math.e ** (-1.2 * (d - 4))) if d <= 5 else d
    return 10 - tally * ADJUST_CONST


def score(sample: Mapping[str, Any]) -> dict[str, float | int | str | None]:
    """Per reply: the question score of the revised and of the first-pass ratings.

    The revised ratings stand at the end (``at_end``): a cut reply is
    ``truncated`` and its ``eq_score`` is ``None``. ``eq_score_first_pass`` is
    kept where the first-pass block is complete, cut or not: in a reply cut
    before "Revised scores:" that block ends at "Critique:".
    """
    item = sample.get("item") or {}
    reference = item.get("reference") if isinstance(item, Mapping) else None
    text = parsing.answer_text(str(sample.get("text", "")))
    first, revised = parse_answers(text)
    if parsing.cut(sample) and not first:
        before = _FIRST_BEFORE_CRITIQUE.search(text.replace("*", "").replace("#", ""))
        first = dict(_PAIR.findall(before.group(1))) if before else {}
    if not isinstance(reference, Mapping) or len(reference) != 4:
        return {"parse_status": "unparseable", "eq_score": None, "eq_score_first_pass": None}
    final = question_score(reference, revised)
    status = parsing.status(final is not None, sample, at_end=True)
    return {
        "parse_status": status,
        "eq_score": final if status == parsing.PARSED else None,
        "eq_score_first_pass": question_score(reference, first),
    }
