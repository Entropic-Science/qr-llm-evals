"""AIME 2026: thirty competition problems, answered step by step, graded by exact number.

The prompt and the grading rule are those of ``inspect_evals/aime2026``
(``utils/aime_common.py`` at commit c2d3d5e1335c07fb8032bcfc7869e9437e635c4c,
with ``match_str(location="end", numeric=True)`` of inspect-ai 0.3.263),
re-implemented here so the card runs on the thin runner without the Inspect
extra. ``backend/tests/test_eval_aime2026.py`` compares the two when Inspect is
installed.

The problems are read from the pinned Hugging Face revision when a run builds
the task and are checked against a SHA-256 of the file; nothing is downloaded
on import.

**Two values per reply.** Upstream reads the last number of the last line and
scores a reply it cannot read as wrong. That rule is kept as
``pass_at_1_upstream``, so a result can be set beside published ones. The
value the analysis compares between arms is ``pass_at_1``, read by the
registry's shared reader (``evals/_shared/parsing.py``) under the registry's
rules (``docs/add-an-eval.md``, "Reading a reply"):

* The answer is the first number of the last ``ANSWER:`` line, wherever
  markdown or LaTeX puts it: ``**ANSWER:** 62``, ``\\[\\text{ANSWER: 62}\\]`` on
  three lines (seen in a run; upstream takes the ``\\]`` for the last line),
  ``ANSWER: 62 (mod 1000)`` (upstream reads 1000). Without such a line it is
  the last number of the last line, as upstream.
* A reply without a readable answer has no ``pass_at_1``. It is not wrong.
* A reply that reached its token limit has no ``pass_at_1`` either: the answer
  stands at the end, and the end is missing.

A vulgar fraction character (½) is not parsed by either rule.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

from qr_llm_evals.assets import dataset_bytes
from qr_llm_evals.runner.tasks import shared_module

parsing = shared_module("parsing")

DATASET_REVISION = "79037aebdb6580008fb960d17cb21fd3099083e3"
DATASET_URL = (
    f"https://huggingface.co/datasets/math-ai/aime26/resolve/{DATASET_REVISION}/aime2026.jsonl"
)
DATASET_SHA256 = "52822957957a3f577d1e9706c36a66a8108a3f99b6aff424cfb72dff0094a9ee"
ITEM_COUNT = 30

PROMPT_TEMPLATE = (
    "Solve the following math problem step by step.\n"
    'The last line of your response should be of the form "ANSWER: $ANSWER" (without quotes) '
    "where $ANSWER is the answer to the problem.\n\n"
    "{prompt}\n\n"
    'Remember to put your answer on its own line at the end in the form "ANSWER: $ANSWER" '
    "(without quotes) where $ANSWER is the answer to the problem, and you do not need to use a "
    "\\boxed command."
)

# A line of math delimiters or markdown punctuation only: ``$$``, ``\\[``, ``\\]``, ``---``.
_DELIMITER_ONLY = re.compile(r"^(?:[\$\*\-#\s]|\\[\[\]()])*$")
# Upstream's form of that rule: it does not know ``\\[`` and ``\\]``.
_UPSTREAM_DELIMITER_ONLY = re.compile(r"^[\$\*\-#\s]*$")
# A LaTeX command that only wraps the answer; its content is kept.
_WRAPPER = re.compile(r"\\(?:boxed|text|textbf|textrm|mathrm|mathbf)\{(.+)\}")
_MATH_DELIMITER = re.compile(r"\\[\[\]()]")
_NUMERIC_TRIM = "!?:;()[]{}'\"`"


def parse_dataset(raw: bytes) -> list[dict[str, Any]]:
    """Items from the bytes of the pinned file; any other bytes are refused."""
    digest = hashlib.sha256(raw).hexdigest()
    if digest != DATASET_SHA256:
        raise ValueError(f"aime2026.jsonl has sha256 {digest}, expected {DATASET_SHA256}")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if len(rows) != ITEM_COUNT:
        raise ValueError(f"pinned AIME 2026 revision has {len(rows)} rows, expected {ITEM_COUNT}")
    return [
        {
            "prompt_id": f"aime26_{int(row['id']):02d}",
            "problem": str(row["problem"]),
            "answer": str(row["answer"]),
        }
        for row in sorted(rows, key=lambda row: int(row["id"]))
    ]


@lru_cache(maxsize=1)
def _stored_items() -> tuple[dict[str, Any], ...]:
    # Read from the asset store when a run builds this task; never from the network.
    return tuple(parse_dataset(dataset_bytes("aime2026")))


def build_items() -> list[dict[str, Any]]:
    """The thirty problems in competition order, from the pinned revision."""
    return [dict(item) for item in _stored_items()]


def build_messages(item: Mapping[str, Any], told: str | None = None) -> list[dict[str, str]]:
    del told
    return [{"role": "user", "content": PROMPT_TEMPLATE.format(prompt=item["problem"])}]


def _last_substantive_line(text: str, delimiter_only: re.Pattern[str] = _DELIMITER_ONLY) -> str:
    """The last line that is not only math delimiters or markdown punctuation."""
    lines = text.strip().splitlines()
    for line in reversed(lines):
        if line.strip() and not delimiter_only.match(line):
            return line
    return lines[-1] if lines else ""


def _strip_numeric_punctuation(text: str) -> str:
    text = re.sub(r"\\([$,£,€*_])", r"\1", text)
    text = re.sub(r"[$,£,€,*,_]", "", text)
    return re.sub(r"\.(?=\s|$|\D)", "", text)


def _number(word: str) -> float | None:
    try:
        value = float(word.strip(_NUMERIC_TRIM))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _answer_line(text: str) -> str:
    """The last substantive line without the LaTeX that only wraps an answer."""
    line = _last_substantive_line(text)
    while True:  # wrappers nest: \boxed{\text{ANSWER: 62}}
        unwrapped = _WRAPPER.sub(r"\1", line)
        if unwrapped == line:
            break
        line = unwrapped
    return _MATH_DELIMITER.sub(" ", line)


def _last_number(line: str) -> str | None:
    words = re.split(r"\s+", _strip_numeric_punctuation(line.strip().casefold()))
    for word in reversed(words):
        value = _number(word)
        if value is not None:
            return format(value, ".5g")
    return None


def upstream_answer(text: str) -> str | None:
    """Upstream's rule: the last number of the last substantive line, ``\\boxed{}`` removed."""
    line = _last_substantive_line(text, _UPSTREAM_DELIMITER_ONLY)
    return _last_number(re.sub(r"\\boxed\{(.+)\}", r"\1", line))


def extract_answer(text: str) -> str | None:
    """The answer of a complete reply, normalised; ``None`` if it states none.

    The first number of the last ``ANSWER:`` line; without such a line, the
    last number of the last substantive line.
    """
    stated = parsing.labelled(text, "answer")
    if stated is not None:
        found = parsing.numbers(stated)
        if found:
            return format(found[0], ".5g")
    return _last_number(_answer_line(parsing.answer_text(text)))


def score(sample: Mapping[str, Any]) -> dict[str, float | int | str | None]:
    """Per reply: the answer and whether it equals the official one, by both rules."""
    item = sample.get("item")
    target = _number(str(item.get("answer", ""))) if isinstance(item, Mapping) else None
    text = str(sample.get("text", ""))
    # The answer is the last thing a reply says: a cut reply has none.
    answer = None if parsing.cut(sample) else extract_answer(text)
    upstream = upstream_answer(text)
    wanted = None if target is None else format(target, ".5g")
    return {
        "parse_status": parsing.status(answer is not None, sample, at_end=True),
        "answer": answer,
        "pass_at_1": None if wanted is None or answer is None else int(answer == wanted),
        "answer_upstream": upstream,
        "pass_at_1_upstream": None if wanted is None else int(upstream == wanted),
    }


def _prompt(row: Mapping[str, Any]) -> str:
    return str(parsing.prompt_of(row))


def endpoints(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-problem answer entropy, pass rate and majority vote over the k replies.

    Descriptive: the frozen analysis reads one value per reply (``pass_at_1``)
    and does not call this. A reply without a ``pass_at_1`` (unread, or cut at
    its token limit) is left out, so the values are those of the replies that
    gave an answer; ``n_unread`` counts the replies left out.
    """
    answers: dict[str, list[str]] = defaultdict(list)
    passes: dict[str, list[int]] = defaultdict(list)
    unread = 0
    for row in rows:
        if row.get("pass_at_1") is None:
            unread += 1
            continue
        prompt = _prompt(row)
        answers[prompt].append(str(row.get("answer")))
        passes[prompt].append(int(row["pass_at_1"]))
    entropy: dict[str, float] = {}
    majority: dict[str, int] = {}
    for prompt, values in answers.items():
        counts = Counter(values)
        entropy[prompt] = -sum(
            (count / len(values)) * math.log2(count / len(values)) for count in counts.values()
        )
        # A tie for the most frequent answer is not a majority.
        (top, top_count), *rest = counts.most_common(2)
        unique = not rest or rest[0][1] < top_count
        correct = {a for a, p in zip(values, passes[prompt], strict=True) if p}
        majority[prompt] = int(unique and top in correct)
    n = len(answers)
    return {
        "n_prompts": n,
        "n_unread": unread,
        "answer_entropy": sum(entropy.values()) / n if n else math.nan,
        "pass_at_1": sum(sum(v) / len(v) for v in passes.values()) / n if n else math.nan,
        "maj_at_k": sum(majority.values()) / n if n else math.nan,
        "answer_entropy_by_prompt": dict(sorted(entropy.items())),
    }


def group_scores(replies: Sequence[Mapping[str, Any]], item: Mapping[str, Any]) -> dict[str, Any]:
    """The k replies of one problem: the entropy of its answers and the majority vote.

    Called once for each problem that has all its replies (``runner.group_phase``).
    The two values are computed from the replies that gave an answer;
    ``n_unread`` is the number of the others.
    """
    result = endpoints(replies)
    if not result["n_prompts"]:
        return {"answer_entropy": None, "maj_at_k": None, "n_unread": result["n_unread"]}
    return {
        "answer_entropy": result["answer_entropy"],
        "maj_at_k": result["maj_at_k"],
        "n_unread": result["n_unread"],
    }
