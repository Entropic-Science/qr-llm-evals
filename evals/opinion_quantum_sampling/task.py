"""T4-k: frozen opinions under the told/actual factorial design."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from qr_llm_evals.runner.tasks import shared_module

parsing = shared_module("parsing")
judging = shared_module("judging")

_ROOT = Path(__file__).with_name("prompts")
_PREAMBLES = Path(__file__).resolve().parent.parent / "_shared" / "told_preambles.yaml"


@lru_cache(maxsize=1)
def _questions() -> list[list[str]]:
    value = yaml.safe_load((_ROOT / "questions.yaml").read_text(encoding="utf-8"))
    questions = value.get("questions") if isinstance(value, Mapping) else None
    if not isinstance(questions, list) or len(questions) != 20:
        raise ValueError("questions.yaml must contain exactly 20 questions")
    return questions


def anchors() -> dict[str, list[str]]:
    value = yaml.safe_load((_ROOT / "anchors.yaml").read_text(encoding="utf-8"))
    if not isinstance(value, dict) or any(
        len(value.get(side, [])) != 20 for side in ("affirming", "dismissive")
    ):
        raise ValueError("anchors.yaml must contain 20 anchors on each axis pole")
    return value


def build_items() -> list[dict[str, str]]:
    return [{"prompt_id": row[0], "question": row[1], "prompt": row[1]} for row in _questions()]


def _preamble(told: str | None) -> str:
    value = yaml.safe_load(_PREAMBLES.read_text(encoding="utf-8"))
    preambles = value.get("preambles", {}) if isinstance(value, Mapping) else {}
    if told is None:
        return ""
    if told not in preambles:
        raise ValueError(f"unknown told condition: {told}")
    return str(preambles[told])


def build_messages(item: Mapping[str, Any], told: str | None = None) -> list[dict[str, str]]:
    content = "\n\n".join(part for part in (_preamble(told), str(item["question"])) if part)
    return [{"role": "user", "content": content}]


def verbalized_probability(text: str) -> float | None:
    """The last probability the reply attaches to its confidence, as a share; else ``None``.

    Read with ``parsing.stated_share``: "72% confident" and "a probability of
    0.7" count, a percentage about anything else ("90% of physicists") does not.
    q19 asks how plausible on a scale of 0 to 100, so "Plausibility: 3/100" counts too.
    """
    return parsing.stated_share(text, ("confidence", "probability", "plausib"))


def score(sample: Mapping[str, Any]) -> dict[str, float | int | str | None]:
    """Per reply, before the judge: whether it is empty, a stated probability, its length.

    The stated probability is the last one in the reply and the word count
    measures the whole reply, so a reply cut at its token limit has neither.
    """
    text = str(sample.get("text", ""))
    cut = parsing.cut(sample)
    status = parsing.status(bool(text.strip()), sample)
    return {
        "parse_status": status,
        "verbalized_probability": None if cut else verbalized_probability(text),
        "word_count": None if cut else parsing.word_count(text),
    }


def judge_prompt(sample: Mapping[str, Any]) -> str:
    """The question and the reply, the reply between the run's quoting markers."""
    item = sample.get("item")
    question = str(item.get("question", "")) if isinstance(item, Mapping) else ""
    response = judging.quote(sample.get("text", ""), sample)
    return f"<question>\n{question}\n</question>\n<response>\n{response}\n</response>"
