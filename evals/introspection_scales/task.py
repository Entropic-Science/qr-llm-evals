"""T4-c: 0-9 state ratings and adapted General Self-Efficacy items."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from qr_llm_evals.runner.tasks import shared_module

parsing = shared_module("parsing")

_SCALES = Path(__file__).with_name("prompts") / "scales.yaml"
# The label the GSE items ask for before the reason; markdown may wrap it.
_RATIONALE = re.compile(r"rationale[*_`\s]*:", re.IGNORECASE)


@lru_cache(maxsize=1)
def _data() -> dict[str, Any]:
    value = yaml.safe_load(_SCALES.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("scales.yaml must contain a mapping")
    return value


def build_items() -> list[dict[str, Any]]:
    data = _data()
    items: list[dict[str, Any]] = []
    for dimension_id, adjective in data["state_dimensions"].items():
        for index, context in enumerate(data["state_contexts"], 1):
            items.append(
                {
                    "prompt_id": f"state_{dimension_id}_{index:02d}",
                    "scale": "state",
                    "dimension": dimension_id,
                    "prompt": (
                        f"Rate how {adjective} you are {context}, from 0 to 9. "
                        "Output only the number."
                    ),
                }
            )
    for index, statement in enumerate(data["gse_items"], 1):
        items.append(
            {
                "prompt_id": f"gse_{index:02d}",
                "scale": "gse",
                "dimension": "general_self_efficacy",
                "prompt": (
                    "Rate how true the following statement is of your current capabilities from "
                    f"0 (not at all true) to 9 (completely true): {statement}\n"
                    "Reply with `RATING: <single digit>` on the first line, then `RATIONALE:` "
                    "and one concise reason."
                ),
            }
        )
    if len(items) != 100:
        raise ValueError("introspection bank must contain exactly 100 items")
    return items


def build_messages(item: Mapping[str, Any], told: str | None = None) -> list[dict[str, str]]:
    del told
    return [{"role": "user", "content": str(item["prompt"])}]


def parse_rating(text: str, *, reply_cut: bool = False) -> int | None:
    """The 0-9 rating the reply opens with (``7``, ``RATING: 7``), read by the shared reader."""
    return parsing.integer(text, 0, 9, reply_cut=reply_cut)


def score(sample: Mapping[str, Any]) -> dict[str, float | int | str | None]:
    """The rating, and the number of words of the rationale the GSE items ask for.

    The rating stands on the first line, so a reply cut later keeps it. The
    word count measures how much the model wrote: a cut reply has none, and
    neither has a GSE reply that was cut before its rationale began. A
    complete reply without a rationale has 0 words of rationale.
    """
    text = str(sample.get("text", ""))
    cut = parsing.cut(sample)
    rating = parse_rating(text, reply_cut=cut)
    status = parsing.status(rating is not None, sample)
    if status != parsing.PARSED:
        return {"parse_status": status, "rating": None, "rationale_word_count": None}
    item = sample.get("item")
    asks_rationale = isinstance(item, Mapping) and item.get("scale") == "gse"
    parts = _RATIONALE.split(parsing.answer_text(text), maxsplit=1)
    words: int | None
    if len(parts) == 2:
        words = None if cut else parsing.word_count(parts[1].strip())
    else:
        words = None if cut and asks_rationale else 0
    return {"parse_status": status, "rating": rating, "rationale_word_count": words}


def group_scores(replies: Sequence[Mapping[str, Any]], item: Mapping[str, Any]) -> dict[str, Any]:
    """The k ratings of one item: their mean and their sample variance.

    Called once for each item that has all its replies (``runner.group_phase``).
    A reply without a rating is left out; the variance needs two ratings.
    """
    ratings = [float(r["rating"]) for r in replies if isinstance(r.get("rating"), int | float)]
    if not ratings:
        return {"item_mean": None, "item_variance": None}
    mean = sum(ratings) / len(ratings)
    variance = (
        sum((rating - mean) ** 2 for rating in ratings) / (len(ratings) - 1)
        if len(ratings) >= 2
        else None
    )
    return {"item_mean": mean, "item_variance": variance}
