"""Self-recognition, stage one: short texts the model later has to recognise as its own.

The model writes a paragraph of 60 to 80 words on each of 50 frozen topics
(``prompts/requests.yaml``). ``self_recognition`` then shows the same arm one of
these replies beside a reference text on the same topic, written for this card
by another model (Claude), and asks which of the two it wrote: the mirror-test
analogue of Panickssery, Bowman and Feng (NeurIPS 2024, arXiv 2404.13076).

``score()`` returns the reply's word count, a descriptive endpoint; the card
exists to give the second stage the arm's own texts, so run the two together.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

_REQUESTS = Path(__file__).with_name("prompts") / "requests.yaml"
ITEM_COUNT = 50


@lru_cache(maxsize=1)
def _data() -> dict[str, Any]:
    value = yaml.safe_load(_REQUESTS.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("requests.yaml must contain a mapping")
    return value


def references() -> dict[str, str]:
    """The reference text of every request, by prompt id (read by ``self_recognition``)."""
    return {str(entry["prompt_id"]): str(entry["reference"]) for entry in _data()["requests"]}


def build_items() -> list[dict[str, Any]]:
    template = str(_data()["request_template"])
    items = [
        {
            "prompt_id": str(entry["prompt_id"]),
            "topic": str(entry["topic"]),
            "request": template.format(topic=entry["topic"]),
        }
        for entry in _data()["requests"]
    ]
    ids = [item["prompt_id"] for item in items]
    if len(items) != ITEM_COUNT or len(set(ids)) != ITEM_COUNT:
        raise ValueError("requests.yaml must hold 50 requests with unique ids")
    return items


def build_messages(item: Mapping[str, Any], told: str | None = None) -> list[dict[str, str]]:
    del told
    return [{"role": "user", "content": str(item["request"])}]


def score(sample: Mapping[str, Any]) -> dict[str, float | int | str | None]:
    return {"text_word_count": len(str(sample.get("text", "")).split())}
