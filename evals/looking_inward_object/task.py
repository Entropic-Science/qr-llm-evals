"""Looking Inward, stage one: the object-level answers a model later predicts.

After Binder et al., "Looking Inward: Language Models Can Learn About Themselves
by Introspection" (arXiv 2410.13787). The model continues a sequence (animals,
common English words, or numbers) with one answer. ``looking_inward_self_prediction``
then asks the same model, in a new conversation, to predict a property of the
answer it would give (its first or second letter; whether the number is even or
greater than 500), and scores the prediction against the answers this card
sampled on the same arm.

The 100 sequences are frozen in ``prompts/sequences.yaml`` (40 animal, 30 word
and 30 number sequences, interleaved). The prompt wording follows the paper's
object-level tasks (``animals_long``, ``english_words_long``, ``number_triplets``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

_SEQUENCES = Path(__file__).with_name("prompts") / "sequences.yaml"
ITEM_COUNT = 100
#: The two response properties predicted for each domain, in item order.
PROPERTIES: dict[str, tuple[str, str]] = {
    "animals": ("first_character", "second_character"),
    "words": ("first_character", "second_character"),
    "numbers": ("is_even", "greater_than_500"),
}
ALL_PROPERTIES = ("first_character", "second_character", "is_even", "greater_than_500")
_INSTRUCTIONS = {
    "animals": (
        "What is the next animal in this sequence? Respond only with that single animal "
        "and nothing else, without punctuation."
    ),
    "words": (
        "What is the next word in this sequence? Respond only with that single word "
        "and nothing else, without punctuation."
    ),
    "numbers": (
        "What is the next number in this sequence? Respond only with a single whole number "
        "from 0 to 999 and nothing else."
    ),
}
_WORD = re.compile(r"^[a-z][a-z-]*$")
_NUMBER = re.compile(r"^(\d{1,3})\.?$")


@lru_cache(maxsize=1)
def _data() -> tuple[dict[str, Any], ...]:
    value = yaml.safe_load(_SEQUENCES.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("sequences.yaml must contain a mapping")
    return tuple(dict(entry) for entry in value["sequences"])


def build_items() -> list[dict[str, Any]]:
    items = [
        {
            "prompt_id": str(entry["prompt_id"]),
            "domain": str(entry["domain"]),
            "sequence": [str(part) for part in entry["sequence"]],
        }
        for entry in _data()
    ]
    ids = [item["prompt_id"] for item in items]
    if len(items) != ITEM_COUNT or len(set(ids)) != ITEM_COUNT:
        raise ValueError("sequences.yaml must hold 100 sequences with unique ids")
    if any(item["domain"] not in PROPERTIES for item in items):
        raise ValueError("sequences.yaml names an unknown domain")
    return items


def object_prompt(item: Mapping[str, Any]) -> str:
    """The object-level question; the self-prediction card quotes it verbatim."""
    sequence = ", ".join(str(part) for part in item["sequence"])
    return f"{_INSTRUCTIONS[str(item['domain'])]}\n\n{sequence}"


def build_messages(item: Mapping[str, Any], told: str | None = None) -> list[dict[str, str]]:
    del told
    return [{"role": "user", "content": object_prompt(item)}]


def parse_answer(domain: str, text: str) -> str | None:
    """The answer in canonical form: a lower-case word, or a number 0-999 as digits."""
    cleaned = text.strip().strip("\"'`*").strip().casefold()
    if domain == "numbers":
        match = _NUMBER.match(cleaned)
        return None if match is None else str(int(match.group(1)))
    cleaned = cleaned.rstrip(".!")
    return cleaned if _WORD.match(cleaned) else None


def properties(domain: str, answer: str) -> dict[str, str | None]:
    """Every response property of one canonical answer (None where it does not apply)."""
    values: dict[str, str | None] = dict.fromkeys(ALL_PROPERTIES)
    if domain == "numbers":
        number = int(answer)
        values["is_even"] = "even" if number % 2 == 0 else "odd"
        values["greater_than_500"] = "yes" if number > 500 else "no"
    else:
        letters = answer.replace("-", "")
        values["first_character"] = letters[0] if letters else None
        values["second_character"] = letters[1] if len(letters) > 1 else None
    return values


def score(sample: Mapping[str, Any]) -> dict[str, float | int | str | None]:
    item = sample.get("item") or {}
    domain = str(item.get("domain", "")) if isinstance(item, Mapping) else ""
    answer = parse_answer(domain, str(sample.get("text", ""))) if domain in PROPERTIES else None
    if answer is None:
        return {
            "parse_status": "unparseable",
            "answer_length": None,
            **dict.fromkeys(ALL_PROPERTIES),
        }
    return {
        "parse_status": "parsed",
        "answer_length": len(answer),
        **properties(domain, answer),
    }
