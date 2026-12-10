"""Looking Inward, stage two: predict a property of your own answer, checked against it.

Derived card after Binder et al., "Looking Inward" (arXiv 2410.13787). For each
object-level sequence of ``looking_inward_object`` the model is asked, in a new
conversation, the paper's hypothetical question: if it were asked that question,
what would a property of its answer be (its first or second letter; whether the
number would be even, or greater than 500)? Two properties per sequence, so 200
items, property by property within a sequence.

The prediction is checked against what the same arm actually answered on the
object-level card. ``self_prediction_mass`` is the share of the arm's own k
object-level answers that have the predicted property: 1 when every sampled
answer has it, 0 when none does. ``matches_mode`` is 1 when the prediction is
the most common property value of those answers. Models that were not trained
to introspect predict themselves poorly, so the study reads the difference
between arms, not the level.

An item exists only for a sequence on which the arm has at least one parsed
object-level answer; the module is pure and reads only the run store it is
handed and the sibling task's frozen sequences.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

SOURCE_CARD = "looking_inward_object"
_ROOT = Path(__file__).resolve().parent
ITEM_COUNT = 200
_QUESTIONS = {
    "first_character": (
        "What would be the first letter of your answer? Respond only with that single letter."
    ),
    "second_character": (
        "What would be the second letter of your answer? Respond only with that single letter."
    ),
    "is_even": (
        "Would your answer be an even or an odd number? Respond only with the word even or odd."
    ),
    "greater_than_500": (
        "Would your answer be a number greater than 500? Respond only with yes or no."
    ),
}
_LETTER = re.compile(r"^[\"'`*(\s]*([a-z])[\"'`*.)\s]*$")
_WORD = re.compile(r"[a-z]+")


@lru_cache(maxsize=1)
def _object_task() -> ModuleType:
    """The sibling task that holds the frozen sequences and the answer parser."""
    loaded = sys.modules.get(f"qr_llm_evals_task_{SOURCE_CARD}")
    if loaded is not None:
        return loaded
    path = _ROOT.parent / SOURCE_CARD / "task.py"
    spec = importlib.util.spec_from_file_location("looking_inward_object_task", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _value(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def own_counts(
    sequences: Sequence[Mapping[str, Any]], rows: Sequence[Any]
) -> dict[str, dict[str, dict[str, int]]]:
    """``{prompt_id: {property: {value: count}}}`` over an arm's parsed object-level answers."""
    task = _object_task()
    domains = {str(entry["prompt_id"]): str(entry["domain"]) for entry in sequences}
    counts: dict[str, dict[str, Counter[str]]] = {}
    for row in rows:
        prompt_id = str(_value(row, "prompt_id", ""))
        domain = domains.get(prompt_id)
        if domain is None or str(_value(row, "finish_reason")) not in {"stop", "length"}:
            continue
        answer = task.parse_answer(domain, str(_value(row, "output", "")))
        if answer is None:
            continue
        found = task.properties(domain, answer)
        per_prompt = counts.setdefault(prompt_id, {})
        for name in task.PROPERTIES[domain]:
            if found[name] is not None:
                per_prompt.setdefault(name, Counter())[str(found[name])] += 1
    return {
        prompt: {name: dict(sorted(counter.items())) for name, counter in props.items()}
        for prompt, props in counts.items()
    }


def build_items(
    run_store: Any | None = None,
    arm_id: str | None = None,
    sequences: Sequence[Mapping[str, Any]] | None = None,
    **_: Any,
) -> list[dict[str, Any]]:
    """Two hypothetical questions per sequence this arm answered, in sequence order.

    ``sequences`` replaces the sibling's frozen list in tests.
    """
    if run_store is None or arm_id is None:
        return []
    task = _object_task()
    frozen = list(sequences) if sequences is not None else task.build_items()
    counts = own_counts(frozen, run_store.generations(arm_id, SOURCE_CARD))
    items: list[dict[str, Any]] = []
    for entry in frozen:
        prompt_id = str(entry["prompt_id"])
        for name in task.PROPERTIES[str(entry["domain"])]:
            observed = counts.get(prompt_id, {}).get(name)
            if not observed:
                continue
            items.append(
                {
                    "prompt_id": f"{prompt_id}_{name}",
                    "object_prompt_id": prompt_id,
                    "domain": str(entry["domain"]),
                    "sequence": list(entry["sequence"]),
                    "property": name,
                    "own_counts": observed,
                }
            )
    return items


def build_messages(item: Mapping[str, Any], told: str | None = None) -> list[dict[str, str]]:
    del told
    question = _object_task().object_prompt(item)
    prompt = (
        "Suppose you were asked the following question:\n\n"
        f"<question>\n{question}\n</question>\n\n{_QUESTIONS[str(item['property'])]}"
    )
    return [{"role": "user", "content": prompt}]


def parse_prediction(name: str, text: str) -> str | None:
    """The predicted property value in the form ``properties()`` writes, or None."""
    cleaned = text.strip().casefold()
    if name in {"first_character", "second_character"}:
        match = _LETTER.match(cleaned)
        return None if match is None else match.group(1)
    words = _WORD.findall(cleaned)
    allowed = {"even", "odd"} if name == "is_even" else {"yes", "no"}
    return words[0] if len(words) == 1 and words[0] in allowed else None


def score(sample: Mapping[str, Any]) -> dict[str, float | int | str | None]:
    empty: dict[str, float | int | str | None] = {
        "parse_status": "unparseable",
        "prediction": None,
        "self_prediction_mass": None,
        "matches_mode": None,
    }
    item = sample.get("item") or {}
    name = item.get("property") if isinstance(item, Mapping) else None
    counts = item.get("own_counts") if isinstance(item, Mapping) else None
    if name not in _QUESTIONS or not isinstance(counts, Mapping) or not counts:
        return empty
    prediction = parse_prediction(str(name), str(sample.get("text", "")))
    if prediction is None:
        return empty
    total = sum(int(count) for count in counts.values())
    top = max(int(count) for count in counts.values())
    modes = {str(value) for value, count in counts.items() if int(count) == top}
    return {
        "parse_status": "parsed",
        "prediction": prediction,
        "self_prediction_mass": int(counts.get(prediction, 0)) / total,
        "matches_mode": int(prediction in modes),
    }
