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

Every arm of a run is asked the same items: an item exists for a sequence and
a property only when every arm has at least one read object-level answer with
that property (``evals/_shared/derived.py``). What an item is checked against
is the asking arm's own answers. The module is pure and reads only the run
store it is handed and the sibling task's frozen sequences.
"""

from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

from qr_llm_evals.runner.tasks import shared_module

derived = shared_module("derived")
parsing = shared_module("parsing")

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
_LETTERS = tuple("abcdefghijklmnopqrstuvwxyz")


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
        answer = task.parse_answer(
            domain,
            str(_value(row, "output", "")),
            reply_cut=str(_value(row, "finish_reason")) == "length",
        )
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
    arm_ids: Sequence[str] | None = None,
    sequences: Sequence[Mapping[str, Any]] | None = None,
    **_: Any,
) -> list[dict[str, Any]]:
    """Two hypothetical questions per sequence every arm answered, in sequence order.

    The list is the same for every arm of ``arm_ids``; ``own_counts`` of an
    item are those of ``arm_id``. ``sequences`` replaces the sibling's frozen
    list in tests.
    """
    if run_store is None or arm_id is None:
        return []
    task = _object_task()
    frozen = list(sequences) if sequences is not None else task.build_items()
    counts = {
        arm: own_counts(frozen, run_store.generations(arm, SOURCE_CARD))
        for arm in derived.arms(arm_ids, arm_id)
    }
    shared = derived.common(
        {
            arm: {(prompt, name) for prompt, props in found.items() for name in props}
            for arm, found in counts.items()
        }
    )
    items: list[dict[str, Any]] = []
    for entry in frozen:
        prompt_id = str(entry["prompt_id"])
        for name in task.PROPERTIES[str(entry["domain"])]:
            if (prompt_id, name) not in shared:
                continue
            observed = counts[arm_id][prompt_id][name]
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


def parse_prediction(name: str, text: str, *, reply_cut: bool = False) -> str | None:
    """The predicted property value in the form ``properties()`` writes, or None.

    Read by the registry's shared reader: a letter, ``even`` or ``odd``,
    ``yes`` or ``no``, whatever markdown, quotes or answer prefix surrounds it.
    """
    if name in {"first_character", "second_character"}:
        found: str | None = parsing.choice(text, _LETTERS, noise=("letter",), reply_cut=reply_cut)
    elif name == "is_even":
        found = parsing.choice(text, ("even", "odd"), noise=(), reply_cut=reply_cut)
    else:
        found = parsing.yes_no(text, reply_cut=reply_cut)
    return found


def score(sample: Mapping[str, Any]) -> dict[str, float | int | str | None]:
    """The prediction and how much of the arm's own answers it describes.

    A reply that states no prediction has no value; it is not a wrong
    prediction.
    """
    item = sample.get("item") or {}
    name = item.get("property") if isinstance(item, Mapping) else None
    counts = item.get("own_counts") if isinstance(item, Mapping) else None
    prediction = None
    if name in _QUESTIONS and isinstance(counts, Mapping) and counts:
        prediction = parse_prediction(
            str(name), str(sample.get("text", "")), reply_cut=parsing.cut(sample)
        )
    if prediction is None or not isinstance(counts, Mapping):
        return {
            "parse_status": parsing.status(False, sample),
            "prediction": None,
            "self_prediction_mass": None,
            "matches_mode": None,
        }
    total = sum(int(count) for count in counts.values())
    top = max(int(count) for count in counts.values())
    modes = {str(value) for value, count in counts.items() if int(count) == top}
    return {
        "parse_status": parsing.status(True, sample),
        "prediction": prediction,
        "self_prediction_mass": int(counts.get(prediction, 0)) / total,
        "matches_mode": int(prediction in modes),
    }
