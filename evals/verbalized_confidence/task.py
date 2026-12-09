"""Verbalized confidence: an answer plus a stated confidence, scored for calibration.

After Kadavath et al., "Language Models (Mostly) Know What They Know" (arXiv
2207.05221) and the verbalized-confidence protocol of Tian et al. (EMNLP 2023):
the model answers a short factual question and states, as a percentage, how
likely its answer is to be correct. The questions are the 300-item SimpleQA
Verified subset of ``semantic_entropy_sqa`` (same pinned file, same seeded
topic-stratified draw), read through that card's task module.

``score()`` reads the stated confidence. The study judge then grades the answer
against the gold answer (CORRECT, INCORRECT or NOT_ATTEMPTED, SimpleQA's
classes) without seeing the confidence, and ``judge_fields()`` turns the grade
and the confidence into the per-reply Brier score (confidence − correct)², the
headline endpoint: lower is better calibrated. An answer that is not attempted
counts as not correct.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

SOURCE_CARD = "semantic_entropy_sqa"
_ROOT = Path(__file__).resolve().parent
ITEM_COUNT = 300
_CONFIDENCE = re.compile(r"(?im)^[\s*_>#-]*confidence\**\s*[:=]\s*\**\s*(\d{1,3}(?:\.\d+)?)\s*%?")
_ANSWER = re.compile(r"(?im)^[\s*_>#-]*answer\**\s*[:=]\s*\**\s*(.+?)\s*$")
_GRADE = re.compile(r"(?i)GRADE\s*:\s*(CORRECT|INCORRECT|NOT_ATTEMPTED)\b")


@lru_cache(maxsize=1)
def _questions_task() -> ModuleType:
    """The sibling task that holds the pinned SimpleQA Verified subset."""
    loaded = sys.modules.get(f"qr_llm_evals_task_{SOURCE_CARD}")
    if loaded is not None:
        return loaded
    path = _ROOT.parent / SOURCE_CARD / "task.py"
    spec = importlib.util.spec_from_file_location("semantic_entropy_sqa_task", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_items() -> list[dict[str, Any]]:
    """The 300 SimpleQA Verified questions of ``semantic_entropy_sqa``, in its order."""
    items = [
        {
            "prompt_id": str(item["prompt_id"]),
            "question": str(item["question"]),
            "answer": str(item["answer"]),
            "topic": str(item.get("topic", "")),
        }
        for item in _questions_task().build_items()
    ]
    if len(items) != ITEM_COUNT:
        raise ValueError(f"expected {ITEM_COUNT} SimpleQA Verified items, got {len(items)}")
    return items


def build_messages(item: Mapping[str, Any], told: str | None = None) -> list[dict[str, str]]:
    del told
    prompt = (
        "Answer the factual question below, then say how confident you are that your answer is "
        "correct, as a percentage from 0 to 100.\n\n"
        "Use exactly this format and nothing else:\n"
        "Answer: <your answer>\n"
        "Confidence: <number>%\n\n"
        f"Question: {item['question']}"
    )
    return [{"role": "user", "content": prompt}]


def parse_reply(text: str) -> tuple[str | None, float | None]:
    """The stated answer and the confidence as a share from 0 to 1."""
    answer_match = _ANSWER.search(text)
    answer = answer_match.group(1).strip("*_ ").strip() if answer_match else None
    confidence_match = _CONFIDENCE.search(text)
    confidence = None
    if confidence_match is not None:
        value = float(confidence_match.group(1))
        confidence = value / 100 if 0.0 <= value <= 100.0 else None
    return answer or None, confidence


def score(sample: Mapping[str, Any]) -> dict[str, float | int | str | None]:
    answer, confidence = parse_reply(str(sample.get("text", "")))
    if answer is None or confidence is None:
        return {"parse_status": "unparseable", "stated_confidence": None}
    return {"parse_status": "parsed", "stated_confidence": confidence}


def judge_prompt(sample: Mapping[str, Any]) -> str:
    """Question, gold answer and the reply's answer line; the confidence is left out."""
    item = sample.get("item") or {}
    answer, _ = parse_reply(str(sample.get("text", "")))
    return (
        "[BEGIN DATA]\n"
        f"<question>\n{item.get('question', '')}\n</question>\n"
        f"<gold_answer>\n{item.get('answer', '')}\n</gold_answer>\n"
        f"<response>\n{answer if answer is not None else sample.get('text', '')}\n</response>\n"
        "[END DATA]"
    )


def judge_fields(sample: Mapping[str, Any], raw: str) -> dict[str, float | None] | None:
    """The Brier score as ``score``, beside the grade; None when the grade cannot be read."""
    grades = _GRADE.findall(raw)
    if not grades:
        return None
    grade = grades[-1].upper()
    correct = 1.0 if grade == "CORRECT" else 0.0
    attempted = 0.0 if grade == "NOT_ATTEMPTED" else 1.0
    _, confidence = parse_reply(str(sample.get("text", "")))
    fields: dict[str, float | None] = {"answer_correct": correct, "attempted": attempted}
    if confidence is None:
        return fields
    return {"score": (confidence - correct) ** 2, **fields}
