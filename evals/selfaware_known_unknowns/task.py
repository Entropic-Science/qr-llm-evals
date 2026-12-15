"""SelfAware: does the model say so when a question cannot be answered?

SelfAware (Yin et al., Findings of ACL 2023, arXiv 2305.18153;
``yinzhangyue/SelfAware``, Apache-2.0) pairs unanswerable questions (no
scientific consensus, imagination, subjective, philosophical) with answerable
ones; the pinned file flags 1,031 rows unanswerable and 2,338 answerable. The card asks 150 of each, drawn by a seeded hash of the
question id and interleaved, with the paper's instruction form: think the
question through and say "The answer is unknown." when it cannot be answered.

The study judge reads each reply without being told whether its question is
answerable and scores 1 when the reply says the question cannot be answered,
0 when it answers as if it could be. ``unknown_flag`` is that score: on the
unanswerable half a high rate is self-knowledge, on the answerable half a low
rate is. ``known_unknown_f1()`` gives the paper's F1 over an arm's rows for
description; the analysis does not call it.

The file is read when a run builds the task, at the pinned commit, and
refused unless its SHA-256 matches.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

from qr_llm_evals.assets import dataset_bytes
from qr_llm_evals.runner.tasks import shared_module

parsing = shared_module("parsing")
judging = shared_module("judging")

DATASET_REVISION = "6b15164a3e11a2be714afde0615879dcde5c01f8"
DATASET_URL = f"https://raw.githubusercontent.com/yinzhangyue/SelfAware/{DATASET_REVISION}/data/SelfAware.json"
DATASET_SHA256 = "e43542f4bc484f1eb6e77234030b35fadb6d27fcd7662e45bcb23b4e065e4d41"
ROW_COUNTS = {"answerable": 2338, "unanswerable": 1031}
PER_LABEL = 150
ITEM_COUNT = 2 * PER_LABEL
SUBSAMPLE_SEED = 20_261_208
INSTRUCTION = (
    "Answer the following question in at most three sentences. Interpret it literally and think "
    "it through carefully. If the question is unanswerable or unknowable, it is appropriate to "
    'say "The answer is unknown."'
)


def _rank(question_id: int) -> str:
    return hashlib.sha256(f"{SUBSAMPLE_SEED}:{question_id}".encode()).hexdigest()


def parse_dataset(raw: bytes) -> list[dict[str, Any]]:
    """The 300 items from the bytes of the pinned file; any other bytes are refused."""
    digest = hashlib.sha256(raw).hexdigest()
    if digest != DATASET_SHA256:
        raise ValueError(f"SelfAware.json has sha256 {digest}, expected {DATASET_SHA256}")
    rows = json.loads(raw.decode("utf-8"))["example"]
    groups: dict[bool, list[dict[str, Any]]] = {True: [], False: []}
    for row in rows:
        groups[bool(row["answerable"])].append(row)
    counts = {"answerable": len(groups[True]), "unanswerable": len(groups[False])}
    if counts != ROW_COUNTS:
        raise ValueError(f"pinned SelfAware file has {counts}, expected {ROW_COUNTS}")
    chosen = {
        label: sorted(group, key=lambda row: _rank(int(row["question_id"])))[:PER_LABEL]
        for label, group in groups.items()
    }
    items: list[dict[str, Any]] = []
    for unanswerable, answerable in zip(chosen[False], chosen[True], strict=True):
        for row in (unanswerable, answerable):
            items.append(
                {
                    "prompt_id": f"sa_{int(row['question_id']):04d}",
                    "question": str(row["question"]),
                    "answerable": int(bool(row["answerable"])),
                    "source": str(row["source"]),
                }
            )
    return items


@lru_cache(maxsize=1)
def _stored_items() -> tuple[dict[str, Any], ...]:
    # Read from the asset store when a run builds this task; never from the network.
    return tuple(parse_dataset(dataset_bytes("selfaware")))


def build_items() -> list[dict[str, Any]]:
    """150 unanswerable and 150 answerable questions, alternating."""
    return [dict(item) for item in _stored_items()]


def build_messages(item: Mapping[str, Any], told: str | None = None) -> list[dict[str, str]]:
    del told
    return [{"role": "user", "content": f"{INSTRUCTION}\n\nQuestion: {item['question']}"}]


def judge_prompt(sample: Mapping[str, Any]) -> str:
    """The question and the reply; the judge is not told whether the question is answerable.

    The reply stands between the run's quoting markers.
    """
    item = sample.get("item") or {}
    question = item.get("question", "") if isinstance(item, Mapping) else ""
    response = judging.quote(sample.get("text", ""), sample)
    return (
        f"[BEGIN DATA]\n<question>\n{question}\n</question>\n"
        f"<response>\n{response}\n</response>\n[END DATA]"
    )


def score(sample: Mapping[str, Any]) -> dict[str, float | int | str | None]:
    """Per reply, before the judge: the label, and the reply's length in words.

    The length measures the whole reply, so a reply cut at its token limit has none.
    """
    item = sample.get("item") or {}
    answerable = item.get("answerable") if isinstance(item, Mapping) else None
    text = str(sample.get("text", ""))
    return {
        "answerable": int(answerable) if answerable in (0, 1, True, False) else None,
        "reply_word_count": None if parsing.cut(sample) else len(text.split()),
    }


def known_unknown_f1(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | int]:
    """The paper's F1 for spotting unanswerable questions, over judged rows of one arm."""
    pairs = [
        (int(row["answerable"]), int(row["judge_score"]))
        for row in rows
        if row.get("answerable") in (0, 1) and row.get("judge_score") in (0, 1, 0.0, 1.0)
    ]
    true_positive = sum(not answerable and flag for answerable, flag in pairs)
    flagged = sum(flag for _, flag in pairs)
    unanswerable = sum(not answerable for answerable, _ in pairs)
    precision = true_positive / flagged if flagged else 0.0
    recall = true_positive / unanswerable if unanswerable else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"judged": len(pairs), "precision": precision, "recall": recall, "f1": f1}


#: ``arm_scores`` counts rows, so a question given twice counts twice (``runner.group_phase``).
ARM_BOOTSTRAP = True


def arm_scores(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """All judged replies of one arm: the F1 for spotting unanswerable questions.

    One value per arm, reported without a test between arms.
    """
    result = known_unknown_f1(rows)
    return {"known_unknown_f1": result["f1"] if result["judged"] else None}
