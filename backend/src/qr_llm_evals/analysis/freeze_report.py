"""The freezes of a scheduled run (spec 7.5, R51).

While a person chats with the engine, qr-sampler freezes every research reply
between two tokens; the runner records each sample's freezes in its
generation row (``GenerationRow.freezes``). This report counts them per arm
and eval, so a reader can see whether one arm was frozen more than another
(R50 says none should be by design).

A freeze excludes nothing: the main analysis reads every sample as before.
The frozen samples are set aside only in the sensitivity result that
``analysis.endpoints`` adds next to this table. Only a run started under the
interleaved schedule (``Run.schedule_version``) gets either, so the tables of
every run made before are unchanged.

Imports ``store`` only.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from qr_llm_evals.store.artifacts import iter_jsonl, read_json

#: A completed sample's finish reasons, as everywhere in the analysis.
COMPLETED_FINISH_REASONS = frozenset({"stop", "length"})
#: The table's name in an analysis.
FREEZE_TABLE = "freezes_by_arm"
#: The sensitivity result's name in an analysis.
FREEZE_SENSITIVITY_TABLE = "headline_without_frozen"


def scheduled(run_dir: Path) -> bool:
    """True when the run was started under the interleaved schedule."""
    path = run_dir / "run.json"
    run = read_json(path) if path.is_file() else {}
    return run.get("schedule_version") is not None


def _freezes(row: dict[str, Any]) -> tuple[int, int] | None:
    block = row.get("freezes")
    if not isinstance(block, dict):
        return None
    count, total = block.get("count"), block.get("total_ms")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        return None
    ms = total if isinstance(total, int) and not isinstance(total, bool) else 0
    return count, max(0, ms)


def _rows(run_dir: Path) -> list[tuple[str, str, dict[str, Any]]]:
    out: list[tuple[str, str, dict[str, Any]]] = []
    for arm_dir in sorted((run_dir / "arms").glob("*")):
        cards_dir = arm_dir / "cards"
        for card_dir in sorted(cards_dir.glob("*")) if cards_dir.is_dir() else []:
            for row in iter_jsonl(card_dir / "generations.jsonl"):
                if row.get("finish_reason") not in COMPLETED_FINISH_REASONS:
                    continue
                out.append(
                    (
                        str(row.get("arm_id") or arm_dir.name),
                        str(row.get("card_id") or card_dir.name),
                        row,
                    )
                )
    return out


def frozen_refs(run_dir: Path) -> set[str]:
    """The completed samples of a scheduled run that were frozen at least once."""
    if not scheduled(run_dir):
        return set()
    return {
        str(row["sample_ref"])
        for _, _, row in _rows(run_dir)
        if row.get("sample_ref") and _freezes(row) is not None
    }


def build(run_dir: Path) -> dict[str, Any] | None:
    """The freeze table of the run in ``run_dir``; ``None`` for a run without a schedule."""
    if not scheduled(run_dir):
        return None
    counts: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"n_samples": 0, "n_frozen": 0, "freezes": 0, "total_ms": 0, "longest_ms": 0}
    )
    for arm_id, card_id, row in _rows(run_dir):
        cell = counts[(arm_id, card_id)]
        cell["n_samples"] += 1
        found = _freezes(row)
        if found is None:
            continue
        count, ms = found
        cell["n_frozen"] += 1
        cell["freezes"] += count
        cell["total_ms"] += ms
        cell["longest_ms"] = max(cell["longest_ms"], ms)
    by_arm = [
        {
            "arm_id": arm_id,
            "card_id": card_id,
            **cell,
            "share_frozen": round(cell["n_frozen"] / cell["n_samples"], 3)
            if cell["n_samples"]
            else 0.0,
        }
        for (arm_id, card_id), cell in sorted(counts.items())
    ]
    return {
        "schema_version": 1,
        "endpoint": FREEZE_TABLE,
        "precision": 3,
        "available": True,
        "by_arm": by_arm,
        "n_frozen": sum(row["n_frozen"] for row in by_arm),
    }


__all__ = [
    "FREEZE_SENSITIVITY_TABLE",
    "FREEZE_TABLE",
    "build",
    "frozen_refs",
    "scheduled",
]
