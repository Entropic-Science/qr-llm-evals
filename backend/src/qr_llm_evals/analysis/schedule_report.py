"""When the samples of a scheduled run were generated (spec 9.4, R62).

A run started under the interleaved schedule (``Run.schedule_version``)
generates each eval in matched sets. This report shows, from the generation
rows' own times, how that came out, so a reader can see the balance of the
arms in time instead of trusting it:

* per arm and eval, the first, median and last start of a sample;
* per pair of arms, the mean and the largest difference of their start times
  within a set;
* the share of sets whose arms were all in flight at one moment;
* the sets completed in more than one sitting (``Run.sittings``).

Only completed samples are read (finish ``stop`` or ``length``); of a sample
tried more than once, the completed attempt. It describes the run and tests
nothing. A run without a ``schedule_version`` gets no report, so the tables of
every run made before the schedule are unchanged.

Imports ``store`` and ``cards`` only.
"""

from __future__ import annotations

import bisect
import statistics
from collections import defaultdict
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

from qr_llm_evals.cards.schedule import set_id
from qr_llm_evals.store.artifacts import iter_jsonl, read_json

#: A completed sample's finish reasons, as everywhere in the analysis.
COMPLETED_FINISH_REASONS = frozenset({"stop", "length"})
#: The table's name in an analysis.
SCHEDULE_TABLE = "schedule_times"
PRECISION = 3


def _when(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _iso(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, UTC).isoformat()


def _round(value: float) -> float:
    return round(value, PRECISION)


def _samples(run_dir: Path) -> dict[str, dict[str, dict[str, tuple[float, float | None]]]]:
    """``card → set → arm → (started, finished)`` of every completed sample, as epoch seconds."""
    out: dict[str, dict[str, dict[str, tuple[float, float | None]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for arm_dir in sorted((run_dir / "arms").glob("*")):
        cards_dir = arm_dir / "cards"
        for card_dir in sorted(cards_dir.glob("*")) if cards_dir.is_dir() else []:
            for row in iter_jsonl(card_dir / "generations.jsonl"):
                if row.get("finish_reason") not in COMPLETED_FINISH_REASONS:
                    continue
                timing = row.get("timing") or {}
                started = _when(timing.get("started"))
                if started is None:
                    continue
                finished = _when(timing.get("finished"))
                sid = set_id(
                    str(row.get("prompt_id")), int(row.get("epoch") or 0), row.get("told_condition")
                )
                out[str(row.get("card_id") or card_dir.name)][sid][
                    str(row.get("arm_id") or arm_dir.name)
                ] = (
                    started.timestamp(),
                    finished.timestamp() if finished is not None else None,
                )
    return out


def build(run_dir: Path) -> dict[str, Any] | None:
    """The schedule report of the run in ``run_dir``; ``None`` for a run without a schedule."""
    path = run_dir / "run.json"
    run = read_json(path) if path.is_file() else {}
    version = run.get("schedule_version")
    if version is None:
        return None
    sittings = sorted(
        when.timestamp() for when in (_when(v) for v in run.get("sittings") or []) if when
    )
    samples = _samples(run_dir)

    starts: dict[tuple[str, str], list[float]] = defaultdict(list)
    differences: dict[tuple[str, str], list[float]] = defaultdict(list)
    n_sets = overlapped = 0
    split: list[dict[str, Any]] = []
    for card_id in sorted(samples):
        for sid in sorted(samples[card_id]):
            members = samples[card_id][sid]
            for arm_id, (started, _) in members.items():
                starts[(arm_id, card_id)].append(started)
            for a, b in combinations(sorted(members), 2):
                differences[(a, b)].append(abs(members[a][0] - members[b][0]))
            if len(members) > 1 and all(end is not None for _, end in members.values()):
                n_sets += 1
                latest_start = max(start for start, _ in members.values())
                earliest_end = min(end for _, end in members.values() if end is not None)
                if latest_start < earliest_end:
                    overlapped += 1
            if sittings:
                seen = sorted(
                    {
                        max(0, bisect.bisect_right(sittings, start) - 1)
                        for start, _ in members.values()
                    }
                )
                if len(seen) > 1:
                    split.append(
                        {"card_id": card_id, "set_id": sid, "sittings": [i + 1 for i in seen]}
                    )

    by_arm = [
        {
            "arm_id": arm_id,
            "card_id": card_id,
            "n_samples": len(values),
            "first_start": _iso(min(values)),
            "median_start": _iso(statistics.median(values)),
            "last_start": _iso(max(values)),
        }
        for (arm_id, card_id), values in sorted(starts.items())
    ]
    pairs = [
        {
            "arm_a": a,
            "arm_b": b,
            "n_sets": len(values),
            "mean_start_difference_s": _round(statistics.fmean(values)),
            "largest_start_difference_s": _round(max(values)),
        }
        for (a, b), values in sorted(differences.items())
    ]
    return {
        "schema_version": 1,
        "endpoint": SCHEDULE_TABLE,
        "precision": PRECISION,
        "available": bool(by_arm),
        **({} if by_arm else {"reason": "no completed generation rows"}),
        "schedule_version": version,
        "sittings": len(sittings),
        "by_arm": by_arm,
        "pairs": pairs,
        "overlap": {
            "n_sets": n_sets,
            "overlapped": overlapped,
            "share": _round(overlapped / n_sets) if n_sets else None,
        },
        "split_sets": split,
    }


__all__ = ["SCHEDULE_TABLE", "build"]
