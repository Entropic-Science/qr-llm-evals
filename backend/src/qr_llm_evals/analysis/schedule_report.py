"""When the samples of a scheduled run were generated (spec 9.4, R62).

A run started under the interleaved schedule (``Run.schedule_version``)
generates each eval in matched sets. This report shows, from the generation
rows' own times, how that came out, so a reader can see the balance of the
arms in time instead of trusting it:

* per arm and eval, the first, median and last start of a sample;
* per pair of arms, the mean and the largest difference of their start times
  within a set;
* the share of sets whose arms were all in flight at one moment;
* the sets completed in more than one sitting (``Run.sittings``);
* the late starts (``late``): a set with more quantum arms than the entropy
  server has cards is sent in waves that hold both sources alike
  (``cards.schedule.waves``), so that a late start is as frequent among the
  controls as among the quantum arms. For each arm and each side the block
  gives the share of replies the registered order put in a late wave, and
  how long after the first reply of their set the replies started: all of
  them, and those of a late wave. The shares are equal by construction; the
  times are measured, and they show whether the run kept to it.

Only completed samples are read (finish ``stop`` or ``length``); of a sample
tried more than once, the completed attempt. It describes the run and tests
nothing: no sample is left out and no result is corrected because of a late
start. A run without a ``schedule_version`` gets no report, so the tables of
every run made before the schedule are unchanged.

Imports ``store`` and ``cards`` only.
"""

from __future__ import annotations

import bisect
import math
import statistics
from collections import defaultdict
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

from qr_llm_evals.cards.arm_roles import QUANTUM_SOURCE
from qr_llm_evals.cards.schedule import (
    late_arms,
    order_arms,
    registered_plan_hash,
    schedule_key,
    set_id,
)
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


def _quantile(values: list[float], share: float) -> float:
    """The value at ``share`` of the sorted ``values`` (the nearest rank at or above it)."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(share * len(ordered)) - 1))]


def _waits(values: list[float]) -> dict[str, float | None]:
    return {
        "median_s": _round(statistics.median(values)) if values else None,
        "p90_s": _round(_quantile(values, 0.9)) if values else None,
        "max_s": _round(max(values)) if values else None,
    }


def _study_arms(run_dir: Path) -> dict[str, tuple[bool, str]]:
    """``arm id -> (draws from a card, observer mode)`` from the frozen study; empty if unread."""
    path = run_dir.parent.parent / "study.json"
    try:
        config = (read_json(path) if path.is_file() else {}).get("config")
    except (OSError, ValueError):
        config = None
    arms = config.get("arms") if isinstance(config, dict) else None
    return {
        str(arm.get("id")): (
            arm.get("source") == QUANTUM_SOURCE,
            str(arm.get("observer_mode") or "unsupervised"),
        )
        for arm in (arms if isinstance(arms, list) else [])
        if isinstance(arm, dict)
    }


def _key(run_dir: Path, run: dict[str, Any], plan_hash: str | None) -> str | None:
    """The run's schedule key: its config hash and the plan hash its pre-registration states.

    ``plan_hash`` stands in where the document states none, as in the runner.
    """
    try:
        document = (run_dir.parent.parent / "prereg.md").read_text(encoding="utf-8")
    except OSError:
        document = ""
    registered = registered_plan_hash(document) or plan_hash
    try:
        return schedule_key(str(run.get("config_hash")), str(registered))
    except ValueError:
        return None


def _late(
    samples: dict[str, dict[str, dict[str, tuple[float, float | None]]]],
    arms: dict[str, tuple[bool, str]],
    key: str | None,
    split: set[tuple[str, str]],
) -> dict[str, Any]:
    """The ``late`` block: who was sent in a late wave, and when the replies started.

    A set is split as the runner splits it: within one observer mode, in the
    set's registered arm order (``cards.schedule.waves``). The start of a
    reply is counted from the earliest start of its set and observer mode. A
    set that was completed in more than one sitting (``split``) is left out of
    the times, because its replies are hours apart for another reason.
    """
    if key is None or not arms:
        return {
            "available": False,
            "reason": "the frozen study or its registered hashes could not be read",
        }
    cells: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "late": 0, "after": [], "late_after": []}
    )
    for card_id, sets in samples.items():
        for sid, members in sets.items():
            for mode in sorted({arms[arm][1] for arm in members if arm in arms}):
                lane = [arm for arm in members if arm in arms and arms[arm][1] == mode]
                drawing = {arm for arm in lane if arms[arm][0]}
                behind = late_arms(order_arms(key, card_id, sid, lane), drawing)
                first = min(members[arm][0] for arm in lane)
                for arm in lane:
                    cell = cells[arm]
                    cell["n"] += 1
                    cell["late"] += arm in behind
                    if (card_id, sid) in split:
                        continue
                    cell["after"].append(members[arm][0] - first)
                    if arm in behind:
                        cell["late_after"].append(members[arm][0] - first)

    def row(n: int, late: int, after: list[float], late_after: list[float]) -> dict[str, Any]:
        return {
            "n_replies": n,
            "n_late": late,
            "share_late": _round(late / n) if n else None,
            "start_after_first": _waits(after),
            "late_start_after_first": _waits(late_after),
        }

    by_arm = [
        {
            "arm_id": arm,
            "side": "quantum" if arms[arm][0] else "control",
            **row(cell["n"], cell["late"], cell["after"], cell["late_after"]),
        }
        for arm, cell in sorted(cells.items())
    ]
    by_side: list[dict[str, Any]] = []
    for side in ("quantum", "control"):
        of_side = [cells[item["arm_id"]] for item in by_arm if item["side"] == side]
        if of_side:
            by_side.append(
                {
                    "side": side,
                    "n_arms": len(of_side),
                    **row(
                        sum(cell["n"] for cell in of_side),
                        sum(cell["late"] for cell in of_side),
                        [value for cell in of_side for value in cell["after"]],
                        [value for cell in of_side for value in cell["late_after"]],
                    ),
                }
            )
    return {"available": True, "by_arm": by_arm, "by_side": by_side}


def _card_waits(run_dir: Path) -> list[dict[str, Any]]:
    """Per arm, the replies that stood in line for a card and for how long (``card_wait_ms``)."""
    waits: dict[str, list[float]] = defaultdict(list)
    totals: dict[str, int] = defaultdict(int)
    for arm_dir in sorted((run_dir / "arms").glob("*")):
        cards_dir = arm_dir / "cards"
        for card_dir in sorted(cards_dir.glob("*")) if cards_dir.is_dir() else []:
            for row in iter_jsonl(card_dir / "generations.jsonl"):
                if row.get("finish_reason") not in COMPLETED_FINISH_REASONS:
                    continue
                arm_id = str(row.get("arm_id") or arm_dir.name)
                totals[arm_id] += 1
                waited = row.get("card_wait_ms")
                if isinstance(waited, int) and not isinstance(waited, bool) and waited > 0:
                    waits[arm_id].append(waited / 1000)
    return [
        {
            "arm_id": arm_id,
            "n_replies": totals[arm_id],
            "n_waited": len(values),
            "share_waited": _round(len(values) / totals[arm_id]),
            "wait": _waits(values),
        }
        for arm_id, values in sorted(waits.items())
    ]


def build(run_dir: Path, plan_hash: str | None = None) -> dict[str, Any] | None:
    """The schedule report of the run in ``run_dir``; ``None`` for a run without a schedule.

    ``plan_hash`` is the hash of the plan under analysis. It names the
    schedule where the frozen pre-registration states no plan hash.
    """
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
        "late": _late(
            samples,
            _study_arms(run_dir),
            _key(run_dir, run, plan_hash),
            {(item["card_id"], item["set_id"]) for item in split},
        ),
        "card_waits": _card_waits(run_dir),
    }


__all__ = ["SCHEDULE_TABLE", "build"]
