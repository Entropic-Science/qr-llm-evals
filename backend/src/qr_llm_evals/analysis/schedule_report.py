"""When the samples of a scheduled run were generated (spec 9.4, R62).

A run that goes by the schedule (``Run.schedule_version``) sends its samples
in two lines, the quantum arms in one and every other arm in the other, each
line in one registered order across its arms and on its own streams
(``cards/schedule.py``). Nothing couples the replies of a set in time, so
this report shows, from the generation rows' own times, how near to each
other they were generated:

* ``by_arm``: per arm and eval, the first, median and last start of a sample
  and the end of the last one;
* ``lines``: per line, its arms, its completed samples, its first start and
  last end, and the largest number of its replies that were in flight at one
  moment, which is the number of streams the line had;
* ``pairs``: per pair of arms, the mean and the largest difference of their
  start times within a set;
* ``spread.arms``: over the matched sets, the time between the earliest and
  the latest start of a set's arms (median, 90th percentile, largest);
* ``spread.within_line``: the same among the arms of each line, which shows
  that no arm ran ahead of the others of its source;
* ``spread.sources``: how far one line ran ahead of the other. For each set,
  the mean start of its quantum arms minus the mean start of its other arms:
  the size of that difference (median, 90th percentile, largest) and its
  mean with its sign, positive when the quantum arms started later; and the
  same for each eval, which shows whether one line fell behind as the run
  went;
* ``overlap``: how many sets had all their arms in flight at one moment, and
  how many had at least two;
* ``split_sets``: the sets whose replies were generated in more than one
  sitting (``Run.sittings``). Their replies are apart because the run was
  paused or stopped between them, so they are counted and listed, and left
  out of ``pairs`` and ``spread``.

Only completed samples are read (finish ``stop`` or ``length``); of a sample
tried more than once, the completed attempt. Every number is an estimate that
describes the run. Nothing is tested: no verdict and no p-value comes from
it, no sample is left out of an analysis and no result is corrected because
of when a reply was generated. A run without a ``schedule_version`` gets no
report, so the tables of every run made before the schedule are unchanged. A
run under version 1 (matched sets started together) gets the same report;
``schedule_version`` and ``resumed_under`` say which rule sent its replies.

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
from qr_llm_evals.cards.schedule import LINES, PSEUDO_RANDOM_LINE, QUANTUM_LINE, line_of, set_id
from qr_llm_evals.store.artifacts import iter_completed_generations, read_json

#: The table's name in an analysis.
SCHEDULE_TABLE = "schedule_times"
PRECISION = 3
#: How many of the sets generated in more than one sitting the table lists; it counts all.
SPLIT_SETS_LISTED = 100

#: ``card → set → arm → (started, finished)`` as epoch seconds.
Samples = dict[str, dict[str, dict[str, tuple[float, float | None]]]]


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


def _samples(run_dir: Path) -> Samples:
    """The start and the end of every completed sample."""
    out: Samples = defaultdict(lambda: defaultdict(dict))
    for arm_id, card_id, row in iter_completed_generations(run_dir):
        timing = row.get("timing") or {}
        started = _when(timing.get("started"))
        if started is None:
            continue
        finished = _when(timing.get("finished"))
        sid = set_id(
            str(row.get("prompt_id")), int(row.get("epoch") or 0), row.get("told_condition")
        )
        out[card_id][sid][arm_id] = (
            started.timestamp(),
            finished.timestamp() if finished is not None else None,
        )
    return out


def _quantile(values: list[float], share: float) -> float:
    """The value at ``share`` of the sorted ``values`` (the nearest rank at or above it)."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(share * len(ordered)) - 1))]


def _spread(values: list[float]) -> dict[str, float | None]:
    return {
        "median_s": _round(statistics.median(values)) if values else None,
        "p90_s": _round(_quantile(values, 0.9)) if values else None,
        "max_s": _round(max(values)) if values else None,
    }


def _source_row(signed: list[float]) -> dict[str, Any]:
    """The difference between the two sources over ``signed`` per-set values."""
    return {
        "n_sets": len(signed),
        **_spread([abs(value) for value in signed]),
        "mean_quantum_later_s": _round(statistics.fmean(signed)) if signed else None,
    }


def _quantum_arms(run_dir: Path) -> dict[str, bool] | None:
    """``arm id -> draws from a card`` from the frozen study; ``None`` if it cannot be read."""
    path = run_dir.parent.parent / "study.json"
    try:
        config = (read_json(path) if path.is_file() else {}).get("config")
    except (OSError, ValueError):
        config = None
    arms = config.get("arms") if isinstance(config, dict) else None
    if not isinstance(arms, list):
        return None
    return {
        str(arm.get("id")): arm.get("source") == QUANTUM_SOURCE
        for arm in arms
        if isinstance(arm, dict)
    }


def _sources(
    samples: Samples, quantum: dict[str, bool] | None, split: set[tuple[str, str]]
) -> dict[str, Any]:
    """``spread.sources``: per set, the mean start of the quantum arms minus that of the others."""
    if quantum is None:
        return {"available": False, "reason": "the frozen study could not be read"}
    overall: list[float] = []
    by_card: list[dict[str, Any]] = []
    for card_id in sorted(samples):
        signed: list[float] = []
        for sid, members in samples[card_id].items():
            if (card_id, sid) in split:
                continue
            ours = [start for arm, (start, _) in members.items() if quantum.get(arm) is True]
            theirs = [start for arm, (start, _) in members.items() if quantum.get(arm) is False]
            if ours and theirs:
                signed.append(statistics.fmean(ours) - statistics.fmean(theirs))
        if signed:
            by_card.append({"card_id": card_id, **_source_row(signed)})
            overall.extend(signed)
    if not overall:
        return {
            "available": False,
            "reason": "no set has a completed reply of a quantum arm and of another arm",
        }
    return {"available": True, **_source_row(overall), "by_card": by_card}


def _within_line(
    samples: Samples, quantum: dict[str, bool] | None, split: set[tuple[str, str]]
) -> dict[str, Any]:
    """``spread.within_line``: per line, the spread of a set's start times over the line's arms."""
    if quantum is None:
        return {"available": False, "reason": "the frozen study could not be read"}
    spreads: dict[str, list[float]] = {line: [] for line in LINES}
    for card_id, sets in samples.items():
        for sid, members in sets.items():
            if (card_id, sid) in split:
                continue
            for line in LINES:
                starts = [
                    start
                    for arm, (start, _) in members.items()
                    if arm in quantum and line_of(draws_from_card=quantum[arm]) == line
                ]
                if len(starts) >= 2:
                    spreads[line].append(max(starts) - min(starts))
    return {
        "available": True,
        **{line: {"n_sets": len(spreads[line]), **_spread(spreads[line])} for line in LINES},
    }


def _lines(samples: Samples, quantum: dict[str, bool] | None) -> list[dict[str, Any]]:
    """Per line: its arms, its samples, when it began and ended, and its replies in flight.

    Without the frozen study the arms cannot be told apart, and the run is
    reported as one line named ``all``.
    """
    arms: dict[str, set[str]] = defaultdict(set)
    spans: dict[str, list[tuple[float, float | None]]] = defaultdict(list)
    for sets in samples.values():
        for members in sets.values():
            for arm_id, span in members.items():
                if quantum is None:
                    line = "all"
                else:
                    line = line_of(draws_from_card=quantum.get(arm_id) is True)
                arms[line].add(arm_id)
                spans[line].append(span)
    out: list[dict[str, Any]] = []
    for line in [name for name in (QUANTUM_LINE, PSEUDO_RANDOM_LINE, "all") if name in spans]:
        events: list[tuple[float, int]] = []
        for started, finished in spans[line]:
            if finished is not None and finished > started:
                events += [(started, 1), (finished, -1)]
        most = now = 0
        # An end sorts before a start at the same instant: a stream that takes its
        # next sample the moment the last one ended is one stream, not two.
        for _, step in sorted(events):
            now += step
            most = max(most, now)
        ends = [finished for _, finished in spans[line] if finished is not None]
        out.append(
            {
                "line": line,
                "arms": sorted(arms[line]),
                "n_samples": len(spans[line]),
                "first_start": _iso(min(started for started, _ in spans[line])),
                "last_end": _iso(max(ends)) if ends else None,
                "max_in_flight": most,
            }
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
    ends: dict[tuple[str, str], list[float]] = defaultdict(list)
    split: list[dict[str, Any]] = []
    for card_id in sorted(samples):
        for sid in sorted(samples[card_id]):
            members = samples[card_id][sid]
            for arm_id, (started, finished) in members.items():
                starts[(arm_id, card_id)].append(started)
                if finished is not None:
                    ends[(arm_id, card_id)].append(finished)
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
    split_keys = {(item["card_id"], item["set_id"]) for item in split}

    differences: dict[tuple[str, str], list[float]] = defaultdict(list)
    arm_spread: list[float] = []
    n_sets = all_arms = any_two = 0
    for card_id in sorted(samples):
        for sid in sorted(samples[card_id]):
            members = samples[card_id][sid]
            if len(members) < 2:
                continue
            if all(end is not None for _, end in members.values()):
                n_sets += 1
                latest_start = max(start for start, _ in members.values())
                earliest_end = min(end for _, end in members.values() if end is not None)
                all_arms += latest_start < earliest_end
                any_two += any(
                    max(a[0], b[0]) < min(a[1] or a[0], b[1] or b[0])
                    for a, b in combinations(members.values(), 2)
                )
            if (card_id, sid) in split_keys:
                continue
            for a, b in combinations(sorted(members), 2):
                differences[(a, b)].append(abs(members[a][0] - members[b][0]))
            first = min(start for start, _ in members.values())
            last = max(start for start, _ in members.values())
            arm_spread.append(last - first)

    by_arm = [
        {
            "arm_id": arm_id,
            "card_id": card_id,
            "n_samples": len(values),
            "first_start": _iso(min(values)),
            "median_start": _iso(statistics.median(values)),
            "last_start": _iso(max(values)),
            "last_end": _iso(max(ends[(arm_id, card_id)])) if ends[(arm_id, card_id)] else None,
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
    quantum = _quantum_arms(run_dir)
    return {
        "schema_version": 2,
        "endpoint": SCHEDULE_TABLE,
        "precision": PRECISION,
        "available": bool(by_arm),
        **({} if by_arm else {"reason": "no completed generation rows"}),
        "schedule_version": version,
        "resumed_under": run.get("resumed_under"),
        "sittings": len(sittings),
        "by_arm": by_arm,
        "lines": _lines(samples, quantum),
        "pairs": pairs,
        "spread": {
            "arms": {"n_sets": len(arm_spread), **_spread(arm_spread)},
            "within_line": _within_line(samples, quantum, split_keys),
            "sources": _sources(samples, quantum, split_keys),
        },
        "overlap": {
            "n_sets": n_sets,
            "all_arms": all_arms,
            "share_all_arms": _round(all_arms / n_sets) if n_sets else None,
            "any_two": any_two,
            "share_any_two": _round(any_two / n_sets) if n_sets else None,
        },
        "n_split_sets": len(split),
        "split_sets": split[:SPLIT_SETS_LISTED],
    }


__all__ = ["SCHEDULE_TABLE", "SPLIT_SETS_LISTED", "build"]
