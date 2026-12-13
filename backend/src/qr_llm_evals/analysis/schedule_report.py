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
* the late starts (``late``). The arms of a set do not all start with its
  first reply: under the pair rule (version 2) a set is cut into parts, each
  one quantum arm and its share of the other arms, and under sets and waves
  (version 1) a set with more quantum arms than the entropy server has cards
  is sent in waves (``cards.schedule.split``). Either way the groups hold
  both sources alike, so that a late start is as frequent among the controls
  as among the quantum arms. For each arm and each side the block gives the
  share of replies the registered order put outside the first group of their
  set, and how long after the first reply of their set the replies started:
  all of them, and the late ones. The shares follow from the registered
  hashes; the times are measured, and they show whether the run kept to it;
* the groups themselves (``parts``): how far apart the replies of one part
  (or wave) started. Its arms are sent together, so the time between its
  first and its last start is the evidence that a control started with its
  quantum arm. A group whose replies are of more than one sitting is counted
  and left out of the times.

The report reads the run's ``schedule_version`` and cuts a set as that rule
does, from the arms that have a completed reply for it. Only completed
samples are read (finish ``stop`` or ``length``); of a sample tried more than
once, the completed attempt. It describes the run and tests nothing: no
sample is left out and no result is corrected because of a late start. A run
without a ``schedule_version`` gets no report, so the tables of every run
made before the schedule are unchanged.

Imports ``store`` and ``cards`` only.
"""

from __future__ import annotations

import bisect
import math
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

from qr_llm_evals.cards.arm_roles import QUANTUM_SOURCE
from qr_llm_evals.cards.schedule import (
    PAIR_RULE,
    SET_RULE,
    order_arms,
    registered_plan_hash,
    schedule_key,
    set_id,
    split,
)
from qr_llm_evals.store.artifacts import iter_completed_generations, read_json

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


Samples = dict[str, dict[str, dict[str, tuple[float, float | None]]]]


def _unread(key: str | None, arms: dict[str, tuple[bool, str]], version: Any) -> str | None:
    """Why the groups of this run's sets cannot be worked out; ``None`` when they can."""
    if key is None or not arms:
        return "the frozen study or its registered hashes could not be read"
    if version not in (SET_RULE, PAIR_RULE):
        return f"this analysis does not know schedule version {version}"
    return None


def _cuts(
    samples: Samples, arms: dict[str, tuple[bool, str]], key: str, version: int
) -> Iterator[tuple[str, str, list[str], list[list[str]]]]:
    """``(eval, set, arms, groups)`` of every matched set of an observer mode.

    A set is cut as the runner cuts it: within one observer mode, in the
    set's registered arm order, into the groups whose arms the run's rule
    sends together (``cards.schedule.split``: waves under version 1, parts
    under version 2), from the arms that have a completed reply for it.
    """
    for card_id, sets in samples.items():
        for sid, members in sets.items():
            for mode in sorted({arms[arm][1] for arm in members if arm in arms}):
                lane = [arm for arm in members if arm in arms and arms[arm][1] == mode]
                drawing = {arm for arm in lane if arms[arm][0]}
                yield (
                    card_id,
                    sid,
                    lane,
                    split(order_arms(key, card_id, sid, lane), drawing, version),
                )


def _parts(
    samples: Samples,
    arms: dict[str, tuple[bool, str]],
    key: str | None,
    version: Any,
    sitting_of: Callable[[float], int],
) -> dict[str, Any]:
    """The ``parts`` block: how far apart the replies of one part, or wave, started.

    The arms of a group are sent together, so the spread of their starts is
    what shows that a control started with its quantum arm. A group with one
    completed reply has no spread, and a group whose replies are of more than
    one sitting (a crash or a stop cut it) is counted and left out.
    """
    reason = _unread(key, arms, version)
    if key is None or reason is not None:
        return {"available": False, "reason": reason}
    spreads: list[float] = []
    n_groups = n_single = n_split = 0
    for card_id, sid, _, groups in _cuts(samples, arms, key, version):
        members = samples[card_id][sid]
        for group in groups:
            starts = [members[arm][0] for arm in group]
            n_groups += 1
            if len(starts) < 2:
                n_single += 1
            elif len({sitting_of(start) for start in starts}) > 1:
                n_split += 1
            else:
                spreads.append(max(starts) - min(starts))
    return {
        "available": True,
        "kind": "part" if version == PAIR_RULE else "wave",
        "n_groups": n_groups,
        "n_single_reply": n_single,
        "n_split_over_sittings": n_split,
        "n_measured": len(spreads),
        "start_spread": _waits(spreads),
    }


def _late(
    samples: Samples,
    arms: dict[str, tuple[bool, str]],
    key: str | None,
    torn: set[tuple[str, str]],
    version: Any,
) -> dict[str, Any]:
    """The ``late`` block: who did not start with the first reply of a set, and when they did.

    A reply is late when the registered order puts it outside the first
    group of its set (:func:`_cuts`). The start of a reply is counted from
    the earliest start of its set and observer mode. A set that was completed
    in more than one sitting (``torn``) is left out of the times, because its
    replies are hours apart for another reason.
    """
    reason = _unread(key, arms, version)
    if key is None or reason is not None:
        return {"available": False, "reason": reason}
    cells: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "late": 0, "after": [], "late_after": []}
    )
    for card_id, sid, lane, groups in _cuts(samples, arms, key, version):
        members = samples[card_id][sid]
        behind = {arm for group in groups[1:] for arm in group}
        first = min(members[arm][0] for arm in lane)
        for arm in lane:
            cell = cells[arm]
            cell["n"] += 1
            cell["late"] += arm in behind
            if (card_id, sid) in torn:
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
    for arm_id, _, row in iter_completed_generations(run_dir):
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
    split_sets: list[dict[str, Any]] = []

    def sitting_of(start: float) -> int:
        return max(0, bisect.bisect_right(sittings, start) - 1)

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
                seen = sorted({sitting_of(start) for start, _ in members.values()})
                if len(seen) > 1:
                    split_sets.append(
                        {"card_id": card_id, "set_id": sid, "sittings": [i + 1 for i in seen]}
                    )

    study_arms, key = _study_arms(run_dir), _key(run_dir, run, plan_hash)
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
        "split_sets": split_sets,
        "late": _late(
            samples,
            study_arms,
            key,
            {(item["card_id"], item["set_id"]) for item in split_sets},
            version,
        ),
        "parts": _parts(samples, study_arms, key, version, sitting_of),
        "card_waits": _card_waits(run_dir),
    }


__all__ = ["SCHEDULE_TABLE", "build"]
