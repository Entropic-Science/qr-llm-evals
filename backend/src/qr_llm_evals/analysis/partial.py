"""The analysis of a run that did not complete, and how it is told apart from a result.

A run that is paused or aborted can be analysed: its operator wants to see what
it holds before deciding to resume it. Such an analysis is not a result of the
study, and nothing it writes may be read as one. So it differs from the
analysis of a completed run in every place a reader can meet it:

* its folder is ``analysis/p_<plan>`` and never ``analysis/a_<plan>``, so it
  cannot overwrite the analysis of the completed run or be overwritten by it;
* every table has a ``partial`` block that names the state of the run and says
  that the table is not a result (the ``decisions`` table of a designed study
  says it in its own fields: ``confirmatory`` is false, the reason is
  ``partial_run`` and every wording begins with "Not confirmatory");
* every figure carries the same sentence, drawn on it;
* ``manifest.json`` has the block with the replies stored and planned;
* ``narrative.md`` is a fixed text: no model writes prose about a partial run.

Which runs did not complete is decided in one place
(:func:`qr_llm_evals.analysis.decisions.unfinished_state`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: The first letters of an analysis folder: of a completed run, and of any other.
FULL_PREFIX = "a_"
PARTIAL_PREFIX = "p_"
#: The key of the block in a table and in the manifest.
PARTIAL_KEY = "partial"
#: Tables that say it in their own fields and take no extra key (their schema is closed).
SELF_LABELLED = frozenset({"decisions"})


def analysis_id(plan_hash: str, *, partial: bool) -> str:
    """The folder name of an analysis of ``plan_hash``."""
    return f"{PARTIAL_PREFIX if partial else FULL_PREFIX}{plan_hash[:16]}"


def is_partial_id(analysis_id: str) -> bool:
    return analysis_id.startswith(PARTIAL_PREFIX)


def note(state: str) -> str:
    """The sentence every table of a partial analysis carries."""
    return (
        f"Partial analysis: the run is {state} and did not complete. Computed from the "
        "replies that were stored when the analysis was made. Not a result of the study."
    )


def figure_stamp(state: str) -> str:
    """The line drawn on every figure of a partial analysis."""
    return f"PARTIAL ANALYSIS (run {state}): not a result of the study"


def narrative(state: str) -> str:
    """``narrative.md`` of a partial analysis: a fixed text, written by no model."""
    return (
        "# No narrative: this is a partial analysis\n\n"
        f"{note(state)}\n\n"
        "No summary is written for a run that did not complete. The tables and figures "
        "beside this file describe what the run held when they were made, and each of "
        "them says so.\n"
    )


def _counts(run: Mapping[str, Any]) -> dict[str, int]:
    """Replies stored and planned, from the progress the run recorded."""
    done = planned = 0
    by_arm = (run.get("progress") or {}).get("by_arm") or {}
    for arm in by_arm.values() if isinstance(by_arm, Mapping) else ():
        cells = arm.get("by_card") if isinstance(arm, Mapping) else None
        for cell in cells.values() if isinstance(cells, Mapping) else ():
            if isinstance(cell, Mapping):
                done += int(cell.get("done") or 0)
                planned += int(cell.get("total") or 0)
    return {"replies_stored": done, "replies_planned": planned}


def label(state: str, run: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The ``partial`` block: the run's state, the sentence and, given the run, its counts."""
    block: dict[str, Any] = {"run_state": state, "note": note(state)}
    if run is not None:
        block.update(_counts(run))
    return block


def stamp_tables(tables: dict[str, dict[str, Any]], state: str) -> None:
    """Put the ``partial`` block on every table that does not say it in its own fields."""
    for name, table in tables.items():
        if name not in SELF_LABELLED:
            table[PARTIAL_KEY] = label(state)


__all__ = [
    "FULL_PREFIX",
    "PARTIAL_KEY",
    "PARTIAL_PREFIX",
    "SELF_LABELLED",
    "analysis_id",
    "figure_stamp",
    "is_partial_id",
    "label",
    "narrative",
    "note",
    "stamp_tables",
]
