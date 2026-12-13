"""The exclusion rule: which samples the clean analysis leaves out.

One rule, read by the analysis (``analysis.endpoints.load_data`` and
``exclude_tainted``) and by the group phase of a run
(``runner.group_phase``), so that a value computed over the replies of a
prompt is computed over the replies the analysis keeps.

A reply the fallback rule set aside needs no rule here: it is not in the
files the analysis reads (``store/paths.SET_ASIDE_DIR``). A reply the rule
kept although some of its tokens fell back is in them, with its share in its
provenance (:func:`fallback_share_of`); it is analysed, and the analysis
repeats its primary table without every such reply.
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any

from qr_llm_evals.store.artifacts import iter_jsonl

#: Finish reasons of a generation row that holds a completed reply.
COMPLETED_FINISH_REASONS = frozenset({"stop", "length"})
#: The taint of a generation that ended in an error before the reply was complete.
STREAM_ERROR = "stream_error"


def excluded_refs(run_dir: Path, completed: AbstractSet[str]) -> set[str]:
    """Sample refs the exclusion rule leaves out of the clean analysis.

    A tainted sample is left out, with one exception that holds for every plan:
    a ``stream_error`` taint does not exclude a sample that has a completed row.
    That taint was written for an attempt that ended in an error. The sample was
    generated again after a resume, and the taint of the failed attempt says
    nothing about the reply that completed. A sample that also carries a taint
    of another kind stays out, and so does one whose every attempt failed.

    ``completed`` is the set of refs that have a completed generation row.
    ``load_data`` and ``exclude_tainted`` both apply this one rule, so the two
    ways of loading the clean data cannot disagree.
    """
    excluded: set[str] = set()
    for row in iter_jsonl(run_dir / "taints.jsonl"):
        if not row.get("sample_ref"):
            continue
        ref = str(row["sample_ref"])
        if row.get("kind") == STREAM_ERROR and ref in completed:
            continue
        excluded.add(ref)
    return excluded


def fallback_share_of(row: Mapping[str, Any]) -> float | None:
    """The fallback share a stored generation row records, or ``None`` when it records none.

    ``provenance.fallback_share``: the share of the reply's tokens that were
    not drawn from the arm's entropy source. It is written only when it is
    above zero, so ``None`` means that every token was drawn from the source,
    that the reply has no token records of the engine, or that the row is
    older than the fallback rule.
    """
    provenance = row.get("provenance")
    share = provenance.get("fallback_share") if isinstance(provenance, Mapping) else None
    if isinstance(share, bool) or not isinstance(share, int | float):
        return None
    return float(share) if 0 < share <= 1 else None
