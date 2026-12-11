"""The exclusion rule: which samples the clean analysis leaves out.

One rule, read by the analysis (``analysis.endpoints.load_data`` and
``exclude_tainted``) and by the group phase of a run
(``runner.group_phase``), so that a value computed over the replies of a
prompt is computed over the replies the analysis keeps.
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from pathlib import Path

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
