"""Finishing a completed reply that a crash left half stored.

A completed sample is stored as five appends under one lock, in this order:
its taints, its generation row, its token records, its flags, its score row.
The score row is the last one and every completed sample gets one (also when
its scorer failed), so it says that the sample was stored whole. A process
that is killed between the generation row and the score row leaves a
completed reply which a resume skips, because it has its row, and which was
never scored: it would be missing from every outcome of its eval.

When an arm's eval is planned, every completed reply without a score row is
finished here (:func:`repair_torn`):

* It is scored. The score never existed, so this is not scoring a stored
  reply again (AGENTS.md invariant 11).
* The checks look at it, as they look at every completed sample once, and its
  flags are written unless the sample has flags already.
* Its token records cannot be made again: the engine's token log holds no raw
  log-probability, and the API's were lost with the process. So nothing is
  rebuilt. A sample that should have token records and has none gets the flag
  ``tier0_missing``. A sample whose records may be a part of what the reply
  had gets the taint ``stateless_row`` and is left out of the clean analysis,
  because a token-stream outcome over half a reply is a wrong value. That is a
  sample whose number of records is not the reply's token count, and, in a run
  that stored its records as plain lines, the sample at the end of a file that
  was cut. The records of a reply are now one frame, which is read whole or
  not at all (``store/frames.py``): a write that was cut leaves the reply
  without records, and it is flagged ``tier0_missing``.

Nothing is generated again and nothing is removed. The Breaker is not fed: the
sample belongs to a sitting that ended.

Layer 2: ``cards``, ``store``, ``tier0`` and the runner's own modules.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import ValidationError

from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.cards.schema import EvalCard
from qr_llm_evals.runner.scoring import TASK_SCORER, score_reply
from qr_llm_evals.runner.tasks import LoadedTask
from qr_llm_evals.store.artifacts import encode_line, ends_mid_line, iter_jsonl
from qr_llm_evals.store.schema import GenerationRow, ResultFlag, Taint
from qr_llm_evals.store.store import RunStore
from qr_llm_evals.tier0.schema import Tier0Record

logger = logging.getLogger("qr_llm_evals.runner")

#: A flag's detail is harness-written and short; the record refuses more.
FLAG_DETAIL_MAX = 300
#: What the taint of a sample with part of its token records says.
PARTIAL_RECORDS = (
    "the harness stopped while this sample was being stored, and its token records may be "
    "a part of the reply's"
)
#: What the flag of a sample without its token records says.
LOST_RECORDS = "the harness stopped before the token records of this sample were stored"


@dataclass(frozen=True, slots=True)
class RepairContext:
    """What the repair needs from the orchestrator that plans the run."""

    store: RunStore
    clock: Callable[[], datetime]
    redact: Callable[[str], str]
    #: The run's token records come from the engine's log (``Run.tier0_source``).
    expects_engine_log: bool
    #: Whether a sample of this arm asked the engine for its token log.
    asked_for_token_log: bool
    #: One lock for every write to the run's files.
    write_lock: Any


def scored_refs(store: RunStore, arm_id: str, card_id: str) -> set[str]:
    """Samples of the arm's eval that were scored: their last score row holds a scorer's answer.

    A row that says the eval's verifier was not there (``verifier_status``
    begins with ``unavailable``: the sandbox of ``livecodebench`` was down)
    is not a score. The reply was never scored, so it is scored when its
    eval is next planned, like a reply a crash left without its row; the
    later row is the one the analysis reads.
    """
    path = store.arm_card(arm_id, card_id).scores_jsonl(TASK_SCORER)
    scored: dict[str, bool] = {}
    for row in iter_jsonl(path):
        if row.get("sample_ref"):
            scored[str(row["sample_ref"])] = not rc.verifier_unavailable(row)
    return {ref for ref, done in scored.items() if done}


def _stored_records(
    store: RunStore, arm_id: str, card_id: str, refs: set[str]
) -> dict[str, list[Tier0Record]]:
    """The stored token records of ``refs``, by sample, in token order."""
    found: dict[str, dict[int, Tier0Record]] = {ref: {} for ref in refs}
    for row in store.iter_tier0_rows(arm_id, card_id):
        ref = row.get("sample_ref")
        if ref not in found:
            continue
        try:
            record = Tier0Record.model_validate(row)
        except ValidationError:
            continue
        found[str(ref)][record.token_index] = record
    return {ref: [records[i] for i in sorted(records)] for ref, records in found.items()}


def repair_torn(
    ctx: RepairContext,
    arm_id: str,
    card: EvalCard,
    task: LoadedTask,
    items: Sequence[Mapping[str, Any]],
    refs: set[str],
) -> list[str]:
    """Finish the completed replies ``refs`` of one arm's eval; the samples that were finished.

    ``items`` are the eval's items as the run plans them now. A reply whose
    item is no longer among them (an eval built from other replies) cannot be
    scored and is left as it is, with a line in the log.
    """
    if not refs:
        return []
    store = ctx.store
    rows: dict[str, GenerationRow] = {}
    for row in store.generations(arm_id, card.id):
        if row.sample_ref in refs and row.finish_reason in rc.COMPLETED_FINISH_REASONS:
            rows[row.sample_ref] = row
    by_prompt = {str(item["prompt_id"]): item for item in items}
    files = store.arm_card(arm_id, card.id)
    # Only a plain token file can end in the middle of a reply's rows. A frame is
    # read whole or not at all (store/frames.py), so a reply stored in frames has
    # all of its records or none.
    cut = ends_mid_line(files.tier0_jsonl)
    records_of = _stored_records(store, arm_id, card.id, set(rows))
    flagged = {str(row.get("sample_ref")) for row in store.iter_flag_rows()}
    tainted = {t.sample_ref for t in store.taints() if t.kind == "stateless_row"}
    expects_records = ctx.asked_for_token_log and ctx.expects_engine_log
    repaired: list[str] = []
    for ref in sorted(rows):
        row = rows[ref]
        item = by_prompt.get(row.prompt_id)
        if item is None:
            logger.warning(
                "run %s: %s has a completed reply and no score, and its item is not among the "
                "eval's items any more; it stays without a score",
                store.run_id,
                ref,
            )
            continue
        now = ctx.clock()
        findings = list(rc.generation_findings(row.output, row.finish_reason))
        records = records_of.get(ref, [])
        taint: Taint | None = None
        if records and (cut or len(records) != row.usage.completion_tokens):
            # Part of the reply's tokens is not a record of the reply.
            if ref not in tainted:
                taint = Taint(sample_ref=ref, kind="stateless_row", detail=PARTIAL_RECORDS, at=now)
            records = []
        elif not records and ref not in tainted and expects_records:
            findings.append(rc.Finding("tier0_missing", LOST_RECORDS))
        outside = rc.u_outside_bracket((r.u, r.cdf_lo, r.cdf_hi) for r in records)
        if outside is not None:
            findings.append(outside)
        score_row, _cause = score_reply(
            task,
            sample_ref=ref,
            prompt_id=row.prompt_id,
            epoch=row.epoch,
            item=dict(item),
            told=row.told_condition,
            text=row.output,
            thinking=row.thinking,
            finish_reason=row.finish_reason,
            tier0_records=records,
            findings=findings,
            redact=ctx.redact,
        )
        flags = [
            ResultFlag(
                sample_ref=ref,
                kind=finding.kind,
                phase=finding.phase,
                card_id=card.id,
                arm_id=arm_id,
                detail=ctx.redact(finding.detail)[:FLAG_DETAIL_MAX],
                count=finding.count,
                at=now,
            )
            for finding in findings
        ]
        for record in (*flags, *([taint] if taint is not None else [])):
            encode_line(record)
        with ctx.write_lock:
            if taint is not None:
                store.append_taint(taint)
            if ref not in flagged:
                store.append_flags(flags)
            # Last, as for every sample: the score row says the sample is whole.
            store.append_score(arm_id, card.id, TASK_SCORER, score_row)
        repaired.append(ref)
        logger.warning(
            "run %s: %s was stored without its score when the harness stopped; it was scored "
            "now and the checks looked at it%s",
            store.run_id,
            ref,
            "; its token records may be incomplete and it is tainted" if taint is not None else "",
            extra={"event": "run.sample_repaired", "run_id": store.run_id, "sample_ref": ref},
        )
    return repaired


__all__ = ["LOST_RECORDS", "PARTIAL_RECORDS", "RepairContext", "repair_torn", "scored_refs"]
