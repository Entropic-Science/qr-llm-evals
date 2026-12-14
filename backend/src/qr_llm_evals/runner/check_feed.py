"""What the orchestrator feeds the run's Breaker, and the stop latch.

Cut out of :mod:`qr_llm_evals.runner.orchestrator` (audit P-2): each function is a method of
:class:`~qr_llm_evals.runner.orchestrator.Orchestrator` moved whole, with ``orch`` for ``self``;
the class keeps a method of the same name that calls it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.cards.schema import EvalCard
from qr_llm_evals.models.schema import Arm
from qr_llm_evals.runner.judge_phase import (
    judge_id_for,
)
from qr_llm_evals.runner.sample import (
    SampleJob,
    SampleOutcome,
)
from qr_llm_evals.runner.scoring import TASK_SCORER
from qr_llm_evals.store.artifacts import iter_jsonl
from qr_llm_evals.store.schema import (
    Halt,
)

if TYPE_CHECKING:
    from qr_llm_evals.runner.orchestrator import Orchestrator

logger = logging.getLogger("qr_llm_evals.runner")


def _note_trip(orch: Orchestrator, trip: rc.Trip | None) -> None:
    """Store the halt of a rule that fired and tell the observers. Once.

    Called from whichever thread fed the Breaker. The halt is written at
    once, so it is on disk while samples in flight are still finishing;
    the state changes to ``paused`` when the orchestrator returns.
    """
    if trip is None:
        return
    with orch._halt_lock:
        if orch._halt is not None:
            return
        halt = Halt.for_run(at=orch.clock(), redact=orch.secrets.redact, **trip.halt_fields())
        orch._halt = halt
    with orch._state_lock, orch._store_lock:
        orch.run_record = orch.store.update_run(lambda stored: stored.with_halt(halt))
    logger.warning(
        "run %s stopped by a result check: %s",
        orch.store.run_id,
        halt.rule,
        extra={"event": "run.check_stopped", "run_id": orch.store.run_id, "rule": halt.rule},
    )
    orch._emit("check.stopped", run_id=orch.store.run_id, **halt.model_dump(mode="json"))
    hooks = orch.dispatch_hooks
    if hooks is not None:
        try:
            hooks.stopped()
        except Exception:  # noqa: BLE001 - a session that will not stop must not undo the halt
            logger.warning("dispatch hook raised on a check stop; ignoring", exc_info=True)


def stop_for(orch: Orchestrator, observe: Callable[[rc.Breaker], rc.Trip | None]) -> None:
    """Hand the Breaker an observation from outside the loops (``runner/watchdog.py``)."""
    orch._note_trip(observe(orch._breaker))


def _may_go_on(orch: Orchestrator) -> bool:
    """False once anything has ended the run's generation."""
    return (
        not orch.control.aborted
        and orch._first_error is None
        and orch._needs_keys is None
        and not orch.stopped
    )


def _job_done(orch: Orchestrator, job: SampleJob, outcome: SampleOutcome | None) -> None:
    """Count a dispatched job off its arm and card; say so when the card's queue has ended."""
    if outcome is None or outcome.generation is None:
        return  # never dispatched (abort, missing key or a stop): the queue has not ended
    with orch._cards_lock:
        key = (job.arm.id, job.card.id)
        left = orch._jobs_left.get(key, 0) - 1
        orch._jobs_left[key] = left
        if left != 0:
            return
        orch._arms_left[job.card.id] = orch._arms_left.get(job.card.id, 0) - 1
        card_ended = orch._arms_left[job.card.id] == 0
    if card_ended:
        orch._note_trip(orch._breaker.end_of_card(job.card.id))


def _seed_scored(orch: Orchestrator, arms: Sequence[Arm], cards: Sequence[EvalCard]) -> None:
    """Give the Breaker the scored samples already stored for each unjudged card.

    ``nothing_parsed`` reads a card's scored samples from its first up to
    the first one that parsed. Counting them from the stored rows means a
    resume or a restart does not move that window. Rows of different arms
    are put in the order their generations finished. Of each arm the rows
    up to its first parsed one are read: a later row cannot come before
    the sample that ends the window.
    """
    for card in cards:
        if card.judge.kind == "llm" or orch._breaker.spent("nothing_parsed", card.id):
            continue
        found: list[tuple[str, int, int, str, str, bool]] = []
        for arm_index, arm in enumerate(arms):
            files = orch.store.arm_card(arm.id, card.id)
            scored: list[tuple[str, bool]] = []
            for row in iter_jsonl(files.scores_jsonl(TASK_SCORER)):
                ref = row.get("sample_ref")
                if not isinstance(ref, str) or "error" in row:
                    continue  # a sample whose scorer failed is not a scored sample
                parsed = rc.unparsed(card.id, row) is None
                scored.append((ref, parsed))
                if parsed:
                    break
            if not scored:
                continue
            wanted = {ref for ref, _ in scored}
            meta: dict[str, tuple[str, str]] = {}
            for gen in iter_jsonl(files.generations_jsonl):
                ref = gen.get("sample_ref")
                if ref in wanted and gen.get("finish_reason") in rc.COMPLETED_FINISH_REASONS:
                    timing = gen.get("timing") or {}
                    meta[ref] = (str(timing.get("finished") or ""), str(gen.get("prompt_id")))
                    if len(meta) == len(wanted):
                        break
            for index, (ref, parsed) in enumerate(scored):
                finished, prompt_id = meta.get(ref, ("", ref))
                found.append((finished, arm_index, index, ref, prompt_id, parsed))
        # The Breaker takes what still counts and ignores the rest.
        for _, _, _, ref, prompt_id, parsed in sorted(found):
            orch._breaker.seed_scored(card.id, prompt_id, ref, parsed=parsed)


def _seed_judged(orch: Orchestrator, arm_ids: Sequence[str], cards: Sequence[EvalCard]) -> None:
    """Give the Breaker the first judge replies already stored for each judged card."""
    for card in cards:
        judge_id = judge_id_for(card, orch.study.judge)
        found: list[tuple[str, int, int, str, bool]] = []
        for arm_index, arm_id in enumerate(arm_ids):
            path = orch.store.arm_card(arm_id, card.id).judge_jsonl(judge_id)
            kept = 0
            for row in iter_jsonl(path):
                ref = row.get("sample_ref")
                status = rc.stored_judge_status(row)
                if not isinstance(ref, str) or status not in rc.FINAL_JUDGE_STATUSES:
                    continue  # no reply came for this row
                found.append(
                    (str(row.get("at") or ""), arm_index, kept, ref, status != "unreadable")
                )
                kept += 1
                if kept >= rc.NOTHING_JUDGED_FIRST:
                    break
        for _, _, _, ref, readable in sorted(found)[: rc.NOTHING_JUDGED_FIRST]:
            orch._breaker.seed_judged(card.id, ref, readable=readable)


def _generation_cells(orch: Orchestrator) -> list[rc.PhaseCell]:
    """Planned and completed samples of every arm and card this orchestrator planned.

    A sample that ended on a finish reason of the provider the harness
    does not map (a content filter, a tool call) is not a failed
    generation for the stop rules, so it is not one of the planned samples
    that ``unfinished`` may find missing: stopping for it would make how a
    reply ended select which samples are generated again.
    """
    with orch._unmapped_lock:
        unmapped = {key: len(refs) for key, refs in orch._unmapped.items()}
    cells: list[rc.PhaseCell] = []
    for arm_id, arm in orch.progress.snapshot().by_arm.items():
        for card_id, cell in arm.by_card.items():
            planned = cell.total - unmapped.get((arm_id, card_id), 0)
            if planned > 0:
                cells.append(rc.PhaseCell(arm_id, card_id, planned, min(cell.done, planned)))
    return cells


def _judge_cells(
    orch: Orchestrator, arm_ids: Sequence[str], cards: Sequence[EvalCard]
) -> tuple[list[rc.PhaseCell], tuple[str, ...]]:
    """For every arm and judged card: completed samples, and those the judge replied to."""
    cells: list[rc.PhaseCell] = []
    missing: list[str] = []
    for card in cards:
        judge_id = judge_id_for(card, orch.study.judge)
        for arm_id in arm_ids:
            completed = orch.store.completed_refs(arm_id, card.id)
            replied = orch.store.completed_judge_refs(arm_id, card.id, judge_id) & completed
            cells.append(rc.PhaseCell(arm_id, card.id, len(completed), len(replied)))
            if len(missing) < rc.HALT_SAMPLE_REFS:
                missing.extend(sorted(completed - replied))
    return cells, tuple(missing[: rc.HALT_SAMPLE_REFS])
