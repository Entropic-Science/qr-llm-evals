"""The evals that run through Inspect: their arms and the requests Inspect sends.

Cut out of :mod:`qr_llm_evals.runner.orchestrator` (audit P-2): each function is a method of
:class:`~qr_llm_evals.runner.orchestrator.Orchestrator` moved whole, with ``orch`` for ``self``;
the class keeps a method of the same name that calls it.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.cards.schema import EvalCard
from qr_llm_evals.models.envelope import (
    SampleContext,
)
from qr_llm_evals.models.schema import Arm
from qr_llm_evals.runner.control import CheckStopped, RunControlError
from qr_llm_evals.runner.judge_phase import (
    NeedsKeysError,
)
from qr_llm_evals.runner.sample import (
    SampleJob,
)
from qr_llm_evals.runner.tasks import (
    LoadedTask,
    messages_hash,
)
from qr_llm_evals.store.schema import (
    GenerationRow,
)

if TYPE_CHECKING:
    from qr_llm_evals.runner.orchestrator import Orchestrator

logger = logging.getLogger("qr_llm_evals.runner")


def _run_inspect_card(orch: Orchestrator, arms: Sequence[Arm], card: EvalCard) -> None:
    """One eval that runs through Inspect: every arm at once, each in a thread of its own.

    Inspect generates one sample at a time for an arm, in its own order,
    so each arm has one stream here and the arms run side by side. Its
    samples are not put in a line across the arms. A request takes a slot
    of its arm's line (:meth:`dispatch`), so quantum replies have no more
    than half of the limit here either.
    """
    threads = [
        threading.Thread(
            target=orch._inspect_arm,
            args=(arm, card),
            name=f"inspect-{arm.id}-{card.id}",
            daemon=True,
        )
        for arm in arms
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def _inspect_arm(orch: Orchestrator, arm: Arm, card: EvalCard) -> None:
    """Run ``card`` through Inspect on ``arm`` and record how it ended."""
    executor = orch._inspect_executor
    if executor is None:  # checked by the caller; kept for the type
        return
    orch._inspect_incomplete.pop(arm.id, None)
    try:
        executor(orch, arm, card)
    except NeedsKeysError as err:
        orch._needs_keys = err
    except Exception as err:  # noqa: BLE001 - a child failure, or a stop
        incomplete = orch._inspect_incomplete.pop(arm.id, None)
        if incomplete is not None and not orch.control.aborted:
            # Inspect cannot go on past a sample without a reply.
            # That is a stop the host can resume, not an abort.
            ref, cause = incomplete
            orch._note_trip(orch._breaker.inspect_incomplete(arm.id, ref, cause))
        # An arm that was ended because another arm stopped the run, or
        # because a key is missing, has no error of its own.
        if not orch.stopped and orch._needs_keys is None and orch._first_error is None:
            orch._first_error = err


def dispatch_inspect(
    orch: Orchestrator, arm: Arm, card: EvalCard, ctx: SampleContext, messages: list[dict[str, str]]
) -> GenerationRow:
    """Inspect IPC adapter to the *same* dispatch/row/Tier-0 path as thin jobs.

    Raises :class:`CheckStopped` when a result check has stopped the run,
    and when this sample did not complete: Inspect cannot go on without
    it, so the bridge closes its child and the run pauses.
    """
    if not orch.control.started:
        raise RunControlError("Inspect dispatch needs explicit start")
    if orch.stopped:
        raise CheckStopped("a result check stopped the run")
    if orch.control.paused and not orch._hold_while_paused():
        if orch.stopped:
            raise CheckStopped("a result check stopped the run")
        raise RunControlError("Inspect run aborted")
    if ctx.card_id != card.id:
        raise ValueError("Inspect card/context mismatch")
    ref = ctx.sample_ref(arm.id)
    key = (arm.id, card.id)
    if key not in orch._inspect_rows:
        orch._inspect_rows[key] = {
            row.sample_ref: row
            for row in orch.store.generations(*key)
            if row.finish_reason in rc.COMPLETED_FINISH_REASONS
        }
    row = orch._inspect_rows[key].get(ref)
    if row is not None:
        if row.messages_hash != messages_hash(messages):
            raise ValueError("Inspect resume prompt differs from stored generation")
        return row
    module = ModuleType("inspect_messages")
    module.build_messages = lambda item, told: messages  # type: ignore[attr-defined]
    module.score = lambda sample: {}  # type: ignore[attr-defined]
    task = LoadedTask(card, module, Path("<inspect>"))
    job = SampleJob(
        arm,
        orch._model_for(arm),
        card,
        task,
        {"prompt_id": ctx.prompt_id},
        ctx.epoch,
        None,
        ctx,
    )
    outcome = orch.dispatch(job)
    row = outcome.generation
    if outcome.completed and row is not None:
        orch._inspect_rows[key][ref] = row
        return row
    if row is not None and not outcome.aborted:
        orch._inspect_incomplete[arm.id] = (ref, outcome.cause)
        raise CheckStopped("an Inspect sample did not complete")
    if orch.stopped:
        raise CheckStopped("a result check stopped the run")
    if row is None:
        raise RuntimeError("Inspect dispatch returned no generation row")
    return row
