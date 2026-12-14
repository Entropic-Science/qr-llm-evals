"""The two lines of a run: their arms, their streams, their order, and the loop of a phase.

Cut out of :mod:`qr_llm_evals.runner.orchestrator` (audit P-2): each function is a method of
:class:`~qr_llm_evals.runner.orchestrator.Orchestrator` moved whole, with ``orch`` for ``self``;
the class keeps a method of the same name that calls it.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from qr_llm_evals.cards import schedule
from qr_llm_evals.cards.schema import EvalCard
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.models.schema import Arm
from qr_llm_evals.runner.sample import (
    SampleJob,
)

if TYPE_CHECKING:
    from qr_llm_evals.runner.orchestrator import Orchestrator

logger = logging.getLogger("qr_llm_evals.runner")


def line_of(orch: Orchestrator, arm: Arm) -> str:
    """The line ``arm``'s samples stand in (``cards/schedule.LINES``)."""
    return orch._line_of[arm.id]


def _line_arms(orch: Orchestrator) -> tuple[int, int]:
    """How many of the arms the run generates for stand in each line: quantum, others."""
    arms = orch.runnable_arms()
    quantum = sum(1 for arm in arms if orch.line_of(arm) == schedule.QUANTUM_LINE)
    return quantum, len(arms) - quantum


def line_streams(orch: Orchestrator) -> dict[str, int]:
    """Streams of each line under the limit on requests in flight.

    ``cards/schedule.line_streams``: at most half of the limit, rounded
    down, for the quantum line and the others for the pseudo-random line;
    the same numbers in every phase.
    """
    return schedule.line_streams(*orch._line_arms(), orch.config.max_inflight)


def _inflight_problem(orch: Orchestrator) -> str | None:
    return schedule.inflight_problem(*orch._line_arms(), orch.config.max_inflight)


def _line_slots(orch: Orchestrator) -> dict[str, threading.BoundedSemaphore]:
    """The request slots of each line: as many as the line has streams.

    A request holds a slot of its arm's line while it is in flight, in a
    line's own streams and in an eval that runs through Inspect alike.
    """
    if orch._one_line:
        shared = threading.BoundedSemaphore(max(1, orch.config.max_inflight))
        return dict.fromkeys(schedule.LINES, shared)
    streams = orch.line_streams()
    return {line: threading.BoundedSemaphore(max(1, streams[line])) for line in schedule.LINES}


def _lines(
    orch: Orchestrator,
    arms: Sequence[Arm],
    cards: Sequence[EvalCard],
    plans: Mapping[str, Sequence[SampleJob]],
) -> list[tuple[str, int, deque[SampleJob]]]:
    """The lines of a phase: name, streams, and the samples in the order they are taken.

    The evals in the phase's order, the sets of an eval in the registered
    order and, within a set, the line's arms in the registered arm order
    (``cards/schedule.line_key``). A run started before the schedule keeps
    the order of its plan. Where the limit leaves the quantum line no
    stream the samples of all arms stand in one line.

    The supervised arms of a source stand in a line of their own, named
    ``<line>/supervised``, by the same rule: their samples wait for an
    observer's session, and in the line of the other arms they would hold
    those back. A waiting sample holds no request slot, and when the
    session runs its request takes a slot of its source, so the half
    holds for the two together.
    """
    card_index = {card.id: index for index, card in enumerate(cards)}
    key = orch.schedule_key() if orch.scheduled else None

    def rank(job: SampleJob) -> tuple[int, str, str, str, str]:
        sid = schedule.set_id(job.ctx.prompt_id, job.epoch, job.told)
        return schedule.line_key(
            key, card_index[job.card.id], job.card.id, sid, job.arm.id, job.position
        )

    streams = orch.line_streams()
    out: list[tuple[str, int, deque[SampleJob]]] = []
    for line in ("all",) if orch._one_line else schedule.LINES:
        for mode in ("unsupervised", "supervised"):
            jobs = [
                job
                for arm in arms
                if arm.observer_mode == mode and (orch._one_line or orch.line_of(arm) == line)
                for job in plans[arm.id]
            ]
            if not jobs:
                continue
            name = line if mode == "unsupervised" else f"{line}/{mode}"
            count = orch.config.max_inflight if orch._one_line else streams[line]
            out.append((name, max(1, count), deque(sorted(jobs, key=rank))))
    return out


def plan_lines(
    orch: Orchestrator, cards: Sequence[EvalCard] | None = None
) -> dict[str, list[SampleJob]]:
    """The pending samples of each line, in the order its streams take them.

    Over the evals the thin runner generates for, or over ``cards``. What
    a phase runs is this plan made when the phase starts (:meth:`_run_phase`).
    """
    arms = orch.runnable_arms()
    chosen = list(cards) if cards is not None else orch.thin_cards()
    plans = {arm.id: orch.plan_arm(arm, chosen) for arm in arms}
    return {name: list(line) for name, _, line in orch._lines(arms, chosen, plans)}


def _run_phase(orch: Orchestrator, arms: Sequence[Arm], cards: Sequence[EvalCard]) -> None:
    """Plan at phase start, then run it; derived phases therefore see stored prerequisites.

    Each line is walked by its own streams, the two lines side by side.
    A stream takes the next sample of its line when its last one has
    ended; nothing here waits for the other line.
    """
    plans = {arm.id: orch.plan_arm(arm, cards, repair=True) for arm in arms}
    # What the phase will run is known now: the file says so before the first reply.
    orch._save_progress(force=True)
    if not orch._begin_phase(arms, cards, plans):
        return
    threads: list[threading.Thread] = []
    for name, streams, line in orch._lines(arms, cards, plans):
        lock = threading.Lock()
        threads.extend(
            threading.Thread(
                target=orch._stream,
                args=(line, lock),
                name=f"line-{name}-{index}",
                daemon=True,
            )
            for index in range(min(streams, len(line)))
        )
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def _stream(orch: Orchestrator, line: deque[SampleJob], lock: threading.Lock) -> None:
    """One stream of a line: the line's next sample when the last one has ended.

    A host pause is waited out before a sample is taken, so a paused run
    holds no sample of its lines. An abort, a check stop, a missing key or
    an error elsewhere ends the stream; what it did not take is planned
    again when the run is resumed.
    """
    while orch._may_go_on():
        if orch.control.paused:
            if not orch._hold_while_paused():
                return
            continue
        with lock:
            if not line:
                return
            job = line.popleft()
        orch._worker(job)


def _begin_phase(
    orch: Orchestrator,
    arms: Sequence[Arm],
    cards: Sequence[EvalCard],
    plans: Mapping[str, Sequence[SampleJob]],
) -> bool:
    """Count the phase's jobs per arm and card; False when a check stop leaves nothing to do."""
    jobs_left: dict[tuple[str, str], int] = {}
    for arm in arms:
        for job in plans[arm.id]:
            key = (arm.id, job.card.id)
            jobs_left[key] = jobs_left.get(key, 0) + 1
    with orch._cards_lock:
        orch._jobs_left = jobs_left
        orch._arms_left = {
            card.id: sum(1 for arm in arms if jobs_left.get((arm.id, card.id), 0) > 0)
            for card in cards
        }
        ended = [card.id for card in cards if orch._arms_left[card.id] == 0]
    # A card with nothing left to generate has reached the end of its queue.
    for card_id in ended:
        orch._note_trip(orch._breaker.end_of_card(card_id))
    return not orch.stopped


def schedule_key(orch: Orchestrator) -> str:
    """``cards/schedule.schedule_key`` of the run's config hash and its plan hash.

    The plan hash is the one the frozen pre-registration states. A study
    whose document states none (only a test's stand-in renderer writes
    such a document) is planned from its config, which is how the
    registered plan is made.
    """
    if orch._schedule_key is None:
        plan_hash: str | None = None
        try:
            prereg_md = orch.store.study_dir.prereg_md.read_text(encoding="utf-8")
        except OSError:
            prereg_md = ""
        plan_hash = schedule.registered_plan_hash(prereg_md)
        if plan_hash is None:
            plan_hash = StatisticalPlan.from_config(orch.study, orch.cards).plan_hash
        orch._schedule_key = schedule.schedule_key(orch.run_record.config_hash, plan_hash)
    return orch._schedule_key
