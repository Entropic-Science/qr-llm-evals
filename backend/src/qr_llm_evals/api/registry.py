"""In-process registry of live runs (spec §2.1, §2.4, D-14).

A :class:`LiveRun` is everything about a run that exists **only in memory**:
its :class:`~qr_llm_evals.runner.control.RunControl`, its event bus (the SSE
fan-out), its :class:`~qr_llm_evals.keys.secrets.SecretBag` and the thread the
orchestrator runs on. The store holds the durable half (``run.json`` + JSONL).

A backend restart therefore loses every ``LiveRun``; :func:`mark_orphans`
flips each run it interrupted to ``needs_keys`` at boot so the host re-enters
the BYO keys and resumes (D-14: honest about never persisting keys). A run
that held no key has none to re-enter and becomes ``paused`` instead. A run
that was never started keeps its state: its first start is still to come, and
the orchestrator records what a first start records. A run that was executing
when the backend stopped, or when it ended without stopping, carries
``interrupted_at`` until it is started or resumed again; the boot tells its
host by that field.

Threading: the orchestrator is synchronous and blocks; it runs on a daemon
thread per run. ``start`` / ``resume`` are the only paths into ``running``
and both need an explicit host control call (AGENTS.md invariant 6).

One run generates at a time (:meth:`RunRegistry.entering`). A run's streams
are the limit on requests in flight, half of them for its quantum arms, and
the draw size of a study is chosen for the quantum streams of one run on the
entropy server's cards: a second run that generated beside it would slow both
and could push quantum replies onto the fallback source. A start or a resume is refused with
the id of the run in the way while that run sends replies to the engine or
may send one without a host action (:attr:`LiveRun.generating`). A run that
is paused with nothing in flight, or that is past its generation (judging,
computing), is not in the way. A readiness check generates on the engine too:
one made for no run is refused while a run generates or is being started
(:meth:`RunRegistry.busy`), and a run is not started while such a check
generates (``api/routes/runs.py``). Nothing else in the harness holds a reply
back: no reply waits for a card.

``run.json`` is changed only through ``RunStore.update_run``, here and in the
orchestrator: each writer changes its own fields on the record as it is on
disk, so the thread of a run and a host action never undo each other.

Storing as it goes, and resume, as one rule. Every phase writes each result
the moment it has it, and a resume asks the files, never the memory, what is
still to do. So an interruption at any point (a pause, a stop, a crash, a
restart) loses at most the work in flight, and a resume ends with the files
an uninterrupted run would have written:

=============  ===================================  =================================
phase          stored at once                       what a resume does
=============  ===================================  =================================
generation     the reply row, its token frame,      plans the samples without a
               its score row, its flags; a reply    completed reply; a completed
               set aside under ``set_aside/``       reply without its score row is
                                                    scored first (``runner/repair``)
judge          one judge row per reply, in the      judges the replies without a
               order of the schedule                judge row, in the same order
group          one row per group in                 computes the groups that have no
               ``scores/group.jsonl``               values; never one a second time
analysis       nothing until it is complete; the    computes it again from the
               tables are a function of the files   stored files (open groups first)
=============  ===================================  =================================

The state that a resume starts from: ``paused`` and ``needs_keys`` (by a host
or a stop; a stop needs its approval) resume with :meth:`RunRegistry.entering`
and a new readiness check; ``running``, ``analysing`` and every other
unfinished state left by a restart are made ``paused``, ``needs_keys`` or
``complete`` by :func:`mark_orphans`. There is no other way back into a run.

Shutdown (:meth:`RunRegistry.close_all`): every run is paused first, so that
no new reply starts while the replies in flight finish; after the drain
time the work that is left is ended with ``RunControl.shutdown``, which the
orchestrator stores as ``paused``. A backend that stops never leaves a run
``aborted``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from qr_llm_evals.file_lock import FileLock
from qr_llm_evals.keys.secrets import SecretBag
from qr_llm_evals.readiness.components import note_change
from qr_llm_evals.runner.control import RunControl, RunControlError
from qr_llm_evals.runner.events import EventSink, RunEvent, RunEventBus
from qr_llm_evals.store.schema import ReadinessReport, Run, RunState
from qr_llm_evals.store.store import RunStore

log = logging.getLogger("qr_llm_evals.api.registry")

TERMINAL_STATES: frozenset[str] = frozenset({"complete", "aborted"})
#: Why a pause is refused once the run has stopped generating.
PAUSE_AFTER_GENERATION = (
    "the run has finished generating and is judging or grouping its replies, which a pause "
    "does not stop; abort it to stop"
)
#: States from which ``start`` is accepted: the run was never started.
STARTABLE: frozenset[str] = frozenset({"created", "ready"})
#: States from which ``resume`` is accepted.
RESUMABLE: frozenset[str] = frozenset({"paused", "needs_keys", "ready"})
#: How long a shutdown waits for a run's thread once its work has been ended.
CLOSE_JOIN_S = 10.0
#: How often a shutdown looks whether the replies in flight have finished.
DRAIN_POLL_S = 0.05

#: The two host actions that lead into ``running``.
Entry = Literal["start", "resume"]
#: Why a readiness check was made for a run (``readiness_log.jsonl``).
ReadinessPurpose = Literal["launch", "start", "resume"]

NEEDS_KEYS_FIRST = "run needs its provider keys first (POST /runs/{id}/keys)"


class Runnable(Protocol):
    """The slice of ``Orchestrator`` the registry drives.

    An orchestrator may also have ``start_refusals() -> list[str]``: why the
    run must not be started now (``Orchestrator.start_refusals``). The
    registry asks it before it starts the run's thread.
    """

    def run(self) -> Run: ...


#: Builds the orchestrator for one run; the app injects transports through it.
OrchestratorFactory = Callable[[RunStore, SecretBag, RunControl, EventSink], Runnable]


class LiveRun:
    def __init__(self, run_store: RunStore, secrets: SecretBag, *, queue_size: int) -> None:
        self.run_store = run_store
        self.secrets = secrets
        self.control = RunControl()
        self.bus = RunEventBus(queue_size)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        #: Set while a partial analysis reads the run folder. The run keeps its
        #: state (paused, aborted), so a crash cannot leave it in another one;
        #: this is what keeps a start or a resume out meanwhile.
        self._partial_analysis = threading.Lock()
        #: Held from the first check of a start or a resume until its thread
        #: runs, the readiness check in between included: one at a time.
        self._entering = threading.Lock()
        #: Set once the backend began to shut down: nothing starts any more.
        self._closing = False

    @property
    def run_id(self) -> str:
        return self.run_store.run_id

    @property
    def thread_alive(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    @property
    def at_rest(self) -> bool:
        """True when no reply of the run is being generated and none is about to be.

        ``RunControl.quiet``, not the number of streams: a reply whose request
        is being built has no stream yet and is sent a moment later, and so
        is one generated in place of a reply the fallback rule set aside,
        also while the run is paused.
        """
        return not self.thread_alive or self.control.quiet

    @property
    def generating(self) -> bool:
        """True while the run sends replies to the engine, or may send one without a host action.

        A thread that runs and has not left its generation phases, unless it
        is held (paused by its host, or ended) and nothing of it is in flight
        or on its way. A paused run goes on only through a resume, which is
        asked whether another run generates.
        """
        if not self.thread_alive or self.control.generation_over:
            return False
        held = self.control.paused or self.control.aborted
        return not (held and self.control.quiet)

    def read(self) -> Run:
        return self.run_store.read_run()

    def update(self, **fields: Any) -> Run:
        """Change fields of ``run.json`` on the record as it is on disk now."""
        return self.run_store.update_run(lambda run: run.model_copy(update=fields))

    def set_state(self, state: RunState, **extra: object) -> Run:
        """Persist a state change made by the API itself (not by the orchestrator)."""
        run = self.update(state=state, **extra)
        self.bus.emit(
            RunEvent(
                "run.state",
                {"run_id": run.run_id, "state": state, "at": datetime.now(UTC).isoformat()},
            )
        )
        return run

    # ── partial analysis ──────────────────────────────────────────────────

    def begin_partial_analysis(self) -> bool:
        """Claim the run folder for a partial analysis; ``False`` when one is running."""
        return self._partial_analysis.acquire(blocking=False)

    def end_partial_analysis(self) -> None:
        self._partial_analysis.release()

    @property
    def partial_analysis_running(self) -> bool:
        return self._partial_analysis.locked()

    def _refuse_during_partial_analysis(self, action: str) -> None:
        if self.partial_analysis_running:
            raise RunControlError(
                f"a partial analysis of this run is being computed; {action} it when that has ended"
            )

    # ── the way into running ──────────────────────────────────────────────

    @contextmanager
    def entering(self) -> Iterator[None]:
        """Claim the run for one start or resume, from its first check to its thread.

        A start is several steps (the state, the readiness report, the
        thread), and the readiness check between them takes seconds. A second
        start or resume that arrives meanwhile is refused, not queued.
        """
        if not self._entering.acquire(blocking=False):
            raise RunControlError(
                "this run is already being started or resumed; wait for that to finish"
            )
        try:
            yield
        finally:
            self._entering.release()

    def check(self, action: Entry) -> Run:
        """Refuse a start or a resume the run cannot take; the record otherwise.

        Asked before the readiness check, so that nothing is generated on the
        engine for a run that could not start anyway, and again by
        :meth:`start` and :meth:`resume` themselves.
        """
        run = self.read()
        self._refuse_during_partial_analysis(action)
        if self._closing:
            raise RunControlError("the backend is shutting down; nothing is started now")
        if action == "start":
            if run.state not in STARTABLE:
                raise RunControlError(f"cannot start a run in state {run.state!r}")
            if run.needs_keys:
                raise RunControlError(NEEDS_KEYS_FIRST)
            return run
        if run.state in TERMINAL_STATES:
            raise RunControlError(f"cannot resume a run in state {run.state!r}")
        if run.state == "needs_keys" or run.needs_keys:
            raise RunControlError(NEEDS_KEYS_FIRST)
        if run.state not in RESUMABLE and run.state != "running":
            raise RunControlError(f"cannot resume a run in state {run.state!r}")
        if self.thread_alive and not self.control.paused and not run.open_halts():
            raise RunControlError("this run is running; there is nothing to resume")
        if self.thread_alive and run.open_halts():
            # Lifting the pause would do nothing: the orchestrator is on
            # its way out and only a new one goes on past a check stop.
            raise RunControlError(
                "a check has stopped this run and the samples that were already "
                "being generated are still finishing; resume once the run is paused"
            )
        return run

    def check_at_rest(self) -> None:
        """Refuse a readiness check while a reply of this run is still being generated.

        The check generates on the engine and draws from the entropy cards. A
        reply of the run that is in flight would share a card with it, and the
        check would measure an engine that is busy with the run.
        """
        if not self.at_rest:
            raise RunControlError(
                "replies of this run are still being generated "
                f"({self.control.in_flight_count} in flight); the readiness "
                "check that a resume makes waits for them, so resume when they have finished"
            )

    def note_readiness(
        self, report: ReadinessReport, *, purpose: ReadinessPurpose, blocking: list[str]
    ) -> None:
        """Keep a readiness check that was made for this run.

        Every check is a line of ``readiness_log.jsonl``. Only a report that
        lets the study start becomes the report the run goes by
        (``readiness.json`` and ``run.json``); one that refused changes
        nothing of the run. A check that finds another sampler or entropy
        server than the run's last report names gets a warning that says so
        (``readiness.components.note_change``): the run may go on, and its
        record shows that it was not sampled by one software throughout.
        """
        report = note_change(report, self.run_store.read_run().readiness)
        dumped = report.model_dump(mode="json")
        self.run_store.append_readiness_log(
            {
                "at": dumped["at"],
                "purpose": purpose,
                "passed": not blocking,
                "blocking": blocking,
                "report": dumped,
            }
        )
        if not blocking:
            self.run_store.record_readiness(report)

    def start(self, factory: OrchestratorFactory) -> Run:
        self.check("start")
        self._launch(factory)
        return self.read()

    def resume(self, factory: OrchestratorFactory) -> Run:
        run = self.check("resume")
        del run  # checked; the record is read again once the run has moved
        with self._lock:
            if self.thread_alive:
                self.control.resume()
                return self.read()
        # The orchestrator returned (a check stop, needs_keys after a restart,
        # or a prior backend process): start a fresh one. It plans again from
        # the store, so it skips completed sample_refs, tries the rest again
        # with the keys held now, and stamps an open halt as resumed.
        self.control = RunControl()
        self._launch(factory)
        return self.read()

    # ── the other host controls ───────────────────────────────────────────

    def pause(self) -> Run:
        run = self.read()
        if run.state != "running":
            raise RunControlError(f"cannot pause a run in state {run.state!r}")
        # The judge and group phases send nothing more to the engine and are not
        # paused by a pause (AUDIT-2 A2-014): say so rather than answer a pause that
        # would do nothing.
        if self.control.generation_over:
            raise RunControlError(PAUSE_AFTER_GENERATION)
        self.control.pause()
        return run

    def abort(self, reason: str = "aborted by host") -> Run:
        run = self.read()
        if run.state in TERMINAL_STATES:
            raise RunControlError(f"run is already {run.state}")
        self.control.abort(reason)
        if not self.thread_alive:
            # Nothing is running that would persist the transition; do it here.
            self.set_state("aborted")
            run = self._drop_keys()
            self.bus.close()
        return run

    def supply_keys(self, keys: Mapping[str, str]) -> Run:
        """Take provider keys for the run; a run that waited for them is ``paused`` again.

        A run that was never started keeps its state: it only stops asking
        for keys, and its first start is still a start.
        """
        if self.read().state == "aborted":
            raise RunControlError("this run is aborted and takes no keys")
        for name, value in keys.items():
            self.secrets.set(name, value)
        present = self.secrets.keys_present()

        def supplied(run: Run) -> Run:
            fields: dict[str, object] = {"keys_present": present}
            if run.needs_keys or run.state == "needs_keys":
                fields["needs_keys"] = False
            if run.state == "needs_keys":
                fields["state"] = "paused"
            return run.model_copy(update=fields)

        return self.run_store.update_run(supplied)

    def _drop_keys(self) -> Run:
        """An aborted run is over: forget its keys, and say so in the record."""
        self.secrets.clear()
        return self.update(keys_present=self.secrets.keys_present())

    # ── thread ────────────────────────────────────────────────────────────

    def _launch(self, factory: OrchestratorFactory) -> None:
        with self._lock:
            if self.thread_alive:
                raise RunControlError("run is already executing")
            orchestrator = factory(self.run_store, self.secrets, self.control, self.bus)
            # What the runner itself would refuse (a limit on requests in flight
            # that leaves the quantum arms no stream, for one) is answered here, to the host, and
            # not found by a thread that nobody waits for.
            refusals: list[str] = getattr(orchestrator, "start_refusals", list)()
            if refusals:
                raise RunControlError("the run was not started: " + " ".join(refusals))
            if self.read().interrupted_at is not None:
                # It goes on now: what interrupted it is over.
                self.update(interrupted_at=None)
            self.control.start()
            thread = threading.Thread(
                target=self._body, args=(orchestrator,), name=f"run-{self.run_id}", daemon=True
            )
            self._thread = thread
            thread.start()

    def _body(self, orchestrator: Runnable) -> None:
        try:
            run = orchestrator.run()
        except Exception:  # noqa: BLE001 - the orchestrator persisted the state already
            log.exception("run %s failed", self.run_id, extra={"run_id": self.run_id})
            run = self.read()
        if run.state == "aborted":
            self._drop_keys()
        if run.state in TERMINAL_STATES:
            self.bus.close()

    def join(self, timeout: float | None = None) -> None:
        t = self._thread
        if t is not None:
            t.join(timeout)

    # ── shutdown ──────────────────────────────────────────────────────────

    def begin_close(self) -> None:
        """Shutdown, first step: the run takes no more work; what is in flight goes on.

        A pause is honoured before the next reply is sent, so a reply that
        has started finishes.
        """
        self._closing = True
        if self.thread_alive and not self.control.aborted:
            self.control.pause()

    def close(self, join_s: float = CLOSE_JOIN_S) -> None:
        """Shutdown, last step: end the thread, leave the run resumable, drop the keys.

        The work is ended with ``RunControl.shutdown``, which the orchestrator
        stores as ``paused``. A thread that does not end within ``join_s`` (a
        judge call, a group computation) is left to end by itself: whatever it
        stores then is ``paused`` too, and a run it leaves ``running`` is
        flipped at the next boot. Never raises for a slow thread, so that the
        other runs are closed as well.
        """
        self._closing = True
        try:
            if self.thread_alive:
                host_aborted = self.control.aborted
                self.control.shutdown()
                if not host_aborted:
                    # A fact of the run, whatever its thread stores after this.
                    self.update(interrupted_at=datetime.now(UTC))
                self.join(join_s)
                if self.thread_alive:
                    log.error(
                        "run %s did not stop within %.0f s of the backend shutdown",
                        self.run_id,
                        join_s,
                        extra={"event": "run.shutdown_slow", "run_id": self.run_id},
                    )
                elif not host_aborted:
                    self._store_at_rest()
        finally:
            self.bus.close()
            self.secrets.clear()

    def _store_at_rest(self) -> None:
        """After a shutdown ended the thread: a run that did not complete is resumable."""

        def at_rest(run: Run) -> Run:
            if run.state == "complete":
                return run
            held = held_keys(run)
            return run.model_copy(
                update={"state": "needs_keys" if held else "paused", "needs_keys": held}
            )

        self.run_store.update_run(at_rest)


class RunRegistry:
    """``run_id -> LiveRun`` for this process."""

    def __init__(self, *, queue_size: int = 2000, host_lock: FileLock | None = None) -> None:
        self._runs: dict[str, LiveRun] = {}
        #: The lock between instances of the backend on one box (None: this
        #: process is the only one, as in development and the tests).
        self.host_lock = host_lock
        self._lock = threading.Lock()
        self._queue_size = queue_size
        #: Held by the one start or resume that is under way in this backend.
        self._entry = threading.Lock()
        self._entering_id: str | None = None

    def register(self, run_store: RunStore, secrets: SecretBag) -> LiveRun:
        live = LiveRun(run_store, secrets, queue_size=self._queue_size)
        with self._lock:
            if run_store.run_id in self._runs:
                raise RunControlError(f"run {run_store.run_id!r} is already registered")
            self._runs[run_store.run_id] = live
        return live

    def adopt(self, run_store: RunStore) -> LiveRun:
        """Attach a bus/control to a run found only on disk (post-restart)."""
        with self._lock:
            existing = self._runs.get(run_store.run_id)
            if existing is not None:
                return existing
            live = LiveRun(run_store, SecretBag(), queue_size=self._queue_size)
            self._runs[run_store.run_id] = live
            return live

    def get(self, run_id: str) -> LiveRun | None:
        with self._lock:
            return self._runs.get(run_id)

    def __len__(self) -> int:
        with self._lock:
            return len(self._runs)

    def values(self) -> list[LiveRun]:
        with self._lock:
            return list(self._runs.values())

    def generating(self, *, besides: LiveRun | None = None) -> list[str]:
        """The ids of the runs that generate now (:attr:`LiveRun.generating`), without ``besides``."""
        return [live.run_id for live in self.values() if live is not besides and live.generating]

    def busy(self, *, besides: LiveRun | None = None) -> list[str]:
        """The runs that generate now or are being started or resumed, without ``besides``.

        What a readiness check must not generate beside: its probes would
        share the engine and the cards with the run's replies, and the run
        that is being started is about to send its first.
        """
        ids = self.generating(besides=besides)
        entering = self._entering_id
        ours = besides is not None and entering == besides.run_id
        if entering is not None and entering not in ids and not ours:
            ids.append(entering)
        return ids

    @contextmanager
    def entering(self, live: LiveRun, action: Entry) -> Iterator[None]:
        """Claim the backend for one start or resume of ``live``; refuse beside a generating run.

        Held from the first check to the run's thread, the readiness check in
        between included, so two runs cannot both find the backend free and
        then both start. Refused, never queued (``RunControlError``, a 409):
        the host of the second run decides when to try again.
        """
        if not self._entry.acquire(blocking=False):
            raise RunControlError(
                f"run {self._entering_id} is being started or resumed on this backend; "
                f"{action} this run when that has finished"
            )
        try:
            self._entering_id = live.run_id
            in_the_way = self.generating(besides=live)
            if in_the_way:
                raise RunControlError(one_run_at_a_time(in_the_way, action))
            if self.host_lock is not None:
                holder = self.host_lock.acquire(f"run {live.run_id}")
                if holder is not None:
                    raise RunControlError(another_instance(holder, action))
            with live.entering():
                yield
        finally:
            self._entering_id = None
            self._entry.release()
            self.release_host_if_idle()

    def release_host_if_idle(self) -> bool:
        """Give the lock between instances back when no run of this process generates.

        Asked after every start or resume (a refused one leaves nothing
        generating) and by the app's housekeeping thread, which sees a run's
        generation end. ``True`` when the lock is not held afterwards.
        """
        lock = self.host_lock
        if lock is None or not lock.held:
            return True
        if self._entering_id is not None or self.generating():
            return False
        lock.release()
        return True

    def close_all(self, drain_s: float = 0.0) -> None:
        """Shut every run down: pause them all, wait for the replies in flight, then end them.

        ``drain_s`` is how long the replies that were in flight get to finish
        before their streams are cut. All runs share the one wait. A run that
        fails to close is logged and the others are still closed.
        """
        runs = self.values()
        for live in runs:
            _closing_step(live, live.begin_close)
        deadline = time.monotonic() + max(0.0, drain_s)
        while time.monotonic() < deadline and not all(live.at_rest for live in runs):
            time.sleep(DRAIN_POLL_S)
        for live in runs:
            _closing_step(live, live.close)
        if self.host_lock is not None:
            self.host_lock.release()


def _closing_step(live: LiveRun, step: Callable[[], None]) -> None:
    try:
        step()
    except Exception:  # noqa: BLE001 - one run that will not close must not keep the others open
        log.exception(
            "run %s was not shut down cleanly",
            live.run_id,
            extra={"event": "run.shutdown_failed", "run_id": live.run_id},
        )


def another_instance(holder: str, action: str) -> str:
    """The sentence that refuses a start or a resume while another instance generates."""
    return (
        f"another instance of the backend on this box is generating ({holder}), and one run "
        f"generates at a time on the engine; {action} this run when that run is paused or its "
        "generation has ended"
    )


def one_run_at_a_time(run_ids: list[str], action: str) -> str:
    """The sentence that refuses a start or a resume beside a run that generates."""
    named = ", ".join(run_ids)
    return (
        f"run {named} is generating on this backend, and one run generates at a time: the "
        "limit on requests in flight and the draw size are set for the streams of one run. "
        "Pause that run and wait until its replies in flight have finished, or wait until it "
        f"has finished generating, then {action} this run"
    )


def held_keys(run: Run) -> bool:
    """Whether the run was given a provider key, by its ``keys_present`` record."""
    return any(run.keys_present.values())


def orphaned(run: Run, at: datetime | None = None) -> Run:
    """The record of ``run`` after a restart took its thread and its keys (boot, D-14).

    ``at`` is the time of the boot. A run found ``running`` had no backend to
    stop it: it is marked as interrupted at ``at``. A run the backend stopped
    in order carries the mark already.

    A finished run is unchanged, and one that was being analysed is
    ``complete`` again (AUDIT-2 A2-013). A run that was never started keeps its
    state, so that its first start is still one: the orchestrator records the
    schedule and the checks it starts under only then. If it held a key it is
    marked as needing it, and a start is refused until the host supplies it.

    Any other run was interrupted. One that held a provider key becomes
    ``needs_keys``: the key is gone with the process and the host supplies it
    again. One that held none has nothing to supply, and the keys route
    refuses an empty request, so it becomes ``paused`` and the host resumes
    it. Nothing goes on by itself.
    """
    if run.state in TERMINAL_STATES:
        return run
    # The analysis is entered from ``complete`` only: generation and judging are
    # done, and the analysis is asked for again from the page.
    if run.state == "analysing":
        return run.model_copy(update={"state": "complete"})
    held = held_keys(run)
    if run.state in STARTABLE:
        return run if run.needs_keys == held else run.model_copy(update={"needs_keys": held})
    fields: dict[str, object] = {"state": "needs_keys" if held else "paused", "needs_keys": held}
    if run.state == "running" and at is not None and run.interrupted_at is None:
        fields["interrupted_at"] = at
    return run.model_copy(update=fields)


def mark_orphans(
    runs: Iterable[Run], write: Callable[[Run], None], at: datetime | None = None
) -> list[str]:
    """Store what a restart did to every run (:func:`orphaned`); the ids that changed."""
    changed: list[str] = []
    for run in runs:
        after = orphaned(run, at)
        if after != run:
            write(after)
            changed.append(run.run_id)
    return changed


__all__ = [
    "CLOSE_JOIN_S",
    "RESUMABLE",
    "STARTABLE",
    "TERMINAL_STATES",
    "LiveRun",
    "OrchestratorFactory",
    "RunRegistry",
    "Runnable",
    "mark_orphans",
    "one_run_at_a_time",
    "orphaned",
]
