"""The thin runner: ``Study → Arm → Card → items × epochs`` (spec §2.1, §2.5).

Per sample: the card's task module builds the messages, ``models.envelope``
builds the request body (the harness owns every ``qr_*`` key), the client
streams it, and the worker appends the sample's taints, **one**
``GenerationRow``, its Tier 0 records, its result-check flags and, last, a
score row — under one lock so the artifact files of an ``(arm, card)`` are
consistent even when several workers finish at once. The score row says that
the sample was stored whole: a completed row without one was cut by a crash
and is finished when the run is resumed (``runner/repair.py``). Events go to
the injected :class:`~qr_llm_evals.runner.events.EventSink`; the sink is the
*only* difference between a viewed and a headless run.

Concurrency: a run has two lines of samples (``cards/schedule.py``). The
quantum line holds the samples of the arms that draw from a card of the
entropy server (source ``qrng`` on the qr-server), the pseudo-random line
those of every other arm. Of the limit on requests in flight
(``QR_EVALS_MAX_INFLIGHT``) at most half, rounded down, are streams of the
quantum line and the others are streams of the pseudo-random line
(``cards/schedule.line_streams``). A stream takes the next sample of its own
line when its last one has ended and never a sample of the other line; no
reply waits for a reply of the other source, and a line does not wait for the
other line to finish a prompt or an eval. In a run that goes by the schedule
(``Run.schedule_version``) a line is the evals in study order and, within an
eval, the matched sets (one prompt, one repetition, one told condition) in
the order the config and plan hashes fix, each set on the line's arms in the
registered arm order: prompt 1 of every arm of the source, then prompt 2. So
no arm runs ahead of the others of its source, and a prompt's replies on two
arms are generated near each other in time without being coupled; the matched
set is the unit of the analysis, not of the dispatch. A run started before
the schedule keeps the order of its plan when resumed. A semaphore for each
line caps its requests in flight whatever the loops do, so quantum replies
never have more than half of the limit. The engine has as many slots as the
limit and its own queue goes by the ``priority`` every client sends
(``QR_EVALS_PRIORITY``): when a person's request takes a slot, the request of
one stream waits in that queue with its line's slot held, and the stream goes
on when the engine has a slot again. Because each ``(arm, card)`` writes
its own files, the order never changes what a row holds; readers join on
``sample_ref``, never row order.

The boundaries of a line. A stream goes on to the line's next eval as soon as
the samples of the last one are taken, while other streams still finish
replies of it, and the two lines may be in different evals. Three things need
every reply of an eval and are told when the eval's last sample has been
dispatched on every arm, whichever line got there last: the Breaker's
``end_of_card``, and after the whole of generation the judge phase and the
group phase. The lines meet at two places only, because of what is read from
the store there, or of who sends the requests: the evals that run through
Inspect start when both lines are through every other eval that is not
derived, and the evals whose prompts are built from stored replies
(``dataset.scheme: derived``) start when everything else is stored. An eval that runs through Inspect is dispatched by Inspect,
one sample at a time on each arm, with the arms side by side; its requests
take a slot of their arm's line, so the half holds there too, but its samples
are not put in the line's order across arms. The supervised arms of a source
stand in a line of their own by the same rule and share the slots of their
source: a sample that waits for an observer's session holds back no other arm.

Replies of quantum arms share the entropy server's cards: the server gives a
new reply the card with the fewest active replies and keeps the reply there.
The harness holds no reply back for a card. One run generates at a time on a
backend (``api/registry.py``), so the streams above are the run's own.

Starting: :meth:`Orchestrator.start_refusals` lists what would make the run
other than its pre-registration says (an arm the stored readiness report found
unavailable; a study that registers its entropy without the engine's token
log; a limit on requests in flight that leaves the quantum line no stream).
``run_generation`` raises :class:`StartRefused` for them before it writes
anything. Whether a run was started before is read from what it holds, never
from its state word (``_never_started``).

Control (:class:`~qr_llm_evals.runner.control.RunControl`): dispatch needs an
explicit ``start``; pause gates new dispatch at the item boundary; abort trips
every in-flight :class:`~qr_llm_evals.client.cancel.CancelToken`, closing the
streams. Resume skips ``RunStore.completed_refs``.

Taints (AGENTS.md invariant 2) exclude a sample from the clean analysis:

* ``stream_error``: an HTTP or transport error, a frame that is not valid
  JSON, or a stream that ended without a finish reason. The row's finish
  reason is ``error``; it has no score and is tried again on resume. An
  attempt that did not complete writes this taint and no other.
* ``engine_fallback``: the sample's own token records say that tokens were
  not drawn from the arm's source (the engine marked them as a fallback, or,
  on a quantum arm, the record names no card of the entropy server), and the
  fallback rule below found no reply for the sample that stays within its
  share. Only a sample without the engine's token records is judged by the
  engine's ``fallback_count``, which is one number for the whole engine.
* ``qrng_degraded``: on an arm that draws from the entropy server (a quantum
  arm or a same-route control, ``cards/arm_roles.server_drawn``), the entropy
  health endpoint reported the source degraded around the sample, or could
  not be reached. The kind keeps its name; its detail says "entropy server".
* ``stateless_row``: the sample's token records could not be built from what
  the engine and the API returned.

A tainted sample is never labelled quantum.

The fallback rule (``cards/result_checks.fallback_verdict``; a run whose
``checks_version`` has it, of a study with a ``design`` or a ``conditioning``
block, whose pre-registration states it): a completed reply is judged by the fallback marks
of its own token records, and by nothing else of it. With no token off its
source it is clean. With some, and no more than
``FALLBACK_SHARE_PERCENT`` percent, it is kept: analysed, its share recorded
in its provenance, never labelled quantum. With more, it is **set aside**:
the row and its token records go to files of their own
(``RunStore.append_set_aside``), no taint, flag or score is written for it,
and the sample is generated again at once on its arm alone, on the stream
and under the request slot the first reply held, up to ``REPLY_ATTEMPTS``
completed replies in all. The last of them is the sample's reply whatever its share,
and carries the ``engine_fallback`` taint when it is over. No other arm's
reply to the prompt is touched. A seeded arm sends the same seed again, so its new
reply is the one it would have given; a quantum arm draws anew. Each reply
that was set aside is fed to the Breaker, so ``entropy_degraded`` counts the
replies that fell back and not only those that stayed.

Result checks (``cards/result_checks/``): every completed sample is looked
at once and what is found is written to ``flags.jsonl``. A flag excludes
nothing. Every dispatched sample is also fed to the run's ``Breaker``. When a
stop rule fires the Breaker latches: the loops take no more work, samples in
flight finish, one ``Halt`` is stored in ``run.json``, one ``check.stopped``
event is emitted and the orchestrator returns with the run ``paused``. Nothing
is removed and nothing resumes by itself. The host's resume builds a new
orchestrator, which stamps the halt as resumed, plans again from the store (so
a sample without a completed row is tried again) and builds a new Breaker from
the stored halts.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import httpx

from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.cards import schedule
from qr_llm_evals.cards.arm_roles import QUANTUM_SOURCE, SERVER_DRAWN
from qr_llm_evals.cards.schema import EvalCard
from qr_llm_evals.client.idle import IdleRule, QueueProbe
from qr_llm_evals.client.metrics import EngineQueueProbe
from qr_llm_evals.client.openai_client import (
    Completion,
    OpenAIClient,
)
from qr_llm_evals.client.profiles import ProviderTarget, target_for
from qr_llm_evals.keys.secrets import SecretBag
from qr_llm_evals.models.envelope import (
    EnvelopeError,
    SampleContext,
    build_envelope,
    check_top_logprobs,
)
from qr_llm_evals.models.schema import Arm, CardOverrides, ModelRef, StudyConfig
from qr_llm_evals.runner import check_feed as _check_feed
from qr_llm_evals.runner import inspect_dispatch as _inspect_dispatch
from qr_llm_evals.runner import lines as _lines
from qr_llm_evals.runner import reply as _reply
from qr_llm_evals.runner.config import RunnerConfig
from qr_llm_evals.runner.control import CheckStopped, RunControl, RunControlError, StartRefused
from qr_llm_evals.runner.entropy_probe import (
    ENTROPY_HEALTH_PATH,
    EntropyProbe,
    EntropyStatus,
)
from qr_llm_evals.runner.events import EventSink, NullEventSink, RunEvent
from qr_llm_evals.runner.group_phase import GroupPhase, card_plans
from qr_llm_evals.runner.judge_phase import (
    JudgePhase,
    NeedsKeysError,
    judge_preflight,
    needs_study_judge,
)
from qr_llm_evals.runner.progress import ProgressTracker
from qr_llm_evals.runner.repair import FLAG_DETAIL_MAX, RepairContext, repair_torn, scored_refs
from qr_llm_evals.runner.sample import (
    DELTA_MIN_INTERVAL_S,
    Clock,
    DispatchHooks,
    Perf,
    SampleJob,
    SampleOutcome,
    TokenFallback,
    WindowTagger,
    _default_tagger,
    request_class_of,
    sample_tps,
)
from qr_llm_evals.runner.scoring import TASK_SCORER
from qr_llm_evals.runner.tasks import (
    LoadedTask,
    effective_k,
    effective_limit,
    load_task_module,
    select_items,
    told_conditions,
)
from qr_llm_evals.store.schema import (
    GenerationRow,
    GenerationWindow,
    Halt,
    Run,
    RunState,
    Taint,
)
from qr_llm_evals.store.store import RunStore
from qr_llm_evals.tier0.schema import Tier0Record

logger = logging.getLogger("qr_llm_evals.runner")

#: Seconds between two writes of the counters to ``run.json`` while generating.
PROGRESS_SAVE_INTERVAL_S = 30.0
#: Seconds a job waits for a free request, or for its session, before it looks
#: again at whether the run was paused, stopped or aborted.
DISPATCH_POLL_S = 0.05


class Orchestrator:
    """Runs one :class:`Run` of a frozen study on the thin engine."""

    def __init__(
        self,
        study: StudyConfig,
        cards: Mapping[str, EvalCard],
        run_store: RunStore,
        config: RunnerConfig,
        *,
        secrets: SecretBag | None = None,
        sink: EventSink | None = None,
        control: RunControl | None = None,
        transport: httpx.BaseTransport | None = None,
        judge_transport: httpx.BaseTransport | None = None,
        entropy_probe: EntropyProbe | None = None,
        queue_probe: QueueProbe | None = None,
        tagger: WindowTagger | None = None,
        dispatch_hooks: DispatchHooks | None = None,
        clock: Clock | None = None,
        perf: Perf | None = None,
        tier0_source: str | None = None,
        inspect_executor: Callable[[Orchestrator, Arm, EvalCard], None] | None = None,
    ) -> None:
        self.study = study
        self.cards = dict(cards)
        self.store = run_store
        self.config = config
        self.secrets = secrets if secrets is not None else SecretBag()
        self.sink = sink if sink is not None else NullEventSink()
        self.control = control if control is not None else RunControl()
        self._transport = transport
        self._judge_transport = judge_transport
        self._probe = (
            entropy_probe
            if entropy_probe is not None
            else EntropyProbe(config.vllm_origin, transport=transport)
        )
        #: The engine's preemption count when this sitting's generation began.
        self._preemptions_at_start: int | None = None
        self._queue_probe: QueueProbe = (
            queue_probe
            if queue_probe is not None
            else EngineQueueProbe(config.vllm_origin, transport=transport)
        )
        self.tagger = tagger or _default_tagger
        # Replaced by the run's recorded depth once generation starts.
        self._top_logprobs = config.top_logprobs
        self.dispatch_hooks = dispatch_hooks
        self.clock: Clock = clock or (lambda: datetime.now(UTC))
        self.perf: Perf = perf or time.perf_counter
        self._tier0_source = tier0_source
        self._inspect_executor = inspect_executor
        self._store_lock = threading.Lock()
        self._state_lock = threading.Lock()
        #: Held while a pause or a return from it is written, so that the many
        #: streams that notice it write one state and one sitting.
        self._announce_lock = threading.Lock()
        #: The line of each arm, and the request slots of each line. Where the
        #: limit leaves the quantum line no stream (a test, or a run from before
        #: the schedule) the two lines are walked as one and share every slot.
        self._line_of: dict[str, str] = {
            arm.id: schedule.line_of(
                draws_from_card=arm.source == QUANTUM_SOURCE
                and self._model_for(arm).provider == "qr_server"
            )
            for arm in study.arms
        }
        self._one_line = self._inflight_problem() is not None
        self._slots = self._line_slots()
        #: Replies set aside so far, by arm and card and then by sample: read from
        #: the store when a pair is first needed, and counted on from there.
        self._set_aside: dict[tuple[str, str], dict[str, int]] = {}
        self._set_aside_lock = threading.Lock()
        self._clients: dict[str, OpenAIClient] = {}
        self._tasks: dict[str, LoadedTask] = {}
        self._inspect_rows: dict[tuple[str, str], dict[str, GenerationRow]] = {}
        self._needs_keys: NeedsKeysError | None = None
        self._first_error: BaseException | None = None
        self.progress = ProgressTracker(
            run_store, self.sink, perf=self.perf, on_sample=self._save_progress
        )
        self._progress_saved: float | None = None
        self.run_record: Run = run_store.read_run()
        # A run that was never started gets the version of the checks and of the
        # schedule it starts under. A run made before them keeps none, so its
        # summary can say that its earlier samples were never looked at, and it
        # keeps the order of its plan.
        self._first_start = self._never_started()
        # One Breaker per orchestrator, built from the stored halts: which
        # one-shot rules are spent survives a resume and a restart, every
        # count starts again.
        self._breaker = rc.Breaker(
            server_arms=[arm.id for arm in study.arms if arm.source in SERVER_DRAWN],
            judged_cards=[card.id for card in self.cards.values() if card.judge.kind == "llm"],
            halts=self.run_record.halts,
        )
        self._halt: Halt | None = None
        self._halt_lock = threading.Lock()
        #: The last few samples that were tried and have no completed row.
        self._incomplete_refs: deque[str] = deque(maxlen=rc.HALT_SAMPLE_REFS)
        #: Samples of this orchestrator that ended on a finish reason the harness
        #: does not map, by arm and card. They are not failed generations.
        self._unmapped: dict[tuple[str, str], set[str]] = {}
        self._unmapped_lock = threading.Lock()
        #: Per arm, ``(sample_ref, cause)`` of an Inspect sample that did not complete.
        self._inspect_incomplete: dict[str, tuple[str, str | None]] = {}
        # Jobs left per (arm, card) and arms left per card in the phase that is
        # running: a card's queue has ended when every arm is through it.
        self._cards_lock = threading.Lock()
        self._jobs_left: dict[tuple[str, str], int] = {}
        self._arms_left: dict[str, int] = {}
        #: The run's schedule key, worked out when the order of a plan first needs it.
        self._schedule_key: str | None = None

    def _never_started(self) -> bool:
        """Whether this is the run's first start, read from what the run holds.

        The state word cannot say it: a backend that restarts between launch
        and start turns ``created`` into ``paused`` or ``needs_keys``, and a
        run that is then resumed would be taken for one made before the
        schedule and the checks. A run was started when it records a version
        of the checks or of the schedule, a sitting or a halt, or holds a
        generation row.
        """
        run = self.run_record
        if (
            run.checks_version is not None
            or run.schedule_version is not None
            or run.sittings
            or run.halts
        ):
            return False
        arms_dir = self.store.run_dir.arms_dir
        if not arms_dir.is_dir():
            return True
        for path in arms_dir.glob("*/cards/*/generations.jsonl"):
            try:
                if path.stat().st_size > 0:
                    return False
            except OSError:
                continue
        return True

    # ── events / state ────────────────────────────────────────────────────

    def _emit(self, type_: str, **data: Any) -> None:
        try:
            self.sink.emit(RunEvent(type_, data))
        except Exception:  # noqa: BLE001 - a broken observer must never change results
            logger.warning("event sink raised on %s; ignoring", type_, exc_info=True)

    def _save_progress(self, force: bool = False) -> None:
        """Write the counters to ``run.json`` while generating.

        A state change writes them too, but a run stays ``running`` for hours:
        without this the file said nothing was planned or done until the run
        paused or ended. Written when ``force`` is set (the plan of a phase is
        known, a card of an arm is through) and otherwise at most every
        :data:`PROGRESS_SAVE_INTERVAL_S` seconds. Only ``progress`` is changed
        (``RunStore.update_run``), so a field another writer set (a key
        supplied, a halt) is kept. A failed write is logged and the run goes
        on: the index still has the counters.
        """
        now = self.perf()
        with self._state_lock:
            last = self._progress_saved
            if not force and last is not None and now - last < PROGRESS_SAVE_INTERVAL_S:
                return
            self._progress_saved = now
            snapshot = self.progress.snapshot()
            try:
                with self._store_lock:
                    self.store.update_run(
                        lambda stored: stored.model_copy(update={"progress": snapshot})
                    )
            except (OSError, ValueError):
                logger.warning("progress of run %s was not written", self.store.run_id)

    def _set_state(self, state: RunState, **extra: Any) -> None:
        """Store a state of the run, with the fields that change with it.

        Only these fields are changed, on the record as it is on disk now: a
        field somebody else wrote since this orchestrator read the record (a
        withdrawal, a key supplied) is kept.
        """
        with self._state_lock:
            fields = {"state": state, "progress": self.progress.snapshot(), **extra}
            with self._store_lock:
                self.run_record = self.store.update_run(
                    lambda stored: stored.model_copy(update=fields)
                )
        self._emit(
            "run.state", run_id=self.run_record.run_id, state=state, at=self.clock().isoformat()
        )

    # ── result checks: the stop latch ─────────────────────────────────────

    @property
    def stopped(self) -> bool:
        """True once a result check stopped the run. The loops take no more work."""
        return self._breaker.tripped is not None

    @property
    def halt(self) -> Halt | None:
        """The halt this orchestrator stored, if a check stopped it."""
        return self._halt

    def _note_trip(self, trip: rc.Trip | None) -> None:
        _check_feed._note_trip(self, trip)

    def stop_for(self, observe: Callable[[rc.Breaker], rc.Trip | None]) -> None:
        _check_feed.stop_for(self, observe)

    def _may_go_on(self) -> bool:
        return _check_feed._may_go_on(self)

    def _wait_while_paused(self) -> bool:
        """Wait at a boundary while the host has paused; False when no more work is taken."""
        return self.control.wait_while_paused(stop=lambda: self.stopped) and not self.stopped

    # ── resolution helpers ────────────────────────────────────────────────

    def _model_for(self, arm: Arm) -> ModelRef:
        for m in self.study.models:
            if m.id == arm.model:
                return m
        raise ValueError(f"arm {arm.id!r} references unknown model {arm.model!r}")

    def _task_for(self, card: EvalCard) -> LoadedTask:
        task = self._tasks.get(card.id)
        if task is None:
            task = load_task_module(card, self.config.repo_root)
            self._tasks[card.id] = task
        return task

    def _target_for(self, model: ModelRef) -> ProviderTarget:
        base_url = None
        if model.provider == "custom" and model.id.startswith("custom:"):
            base_url = model.id[len("custom:") :].split("#", 1)[0]
        return target_for(model.provider, base_url, vllm_origin=self.config.vllm_origin)

    def _client_for(self, model: ModelRef) -> OpenAIClient:
        client = self._clients.get(model.id)
        if client is None:
            target = self._target_for(model)
            api_key = None
            if target.needs_key:
                api_key = self.secrets.get(target.secret_name or "")
                if not api_key:
                    raise NeedsKeysError(target.secret_name or model.provider)
            # A stream of the engine may wait in the engine's queue behind
            # people's requests (spec 7.6); a silent stream asks the engine
            # before it gives up.
            idle_rule = (
                IdleRule(
                    self._queue_probe,
                    idle_s=self.config.stream_idle_s,
                    freeze_max_s=self.config.freeze_max_s,
                )
                if model.provider == "qr_server"
                else None
            )
            client = OpenAIClient(
                target.base_url,
                api_key=api_key,
                timeout=self.config.stream_idle_s,
                extra_headers=target.extra_headers,
                transport=self._transport,
                idle_rule=idle_rule,
            )
            self._clients[model.id] = client
        return client

    def _overrides_for(self, card_id: str) -> CardOverrides:
        for sel in self.study.cards:
            if sel.card_id == card_id:
                return sel.overrides
        return CardOverrides()

    # ── planning ──────────────────────────────────────────────────────────

    def runnable_arms(self) -> list[Arm]:
        return [a for a in self.study.arms if a.availability == "available"]

    def start_refusals(self) -> list[str]:
        """Why this run must not be started now, as complete sentences; empty when it may.

        Each of these would make the run something other than its
        pre-registration says, and none of them shows in the results later:

        * The readiness report stored on the run (``Run.readiness``) found an
          arm unavailable that the study runs.
        * The study registers its entropy (a ``conditioning`` block) and has
          arms that draw from the entropy server, and the run's record does
          not say that its token records come from the engine's log. Without
          the log a reply cannot be checked for fallback tokens or for the
          card that served it, and it would be labelled on trust.
        * The run goes by the schedule, the study has a quantum arm, and the
          limit on requests in flight is below 2: half of it, which is what
          the quantum line gets, would be no stream.
        * The run recorded an earlier version of the schedule
          (``Run.schedule_version``): its replies so far were sent by a rule
          this harness no longer has, and its pre-registration states that
          rule, so the rest of it cannot be sent under the same one.
        * The study has a design or a conditioning block and the run recorded
          another version of the result checks (``Run.checks_version``): its
          pre-registration states the checks it started under, and its replies
          would be read by two readers.

        Whether there is a report, and how old it may be, is the API's rule.
        The API asks here before it starts the run's thread, and
        :meth:`run_generation` refuses for the same reasons whoever calls it.
        """
        arms = self.runnable_arms()
        reasons: list[str] = []
        report = self.run_record.readiness
        if report is not None:
            for arm in arms:
                found = report.arms.get(arm.id)
                if found is not None and not found.available:
                    why = f": {found.reason}" if found.reason else ""
                    reasons.append(
                        f"The readiness check of this run found arm {arm.id} unavailable{why}."
                    )
        server_arms = [arm.id for arm in arms if arm.source in SERVER_DRAWN]
        if self.study.conditioning is not None and server_arms and not self._expects_engine_log():
            reasons.append(
                "The study's arms "
                + ", ".join(server_arms)
                + " draw from the entropy server, and no readiness check of this run found the "
                "engine's token log (tier0_source is not engine_log): without the log, a reply "
                "cannot be checked for fallback tokens or for the card that served it."
            )
        if self.scheduled and not self.config.allow_shared_streams:
            problem = self._inflight_problem()
            if problem is not None:
                reasons.append(problem[0].upper() + problem[1:] + ".")
        recorded = self.run_record.schedule_version
        if recorded is not None and recorded != schedule.SCHEDULE_VERSION:
            reasons.append(schedule.version_refusal(recorded))
        checks = self.run_record.checks_version
        registered = self.study.design is not None or self.study.conditioning is not None
        if registered and checks is not None and checks != rc.CHECKS_VERSION:
            reasons.append(rc.checks_version_refusal(checks))
        return reasons

    def thin_cards(self) -> list[EvalCard]:
        """Study cards in study order that the thin runner generates for."""
        out: list[EvalCard] = []
        for sel in self.study.cards:
            card = self.cards.get(sel.card_id)
            if card is None:
                raise ValueError(f"study selects unknown card {sel.card_id!r}")
            if card.engine == "thin" and card.generates and card.status == "implemented":
                out.append(card)
        return out

    def plan_arm(
        self, arm: Arm, cards: Sequence[EvalCard] | None = None, *, repair: bool = False
    ) -> list[SampleJob]:
        """The samples of one arm in the order it is sent them, minus the completed refs.

        The evals in study order. Within an eval, in a run that goes by the
        schedule, the matched sets in the registered order
        (``cards/schedule.order_sets``), which is the same for every arm; in a
        run started before the schedule, the order of the plan (item,
        repetition, told condition). This is the arm's part of its line
        (:meth:`_lines`). A resumed run plans again from the store, so a
        line is the same line without the completed samples.

        ``repair`` is set where a phase is about to run: a completed reply that
        a crash left without its score is finished first (``runner/repair.py``).
        """
        model = self._model_for(arm)
        jobs: list[SampleJob] = []
        for card in cards if cards is not None else self.thin_cards():
            card_jobs: list[SampleJob] = []
            task = self._task_for(card)
            overrides = self._overrides_for(card.id)
            items = select_items(
                task.build_items(
                    run_store=self.store,
                    arm_id=arm.id,
                    arm_ids=[candidate.id for candidate in self.runnable_arms()],
                ),
                card,
                overrides,
            )
            k = effective_k(card, overrides)
            max_tokens = effective_limit(card, overrides)
            tolds = told_conditions(card)
            total = len(items) * k * len(tolds)
            done = self.store.completed_refs(arm.id, card.id)
            if repair and done:
                torn = done - scored_refs(self.store, arm.id, card.id)
                if torn:
                    repair_torn(self._repair_context(arm, model), arm.id, card, task, items, torn)
            self.progress.set_total(arm.id, card.id, total, done=0)
            n_done = 0
            position = -1
            for item in items:
                for epoch in range(k):
                    for told in tolds:
                        position += 1
                        ctx = SampleContext(
                            card_id=card.id,
                            prompt_id=str(item["prompt_id"]),
                            epoch=epoch,
                            max_tokens=max_tokens,
                            thinking=card.thinking,
                            told_condition=told,
                        )
                        if ctx.sample_ref(arm.id) in done:
                            n_done += 1
                            continue
                        card_jobs.append(
                            SampleJob(
                                arm, model, card, task, dict(item), epoch, told, ctx, position
                            )
                        )
            if n_done:
                self.progress.set_total(arm.id, card.id, total, done=n_done)
            jobs.extend(self._in_registered_order(card, card_jobs))
        return jobs

    def _in_registered_order(self, card: EvalCard, jobs: list[SampleJob]) -> list[SampleJob]:
        """The jobs of one arm and eval by the rank of their matched set; as planned otherwise."""
        if not self.scheduled or len(jobs) < 2:
            return jobs
        key = self.schedule_key()

        def rank(job: SampleJob) -> tuple[str, str]:
            sid = schedule.set_id(job.ctx.prompt_id, job.epoch, job.told)
            return schedule.set_rank(key, card.id, sid), sid

        return sorted(jobs, key=rank)

    def _repair_context(self, arm: Arm, model: ModelRef) -> RepairContext:
        return RepairContext(
            store=self.store,
            clock=self.clock,
            redact=self.secrets.redact,
            expects_engine_log=self._expects_engine_log(),
            asked_for_token_log=(
                model.provider == "qr_server"
                and arm.sampling != "greedy"
                and bool(self.config.token_log_dir)
            ),
            write_lock=self._store_lock,
        )

    @property
    def scheduled(self) -> bool:
        """True when this run goes by the schedule (``cards/schedule.py``).

        A run that records a ``schedule_version``, and a run that was never
        started: it records one at its first start. A run started before the
        schedule is the only one that does not.
        """
        return self._first_start or self.run_record.schedule_version is not None

    # ── the two lines ─────────────────────────────────────────────────────

    def line_of(self, arm: Arm) -> str:
        return _lines.line_of(self, arm)

    def _line_arms(self) -> tuple[int, int]:
        return _lines._line_arms(self)

    def line_streams(self) -> dict[str, int]:
        return _lines.line_streams(self)

    def _inflight_problem(self) -> str | None:
        return _lines._inflight_problem(self)

    def _line_slots(self) -> dict[str, threading.BoundedSemaphore]:
        return _lines._line_slots(self)

    def _lines(
        self,
        arms: Sequence[Arm],
        cards: Sequence[EvalCard],
        plans: Mapping[str, Sequence[SampleJob]],
    ) -> list[tuple[str, int, deque[SampleJob]]]:
        return _lines._lines(self, arms, cards, plans)

    def plan_lines(self, cards: Sequence[EvalCard] | None = None) -> dict[str, list[SampleJob]]:
        return _lines.plan_lines(self, cards)

    def _run_phase(self, arms: Sequence[Arm], cards: Sequence[EvalCard]) -> None:
        _lines._run_phase(self, arms, cards)

    def _stream(self, line: deque[SampleJob], lock: threading.Lock) -> None:
        _lines._stream(self, line, lock)

    def _begin_phase(
        self,
        arms: Sequence[Arm],
        cards: Sequence[EvalCard],
        plans: Mapping[str, Sequence[SampleJob]],
    ) -> bool:
        return _lines._begin_phase(self, arms, cards, plans)

    # ── the registered order ──────────────────────────────────────────────

    def schedule_key(self) -> str:
        return _lines.schedule_key(self)

    def _job_done(self, job: SampleJob, outcome: SampleOutcome | None) -> None:
        _check_feed._job_done(self, job, outcome)

    # ── refilling the Breaker's windows from the store ────────────────────

    def _seed_scored(self, arms: Sequence[Arm], cards: Sequence[EvalCard]) -> None:
        _check_feed._seed_scored(self, arms, cards)

    def _seed_judged(self, arm_ids: Sequence[str], cards: Sequence[EvalCard]) -> None:
        _check_feed._seed_judged(self, arm_ids, cards)

    # ── the run ───────────────────────────────────────────────────────────

    def _record_request_settings(self) -> None:
        """Write ``request_settings.json`` once; a resume keeps and uses the first snapshot.

        The analysis reads ``top_logprobs`` from it to label API-logprob endpoints
        and to report how many sampled tokens fell inside the returned top-k. A
        run never mixes depths: if the deployment setting changed since the run
        started, the run goes on with the depth it recorded.
        """
        depth = check_top_logprobs(self.config.top_logprobs)
        with self._store_lock:
            existing = self.store.read_request_settings()
            if existing is None:
                self.store.write_request_settings({"schema_version": 1, "top_logprobs": depth})
            elif existing.get("top_logprobs") != depth:
                recorded = check_top_logprobs(existing.get("top_logprobs"))  # type: ignore[arg-type]
                logger.warning(
                    "run %s started with top_logprobs=%s; the deployment now says %s; "
                    "the run keeps %s",
                    self.store.run_id,
                    recorded,
                    depth,
                    recorded,
                )
                depth = recorded
        self._top_logprobs = depth

    def _note_envelope_change(self, arms: list[Arm]) -> None:
        """On a resume, say in the log when an arm's envelope is not the one readiness accepted.

        The harness builds the envelope, not the frozen study, so a run that
        started under one version of the harness and is resumed under another
        can send a different one (a pin the harness began to send, for one).
        The run goes on. Each generation row holds the hash of the envelope it
        was sent with, and that is what tells the two parts of such a run apart.
        """
        if self._first_start:
            return
        try:
            report = self.store.read_readiness()
        except (OSError, ValueError):
            return
        if report is None:
            return
        ctx = SampleContext("dry_run", "dry_run", 0, 1)
        for arm in arms:
            recorded = report.arms[arm.id].resolved_qr_args if arm.id in report.arms else {}
            if not recorded:
                continue  # a provider arm, or an arm readiness built no envelope for
            try:
                current = build_envelope(arm, ctx, conditioning=self.study.conditioning)
            except EnvelopeError:
                continue
            # The seed is derived for each request; every other key is the arm's.
            changed = sorted(
                key
                for key in (set(current) | set(recorded)) - {"qr_seed"}
                if key not in current or key not in recorded or current[key] != recorded[key]
            )
            if changed:
                logger.warning(
                    "run %s, arm %s: the sampling envelope differs from the one this run's "
                    "readiness check recorded, on %s; the run goes on with the current "
                    "envelope, and each generation row records the hash of the one it was "
                    "sent with",
                    self.store.run_id,
                    arm.id,
                    changed,
                )

    def _start_fields(self) -> dict[str, Any]:
        """What a starting orchestrator records beside the state ``running``.

        The host started or resumed this run, so every halt still open is
        stamped as resumed. This is the only place that stamp is written: a
        resume that only lifts a host or quota pause never gets here.
        """
        fields: dict[str, Any] = {}
        if self.run_record.open_halts():
            fields["halts"] = self.run_record.with_halts_resumed(self.clock()).halts
        if self._first_start and self.run_record.checks_version is None:
            fields["checks_version"] = rc.CHECKS_VERSION
        # The version is recorded once, when the run starts. A run that recorded
        # another version is refused before it gets here (start_refusals).
        if self._first_start and self.run_record.schedule_version is None:
            fields["schedule_version"] = schedule.SCHEDULE_VERSION
        if self.scheduled:
            fields["sittings"] = [*self.run_record.sittings, self.clock()]
        return fields

    def _judge_preflight(self) -> None:
        """Before the first generation: ask the study's judge one small thing.

        A key, a model name or a setting the provider refuses would otherwise
        show only after every sample was generated. Skipped when none of the
        study's evals is scored by the study judge or the run holds no judge key.

        Only a status that refuses the request stops the run. Whatever else
        happens to this one request (no answer, an answer that cannot be read,
        an error nobody expected) says nothing about the key or the settings:
        the run starts, and a judge that really cannot be used is caught in
        the judge phase. Nothing here may leave the run ``running`` with no
        thread behind it.
        """
        selected = [self.cards[s.card_id] for s in self.study.cards if s.card_id in self.cards]
        if not needs_study_judge(selected):
            return
        try:
            status = judge_preflight(
                self.study.judge,
                self.secrets,
                run_id=self.store.run_id,
                transport=self._judge_transport,
            )
        except Exception as err:  # noqa: BLE001 - inconclusive, never fatal
            # The message may quote the answer; the log names the class only.
            logger.warning(
                "run %s: the judge request before the first generation failed with %s; "
                "the run starts without its answer",
                self.store.run_id,
                type(err).__name__,
            )
            return
        self._note_trip(self._breaker.judge_preflight(status))

    def run_generation(self) -> Run:
        """Generate every pending sample of every available arm; returns the updated run."""
        if not self.control.started:
            raise RunControlError("run_generation() needs an explicit RunControl.start()")
        refusals = self.start_refusals()
        if refusals:
            # Nothing was written: the run keeps its state and can be started again.
            refused = StartRefused(refusals)
            logger.error("run %s: %s", self.store.run_id, refused)
            self._emit("error", message=str(refused), code="start_refused")
            raise refused
        arms = self.runnable_arms()
        cards = self.thin_cards()
        base_cards = [card for card in cards if card.dataset.scheme != "derived"]
        derived_cards = [card for card in cards if card.dataset.scheme == "derived"]
        self._record_request_settings()
        self._note_envelope_change(arms)
        self._set_state("running", **self._start_fields())
        self._preemptions_at_start = self._engine_preemptions()
        if not self._wait_while_paused():
            return self._finish_generation()
        self._judge_preflight()
        if self.stopped:
            return self._finish_generation()
        self._seed_scored(arms, cards)

        self._run_phase(arms, base_cards)
        # A top-layer composition root injects the optional engine, preserving
        # the no-layer-2-imports rule. Never silently complete selected Inspect cards.
        if self._may_go_on():
            for selection in self.study.cards:
                card = self.cards[selection.card_id]
                if card.engine != "inspect" or card.status != "implemented":
                    continue
                if self._inspect_executor is None:
                    self._set_state("aborted")
                    raise RuntimeError("selected Inspect card requires an Inspect executor")
                self._run_inspect_card(arms, card)
                if not self._may_go_on():
                    break
        if self._may_go_on():
            self._run_phase(arms, derived_cards)
        if self._may_go_on():
            self._note_trip(
                self._breaker.end_of_phase(
                    "generation", self._generation_cells(), tuple(self._incomplete_refs)
                )
            )
        return self._finish_generation()

    def _run_inspect_card(self, arms: Sequence[Arm], card: EvalCard) -> None:
        _inspect_dispatch._run_inspect_card(self, arms, card)

    def _inspect_arm(self, arm: Arm, card: EvalCard) -> None:
        _inspect_dispatch._inspect_arm(self, arm, card)

    def _generation_cells(self) -> list[rc.PhaseCell]:
        return _check_feed._generation_cells(self)

    def dispatch_inspect(
        self, arm: Arm, card: EvalCard, ctx: SampleContext, messages: list[dict[str, str]]
    ) -> GenerationRow:
        return _inspect_dispatch.dispatch_inspect(self, arm, card, ctx, messages)

    def _finish_generation(self) -> Run:
        self.progress.flush()
        self._note_preemptions()
        if self._first_error is not None:
            if self.control.aborted:
                # An error that came while the work was being ended from outside is that
                # ending's (an Inspect eval answers an abort with an exception): a
                # shutdown is stored as a pause here too.
                self._set_state(self._ended_state())
                raise self._first_error
            # Any other error stops the run as a check does (``generation_error``): the
            # replies in flight have finished, everything is stored, and Resume goes on.
            # The halt names the error's class only; its message may quote a reply.
            self._note_trip(self._breaker.generation_error(type(self._first_error).__name__))
        if self._needs_keys is not None:
            self._set_state("needs_keys", needs_keys=True)
            return self.run_record
        if self.control.aborted:
            self._set_state(self._ended_state())
        elif self.stopped:
            # A stop is a pause with a stored reason: the halt is in run.json
            # already, and only a host resume goes on from here.
            self._set_state("paused")
        return self.run_record

    def _ended_state(self) -> RunState:
        """What a run whose work was ended from outside is stored as.

        ``aborted`` when the host aborted it, which is final. ``paused`` when
        the backend is shutting down (``RunControl.shutdown``): the host did
        not give the run up, and resumes it on the next backend.
        """
        return "paused" if self.control.interrupted else "aborted"

    def run_judge(self) -> dict[str, int]:
        """Judge phase for every judged thin card (resumable by ``sample_ref``)."""
        judged_cards = [card for card in self.thin_cards() if card.judge.kind == "llm"]
        # As in generation: a derived card comes after the cards it reads from.
        judged_cards.sort(key=lambda card: card.dataset.scheme == "derived")
        arm_ids = [a.id for a in self.runnable_arms()]
        self._seed_judged(arm_ids, judged_cards)
        phase = JudgePhase(
            self.store,
            self.study,
            self.secrets,
            vllm_origin=self.config.vllm_origin,
            schedule_key=self.schedule_key(),
            concurrency=self.config.judge_concurrency,
            sink=self.sink,
            transport=self._judge_transport,
            repo_root=self.config.repo_root,
            clock=self.clock,
            should_stop=lambda: self.control.aborted,
            breaker=self._breaker,
            on_trip=self._note_trip,
        )
        totals = {"judged": 0, "skipped": 0, "failed": 0}
        for card in judged_cards:
            if self.stopped or self.control.aborted:
                break
            counts = phase.judge_card(arm_ids, card, self._task_for(card))
            for k, v in counts.items():
                totals[k] += v
        if not self.stopped and not self.control.aborted:
            cells, missing = self._judge_cells(arm_ids, judged_cards)
            self._note_trip(self._breaker.end_of_phase("judge", cells, missing))
        return totals

    def run_groups(self) -> dict[str, int]:
        """The group phase: values over the replies of a prompt, a cluster or an arm.

        Runs after the judge phase, for the cards whose task module has
        ``group_scores`` or ``arm_scores``. Resumable: a group that has its
        values is not computed again.
        """
        plans = card_plans(self.store, self.study, self.cards, task_for=self._task_for)
        phase = GroupPhase(
            self.store,
            sink=self.sink,
            redact=self.secrets.redact,
            should_stop=lambda: self.control.aborted or self.stopped,
            repo_root=self.config.repo_root,
            workers=self.config.group_workers,
        )
        return phase.run(plans)

    def _judge_cells(
        self, arm_ids: Sequence[str], cards: Sequence[EvalCard]
    ) -> tuple[list[rc.PhaseCell], tuple[str, ...]]:
        return _check_feed._judge_cells(self, arm_ids, cards)

    def run(self) -> Run:
        """Generation, then the judge phase, then ``complete``.

        Ends ``paused`` when a result check stopped the run or the backend is
        shutting down, ``needs_keys`` when a key is missing and ``aborted``
        when the host aborted.
        """
        run = self.run_generation()
        if run.state != "running":
            return run
        # Nothing more is sent to the engine: another run of the backend may generate.
        self.control.end_generation()
        try:
            self.run_judge()
        except NeedsKeysError as err:
            logger.info("judge phase needs keys: %s", err)
            self._set_state("needs_keys", needs_keys=True)
            return self.run_record
        except Exception as err:  # noqa: BLE001 - stored as a stop; never left running
            # The message may quote a reply or a path. The halt names the class only.
            logger.exception("judge phase failed for run %s", self.store.run_id)
            self._note_trip(self._breaker.judge_phase_error(type(err).__name__))
        if not self.stopped and not self.control.aborted:
            try:
                self.run_groups()
            except Exception:  # noqa: BLE001 - the replies are stored; a later run computes these
                # A failure here loses no reply and no judgement. The run completes without
                # the group values, and a resume of it computes what is missing.
                logger.exception("group phase failed for run %s", self.store.run_id)
        if self.control.aborted:
            self._set_state(self._ended_state())
        elif self.stopped:
            self._set_state("paused")
        else:
            self._set_state("complete")
        return self.run_record

    # ── pause ─────────────────────────────────────────────────────────────

    def _hold_while_paused(self) -> bool:
        """Wait out a host pause and say so in the record; False when no more work is taken."""
        self._announce_paused()
        if not self._wait_while_paused():
            return False
        self._announce_resumed()
        return True

    def _announce_paused(self) -> None:
        """Store ``paused`` once no reply of the run is in flight or on its way.

        Every stream of both lines comes here on a pause, and so does every
        reply that ends while the run is pausing. Until the last of them has
        ended the record stays ``running`` (the control says ``paused``: the
        run is pausing), so whatever trusts ``paused`` (a deploy, a partial
        analysis, a resume) never meets a reply still being written.
        """
        with self._announce_lock:
            if self.run_record.state != "paused" and self.control.quiet:
                self._set_state("paused")

    def _announce_resumed(self) -> None:
        with self._announce_lock:
            if self.run_record.state == "running" or self.control.aborted:
                return
            # A return from a host pause begins a new sitting of a scheduled run.
            extra = (
                {"sittings": [*self.run_record.sittings, self.clock()]} if self.scheduled else {}
            )
            self._set_state("running", **extra)

    def _worker(self, job: SampleJob) -> None:
        """Dispatch one job of a stream and count it."""
        outcome: SampleOutcome | None = None
        try:
            outcome = self.dispatch(job)
            # A job a check stop kept from being sent was not aborted: it is
            # still to do, and the next plan picks it up.
            if outcome.generation is not None or self.control.aborted:
                self.progress.record(
                    job.arm.id, job.card.id, completed=outcome.completed, aborted=outcome.aborted
                )
        except NeedsKeysError as err:
            self._needs_keys = err
            self._emit(
                "error",
                sample_ref=job.sample_ref,
                message=self.secrets.redact(str(err)),
                code="needs_keys",
            )
        except Exception as err:  # noqa: BLE001 - recorded, run stops submitting
            logger.exception("sample %s failed", job.sample_ref)
            if self._first_error is None:
                self._first_error = err
            self._emit(
                "error",
                sample_ref=job.sample_ref,
                message=self.secrets.redact(f"{type(err).__name__}: {err}"),
            )
        finally:
            self._job_done(job, outcome)

    # ── one sample ────────────────────────────────────────────────────────

    def dispatch(self, job: SampleJob) -> SampleOutcome:
        """Generate one sample and persist its taints, row, Tier 0 records, flags and score.

        Thin and Inspect samples both pass through here, so the result checks
        and the Breaker see every sample, and the limit on requests in flight
        holds for both: a request holds a slot of its arm's line. A host
        pause, an abort and a check stop hold a job back until the moment it
        is sent; a reply that was sent finishes.

        Nothing here waits for another arm or for a card of the entropy
        server. A sample of a supervised arm waits for its session
        (``dispatch_hooks.admit``) without a request slot.
        """
        slots = self._slots[self.line_of(job.arm)]
        while self._may_go_on():
            if self.control.paused and not self._hold_while_paused():
                break
            if not slots.acquire(timeout=DISPATCH_POLL_S):
                continue
            admitted = False
            outcome = None
            try:
                # On its way from the last look at the pause (RunControl.quiet).
                with self.control.starting():
                    if self.control.aborted or self.control.paused or self.stopped:
                        continue
                    tags = (
                        self.dispatch_hooks.admit(job)
                        if self.dispatch_hooks is not None
                        else self.tagger(job)
                    )
                    if tags is not None:
                        admitted = True
                        outcome = self._generate(job, tags)
                        return outcome
            finally:
                try:
                    if admitted and self.dispatch_hooks is not None:
                        self.dispatch_hooks.finished(job, outcome)
                finally:
                    slots.release()
                    if admitted and self.control.paused:
                        # The last reply to end under a pause stores it.
                        self._announce_paused()
            # Not admitted: a supervised sample waits for its session.
            time.sleep(DISPATCH_POLL_S)
        return SampleOutcome(finish_reason="abort", completed=False, aborted=True)

    @property
    def fallback_rule(self) -> bool:
        """Whether this run goes by the fallback rule.

        The checks it started under have the rule, and the study's
        pre-registration states it: a study with a ``design`` or a
        ``conditioning`` block. Any other study keeps what its document says,
        that a token off its source taints the sample.
        """
        return rc.fallback_rule_applies(
            self.run_record.checks_version,
            registered=self.study.design is not None or self.study.conditioning is not None,
        )

    def _set_aside_counts(self, arm_id: str, card_id: str) -> dict[str, int]:
        return _reply._set_aside_counts(self, arm_id, card_id)

    def _next_attempt(self, job: SampleJob) -> int:
        return _reply._next_attempt(self, job)

    def _generate(self, job: SampleJob, tags: tuple[GenerationWindow, str | None]) -> SampleOutcome:
        return _reply._generate(self, job, tags)

    def _dispatch(
        self,
        job: SampleJob,
        tags: tuple[GenerationWindow, str | None],
        *,
        attempt: int = 1,
    ) -> SampleOutcome:
        return _reply._dispatch(self, job, tags, attempt=attempt)

    _finish_reason = staticmethod(_reply._finish_reason)

    _usage = staticmethod(_reply._usage)

    def _entropy_verdict(
        self,
        arm: Arm,
        before: EntropyStatus | None,
        after: EntropyStatus | None,
        sample_ref: str,
        at: datetime,
        taints: list[Taint],
        *,
        completed: bool = True,
    ) -> tuple[int, bool, str | None]:
        return _reply._entropy_verdict(
            self, arm, before, after, sample_ref, at, taints, completed=completed
        )

    def _store_set_aside(
        self,
        job: SampleJob,
        row: GenerationRow,
        records: Sequence[Tier0Record],
        *,
        probe_before_bad: bool,
    ) -> SampleOutcome:
        return _reply._store_set_aside(self, job, row, records, probe_before_bad=probe_before_bad)

    _token_fallback = staticmethod(_reply._token_fallback)

    def _expects_engine_log(self) -> bool:
        return _reply._expects_engine_log(self)

    def _tier0(
        self,
        job: SampleJob,
        completion: Completion,
        body: Mapping[str, Any],
        finished: datetime,
        session_id: str | None,
        window: GenerationWindow,
        taints: list[Taint],
        findings: list[rc.Finding],
    ) -> list[Tier0Record]:
        return _reply._tier0(
            self, job, completion, body, finished, session_id, window, taints, findings
        )

    def _resumes(self, job: SampleJob, body: Mapping[str, Any]) -> int | None:
        return _reply._resumes(self, job, body)

    def _engine_preemptions(self) -> int | None:
        return _reply._engine_preemptions(self)

    def _note_preemptions(self) -> None:
        _reply._note_preemptions(self)

    def _score(
        self,
        job: SampleJob,
        completion: Completion,
        finish_reason: str,
        tier0_records: Sequence[Tier0Record],
        findings: list[rc.Finding],
    ) -> tuple[dict[str, Any], str | None]:
        return _reply._score(self, job, completion, finish_reason, tier0_records, findings)


__all__ = [
    "DELTA_MIN_INTERVAL_S",
    "DISPATCH_POLL_S",
    "ENTROPY_HEALTH_PATH",
    "FLAG_DETAIL_MAX",
    "PROGRESS_SAVE_INTERVAL_S",
    "TASK_SCORER",
    "CheckStopped",
    "DispatchHooks",
    "EntropyProbe",
    "EntropyStatus",
    "Orchestrator",
    "RunnerConfig",
    "SampleJob",
    "SampleOutcome",
    "StartRefused",
    "TokenFallback",
    "WindowTagger",
    "request_class_of",
    "sample_tps",
]
