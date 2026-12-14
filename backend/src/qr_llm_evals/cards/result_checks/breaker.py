"""The Breaker of the result checks: whether a stop rule fired, and with what counts.

Part of the package :mod:`qr_llm_evals.cards.result_checks`, which passes every name on.
"""

import threading
from collections import Counter, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from .catalogue import (
    _SAW,
    CAUSE_SET_ASIDE,
    COMPLETED_FINISH_REASONS,
    DISK_MIN_FREE_GIB,
    EMPTY_OUTPUTS_MIN_ARMS,
    EMPTY_OUTPUTS_MIN_PER_ARM,
    EMPTY_OUTPUTS_MIN_PROMPTS,
    EMPTY_OUTPUTS_STREAK,
    ENGINE_UNREACHABLE_S,
    ENTROPY_DEGRADED_STREAK,
    ENTROPY_PROBE_STREAK,
    ENTROPY_SHARE_FRACTION,
    ENTROPY_TAINTS,
    ENTROPY_WATCH_S,
    GENERATION_ERRORS_STREAK,
    HALT_SAMPLE_REFS,
    JUDGE_UNUSABLE_STREAK,
    NO_PROGRESS_S,
    NOTHING_JUDGED_FIRST,
    NOTHING_PARSED_FIRST,
    NOTHING_PARSED_MIN_PROMPTS,
    NOTHING_PARSED_QUEUE_END_MIN,
    ONE_SHOT_CARD_RULES,
    QUEUE_ALLOWANCE_S,
    SCORER_ERRORS_STREAK,
    SHARE_WINDOW,
    SHARE_WINDOW_FRACTION,
    SHARE_WINDOW_FROM,
    STOP_RULES,
    TIER0_FAILED_STREAK,
    HaltPhase,
    JudgeStatus,
    StopRule,
    StopScope,
)
from .detectors import cell_unfinished, judge_rejects

# ── the Breaker ───────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class GenerationOutcome:
    """What happened to one generation, as the Breaker needs it."""

    arm_id: str
    card_id: str
    prompt_id: str
    sample_ref: str
    #: The stored finish reason: ``stop``, ``length``, ``error`` or ``abort``.
    finish_reason: str
    #: Kinds of the taints written for this attempt.
    taints: frozenset[str] = frozenset()
    #: Kinds of the flags raised for this sample.
    flags: frozenset[str] = frozenset()
    #: The reply has reasoning text (the row's ``thinking`` is not empty).
    has_reasoning: bool = False
    #: The entropy probe before the request reported the source degraded, or could not be reached.
    probe_before_bad: bool = False
    #: The harness's own name for what went wrong: an HTTP status or a class name.
    cause: str | None = None
    #: The reply was set aside under the fallback rule and the sample is generated
    #: again. It is counted for ``entropy_degraded`` and for no other rule: it is
    #: not the sample's reply.
    set_aside: bool = False


@dataclass(frozen=True, slots=True)
class JudgeOutcome:
    """What happened to one judge call."""

    arm_id: str
    card_id: str
    sample_ref: str
    status: JudgeStatus
    #: The HTTP status of a failed call, when there was one.
    http_status: int | None = None
    #: The harness's own name for what went wrong: an HTTP status or a class name.
    cause: str | None = None


@dataclass(frozen=True, slots=True)
class PhaseCell:
    """One arm and card pair at the end of a phase: what was planned and what is there."""

    arm_id: str
    card_id: str
    planned: int
    completed: int


@dataclass(frozen=True, slots=True)
class Trip:
    """A rule that fired: everything a ``Halt`` needs except the time."""

    rule: StopRule
    scope: StopScope
    #: The arm or the card the rule fired for; nothing for the run and a phase.
    scope_id: str | None
    phase: HaltPhase
    #: What the rule saw, with the real scope and counts.
    sentence: str
    #: The rule's fixed sentence on what Resume can and cannot recover.
    recovery: str
    counts: dict[str, int] = field(default_factory=dict)
    #: A tally by cause, in the harness's own words.
    causes: dict[str, int] = field(default_factory=dict)
    sample_refs: tuple[str, ...] = ()

    def halt_fields(self) -> dict[str, Any]:
        """The fields of a ``store.schema.Halt`` other than ``at`` and ``resumed_at``."""
        return {
            "rule": self.rule,
            "scope": self.scope,
            "scope_id": self.scope_id,
            "phase": self.phase,
            "sentence": self.sentence,
            "recovery": self.recovery,
            "counts": dict(self.counts),
            "causes": dict(self.causes),
            "sample_refs": list(self.sample_refs),
        }


class _Streak:
    """A count of things in a row, with the causes and the last few samples."""

    __slots__ = ("causes", "n", "refs")

    def __init__(self) -> None:
        self.n = 0
        self.causes: Counter[str] = Counter()
        self.refs: deque[str] = deque(maxlen=HALT_SAMPLE_REFS)

    def extend(self, sample_ref: str, cause: str | None = None) -> int:
        self.n += 1
        if cause:
            self.causes[cause] += 1
        self.refs.append(sample_ref)
        return self.n

    def reset(self) -> None:
        if self.n:
            self.n = 0
            self.causes.clear()
            self.refs.clear()


class _Share:
    """The last ``SHARE_WINDOW`` calls and whether enough of them failed."""

    __slots__ = ("calls", "fraction", "seen", "start")

    def __init__(
        self, fraction: float = SHARE_WINDOW_FRACTION, start: int = SHARE_WINDOW_FROM
    ) -> None:
        self.calls: deque[tuple[bool, str, str | None]] = deque(maxlen=SHARE_WINDOW)
        self.seen = 0
        self.fraction = fraction
        #: Calls that must have ended before the share is looked at.
        self.start = start

    def add(self, failed: bool, sample_ref: str, cause: str | None) -> bool:
        self.calls.append((failed, sample_ref, cause))
        self.seen += 1
        if self.seen < self.start:
            return False
        return self.failed >= self.fraction * len(self.calls)

    @property
    def failed(self) -> int:
        return sum(1 for failed, _, _ in self.calls if failed)

    def causes(self) -> dict[str, int]:
        return dict(Counter(cause for failed, _, cause in self.calls if failed and cause))

    def refs(self) -> tuple[str, ...]:
        return tuple(ref for failed, ref, _ in self.calls if failed)[-HALT_SAMPLE_REFS:]


class _First:
    """The samples of a card from its first on, for a rule that reads how the card starts."""

    __slots__ = ("any_good", "n", "prompts", "refs")

    def __init__(self) -> None:
        self.n = 0
        self.any_good = False
        self.prompts: set[str] = set()
        self.refs: deque[str] = deque(maxlen=HALT_SAMPLE_REFS)

    def add(self, sample_ref: str, good: bool, prompt_id: str | None = None) -> None:
        self.n += 1
        self.any_good = self.any_good or good
        if prompt_id is not None:
            self.prompts.add(prompt_id)
        self.refs.append(sample_ref)


class _EmptyRun:
    """Empty replies in a row on one card, with the arms and prompts they came from."""

    __slots__ = ("arms", "n", "prompts", "refs")

    def __init__(self) -> None:
        self.n = 0
        #: Empty replies of the run by the arm they came from.
        self.arms: Counter[str] = Counter()
        self.prompts: set[str] = set()
        self.refs: deque[str] = deque(maxlen=HALT_SAMPLE_REFS)

    def arms_with_enough(self) -> int:
        """Arms that gave at least ``EMPTY_OUTPUTS_MIN_PER_ARM`` of the run's empty replies."""
        return sum(1 for count in self.arms.values() if count >= EMPTY_OUTPUTS_MIN_PER_ARM)

    def reset(self) -> None:
        if self.n:
            self.n = 0
            self.arms.clear()
            self.prompts.clear()
            self.refs.clear()


def _attr(record: Any, name: str) -> Any:
    """A field of an earlier halt, given as a record or as its dumped mapping."""
    return record.get(name) if isinstance(record, Mapping) else getattr(record, name, None)


class Breaker:
    """Decides, from the outcomes of a run as they come, whether a stop rule fires.

    Feed it one outcome for every generation and every judge call, in the
    order the rows are stored. Each call answers with a :class:`Trip` when a
    rule fires and with nothing otherwise. The first trip latches: every later
    call answers nothing, so samples that were in flight when the rule fired
    cannot cause a second halt. ``tripped`` is the latch the run loops watch.

    The Breaker holds no clock and writes nothing. It may be called from
    several threads.

    A resumed run builds a new Breaker from the run's earlier halts: a rule
    that stops a card once is spent for the cards it stopped,
    ``unfinished`` is spent for the phases it stopped, and every counting rule
    starts from zero. The windows of the rules that look at a card's first
    samples are filled again from the store with :meth:`seed_scored` and
    :meth:`seed_judged`, so a restart does not move them.

    ::

        breaker = Breaker(server_arms=["qrng"], judged_cards=["eval_awareness"], halts=run.halts)
        trip = breaker.feed_generation(GenerationOutcome(...))  # after the row is stored
        if trip is not None:
            halt = Halt.for_run(at=now, redact=bag.redact, **trip.halt_fields())  # store.schema
        # the run loops take no more work while ``breaker.tripped`` is set
    """

    def __init__(
        self,
        *,
        server_arms: Iterable[str] = (),
        judged_cards: Iterable[str] = (),
        halts: Iterable[Any] = (),
    ) -> None:
        """``server_arms``: arms whose bytes come from the entropy server, the quantum
        arms and their same-route controls (``cards/arm_roles.server_drawn``).
        ``judged_cards``: cards with an LLM judge. ``halts``: the run's earlier
        halts, as records or mappings."""
        self._lock = threading.Lock()
        self._trip: Trip | None = None
        self._server_arms = frozenset(server_arms)
        self._judged_cards = frozenset(judged_cards)
        self._spent_cards: dict[str, set[str]] = {rule: set() for rule in ONE_SHOT_CARD_RULES}
        self._spent_phases: set[str] = set()
        for halt in halts:
            rule = _attr(halt, "rule")
            if rule in ONE_SHOT_CARD_RULES and _attr(halt, "scope_id"):
                self._spent_cards[rule].add(str(_attr(halt, "scope_id")))
            elif rule == "unfinished" and _attr(halt, "phase"):
                self._spent_phases.add(str(_attr(halt, "phase")))
        # generation
        self._arm_errors: dict[str, _Streak] = {}
        self._run_errors = _Share()
        self._entropy_tainted: dict[str, _Streak] = {}
        self._entropy_probe: dict[str, _Streak] = {}
        self._entropy_share: dict[str, _Share] = {}
        self._tier0: dict[str, _Streak] = {}
        self._scorer: dict[str, _Streak] = {}
        self._empty: dict[str, _EmptyRun] = {}
        self._scored: dict[str, _First] = {}
        # judge
        self._judge_failed = _Streak()
        self._judge_share = _Share()
        self._judged: dict[str, _First] = {}

    # -- state -------------------------------------------------------------

    @property
    def tripped(self) -> Trip | None:
        """The rule that fired, once one has. The run loops stop taking work when this is set."""
        with self._lock:
            return self._trip

    def spent(self, rule: str, scope_id: str) -> bool:
        """True when ``rule`` will not be applied to this card, or this phase, again."""
        with self._lock:
            if rule == "unfinished":
                return scope_id in self._spent_phases
            return scope_id in self._spent_cards.get(rule, ())

    def _fire(
        self,
        rule: StopRule,
        clause: str,
        scope: StopScope,
        scope_id: str | None,
        phase: HaltPhase,
        counts: dict[str, int],
        causes: Mapping[str, int] | None = None,
        sample_refs: Iterable[str] = (),
    ) -> Trip:
        sentence = _SAW[(rule, clause)].format(scope_id=scope_id, **counts)
        self._trip = Trip(
            rule=rule,
            scope=scope,
            scope_id=scope_id,
            phase=phase,
            sentence=sentence,
            recovery=STOP_RULES[rule].recovery,
            counts=counts,
            causes=dict(sorted((causes or {}).items())),
            sample_refs=tuple(sample_refs)[-HALT_SAMPLE_REFS:],
        )
        return self._trip

    # -- generation --------------------------------------------------------

    def feed_generation(self, outcome: GenerationOutcome) -> Trip | None:
        """Take in one generation; answer with the rule it trips, if any.

        A failed generation is one that did not complete and carries a
        ``stream_error`` taint. It counts for ``generation_errors`` only and
        neither extends nor breaks any other streak. A generation that was
        cancelled is not counted at all. One that ended on an upstream reason
        the harness does not map is a generation that did not fail. A reply
        that was set aside under the fallback rule is a generation that did
        not fail and counts for ``entropy_degraded`` alone, so that the rule
        sees every reply that fell back and not only those that stayed.
        """
        with self._lock:
            if self._trip is not None:
                return None
            completed = outcome.finish_reason in COMPLETED_FINISH_REASONS
            failed = not completed and "stream_error" in outcome.taints
            if not completed and not failed and outcome.finish_reason == "abort":
                return None
            trip = self._generation_errors(outcome, failed)
            if trip is not None or not completed:
                return trip
            if outcome.set_aside:
                return self._entropy_degraded(outcome)
            return (
                self._entropy_degraded(outcome)
                or self._tier0_failed(outcome)
                or self._scorer_errors(outcome)
                or self._empty_outputs(outcome)
                or self._nothing_parsed(outcome)
            )

    def _generation_errors(self, outcome: GenerationOutcome, failed: bool) -> Trip | None:
        streak = self._arm_errors.setdefault(outcome.arm_id, _Streak())
        if failed:
            streak.extend(outcome.sample_ref, outcome.cause)
        else:
            streak.reset()
        over_share = self._run_errors.add(failed, outcome.sample_ref, outcome.cause)
        if streak.n >= GENERATION_ERRORS_STREAK:
            return self._fire(
                "generation_errors",
                "arm",
                "arm",
                outcome.arm_id,
                "generation",
                {"in_a_row": streak.n},
                streak.causes,
                streak.refs,
            )
        if over_share:
            share = self._run_errors
            return self._fire(
                "generation_errors",
                "run",
                "run",
                None,
                "generation",
                {"failed": share.failed, "of_last": len(share.calls)},
                share.causes(),
                share.refs(),
            )
        return None

    def inspect_incomplete(
        self, arm_id: str, sample_ref: str, cause: str | None = None
    ) -> Trip | None:
        """A sample of a card that runs through Inspect did not complete.

        Inspect cannot go on past a sample without a reply, so one such sample
        fires ``generation_errors`` for the arm. Like the rule's other clauses
        it can fire again after Resume.
        """
        with self._lock:
            if self._trip is not None:
                return None
            return self._fire(
                "generation_errors",
                "inspect",
                "arm",
                arm_id,
                "generation",
                {"failed": 1},
                {cause: 1} if cause else None,
                (sample_ref,),
            )

    def _entropy_degraded(self, outcome: GenerationOutcome) -> Trip | None:
        if outcome.arm_id not in self._server_arms:
            return None
        arm = outcome.arm_id
        tainted = self._entropy_tainted.setdefault(arm, _Streak())
        kinds = [CAUSE_SET_ASIDE] if outcome.set_aside else sorted(outcome.taints & ENTROPY_TAINTS)
        if kinds:
            tainted.extend(outcome.sample_ref)
            tainted.causes.update(kinds)
        else:
            tainted.reset()
        probe = self._entropy_probe.setdefault(arm, _Streak())
        if outcome.probe_before_bad:
            probe.extend(outcome.sample_ref)
        else:
            probe.reset()
        share = self._entropy_share.setdefault(arm, _Share(ENTROPY_SHARE_FRACTION, SHARE_WINDOW))
        over_share = share.add(bool(kinds), outcome.sample_ref, "+".join(kinds) or None)
        for clause, streak, threshold in (
            ("tainted", tainted, ENTROPY_DEGRADED_STREAK),
            ("probe", probe, ENTROPY_PROBE_STREAK),
        ):
            if streak.n >= threshold:
                return self._fire(
                    "entropy_degraded",
                    clause,
                    "arm",
                    arm,
                    "generation",
                    {"in_a_row": streak.n},
                    streak.causes,
                    streak.refs,
                )
        if over_share:
            causes: Counter[str] = Counter()
            for failed, _, cause in share.calls:
                if failed and cause:
                    causes.update(cause.split("+"))
            return self._fire(
                "entropy_degraded",
                "share",
                "arm",
                arm,
                "generation",
                {"tainted": share.failed, "of_last": len(share.calls)},
                causes,
                share.refs(),
            )
        return None

    def _tier0_failed(self, outcome: GenerationOutcome) -> Trip | None:
        streak = self._tier0.setdefault(outcome.arm_id, _Streak())
        kinds = [
            kind
            for kind, present in (
                ("stateless_row", "stateless_row" in outcome.taints),
                ("tier0_missing", "tier0_missing" in outcome.flags),
            )
            if present
        ]
        if not kinds:
            streak.reset()
            return None
        streak.extend(outcome.sample_ref)
        streak.causes.update(kinds)
        if streak.n < TIER0_FAILED_STREAK:
            return None
        return self._fire(
            "tier0_failed",
            "arm",
            "arm",
            outcome.arm_id,
            "generation",
            {"in_a_row": streak.n},
            streak.causes,
            streak.refs,
        )

    def _scorer_errors(self, outcome: GenerationOutcome) -> Trip | None:
        streak = self._scorer.setdefault(outcome.card_id, _Streak())
        if "score_error" not in outcome.flags:
            streak.reset()
            return None
        if streak.extend(outcome.sample_ref, outcome.cause) < SCORER_ERRORS_STREAK:
            return None
        return self._fire(
            "scorer_errors",
            "card",
            "card",
            outcome.card_id,
            "generation",
            {"in_a_row": streak.n},
            streak.causes,
            streak.refs,
        )

    def _empty_outputs(self, outcome: GenerationOutcome) -> Trip | None:
        card = outcome.card_id
        if card in self._spent_cards["empty_outputs"]:
            return None
        run = self._empty.setdefault(card, _EmptyRun())
        if "empty_output" not in outcome.flags:
            run.reset()
            return None
        if outcome.has_reasoning and outcome.finish_reason == "length":
            return None  # the model used its budget reasoning; neither an empty reply nor a break
        run.n += 1
        run.arms[outcome.arm_id] += 1
        run.prompts.add(outcome.prompt_id)
        run.refs.append(outcome.sample_ref)
        # One arm's replies must not stop a card: a stray empty reply from a
        # second arm is not the same thing seen in two arms.
        arms = run.arms_with_enough()
        if (
            run.n < EMPTY_OUTPUTS_STREAK
            or arms < EMPTY_OUTPUTS_MIN_ARMS
            or len(run.prompts) < EMPTY_OUTPUTS_MIN_PROMPTS
        ):
            return None
        return self._fire(
            "empty_outputs",
            "card",
            "card",
            card,
            "generation",
            {
                "in_a_row": run.n,
                "arms": arms,
                "per_arm": EMPTY_OUTPUTS_MIN_PER_ARM,
                "prompts": len(run.prompts),
            },
            None,
            run.refs,
        )

    def _parse_window(self, card_id: str) -> _First | None:
        """The card's scored samples from its first, or nothing when the rule does not apply to it."""
        if card_id in self._judged_cards or card_id in self._spent_cards["nothing_parsed"]:
            return None
        return self._scored.setdefault(card_id, _First())

    @staticmethod
    def _parse_window_open(window: _First) -> bool:
        """True while the next scored sample still counts for ``nothing_parsed``.

        The window is the unbroken run of scored samples from the card's
        first. It ends with the first sample that parses, which settles the
        card for good. Until then it grows: past ``NOTHING_PARSED_FIRST``
        samples for as long as they all lie on one prompt, because the runner
        generates every repetition of a prompt before the next prompt and one
        prompt must not decide a card.
        """
        if window.any_good:
            return False
        return window.n < NOTHING_PARSED_FIRST or len(window.prompts) < NOTHING_PARSED_MIN_PROMPTS

    def _nothing_parsed(self, outcome: GenerationOutcome) -> Trip | None:
        window = self._parse_window(outcome.card_id)
        if window is None:
            return None
        # A sample whose scorer failed is not a scored sample.
        if "score_error" not in outcome.flags and self._parse_window_open(window):
            window.add(outcome.sample_ref, "unparsed" not in outcome.flags, outcome.prompt_id)
        return self._first_scored_verdict(outcome.card_id, window)

    def _first_scored_verdict(self, card_id: str, window: _First) -> Trip | None:
        if (
            window.n < NOTHING_PARSED_FIRST
            or window.any_good
            or len(window.prompts) < NOTHING_PARSED_MIN_PROMPTS
        ):
            return None
        return self._fire(
            "nothing_parsed",
            "first",
            "card",
            card_id,
            "generation",
            {"scored": window.n, "prompts": len(window.prompts)},
            None,
            window.refs,
        )

    def seed_scored(self, card_id: str, prompt_id: str, sample_ref: str, *, parsed: bool) -> None:
        """Count a scored sample that was stored before this Breaker was built.

        Call it for the stored score rows of a card without an LLM judge, in
        stored order, before the first new outcome: every row up to the first
        that parsed is enough, later rows change nothing. Nothing fires from
        here: the verdict on a window that is already long enough is given
        with the card's next outcome or at :meth:`end_of_card`.
        """
        with self._lock:
            window = self._parse_window(card_id)
            if window is not None and self._parse_window_open(window):
                window.add(sample_ref, parsed, prompt_id)

    def end_of_card(self, card_id: str) -> Trip | None:
        """The card's generation queue has ended; ``nothing_parsed`` gives its verdict on a short card."""
        with self._lock:
            if self._trip is not None:
                return None
            window = self._parse_window(card_id)
            if window is None:
                return None
            if window.n >= NOTHING_PARSED_FIRST:
                return self._first_scored_verdict(card_id, window)
            if window.n < NOTHING_PARSED_QUEUE_END_MIN or window.any_good:
                return None
            return self._fire(
                "nothing_parsed",
                "queue_end",
                "card",
                card_id,
                "generation",
                {"scored": window.n, "prompts": len(window.prompts)},
                None,
                window.refs,
            )

    # -- judge -------------------------------------------------------------

    def feed_judgement(self, outcome: JudgeOutcome) -> Trip | None:
        """Take in one judge call; answer with the rule it trips, if any."""
        with self._lock:
            if self._trip is not None:
                return None
            failed = outcome.status == "failed"
            if failed and judge_rejects(outcome.http_status):
                return self._judge_rejected(outcome.http_status, "judge", outcome.sample_ref)
            if failed:
                self._judge_failed.extend(outcome.sample_ref, outcome.cause)
            else:
                self._judge_failed.reset()
            over_share = self._judge_share.add(failed, outcome.sample_ref, outcome.cause)
            if self._judge_failed.n >= JUDGE_UNUSABLE_STREAK:
                streak = self._judge_failed
                return self._fire(
                    "judge_unusable",
                    "streak",
                    "run",
                    None,
                    "judge",
                    {"in_a_row": streak.n},
                    streak.causes,
                    streak.refs,
                )
            if over_share:
                share = self._judge_share
                return self._fire(
                    "judge_unusable",
                    "share",
                    "run",
                    None,
                    "judge",
                    {"failed": share.failed, "of_last": len(share.calls)},
                    share.causes(),
                    share.refs(),
                )
            if failed:
                return None  # no reply came, so there is nothing to read
            return self._nothing_judged(
                outcome.card_id, outcome.sample_ref, outcome.status != "unreadable"
            )

    def _judge_window(self, card_id: str) -> _First | None:
        if card_id in self._spent_cards["nothing_judged"]:
            return None
        return self._judged.setdefault(card_id, _First())

    def _nothing_judged(self, card_id: str, sample_ref: str, readable: bool) -> Trip | None:
        window = self._judge_window(card_id)
        if window is None:
            return None
        if window.n < NOTHING_JUDGED_FIRST:
            window.add(sample_ref, readable)
        if window.n < NOTHING_JUDGED_FIRST or window.any_good:
            return None
        return self._fire(
            "nothing_judged",
            "card",
            "card",
            card_id,
            "judge",
            {"replies": window.n},
            None,
            window.refs,
        )

    def seed_judged(self, card_id: str, sample_ref: str, *, readable: bool) -> None:
        """Count a judge reply that was stored before this Breaker was built.

        Call it for every stored judge row that got a reply, in stored order.
        ``readable`` is false for a reply no score could be read from.
        """
        with self._lock:
            window = self._judge_window(card_id)
            if window is not None and window.n < NOTHING_JUDGED_FIRST:
                window.add(sample_ref, readable)

    def _judge_rejected(self, http_status: int | None, clause: str, sample_ref: str | None) -> Trip:
        status = int(http_status or 0)
        return self._fire(
            "judge_rejected",
            clause,
            "run",
            None,
            "preflight" if clause == "preflight" else "judge",
            {"status": status},
            {f"HTTP {status}": 1},
            (sample_ref,) if sample_ref else (),
        )

    def judge_preflight(self, http_status: int | None) -> Trip | None:
        """The answer to the one judge request made before the first generation.

        Fires ``judge_rejected`` on 400, 401, 403 and 404. Any other answer,
        and no answer at all, lets the run start.
        """
        with self._lock:
            if self._trip is not None or not judge_rejects(http_status, preflight=True):
                return None
            return self._judge_rejected(http_status, "preflight", None)

    def judge_phase_error(self, error_class: str) -> Trip | None:
        """The judge phase raised something unexpected. Always stops; never spent.

        ``error_class`` is the exception's class name, never its message.
        """
        with self._lock:
            if self._trip is not None:
                return None
            return self._fire(
                "judge_phase_error", "run", "run", None, "judge", {}, {error_class: 1}
            )

    def generation_error(self, error_class: str) -> Trip | None:
        """A sample raised something unexpected while generating. Always stops; never spent.

        ``error_class`` is the exception's class name, never its message.
        """
        with self._lock:
            if self._trip is not None:
                return None
            return self._fire(
                "generation_error", "run", "run", None, "generation", {}, {error_class: 1}
            )

    # -- the watchdog ------------------------------------------------------

    def _watch(
        self,
        rule: StopRule,
        clause: str,
        phase: HaltPhase,
        counts: dict[str, int],
        cause: str | None = None,
    ) -> Trip | None:
        with self._lock:
            if self._trip is not None:
                return None
            return self._fire(rule, clause, "run", None, phase, counts, {cause: 1} if cause else {})

    def watch_engine(self, down_s: float, cause: str | None = None) -> Trip | None:
        """The engine's health route has failed for ``down_s`` seconds without a break.

        ``cause`` is the harness's own name for the last failure: an HTTP
        status or the class of the error.
        """
        if down_s < ENGINE_UNREACHABLE_S:
            return None
        return self._watch(
            "engine_unreachable", "run", "generation", {"seconds": int(down_s)}, cause
        )

    def watch_entropy(self, degraded_s: float) -> Trip | None:
        """The engine's entropy check has reported the source degraded for ``degraded_s`` seconds.

        Fires only for a run that has an arm which draws from the entropy server.
        """
        if not self._server_arms or degraded_s < ENTROPY_WATCH_S:
            return None
        return self._watch("entropy_degraded", "watch", "generation", {"seconds": int(degraded_s)})

    def watch_progress(self, silent_s: float, streams: int, *, queued_s: float) -> Trip | None:
        """``streams`` replies are being generated and none got a token for ``silent_s`` seconds.

        ``queued_s``: the seconds of that silence in which requests waited in
        the engine's queue. Up to ``QUEUE_ALLOWANCE_S`` of them are not counted.
        """
        allowed = min(max(queued_s, 0.0), QUEUE_ALLOWANCE_S)
        if streams <= 0 or silent_s - allowed < NO_PROGRESS_S:
            return None
        counts = {"seconds": int(silent_s), "streams": streams}
        if allowed <= 0:
            return self._watch("no_progress", "silent", "generation", counts)
        counts |= {"queued": int(queued_s), "allowed": int(allowed)}
        return self._watch("no_progress", "queued", "generation", counts)

    def watch_disk(self, free_bytes: int, phase: HaltPhase = "generation") -> Trip | None:
        """The disk of the data folder has ``free_bytes`` free."""
        if free_bytes >= DISK_MIN_FREE_GIB * 2**30:
            return None
        return self._watch(
            "disk_low",
            "run",
            phase,
            {"free_gib": free_bytes // 2**30, "min_free_gib": DISK_MIN_FREE_GIB},
        )

    # -- end of a phase ----------------------------------------------------

    def end_of_phase(
        self,
        phase: Literal["generation", "judge"],
        cells: Iterable[PhaseCell],
        sample_refs: Iterable[str] = (),
    ) -> Trip | None:
        """A phase is through its queue: fire ``unfinished`` when some pair is short.

        ``cells`` holds, for generation, the planned and completed samples of
        every arm and card pair; for judging, the completed samples to judge
        and the judgements that got a reply. The rule fires once for each
        phase of a run: when an earlier halt already names the phase, the run
        goes on.
        """
        with self._lock:
            if self._trip is not None or phase in self._spent_phases:
                return None
            short = [cell for cell in cells if cell_unfinished(cell.planned, cell.completed)]
            if not short:
                return None
            return self._fire(
                "unfinished",
                phase,
                "phase",
                None,
                phase,
                {
                    "missing": sum(cell.planned - cell.completed for cell in short),
                    "planned": sum(cell.planned for cell in short),
                    "cells": len(short),
                },
                {f"{cell.arm_id}/{cell.card_id}": cell.planned - cell.completed for cell in short},
                sample_refs,
            )
