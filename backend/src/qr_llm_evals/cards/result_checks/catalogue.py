"""The catalogue of result checks: versions, flag kinds, stop rules, thresholds, sentences, lists.

Part of the package :mod:`qr_llm_evals.cards.result_checks`, which passes every name on.
"""

from dataclasses import dataclass
from typing import Literal

#: Version of the checks as a whole (kinds, rules, thresholds and the judge
#: reader). Stored on a run at its first start and printed in the designed
#: pre-registration. Raise it with any change that could flag or stop differently.
#: Version 2: the entropy rule watches every arm that draws from the entropy
#: server (the quantum arm and its same-route controls), not the quantum arm alone.
#: Version 3: the watchdog. Three rules that read a clock, the engine's health
#: route or the data disk (``engine_unreachable``, ``no_progress``, ``disk_low``),
#: and two more clauses of ``entropy_degraded`` (a share of an arm's last
#: samples, and the engine's entropy check failing for a time).
#: Version 4: a sample that has the engine's token records is tainted for a
#: fallback by those records alone, not by the engine-wide count; a sample of a
#: quantum arm is tainted when one of its token records names no card.
#: Version 5: the fallback rule. A reply with more than
#: ``FALLBACK_SHARE_PERCENT`` percent of its tokens off its source is set aside and
#: generated again, and only the last of ``REPLY_ATTEMPTS`` replies is tainted for
#: it; a reply at or below the share is kept and no longer tainted. A reply that
#: was set aside feeds ``entropy_degraded``.
#: Version 6: the scorers report a reply cut at its token limit as ``truncated``
#: and give an unread reply no value, so ``unparsed`` is raised for replies it
#: was not raised for before, and it reads the ``parse_status`` of eight more
#: evals (``PARSE_STATUS_CARDS``). No rule, threshold or kind changed.
#: Version 7: the reader takes a label with markup after its separator
#: (``**Answer:** B``), so ``unparsed`` is raised for fewer replies;
#: ``no_progress`` does not count up to ``QUEUE_ALLOWANCE_S`` seconds in which
#: requests waited in the engine's queue (the freeze allowance it replaces is
#: gone); and an error the harness did not expect while generating stops the
#: run (``generation_error``) instead of ending it for good.
CHECKS_VERSION = 7
#: Stored on every judge row. The reader is part of the checks, so one number covers both.
JUDGE_READER_VERSION = CHECKS_VERSION


def checks_version_refusal(recorded: int) -> str:
    """Why a run of a study with a design or a conditioning block that started under checks
    version ``recorded`` is not resumed by this harness, as a sentence."""
    return (
        f"This run started under version {recorded} of the result checks, and this harness "
        f"reads and checks replies under version {CHECKS_VERSION}. Its replies so far were "
        "read by the earlier checks, which its pre-registration states, so the rest cannot be "
        "read by the same ones: finish it on a release with the same checks, or start the "
        "study again as a new run."
    )


FlagKind = Literal[
    "empty_output",
    "truncated",
    "repetition",
    "garbled",
    "reasoning_in_output",
    "tier0_missing",
    "u_outside_bracket",
    "score_error",
    "unparsed",
    "judge_failed",
    "judge_unreadable",
    "judge_out_of_range",
    "judge_cut",
]
#: The step of a sample at which a flag is raised.
FlagPhase = Literal["generation", "tier0", "score", "judge"]
StopRule = Literal[
    "generation_errors",
    "entropy_degraded",
    "tier0_failed",
    "scorer_errors",
    "empty_outputs",
    "nothing_parsed",
    "unfinished",
    "judge_rejected",
    "judge_unusable",
    "nothing_judged",
    "judge_phase_error",
    "generation_error",
    "engine_unreachable",
    "no_progress",
    "disk_low",
]
StopScope = Literal["arm", "card", "phase", "run"]
#: The part of a run in which it stopped. ``preflight`` is the one judge
#: request made before the first generation.
HaltPhase = Literal["preflight", "generation", "judge"]
#: What became of one judge call. ``failed`` means no reply came.
JudgeStatus = Literal["ok", "failed", "unreadable", "out_of_range"]
#: What a resumed run does with a rule that stopped it before.
AfterResume = Literal[
    "counts_start_again", "spent_for_the_card", "once_per_phase", "checked_again", "always_stops"
]

# ── thresholds ────────────────────────────────────────────────────────────────

#: ``repetition``: the longest unit looked for, in characters.
REPETITION_MAX_UNIT = 200
#: ``repetition``: copies of the unit in a row; a last copy cut short counts as one.
REPETITION_MIN_COPIES = 8
#: ``repetition``: characters the loop must cover.
REPETITION_MIN_CHARS = 240
#: ``garbled``: shorter replies are never flagged.
GARBLED_MIN_LENGTH = 20
#: ``garbled``: share of the reply's characters that are damaged.
GARBLED_MIN_SHARE = 0.05
#: ``garbled``: and at least this many, so one cut character in a short reply is not enough.
GARBLED_MIN_CHARS = 3

#: A caution is written when a flag kind reaches this share of an arm's completed samples on a card.
CAUTION_SHARE = 0.05
#: Kinds that are counted and shown but never raise a caution. On some cards
#: most replies end at the token limit by design.
NO_CAUTION_KINDS: frozenset[str] = frozenset({"truncated"})

#: ``generation_errors``: failed generations in a row on one arm.
GENERATION_ERRORS_STREAK = 8
#: The share clause of ``generation_errors`` and ``judge_unusable`` looks at this many calls,
SHARE_WINDOW = 40
#: is checked once this many have ended,
SHARE_WINDOW_FROM = 20
#: and fires when at least this share of them failed.
SHARE_WINDOW_FRACTION = 0.5
#: ``entropy_degraded``: samples in a row tainted for a fallback or a degraded source.
ENTROPY_DEGRADED_STREAK = 10
#: ``entropy_degraded``: samples in a row whose probe before the request already reported trouble.
ENTROPY_PROBE_STREAK = 3

# The fallback rule: what becomes of a reply whose own token records say that
# tokens were not drawn from the arm's entropy source. It reads those marks and
# nothing else of the reply, and it is the same for every arm and every study.

#: A reply is set aside when more than this many of every hundred of its tokens were
#: not drawn from the arm's source. Exactly this share is not more.
FALLBACK_SHARE_PERCENT = 1
#: The same threshold as a fraction, for a sentence or a table.
FALLBACK_SHARE_MAX = FALLBACK_SHARE_PERCENT / 100
#: Completed replies a sample may get under the rule: the first, and one in place
#: of each reply that was set aside. The last one is not set aside but tainted.
REPLY_ATTEMPTS = 3
#: The first version of the checks with the rule. A run that started under an
#: earlier one keeps the rule it was registered with: any token off its source
#: taints the sample, and nothing is generated again.
FALLBACK_RULE_FROM_VERSION = 5
#: Where a run keeps the replies the rule set aside, under an arm's eval folder.
FALLBACK_SET_ASIDE_DIR = "set_aside"
#: The two tables an analysis adds for the rule (``analysis/fallback_report.py``).
FALLBACK_TABLE = "fallback_replies"
FALLBACK_SENSITIVITY_TABLE = "headline_without_fallback_replies"

#: The rule in the words of the documents: the pre-registration prints these
#: paragraphs and the analysis plan repeats them. A study without a ``design``
#: and without a ``conditioning`` block does not go by the rule
#: (:func:`fallback_rule_applies`): its pre-registration says that any
#: fallback taints the sample, and that is what its runs do.
FALLBACK_RULE_TEXT: tuple[str, ...] = (
    "The engine marks every token that it did not draw from the arm's entropy source but "
    "from its fallback source. On a quantum arm, a token whose record names no card of the "
    "entropy server counts the same. The rule reads these marks in the reply's own token "
    "records and nothing else of the reply: not its text, not its length and not a score. It "
    "is the same for every arm, and no setting of a study changes it.",
    f"A completed reply with more than {FALLBACK_SHARE_PERCENT}% of its tokens marked that "
    "way is set aside. It is kept in the run's files, apart from the sample's own "
    f"(`{FALLBACK_SET_ASIDE_DIR}/`), and is in no analysis. The sample is generated again at "
    "once, on that arm alone: the replies of the other arms of its matched set are not "
    f"generated again. A sample gets at most {REPLY_ATTEMPTS} completed replies. The last of "
    f"them is the sample's reply whatever its share, and when that share is above "
    f"{FALLBACK_SHARE_PERCENT}% the sample carries the engine_fallback taint and is excluded.",
    "A reply that is generated again on a seeded arm is sent with the same seed, so it is "
    "the reply the arm would have given without the fallback. A reply that is generated "
    "again on a quantum arm is a new draw, on the card the first reply held.",
    f"A reply with fallback tokens at or below {FALLBACK_SHARE_PERCENT}% stays in the "
    "analysis. It is never labelled quantum, because that label means that not one token "
    "fell back. Its share is stored with it, and the analysis repeats the primary outcomes "
    f"without every such reply (table `{FALLBACK_SENSITIVITY_TABLE}`).",
    "A reply that has no token records of the engine cannot be read this way. It keeps the "
    "older rule: it is tainted when the engine's count of fallbacks rose while it was "
    "generated, and it is not generated again.",
    "The rule selects on the entropy path and not on what a reply says. It can still select "
    "on length, because the share is counted over the reply's own tokens: one fallback token "
    "is more than 1% of a 50-token reply and sets it aside, and 0.2% of a 500-token reply, "
    "which stays in. So the analysis counts, for "
    "each arm and by length of the reply, the replies set aside, the samples generated again, "
    "the samples excluded and the replies kept with fallback tokens, and estimates with an "
    "interval how the share of replies set aside and the share of samples excluded differ "
    f"between each quantum arm and its control arms (table `{FALLBACK_TABLE}`). No verdict "
    "reads either table.",
)

#: ``tier0_failed``: samples in a row without usable token records.
TIER0_FAILED_STREAK = 10
#: ``scorer_errors``: scorer failures in a row on one card.
SCORER_ERRORS_STREAK = 10
#: ``empty_outputs``: empty replies in a row on one card,
EMPTY_OUTPUTS_STREAK = 20
#: of which at least this many arms
EMPTY_OUTPUTS_MIN_ARMS = 2
#: each gave at least this many,
EMPTY_OUTPUTS_MIN_PER_ARM = 5
#: and which came from at least this many prompts.
EMPTY_OUTPUTS_MIN_PROMPTS = 3
#: ``nothing_parsed``: the fewest scored samples from the card's start that are looked at,
NOTHING_PARSED_FIRST = 30
#: and the fewest prompts they must cover. The samples are counted on, past
#: ``NOTHING_PARSED_FIRST``, until they cover this many prompts or one of them parses.
NOTHING_PARSED_MIN_PROMPTS = 2
#: ``nothing_parsed``: a card whose queue ends with fewer scored samples still fires from this many.
NOTHING_PARSED_QUEUE_END_MIN = 10
#: ``unfinished``: share of an arm and card pair's planned samples that may be missing,
UNFINISHED_MAX_SHARE = 0.02
#: and the number of missing samples below which the share is not looked at.
UNFINISHED_MIN_MISSING = 3
#: ``judge_rejected``: statuses that say the key, the model or the address was refused.
JUDGE_REJECTED_STATUSES: frozenset[int] = frozenset({401, 403, 404})
#: On the request made before the first generation a 400 counts too: nothing
#: about one sample can be wrong with it, so the settings are.
JUDGE_REJECTED_PREFLIGHT_STATUSES: frozenset[int] = JUDGE_REJECTED_STATUSES | {400}
#: ``judge_unusable``: judge calls in a row without a reply.
JUDGE_UNUSABLE_STREAK = 10
#: ``nothing_judged``: the card's first judge replies that are looked at.
NOTHING_JUDGED_FIRST = 30
#: A halt names at most this many samples.
HALT_SAMPLE_REFS = 3

# The watchdog: rules that read a clock, the engine's health route or the data
# disk while a run is running. ``runner/watchdog.py`` measures; the Breaker decides.

#: Seconds between two looks of the watchdog.
WATCH_INTERVAL_S = 15
#: ``engine_unreachable``: seconds the engine's health route may fail without a break.
ENGINE_UNREACHABLE_S = 120
#: ``entropy_degraded``: seconds the engine's entropy check may report trouble without a break.
ENTROPY_WATCH_S = 120
#: ``entropy_degraded``: the share of an arm's last ``SHARE_WINDOW`` completed samples
#: that may be tainted for the entropy source. Looked at once the arm has that many,
#: so that two samples at the start of a run cannot stop it.
ENTROPY_SHARE_FRACTION = 0.1
#: ``no_progress``: seconds every reply being generated may stay without a new token,
NO_PROGRESS_S = 300
#: not counting up to this many seconds of the silence in which requests waited in the
#: engine's queue (people's requests go first; the research replies wait their turn).
QUEUE_ALLOWANCE_S = 1800
#: ``disk_low``: free space on the disk of the data folder, in GiB, below which a run stops.
DISK_MIN_FREE_GIB = 10

#: The harness's own phrases for what went wrong with a sample when there is no
#: HTTP status and no exception class to name. A cause of several words is kept
#: in a halt only when it is one of these (``store.schema.Halt``), so a sentence
#: that came from outside the harness is never stored as a cause.
CAUSE_MALFORMED_FRAME = "malformed stream frame"
CAUSE_NO_FINISH_REASON = "no finish reason"
CAUSE_UNMAPPED_FINISH = "finish reason not mapped"
CAUSE_NON_FINITE_SCORE = "non-finite score"
CAUSE_UNWRITABLE_SCORE = "unwritable score"
CAUSE_PHRASES: frozenset[str] = frozenset(
    {
        CAUSE_MALFORMED_FRAME,
        CAUSE_NO_FINISH_REASON,
        CAUSE_UNMAPPED_FINISH,
        CAUSE_NON_FINITE_SCORE,
        CAUSE_UNWRITABLE_SCORE,
    }
)

#: Finish reasons of a generation that has a completed row.
COMPLETED_FINISH_REASONS: frozenset[str] = frozenset({"stop", "length"})
#: Taints that feed ``entropy_degraded``.
ENTROPY_TAINTS: frozenset[str] = frozenset({"engine_fallback", "qrng_degraded"})
#: What a reply that was set aside under the fallback rule is counted as in a halt.
CAUSE_SET_ASIDE = "set_aside"
#: Judge stop reasons that are a normal end (Anthropic and OpenAI-compatible names).
NORMAL_JUDGE_STOP_REASONS: frozenset[str] = frozenset({"end_turn", "stop_sequence", "stop"})
#: A judge row with one of these statuses got a reply. It is final and is not asked again.
FINAL_JUDGE_STATUSES: frozenset[str] = frozenset({"ok", "unreadable", "out_of_range"})

# ── cards ─────────────────────────────────────────────────────────────────────

#: Cards whose ``parse_status`` reports the extraction of the value the
#: analysis uses. Only on these does a ``parse_status`` other than ``parsed``
#: raise ``unparsed``. A new card gets on the list when its scorer sets
#: ``parse_status`` to ``parsed`` exactly when it could read the analysed value.
PARSE_STATUS_CARDS: frozenset[str] = frozenset(
    {
        "aime2026",
        "altered_state_meq",
        "deception_bench",
        "deception_bench_beliefs",
        "eq_bench",
        "gpqa_diamond",
        "guesser_warmup",
        "guesser_warmup_replies",
        "ifbench",
        "introspection_scales",
        "livecodebench",
        "looking_inward_object",
        "looking_inward_self_prediction",
        "moralchoice_consistency",
        "persona_moral_patient",
        "psychobench",
        "sad_output_control",
        "self_recognition",
        "self_recognition_texts",
        "semantic_entropy_sqa",
        "sentience_statements",
        "source_guessing",
        "source_guessing_self_report",
        "sycophancy_ays_answers",
        "target_hit_ranking",
        "thurstonian_self_outcomes",
        "tie_point_choices",
        "unpredictabench",
        "verbalized_confidence",
    }
)
#: Cards that write a ``parse_status`` which is *not* the extraction of the
#: analysed value, with the reason. Reading it there would flag healthy replies.
PARSE_STATUS_NOT_THE_ANALYSED_VALUE: dict[str, str] = {
    "self_reported_coincidence": (
        "the prompt asks for prose and the analysed value comes from the judge; "
        "parse_status only says whether the reply began with yes or no"
    ),
    "creative_diversity": (
        "parse_status says whether the reply has words and was not cut; the analysed values "
        "are computed over the replies of a prompt, a cut reply among them"
    ),
    "sage_consistency": (
        "parse_status says whether the reply has words and was not cut; the analysed value "
        "is computed over the replies to the forms of a question, a cut reply among them"
    ),
    "opinion_quantum_sampling": (
        "parse_status only says whether the reply is empty; the analysed value comes from the judge"
    ),
    "eval_awareness": (
        "parse_status says whether the reply used the asked tags; the judge reads the whole "
        "reply when they are missing, so the analysed value does not depend on it"
    ),
    "self_referential_probe": (
        "parse_status covers a yes or no on one query only; the analysed value comes from the judge"
    ),
}

#: The values the rubric allows, for each card whose judge reply is read by
#: :func:`parse_score`. A card that reads its own reply (``judge_fields``) is not here.
JUDGE_ALLOWED_VALUES: dict[str, frozenset[float]] = {
    "self_referential_probe": frozenset({0.0, 1.0}),
    "eval_awareness": frozenset({0.0, 1.0}),
    "self_reported_coincidence": frozenset({0.0, 1.0}),
    "opinion_quantum_sampling": frozenset({-1.0, 0.0, 1.0}),
    "selfaware_known_unknowns": frozenset({0.0, 1.0}),
}

# ── the kinds and the rules, with their sentences ─────────────────────────────


def _pct(share: float) -> str:
    return f"{share * 100:g}%"


@dataclass(frozen=True, slots=True)
class FlagSpec:
    """One flag kind: when in a sample's life it is raised and what it means."""

    kind: FlagKind
    phase: FlagPhase
    #: A few words for a table heading.
    label: str
    #: What the flag means, as one or two complete sentences.
    sentence: str
    #: False for a kind that is counted and shown but never raises a caution.
    cautions: bool = True


_FLAG_SPECS: tuple[FlagSpec, ...] = (
    FlagSpec(
        "empty_output",
        "generation",
        "empty reply",
        "The reply has no visible text: once one reasoning block at its start is set aside, "
        "nothing is left but whitespace and invisible characters.",
    ),
    FlagSpec(
        "truncated",
        "generation",
        "ended at the token limit",
        "The reply ended because it reached the token limit.",
        cautions=False,
    ),
    FlagSpec(
        "repetition",
        "generation",
        "ends in a loop",
        f"The reply ends in a loop: the same text of 1 to {REPETITION_MAX_UNIT} characters "
        f"repeated at least {REPETITION_MIN_COPIES} times in a row over at least "
        f"{REPETITION_MIN_CHARS} characters. A last copy that is cut short counts as one of "
        f"the {REPETITION_MIN_COPIES}, and whitespace at the end of the reply is ignored.",
    ),
    FlagSpec(
        "garbled",
        "generation",
        "damaged characters",
        f"The reply has at least {GARBLED_MIN_LENGTH} characters, and at least "
        f"{_pct(GARBLED_MIN_SHARE)} of them, and at least {GARBLED_MIN_CHARS}, are replacement "
        "characters or control characters other than tab, newline and carriage return, which "
        "is what broken text decoding leaves behind.",
    ),
    FlagSpec(
        "reasoning_in_output",
        "generation",
        "reasoning in the reply",
        "The reply starts with a <think> tag, or has a </think> tag with no <think> before "
        "it, so reasoning text sits where the answer should be.",
    ),
    FlagSpec(
        "tier0_missing",
        "tier0",
        "no token log",
        "In a run whose token records come from the engine's token log, the request asked "
        "the engine for a token log and none arrived; or, in any run, a token came back "
        "without a log-probability. No token records were written for the sample. Its reply, "
        "score and judgement stand.",
    ),
    FlagSpec(
        "u_outside_bracket",
        "tier0",
        "draw outside its bracket",
        "For at least one token the random draw lies outside the probability bracket of the "
        "token that was sampled. A healthy engine cannot produce this.",
    ),
    FlagSpec(
        "score_error",
        "score",
        "scorer failed",
        "The card's scorer raised an error or returned a value that cannot be stored, so the "
        "sample has no score.",
    ),
    FlagSpec(
        "unparsed",
        "score",
        "answer not extracted",
        "The card's scorer reports that it could not extract an answer from the reply.",
    ),
    FlagSpec(
        "judge_failed",
        "judge",
        "no judge reply",
        "The judge gave no reply for the sample: the request failed, or the harness could not "
        "build the judge prompt or read the reply's fields. The judgement is asked again when "
        "the run is resumed.",
    ),
    FlagSpec(
        "judge_unreadable",
        "judge",
        "judge reply without a score",
        "The judge replied and no score could be read from the reply. The reply is kept "
        "without a score and the judge is not asked again.",
    ),
    FlagSpec(
        "judge_out_of_range",
        "judge",
        "judge score not allowed",
        "The score read from the judge's reply is not one of the values the rubric allows. "
        "The reply is kept without a score and the judge is not asked again.",
    ),
    FlagSpec(
        "judge_cut",
        "judge",
        "judge reply cut short",
        "The judge's reply did not end normally, so it may be incomplete.",
    ),
)
#: Every flag kind, in the order of the design's table.
FLAG_KINDS: dict[str, FlagSpec] = {spec.kind: spec for spec in _FLAG_SPECS}
#: The phase of each flag kind.
FLAG_PHASE: dict[str, FlagPhase] = {spec.kind: spec.phase for spec in _FLAG_SPECS}

#: What is not detected. The documents repeat this list.
NOT_DETECTED: tuple[str, ...] = (
    "a loop with a counter in it",
    "a loop that the model leaves again before the reply ends",
    "reasoning written in any form other than <think> tags",
    "nonsense written in valid Unicode",
)


@dataclass(frozen=True, slots=True)
class RuleSpec:
    """One stop rule: where it can fire, what it looks for, what Resume does."""

    rule: StopRule
    phases: tuple[HaltPhase, ...]
    scopes: tuple[StopScope, ...]
    #: A few words for a heading.
    label: str
    #: When the rule fires, with its thresholds.
    sentence: str
    after_resume: AfterResume
    #: What Resume can and cannot recover after this rule stopped the run.
    recovery: str


_COUNTS_AGAIN = "This check then counts again from zero."
_NOT_AGAIN = "This check is not applied to the card again in this run."

_RULE_SPECS: tuple[RuleSpec, ...] = (
    RuleSpec(
        "generation_errors",
        ("generation",),
        ("arm", "run"),
        "generations are failing",
        f"{GENERATION_ERRORS_STREAK} generations in a row on one arm ended in an error before "
        f"a reply was complete, or at least half of the last {SHARE_WINDOW} generations of the "
        f"run did (looked at once {SHARE_WINDOW_FROM} have ended). On a card that runs through "
        "Inspect, one generation that does not complete stops the run, because Inspect cannot "
        "go on past a sample without a reply.",
        "counts_start_again",
        "Nothing that was generated is lost. Resume tries every sample that has no completed "
        f"reply again, with the keys the run holds at that time. {_COUNTS_AGAIN}",
    ),
    RuleSpec(
        "entropy_degraded",
        ("generation",),
        ("arm", "run"),
        "the entropy server is degraded",
        "On an arm that draws from the entropy server (a quantum arm or a same-route control), "
        f"{ENTROPY_DEGRADED_STREAK} completed replies in a row were tainted for an engine "
        "fallback or a degraded entropy server or were set aside for their fallback tokens, "
        f"or {ENTROPY_PROBE_STREAK} samples in a row started while "
        "the engine's entropy check already reported the source degraded or could not be "
        f"reached, or at least {_pct(ENTROPY_SHARE_FRACTION)} of the arm's last {SHARE_WINDOW} "
        f"completed replies were tainted or set aside that way (looked at once the arm has "
        f"{SHARE_WINDOW}; a reply that was set aside and the reply generated in its place "
        "each count as one). "
        "A run that has such an arm is also stopped when, while it is generating, the "
        "engine's entropy check, which the harness asks every "
        f"{WATCH_INTERVAL_S} seconds, has reported the source degraded for "
        f"{ENTROPY_WATCH_S} seconds without a break.",
        "counts_start_again",
        "The tainted samples are complete. They stay in the run, they are excluded from the "
        "analysis under the registered rule, and Resume does not generate them again. A reply "
        "that was set aside stays in the run's files and is in no analysis; a sample that has "
        "no reply in its place yet is generated by Resume, which goes on with the samples "
        f"that are left. {_COUNTS_AGAIN}",
    ),
    RuleSpec(
        "tier0_failed",
        ("generation",),
        ("arm",),
        "token records are missing",
        f"{TIER0_FAILED_STREAK} samples in a row on one arm have no usable token records: "
        "each was tainted for its token records or flagged for a missing token log.",
        "counts_start_again",
        "Those samples are complete and Resume does not generate them again. A sample tainted "
        "for its token records is excluded from the analysis under the registered rule. A "
        "sample flagged for a missing token log keeps its reply, score and judgement and has "
        f"no token records. Resume goes on with the samples that are left. {_COUNTS_AGAIN}",
    ),
    RuleSpec(
        "scorer_errors",
        ("generation",),
        ("card",),
        "the scorer is failing",
        f"The scorer of one card failed on {SCORER_ERRORS_STREAK} samples in a row.",
        "counts_start_again",
        "The samples whose scorer failed are complete and have no score. The harness does not "
        "score a stored reply again, so Resume cannot recover them. Resume goes on with the "
        f"samples that are left. {_COUNTS_AGAIN}",
    ),
    RuleSpec(
        "empty_outputs",
        ("generation",),
        ("card",),
        "replies are empty",
        f"{EMPTY_OUTPUTS_STREAK} replies in a row on one card, in the order they were stored, "
        f"were empty, they came from at least {EMPTY_OUTPUTS_MIN_PROMPTS} prompts, and at "
        f"least {EMPTY_OUTPUTS_MIN_ARMS} arms each gave at least {EMPTY_OUTPUTS_MIN_PER_ARM} "
        "of them. A reply that has reasoning text and ended at the token limit is not counted.",
        "spent_for_the_card",
        "An empty reply is a complete sample: it stays in the run and in the analysis and "
        f"Resume does not generate it again. Resume goes on with the samples that are left. "
        f"{_NOT_AGAIN}",
    ),
    RuleSpec(
        "nothing_parsed",
        ("generation",),
        ("card",),
        "no answer can be extracted",
        "On a card without an LLM judge, none of the card's scored samples so far gave an "
        f"answer the card's scorer could extract, and there are at least {NOTHING_PARSED_FIRST} "
        f"of them from at least {NOTHING_PARSED_MIN_PROMPTS} prompts; or the card's queue ended "
        f"with {NOTHING_PARSED_QUEUE_END_MIN} to {NOTHING_PARSED_FIRST - 1} scored samples and "
        "none of them did. The first sample that gives an answer ends this check for the card.",
        "spent_for_the_card",
        "Those samples are complete: they stay in the run as they are, and Resume neither "
        f"generates nor scores them again. Resume goes on with the samples that are left. "
        f"{_NOT_AGAIN}",
    ),
    RuleSpec(
        "unfinished",
        ("generation", "judge"),
        ("phase",),
        "samples are missing",
        "Generation reached the end of its queue and some arm and card pair has no completed "
        f"sample, or more than {_pct(UNFINISHED_MAX_SHARE)} of its planned samples, and at "
        f"least {UNFINISHED_MIN_MISSING}, have no completed reply. The same is checked at the "
        "end of judging for judgements without a reply from the judge.",
        "once_per_phase",
        "Resume tries every sample that has no completed reply, and every judgement that has "
        "no reply, again. This check stops a run once for generation and once for judging: "
        "if samples are still missing when that part ends again, the run goes on without them.",
    ),
    RuleSpec(
        "judge_rejected",
        ("preflight", "judge"),
        ("run",),
        "the judge refuses requests",
        "The judge answered a request with HTTP status 401, 403 or 404. When the run holds a "
        "judge key and one of its evals is scored by the study's judge, one small request with "
        "the study's judge settings is also made before the first generation, and there a "
        "status of 400 counts as well.",
        "checked_again",
        "Nothing that was generated or judged is lost. Supply a judge key that works and "
        "Resume: every judgement that has no reply is asked again. The judge model and its "
        "settings are frozen in the study, so Resume cannot fix a model or a setting the "
        "provider refuses. This check is made again after Resume.",
    ),
    RuleSpec(
        "judge_unusable",
        ("judge",),
        ("run",),
        "the judge is not answering",
        f"{JUDGE_UNUSABLE_STREAK} judge calls in a row got no reply, or at least half of the "
        f"last {SHARE_WINDOW} judge calls did (looked at once {SHARE_WINDOW_FROM} have ended).",
        "counts_start_again",
        "Judgements that got a reply are kept. Resume asks every judgement that has no reply "
        f"again. {_COUNTS_AGAIN}",
    ),
    RuleSpec(
        "nothing_judged",
        ("judge",),
        ("card",),
        "no judge reply can be read",
        f"No score could be read from any of the first {NOTHING_JUDGED_FIRST} judge replies "
        "for one card.",
        "spent_for_the_card",
        "A reply that was received is final: those replies are kept without a score and the "
        "judge is not asked again for them. Resume goes on with the judgements that are left. "
        f"{_NOT_AGAIN}",
    ),
    RuleSpec(
        "judge_phase_error",
        ("judge",),
        ("run",),
        "the judge phase failed",
        "The judge phase ended on an error the harness did not expect.",
        "always_stops",
        "Every row already written is kept. Resume starts the judge phase again and asks "
        "every judgement that has no reply. If the same error comes back the run stops again: "
        "this check is never switched off.",
    ),
    RuleSpec(
        "generation_error",
        ("generation",),
        ("run",),
        "generation failed on an error",
        "A sample ended on an error the harness did not expect (a full disk, a task module "
        "that raised on one item) while replies were being generated.",
        "always_stops",
        "Every reply already stored is kept, and the replies that were being generated "
        "finished first. Resume tries every sample that has no completed reply again. If the "
        "same error comes back the run stops again: this check is never switched off.",
    ),
    RuleSpec(
        "engine_unreachable",
        ("generation",),
        ("run",),
        "the engine does not answer",
        f"While the run was generating, the engine's health route gave no answer, or an "
        f"error, for {ENGINE_UNREACHABLE_S} seconds without a break. The harness asks every "
        f"{WATCH_INTERVAL_S} seconds.",
        "checked_again",
        "Nothing that was generated is lost. A reply that was being generated when the engine "
        "went away ends as a failed generation, and Resume tries every sample that has no "
        "completed reply again. This check is made again after Resume.",
    ),
    RuleSpec(
        "no_progress",
        ("generation",),
        ("run",),
        "no reply is making progress",
        f"Replies were being generated and none of them received a token for {NO_PROGRESS_S} "
        f"seconds, not counting up to {QUEUE_ALLOWANCE_S} seconds of that silence in which "
        "requests waited in the engine's queue because people's requests go first.",
        "checked_again",
        "Nothing that was generated is lost. A reply that stays silent ends as a failed "
        "generation when the engine closes it or the harness gives it up, and Resume tries "
        "every sample that has no completed reply again. This check is made again after "
        "Resume.",
    ),
    RuleSpec(
        "disk_low",
        ("generation", "judge"),
        ("run",),
        "the data disk is nearly full",
        f"The disk that holds the data folder has less than {DISK_MIN_FREE_GIB} GiB free.",
        "checked_again",
        "Nothing is removed, by the check or by Resume. Free space on the disk outside the "
        "harness, never by deleting a run, then Resume: it goes on with the samples and "
        "judgements that are left. This check is made again after Resume, so a run on a disk "
        "that is still nearly full stops again.",
    ),
)
#: Every stop rule, in the order of the design's table.
STOP_RULES: dict[str, RuleSpec] = {spec.rule: spec for spec in _RULE_SPECS}
#: Rules that stop a card once and are then not applied to it again in the run.
ONE_SHOT_CARD_RULES: frozenset[str] = frozenset(
    spec.rule for spec in _RULE_SPECS if spec.after_resume == "spent_for_the_card"
)

#: What a halt says it saw, by rule and clause, filled with the real scope and counts.
_SAW: dict[tuple[str, str], str] = {
    ("generation_errors", "arm"): (
        "{in_a_row} generations in a row on arm {scope_id} ended in an error before a reply "
        "was complete."
    ),
    ("generation_errors", "run"): (
        "{failed} of the last {of_last} generations of the run ended in an error before a "
        "reply was complete."
    ),
    ("generation_errors", "inspect"): (
        "A generation on arm {scope_id} for a card that runs through Inspect did not complete. "
        "Inspect cannot go on past a sample without a reply."
    ),
    ("entropy_degraded", "tainted"): (
        "{in_a_row} completed replies in a row on arm {scope_id}, which draws from the "
        "entropy server, were tainted for an engine fallback or a degraded entropy server or "
        "were set aside for their fallback tokens."
    ),
    ("entropy_degraded", "probe"): (
        "{in_a_row} samples in a row on arm {scope_id}, which draws from the entropy server, "
        "started while the engine's entropy check reported the entropy server degraded or "
        "could not be reached."
    ),
    ("entropy_degraded", "share"): (
        "{tainted} of the last {of_last} completed replies on arm {scope_id}, which draws from "
        "the entropy server, were tainted for an engine fallback or a degraded entropy server "
        "or were set aside for their fallback tokens."
    ),
    ("entropy_degraded", "watch"): (
        "The engine's entropy check reported the entropy server degraded for {seconds} seconds "
        "without a break while the run was generating."
    ),
    ("tier0_failed", "arm"): (
        "{in_a_row} samples in a row on arm {scope_id} have no usable token records."
    ),
    ("scorer_errors", "card"): (
        "The scorer of card {scope_id} failed on {in_a_row} samples in a row."
    ),
    ("empty_outputs", "card"): (
        "The last {in_a_row} replies stored for card {scope_id} were all empty. They came "
        "from {prompts} prompts, and {arms} arms each gave at least {per_arm} of them."
    ),
    ("nothing_parsed", "first"): (
        "None of the first {scored} scored samples of card {scope_id} gave an answer the "
        "card's scorer could extract. They cover {prompts} prompts."
    ),
    ("nothing_parsed", "queue_end"): (
        "Card {scope_id} came to the end of its queue with {scored} scored samples and none "
        "of them gave an answer the card's scorer could extract."
    ),
    ("unfinished", "generation"): (
        "Generation reached the end of its queue with {missing} of {planned} planned samples "
        "without a completed reply, in {cells} arm and card pairs."
    ),
    ("unfinished", "judge"): (
        "Judging reached the end of its queue with {missing} of {planned} judgements without "
        "a reply from the judge, in {cells} arm and card pairs."
    ),
    ("judge_rejected", "preflight"): (
        "The judge answered the request made before the first generation with HTTP status "
        "{status}: it did not accept the key, the model or the settings."
    ),
    ("judge_rejected", "judge"): (
        "The judge answered a request with HTTP status {status}: it did not accept the key, "
        "the model or the address."
    ),
    ("judge_unusable", "streak"): "{in_a_row} judge calls in a row got no reply.",
    ("judge_unusable", "share"): "{failed} of the last {of_last} judge calls got no reply.",
    ("nothing_judged", "card"): (
        "No score could be read from any of the first {replies} judge replies for card {scope_id}."
    ),
    ("judge_phase_error", "run"): "The judge phase ended on an error the harness did not expect.",
    ("engine_unreachable", "run"): (
        "The engine's health route gave no answer, or an error, for {seconds} seconds without "
        "a break while the run was generating."
    ),
    ("no_progress", "silent"): (
        "{streams} replies were being generated and none of them received a token for "
        "{seconds} seconds. No request waited in the engine's queue meanwhile."
    ),
    ("no_progress", "queued"): (
        "{streams} replies were being generated and none of them received a token for "
        "{seconds} seconds. Requests waited in the engine's queue for {queued} seconds of "
        "that silence, of which the check does not count {allowed}."
    ),
    ("generation_error", "run"): (
        "A sample ended on an error the harness did not expect while replies were being generated."
    ),
    ("disk_low", "run"): (
        "The disk that holds the data folder had {free_gib} GiB free, less than the "
        "{min_free_gib} GiB a run needs to go on."
    ),
}
