"""The detectors of the result checks: what a reply, its token records and a judge reply show.

Part of the package :mod:`qr_llm_evals.cards.result_checks`, which passes every name on.
"""

import json
import math
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, get_args

from .catalogue import (
    FALLBACK_RULE_FROM_VERSION,
    FALLBACK_SHARE_PERCENT,
    FLAG_PHASE,
    GARBLED_MIN_CHARS,
    GARBLED_MIN_LENGTH,
    GARBLED_MIN_SHARE,
    JUDGE_ALLOWED_VALUES,
    JUDGE_REJECTED_PREFLIGHT_STATUSES,
    JUDGE_REJECTED_STATUSES,
    NORMAL_JUDGE_STOP_REASONS,
    PARSE_STATUS_CARDS,
    REPETITION_MAX_UNIT,
    REPETITION_MIN_CHARS,
    REPETITION_MIN_COPIES,
    REPLY_ATTEMPTS,
    UNFINISHED_MAX_SHARE,
    UNFINISHED_MIN_MISSING,
    FlagKind,
    FlagPhase,
    JudgeStatus,
)

# ── generation-phase detectors ────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Finding:
    """What a detector found: the kind, harness-written detail and a count where one applies."""

    kind: FlagKind
    #: Lengths, counts, a stop reason, a status, a class name. Never reply text or a key.
    detail: str = ""
    count: int | None = None

    @property
    def phase(self) -> FlagPhase:
        return FLAG_PHASE[self.kind]


_THINK_OPEN = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)


def _invisible(ch: str) -> bool:
    """Whitespace, a control character or a format character (zero-width space, BOM)."""
    category = unicodedata.category(ch)
    return category[0] == "Z" or category in ("Cc", "Cf")


def _first_visible(text: str) -> int:
    for index, ch in enumerate(text):
        if not _invisible(ch):
            return index
    return len(text)


def empty_output(text: str) -> Finding | None:
    """No visible text once one leading reasoning block is removed.

    The block is ``<think>`` to ``</think>``, or to the end of the reply when
    it is never closed (a reply cut inside its reasoning); the tags are matched
    without regard to case.
    """
    rest = text[_first_visible(text) :]
    if _THINK_OPEN.match(rest):
        close = _THINK_CLOSE.search(rest)
        rest = "" if close is None else rest[close.end() :]
    if all(_invisible(ch) for ch in rest):
        return Finding("empty_output", f"a reply of {len(text)} characters with no visible text")
    return None


def truncated(finish_reason: str | None) -> Finding | None:
    """The generation ended at the token limit."""
    if finish_reason == "length":
        return Finding("truncated", "finish reason length")
    return None


def _periodic_suffix(text: str, period: int) -> int:
    """Length of the longest suffix of ``text`` in which every character equals the one ``period`` before it."""
    index = len(text) - 1
    while index - period >= 0 and text[index] == text[index - period]:
        index -= 1
    return len(text) - 1 - index + period


def repetition(text: str) -> Finding | None:
    """The reply, without trailing whitespace, ends in a loop.

    A loop is a unit of 1 to ``REPETITION_MAX_UNIT`` characters repeated in a
    row at least ``REPETITION_MIN_COPIES`` times and covering at least
    ``REPETITION_MIN_CHARS`` characters; a last copy cut short counts as a copy.
    The shortest such unit is reported.
    """
    body = text.rstrip()
    size = len(body)
    for period in range(1, REPETITION_MAX_UNIT + 1):
        # The shortest suffix that holds enough copies and enough characters.
        need = max(REPETITION_MIN_CHARS, (REPETITION_MIN_COPIES - 1) * period + 1)
        if size < need:
            break  # a longer unit needs at least as much
        # One slice comparison decides the unit; the exact extent is measured only on a hit.
        if body[size - need + period :] != body[size - need : size - period]:
            continue
        covered = _periodic_suffix(body, period)
        copies = math.ceil(covered / period)
        unit = "1 character" if period == 1 else f"{period} characters"
        return Finding(
            "repetition",
            f"a unit of {unit} repeated {copies} times over the last {covered} of {size} "
            "characters",
            copies,
        )
    return None


def _damaged(ch: str) -> bool:
    if ch == "�":
        return True
    return unicodedata.category(ch) == "Cc" and ch not in "\t\n\r"


def garbled(text: str) -> Finding | None:
    """A share of the reply is U+FFFD or control characters other than tab, newline, carriage return."""
    size = len(text)
    if size < GARBLED_MIN_LENGTH:
        return None
    damaged = sum(1 for ch in text if _damaged(ch))
    if damaged >= GARBLED_MIN_CHARS and damaged >= GARBLED_MIN_SHARE * size:
        return Finding(
            "garbled",
            f"{damaged} of {size} characters are replacement or control characters",
            damaged,
        )
    return None


def reasoning_in_output(text: str) -> Finding | None:
    """The visible text starts with ``<think>``, or has ``</think>`` with no ``<think>`` before it."""
    if _THINK_OPEN.match(text, _first_visible(text)):
        return Finding("reasoning_in_output", "the reply starts with a <think> tag")
    close = _THINK_CLOSE.search(text)
    if close is not None and _THINK_OPEN.search(text, 0, close.start()) is None:
        return Finding("reasoning_in_output", "a </think> tag with no <think> tag before it")
    return None


def generation_findings(text: str, finish_reason: str | None) -> tuple[Finding, ...]:
    """Every generation-phase flag of one completed reply, in the catalogue's order."""
    found = (
        empty_output(text),
        truncated(finish_reason),
        repetition(text),
        garbled(text),
        reasoning_in_output(text),
    )
    return tuple(finding for finding in found if finding is not None)


# ── Tier 0 ────────────────────────────────────────────────────────────────────


def u_in_bracket(u: float, cdf_lo: float, cdf_hi: float) -> bool:
    """True when the draw lies in the closed bracket of the sampled token.

    The engine picks the token whose bracket holds ``u`` and logs all three
    numbers unrounded, so a healthy token always passes. A value that is not a
    number fails.
    """
    return cdf_lo <= u <= cdf_hi


def count_u_outside(
    tokens: Iterable[tuple[float | None, float | None, float | None]],
) -> int:
    """How many ``(u, cdf_lo, cdf_hi)`` triples have the draw outside the bracket.

    A token that lacks any of the three numbers cannot be tested and is not counted.
    """
    outside = 0
    for u, cdf_lo, cdf_hi in tokens:
        if u is None or cdf_lo is None or cdf_hi is None:
            continue
        if not u_in_bracket(u, cdf_lo, cdf_hi):
            outside += 1
    return outside


def u_outside_bracket(
    tokens: Iterable[tuple[float | None, float | None, float | None]],
) -> Finding | None:
    """The ``u_outside_bracket`` flag of one sample's tokens, or nothing."""
    outside = count_u_outside(tokens)
    if outside == 0:
        return None
    return Finding(
        "u_outside_bracket", f"{outside} tokens have a draw outside their bracket", outside
    )


# ── where a sample's tokens were drawn from ───────────────────────────────────

#: What the entropy server names a draw that no card served: its pseudo-random
#: controls (``cards/arm_roles.SAME_ROUTE_CONTROLS``; a test holds the two equal).
NOT_A_CARD: frozenset[str] = frozenset({"prng_uniform", "prng_resample", "prng_markov"})


@dataclass(frozen=True, slots=True)
class EntropyTally:
    """Where the tokens of one sample were drawn from, as the engine's own token rows say."""

    #: Token rows that carry the engine's fallback mark.
    tokens: int
    #: Of them, rows the engine drew from its fallback source.
    fallback: int
    #: Of the others, on a quantum arm: rows that name no card, or carry a keying.
    off_card: int

    @property
    def off_source(self) -> int:
        """Tokens that were not drawn from the arm's entropy source."""
        return self.fallback + self.off_card

    @property
    def share(self) -> float:
        """``off_source`` as a share of the sample's token rows."""
        return self.off_source / self.tokens if self.tokens else 0.0

    @property
    def over_share(self) -> bool:
        """More than ``FALLBACK_SHARE_PERCENT`` percent of the tokens are off the source.

        Compared in whole numbers, so that a reply at exactly the threshold is
        on the same side of it on every machine.
        """
        return self.off_source * 100 > FALLBACK_SHARE_PERCENT * self.tokens

    @property
    def detail(self) -> str:
        """The taint's detail: counts only, in the harness's own words."""
        parts: list[str] = []
        if self.fallback:
            parts.append(
                f"{self.fallback} of {self.tokens} token records say the engine drew from "
                "its fallback source"
            )
        if self.off_card:
            parts.append(
                f"{self.off_card} of {self.tokens} token records of this quantum arm name no "
                "card of the entropy server, or a keyed draw"
            )
        return "; ".join(parts)


def served_by_card(device: str | None, keying: str | None) -> bool:
    """Whether a token row says that a card of the entropy server served the draw.

    It names a serving source that is none of the server's pseudo-random
    controls, and it carries no keying: only a control keys its bytes.
    """
    return device is not None and device not in NOT_A_CARD and keying is None


def entropy_tally(
    tokens: Iterable[tuple[bool | None, str | None, str | None]], *, quantum: bool
) -> EntropyTally | None:
    """Count a sample's tokens by where they were drawn from.

    ``tokens`` gives ``(is_fallback, entropy_device, keying)`` of each token
    row. ``quantum`` says that the arm draws from a card, so every token that
    is not a fallback must name one. ``None`` when no row carries the fallback
    mark: such records were built from the API's log-probabilities and say
    nothing about the source.
    """
    marked = fallback = off_card = 0
    for is_fallback, device, keying in tokens:
        if is_fallback is None:
            continue
        marked += 1
        if is_fallback:
            fallback += 1
        elif quantum and not served_by_card(device, keying):
            off_card += 1
    if marked == 0:
        return None
    return EntropyTally(tokens=marked, fallback=fallback, off_card=off_card)


#: What the fallback rule makes of a completed reply.
#:
#: * ``clean``: every token was drawn from the arm's source.
#: * ``kept``: some were not, and no more than the threshold. The reply is analysed
#:   and is never labelled quantum.
#: * ``set_aside``: more than the threshold. The reply is kept on disk, is in no
#:   analysis, and the sample is generated again on its arm.
#: * ``excluded``: more than the threshold on the last reply the sample may get. It
#:   is the sample's reply and carries the ``engine_fallback`` taint.
FallbackVerdict = Literal["clean", "kept", "set_aside", "excluded"]


def fallback_rule_applies(checks_version: int | None, *, registered: bool = True) -> bool:
    """Whether a run that started under ``checks_version`` goes by the fallback rule.

    ``registered`` is whether the study's pre-registration states the rule: a
    study with a ``design`` or a ``conditioning`` block. A study without
    either is from before the rule, and its document says that any fallback
    taints the sample.
    """
    return (
        registered and checks_version is not None and checks_version >= FALLBACK_RULE_FROM_VERSION
    )


def fallback_verdict(tally: EntropyTally, attempt: int) -> FallbackVerdict:
    """The fallback rule for one completed reply; ``attempt`` counts the sample's replies from 1.

    It is given the counts of the reply's own token rows and nothing else: not
    the text, not a score, not the arm.
    """
    if tally.off_source == 0:
        return "clean"
    if not tally.over_share:
        return "kept"
    return "set_aside" if attempt < REPLY_ATTEMPTS else "excluded"


# ── score ─────────────────────────────────────────────────────────────────────

_STATUS_WORD = re.compile(r"[a-z_]{1,40}")


def unparsed(card_id: str, score_row: Mapping[str, Any]) -> Finding | None:
    """The card reports a failed extraction in its score row.

    Three signals are read: on a card of :data:`PARSE_STATUS_CARDS` a
    ``parse_status`` that is present and not ``parsed``; on any card an
    ``answer_valid`` equal to 0, or a ``verifier_status`` that starts with
    ``unavailable``.
    """
    if card_id in PARSE_STATUS_CARDS and "parse_status" in score_row:
        status = score_row["parse_status"]
        if status != "parsed":
            # The card's own word is kept only when it is a plain status word.
            word = status if isinstance(status, str) and _STATUS_WORD.fullmatch(status) else "other"
            return Finding("unparsed", f"parse_status {word}")
    valid = score_row.get("answer_valid")
    if isinstance(valid, int | float) and not isinstance(valid, bool) and valid == 0:
        return Finding("unparsed", "answer_valid 0")
    if verifier_unavailable(score_row):
        # What follows the word is the verifier's own error text and is left out.
        return Finding("unparsed", "verifier_status unavailable")
    return None


def verifier_unavailable(score_row: Mapping[str, Any]) -> bool:
    """The eval's verifier gave no verdict on this reply, so the row holds no score."""
    verifier = score_row.get("verifier_status")
    return isinstance(verifier, str) and verifier.startswith("unavailable")


def non_finite_fields(score_row: Mapping[str, Any]) -> tuple[str, ...]:
    """Keys of a score row whose value is NaN or an infinity and so cannot be stored."""

    def bad(value: Any) -> bool:
        if isinstance(value, float):
            return not math.isfinite(value)
        if isinstance(value, Mapping):
            return any(bad(v) for v in value.values())
        if isinstance(value, list | tuple):
            return any(bad(v) for v in value)
        return False

    return tuple(str(key) for key, value in score_row.items() if bad(value))


# ── the judge reader ──────────────────────────────────────────────────────────

_EMPHASIS = re.compile(r"[*_`]")
_SCORE_LINE = re.compile(
    r"score\s*[:=]\s*([-+]?\d+(?:\.\d+)?)"  # SCORE: n or SCORE = n
    r"(?:\.|\s*\([^()]*\))?",  # one trailing full stop or one parenthesised remark
    re.IGNORECASE,
)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        number = float(value)
    except OverflowError:  # a whole number too large for a float
        return None
    return number if math.isfinite(number) else None


def _first_json_score(text: str) -> float | None:
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start >= 0:
        try:
            value, _ = decoder.raw_decode(text, start)
        except (ValueError, RecursionError):  # not JSON, or nested too deep to decode
            value = None
        if isinstance(value, dict):
            score = _number(value.get("score"))
            if score is not None:
                return score
        start = text.find("{", start + 1)
    return None


def parse_score(text: str) -> float | None:
    """Read the score from a judge's reply, or nothing.

    1. The last line that is ``SCORE: n`` or ``SCORE = n`` once markdown
       emphasis, backticks, surrounding whitespace and one trailing full stop or
       parenthesised remark are removed.
    2. Otherwise the first JSON object anywhere in the reply, fenced or not,
       that has a numeric ``score``.
    3. Nothing else is read. In particular a number elsewhere in the reply is
       never taken for the score.

    A score that is not a finite number (a whole number of hundreds of digits)
    is not a score: the reply is then read as having none. This function never
    raises, whatever the reply holds.
    """
    try:
        for line in reversed(text.splitlines()):
            match = _SCORE_LINE.fullmatch(_EMPHASIS.sub("", line).strip())
            if match:
                number = float(match.group(1))
                return number if math.isfinite(number) else None
        return _first_json_score(text)
    except Exception:  # noqa: BLE001 - a reply that was received must always get a reading
        return None


def allowed_judge_values(card_id: str) -> frozenset[float] | None:
    """The values the card's rubric allows, or None when the catalogue lists none for it."""
    return JUDGE_ALLOWED_VALUES.get(card_id)


@dataclass(frozen=True, slots=True)
class JudgeReading:
    """What was read from one judge reply."""

    #: The score to store: the value read when the rubric allows it, else nothing.
    score: float | None
    #: ``ok``, or the reason there is no score: ``unreadable`` or ``out_of_range``.
    status: Literal["ok", "unreadable", "out_of_range"]
    #: The number the reader found, kept for the flag's detail when it is not allowed.
    read: float | None = None


def read_judge_score(card_id: str, text: str) -> JudgeReading:
    """Read a reply with :func:`parse_score`, then test the value against the card's rubric.

    Never raises: a reply nothing can be read from is ``unreadable``.
    """
    value = parse_score(text)
    if value is None or not math.isfinite(value):
        return JudgeReading(None, "unreadable")
    allowed = allowed_judge_values(card_id)
    if allowed is not None and value not in allowed:
        return JudgeReading(None, "out_of_range", value)
    return JudgeReading(value, "ok", value)


def judge_cut(stop_reason: str | None) -> Finding | None:
    """The judge's stop reason is known and is not a normal end."""
    if stop_reason is None or stop_reason in NORMAL_JUDGE_STOP_REASONS:
        return None
    word = stop_reason if _STATUS_WORD.fullmatch(stop_reason) else "other"
    return Finding("judge_cut", f"stop reason {word}")


def judge_rejects(http_status: int | None, *, preflight: bool = False) -> bool:
    """True when a judge's HTTP status means the key, the model or the settings were refused."""
    statuses = JUDGE_REJECTED_PREFLIGHT_STATUSES if preflight else JUDGE_REJECTED_STATUSES
    return http_status in statuses


def stored_judge_status(row: Mapping[str, Any]) -> str:
    """The status of a stored judge row, also for rows written before rows had one.

    A row without a status is ``ok`` when it has a score and ``failed`` when it
    has none: such a row is asked again on resume, as it always was.
    """
    status = row.get("status")
    if isinstance(status, str) and status in get_args(JudgeStatus):
        return status
    return "ok" if row.get("score") is not None else "failed"


# ── unfinished ────────────────────────────────────────────────────────────────


def cell_unfinished(planned: int, completed: int) -> bool:
    """True when an arm and card pair is short of its planned samples.

    Short means no completed sample at all, or more than
    ``UNFINISHED_MAX_SHARE`` of the planned samples missing and at least
    ``UNFINISHED_MIN_MISSING`` of them. A pair with nothing planned is never short.
    """
    if planned <= 0:
        return False
    missing = planned - completed
    if missing <= 0:
        return False
    if completed <= 0:
        return True
    return missing >= UNFINISHED_MIN_MISSING and missing > UNFINISHED_MAX_SHARE * planned
