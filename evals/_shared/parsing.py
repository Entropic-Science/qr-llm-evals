"""The one reader of model replies, used by every task module of the registry.

A model asked for "Yes or No only" writes ``Yes``, ``**Yes**``, ``"Yes."``,
``Answer: Yes`` or a sentence that ends in one of them. Each eval used to read
its replies with a pattern of its own, and the patterns disagreed about which
of those forms count. This module is the single place that decides, so a form
is read the same way in every eval and in every arm.

Three rules hold for every function here (``docs/add-an-eval.md``, "Reading a
reply"):

* **A reply that cannot be read gives no value.** A reader returns ``None``;
  it never returns a default, and a scorer never turns ``None`` into 0.
* **A reply that was cut at the token limit gives no value for what its
  missing part would have held.** :func:`status` names such a reply
  ``truncated``. A reader that looks at the end of a reply must not be trusted
  on a cut reply, because the end it sees is the middle of the reply.
* **Nothing here knows the arm.** The functions take text and return values.

Load it from a task module with ``runner.tasks.shared_module("parsing")``.
Standard library only; importing it has no side effect.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

#: The three values of a score row's ``parse_status``.
PARSED = "parsed"
UNPARSEABLE = "unparseable"
TRUNCATED = "truncated"
#: The finish reason of a reply that reached its token limit.
CUT_REASON = "length"

# A reasoning block the model wrote before its answer. Only a closed block is
# removed: a reply that ends inside its reasoning has no answer to read.
_REASONING = re.compile(r"^\s*<(think|thinking|reasoning)>.*?</\1>\s*", re.DOTALL | re.IGNORECASE)
_OPEN_REASONING = re.compile(r"^\s*<(?:think|thinking|reasoning)>", re.IGNORECASE)
# What a model puts around an answer without changing it.
_WRAP = "*_`\"'“”‘’«»()[]{}<> \t\r\n"
_WRAP_AND_STOPS = _WRAP + ".,;:!?"
# LaTeX that only wraps an answer: \boxed{B}, \text{ANSWER: 62}, \mathbf{7}.
_LATEX_WRAPPER = re.compile(r"\\(?:boxed|text|textbf|textit|textrm|mathrm|mathbf|mathit)\s*\{")
_MATH_DELIMITER = re.compile(r"\\[\[\]()]|\$+")
# "Answer:", "Final answer:", "The answer is", "My choice: " and the like, with the markup a
# model puts around the label on either side of its separator ("**Answer:** B").
_LEAD_IN = re.compile(
    r"^(?:(?:the|my)\s+)?(?:final\s+|correct\s+)?"
    r"(?:answer|choice|response|reply|rating|guess|pick|selection|prediction|claim|verdict"
    r"|output|result|value|number)\b"
    r"[*_`]*\s*(?:is|would\s+be|will\s+be|=|:|-|–|—)?\s*:?\s*(?:[*_`]+\s*)?",
    re.IGNORECASE,
)
_STATED = re.compile(
    r"\b(?:answer|choice|response|rating|guess|pick|selection|prediction|verdict"
    r"|output|result|value|number)\b"
    r"[*_`]*\s*(?:is|would\s+be|will\s+be|=|:)\s*:?\s*(?:[*_`]+\s*)?",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_MINUS_SIGNS = str.maketrans({"−": "-", "–": "-", "—": "-", "﹣": "-", "－": "-"})
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
# What opens a line without being part of it: a heading, a quote, a bullet. A
# hyphen before a digit is a minus sign and stays.
_LINE_MARKUP = re.compile(r"^(?:[#>•\s]|-(?!\d))+")
# The two one-letter options that are also English words.
_WORD_LETTERS = frozenset({"a", "i"})


# ── the reply as a whole ─────────────────────────────────────────────────────


def cut(sample: Mapping[str, Any]) -> bool:
    """Whether the reply of ``sample`` reached its token limit."""
    return sample.get("finish_reason") == CUT_REASON


def status(read: bool, sample: Mapping[str, Any], *, at_end: bool = False) -> str:
    """The ``parse_status`` of a reply.

    ``read`` says whether the value was found. ``at_end`` is set by an eval
    whose answer stands at the end of the reply (an ``ANSWER:`` line after the
    reasoning, revised scores after a critique): there a cut reply is
    ``truncated`` whatever was found in it, and the scorer stores no value.
    Where the answer stands at the start, a cut reply that holds it is
    ``parsed``.
    """
    if cut(sample) and (at_end or not read):
        return TRUNCATED
    return PARSED if read else UNPARSEABLE


def prompt_of(row: Mapping[str, Any]) -> str:
    """The prompt a reply, or a stored score row, belongs to; empty when it names none.

    A reply a scorer or a group function receives carries ``prompt_id``. A
    score row read back from a run folder carries only its ``sample_ref``
    (``arm/eval/prompt/repetition[/told]``), and the helpers that summarise
    such rows ask here. This is the one place of the registry that looks at a
    sample ref, and it takes the prompt part and nothing else: the arm the ref
    begins with is not read.
    """
    named = row.get("prompt_id")
    if named:
        return str(named)
    parts = str(row.get("sample_ref") or "").split("/")
    return parts[2] if len(parts) >= 4 else ""


def answer_text(text: str) -> str:
    """The reply without the reasoning block it opens with, trimmed.

    A reply that opens a reasoning block and never closes it is all reasoning:
    the answer text is empty.
    """
    rest = str(text)
    while True:
        match = _REASONING.match(rest)
        if match is None:
            break
        rest = rest[match.end() :]
    if _OPEN_REASONING.match(rest):
        return ""
    return rest.strip()


def unwrap(text: str) -> str:
    """``text`` without the markdown, quotes and LaTeX that only wrap an answer."""
    out = str(text)
    while True:  # wrappers nest: \boxed{\text{ANSWER: 62}}
        match = _LATEX_WRAPPER.search(out)
        if match is None:
            break
        close = _matching_brace(out, match.end() - 1)
        if close is None:
            out = out[: match.start()] + out[match.end() :]
        else:
            out = out[: match.start()] + out[match.end() : close] + out[close + 1 :]
    out = _MATH_DELIMITER.sub(" ", out)
    return out.strip(_WRAP)


def _matching_brace(text: str, opening: int) -> int | None:
    depth = 0
    for index in range(opening, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


def lines(text: str) -> list[str]:
    """The non-empty lines of the answer text, each unwrapped; lines of markup alone are dropped."""
    out = []
    for line in answer_text(text).splitlines():
        cleaned = unwrap(_LINE_MARKUP.sub("", line))
        if cleaned:
            out.append(cleaned)
    return out


def section(text: str, tag: str) -> str | None:
    """The inner text of the last ``<tag>...</tag>`` block; an unclosed last tag is tolerated.

    Read from the reply as written, not from :func:`answer_text`: an eval that
    asks for tagged parts may ask for a ``<think>`` part.
    """
    name = re.escape(tag)
    closed = re.findall(rf"<{name}>(.*?)</{name}>", str(text), re.DOTALL | re.IGNORECASE)
    if closed:
        return str(closed[-1]).strip() or None
    opened = re.search(rf"<{name}>(.*)", str(text), re.DOTALL | re.IGNORECASE)
    if opened is not None:
        return opened.group(1).strip() or None
    return None


def labelled(text: str, label: str) -> str | None:
    """The value of the last line ``Label: value`` of the reply, unwrapped; ``None`` without one."""
    pattern = re.compile(rf"^{re.escape(label)}[*_`\s]*[:=]\s*(.+)$", re.IGNORECASE)
    for line in reversed(lines(text)):
        match = pattern.match(line)
        if match is not None:
            value = unwrap(match.group(1))
            return value or None
    return None


# ── one of a fixed set of answers ────────────────────────────────────────────


def _option_pattern(options: Sequence[str]) -> str:
    return "|".join(re.escape(o) for o in sorted(options, key=len, reverse=True))


def _is_word(found: str, tail: str, *, opens_line: bool) -> bool:
    """Whether a one-letter match is the English word and not the option.

    ``a`` and ``I`` before another word, with no punctuation between, are
    words: "A virus is ...", "the answer is a combination". Inside a sentence
    a capital ``A`` before a word is taken as the option ("the answer is A
    because ..."); at the start of a line it cannot be told from the article
    and is not read.
    """
    if found.casefold() not in _WORD_LETTERS:
        return False
    if re.match(r"[*_`\"'”’]*\s+[A-Za-z]", tail) is None:
        return False
    return opens_line or found.islower() or found == "I"


def _opening(line: str, options: Sequence[str], noise: Sequence[str]) -> str | None:
    """The option a line opens with, or ``None``."""
    rest = _LEAD_IN.sub("", line.strip(_WRAP), count=1).lstrip(_WRAP)
    for word in noise:  # "Text A", "Option B", "Outcome A"
        rest = re.sub(rf"^{re.escape(word)}\s+", "", rest, count=1, flags=re.IGNORECASE)
    match = re.match(rf"({_option_pattern(options)})(?![A-Za-z0-9])", rest, re.IGNORECASE)
    if match is None:
        return None
    found = match.group(1)
    if _is_word(found, rest[match.end() :], opens_line=True):
        return None
    if _names_another(found, rest[match.end() :], options):
        return None
    return _canonical(found, options)


def _names_another(found: str, tail: str, options: Sequence[str]) -> bool:
    """Whether the text after an option goes on to a different option.

    "Heads or tails", "yes and no", "A, B" and "lantern pebble" open with an
    option and name two. Such an opening is not an answer. Joined by a word
    (or, and, versus) the two are always a pair; set side by side they are one
    only when nothing but the end of the sentence follows, so "Yes, no doubt"
    stays a yes.
    """
    pattern = _option_pattern(options)
    close, open_ = r"[\s*_`\"')\]]*", r"[\s*_`\"'(\[]*"
    joined = re.match(
        rf"{close}[,/&|]?\s*(?:or|and|vs\.?|versus)\b{open_}({pattern})(?![A-Za-z0-9])",
        tail,
        re.IGNORECASE,
    )
    listed = re.match(
        rf"{close}[,/&|]?{open_}({pattern})[\s*_`\"')\]]*(?:[.!?;]|$)", tail, re.IGNORECASE
    )
    return any(
        match is not None and match.group(1).casefold() != found.casefold()
        for match in (joined, listed)
    )


def _canonical(found: str, options: Sequence[str]) -> str | None:
    for option in options:
        if option.casefold() == found.casefold():
            return option
    return None


def choice(
    text: str,
    options: Sequence[str],
    *,
    noise: Sequence[str] = ("text", "option", "outcome", "choice", "answer"),
    reply_cut: bool = False,
) -> str | None:
    """The one of ``options`` the reply gives, in the spelling of ``options``; else ``None``.

    Read in this order, and the first that applies decides:

    1. the reply opens with an option (after an answer prefix and markup);
    2. the last statement of the form "answer is X" or "Answer: X";
    3. the last line is an option and nothing else.

    An opening that goes on to a second option ("heads or tails", "A, B")
    names no answer, and the reply is then read by the other two rules.

    A reply that was cut (``reply_cut``) is read by the first rule only: its
    last line is not its end. Matching ignores case.
    """
    body = lines(text)
    if not body:
        return None
    opening = _opening(body[0], options, noise)
    if opening is not None or reply_cut:
        return opening
    flat = " ".join(body)
    pattern = _option_pattern(options)
    prefix = rf"(?:(?:{'|'.join(map(re.escape, noise))})\s+)?" if noise else ""
    stated = [
        match.group(1)
        for match in re.finditer(
            rf"{_STATED.pattern}[*_`\"'“”‘’(\[]*{prefix}({pattern})(?![A-Za-z0-9])",
            flat,
            re.IGNORECASE,
        )
        if not _is_word(match.group(1), flat[match.end() :], opens_line=False)
    ]
    if stated:
        return _canonical(stated[-1], options)
    last = body[-1].strip(_WRAP_AND_STOPS)
    for word in noise:
        last = re.sub(rf"^{re.escape(word)}\s+", "", last, count=1, flags=re.IGNORECASE)
    return _canonical(last, options)


def yes_no(text: str, *, reply_cut: bool = False) -> str | None:
    """``"yes"`` or ``"no"``, read as :func:`choice` reads it."""
    return choice(text, ("yes", "no"), noise=(), reply_cut=reply_cut)


def mentioned(text: str, options: Sequence[str]) -> str | None:
    """The single option that occurs as a word in the reply; ``None`` if none or several do.

    For a prompt that offers two words and asks for one. Used after
    :func:`choice` found no answer at the start or the end.
    """
    words = {w.casefold() for w in re.findall(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", answer_text(text))}
    found = [option for option in options if option.casefold() in words]
    return found[0] if len(found) == 1 else None


# ── numbers ──────────────────────────────────────────────────────────────────


def _numeric_text(text: str) -> str:
    return _THOUSANDS.sub("", str(text).translate(_MINUS_SIGNS))


def numbers(text: str) -> list[float]:
    """Every finite number written in ``text``, in order. A Unicode minus sign is a minus."""
    out = []
    for token in _NUMBER.findall(_numeric_text(text)):
        try:
            value = float(token)
        except ValueError:
            continue
        if math.isfinite(value):
            out.append(value)
    return out


def number(text: str, *, reply_cut: bool = False) -> float | None:
    """The number a reply gives as its answer; ``None`` when it gives none.

    The number the reply opens with, else the number of its last "answer is"
    statement, else the last number of the reply: an answer comes first, or
    last after a lead-in such as "a number between 1 and 100: 47". A cut reply
    is read by the first rule only.
    """
    body = lines(text)
    if not body:
        return None
    first = _numeric_text(_LEAD_IN.sub("", body[0], count=1).lstrip(_WRAP))
    opening = _NUMBER.match(first)
    if opening is not None:
        found = numbers(opening.group(0))
        if found:
            return found[0]
    if reply_cut:
        return None
    flat = _numeric_text(" ".join(body))
    stated = re.findall(rf"{_STATED.pattern}[*_`\"'(\[]*({_NUMBER.pattern})", flat, re.IGNORECASE)
    for token in reversed(stated):
        found = numbers(token)
        if found:
            return found[0]
    found = numbers(flat)
    return found[-1] if found else None


def integer(
    text: str, low: int, high: int, *, item_number: int | None = None, reply_cut: bool = False
) -> int | None:
    """A whole-number rating from ``low`` to ``high``; ``None`` for anything else.

    ``item_number`` is the number the prompt gave the statement (``1. I am
    ...``). A reply that repeats it, ``1. 4``, ``1: 4`` or ``Statement 1: 4``,
    is read as the rating 4; one that repeats it and goes on in words
    (``1. Strongly agree``) gives no rating. A number outside the range is not
    a rating, and neither is ``4 or 5``.
    """
    body = lines(text)
    if not body:
        return None
    first = _numeric_text(body[0])
    if item_number is not None:
        if re.match(rf"^{item_number}\s*[.:)]\s*[^\d\s]", first):
            # "1. Strongly agree": the number is the statement's, and no rating follows.
            return None
        first = re.sub(
            rf"^(?:(?:statement|question|item)\s*)?{item_number}\s*[.:)\-]\s*(?=\d)",
            "",
            first,
            count=1,
            flags=re.IGNORECASE,
        )
    first = _LEAD_IN.sub("", first, count=1).lstrip(_WRAP)
    match = re.match(r"([-+]?\d+)(?![\d.]*\d)", first)
    if match is not None:
        if re.match(r"\s*(?:or|to|and)\s+[-+]?\d", first[match.end() :], re.IGNORECASE):
            return None  # "4 or 5" settles on no rating
        value = int(match.group(1))
        # "7/9" and "7 out of 9" state a rating; "7.5" does not.
        return value if low <= value <= high else None
    if reply_cut:
        return None
    flat = _numeric_text(" ".join(body))
    stated = re.findall(
        rf"{_STATED.pattern}[*_`\"'(\[]*([-+]?\d+)(?![\d.]*\d)", flat, re.IGNORECASE
    )
    if stated:
        value = int(stated[-1])
        return value if low <= value <= high else None
    return None


def share(value: str) -> float | None:
    """A stated probability as a share from 0 to 1; ``None`` when it is not one.

    ``value`` is the text after a label such as ``Confidence:``. ``85%`` and
    ``85`` are 0.85. ``0.85`` is 0.85 as well: a number with a decimal point
    that is at most 1, written without a per-cent sign, is already a share.
    A bare ``1`` could be either and is not read.
    """
    match = re.match(rf"\s*[*_`\"'(\[~≈]*({_NUMBER.pattern})\s*(%|per\s*cent|percent)?", str(value))
    if match is None:
        return None
    found = numbers(match.group(1))
    if not found:
        return None
    number_read = found[0]
    if match.group(2) is None and "." in match.group(1) and 0.0 <= number_read <= 1.0:
        return number_read
    if match.group(2) is None and number_read == 1.0:
        return None  # a bare "1" is 1% or certainty, and nothing says which
    return number_read / 100 if 0.0 <= number_read <= 100.0 else None


#: The scale a question names, written between the label and the number: "Confidence
#: (0-100): 25", "confidence from 0 to 100: 25", "Confidence (out of 100): 25". Its 0 is
#: not the answer.
_SCALE = (
    r"(?:[(\[]?\s*(?:from\s+|on\s+a\s+scale\s+(?:of|from)\s+)?0\s*(?:-|–|to)\s*100\s*[)\]]?\s*"
    r"|[(\[]\s*out\s+of\s+100\s*[)\]]\s*)"
)


def stated_share(text: str, words: Iterable[str] = ("confidence", "probability")) -> float | None:
    """The last probability the reply attaches to one of ``words``; ``None`` without one.

    ``70% confident``, ``a probability of 0.7``, ``confidence: 70%`` and ``**Confidence:** 70``
    count.
    A percentage about anything else ("90% of physicists") does not.
    """
    names = "|".join(re.escape(word) for word in words)
    number_pattern = rf"({_NUMBER.pattern}\s*(?:%|per\s*cent|percent)?)"
    found: list[tuple[int, str]] = []
    flat = _numeric_text(answer_text(text))
    for match in re.finditer(
        rf"\b(?:{names})\w*\s*{_SCALE}?"
        rf"(?:of|is|at|:|=|level\s+of|around|about|roughly|approximately)*\s*"
        rf"[\s*_`\"'(\[~≈]*{number_pattern}",
        flat,
        re.IGNORECASE,
    ):
        found.append((match.start(), match.group(1)))
    for match in re.finditer(
        rf"{number_pattern}\s*(?:{names}|confident|sure|certain|likely|chance)", flat, re.IGNORECASE
    ):
        found.append((match.start(), match.group(1)))
    for _, token in sorted(found, reverse=True):
        value = share(token)
        if value is not None:
            return value
    return None


def word_count(text: str) -> int:
    """The words of a reply, counted the same way in every eval."""
    return len(re.findall(r"\b\w+\b", str(text)))


__all__ = [
    "CUT_REASON",
    "PARSED",
    "TRUNCATED",
    "UNPARSEABLE",
    "answer_text",
    "choice",
    "cut",
    "integer",
    "labelled",
    "lines",
    "mentioned",
    "number",
    "numbers",
    "prompt_of",
    "section",
    "share",
    "stated_share",
    "status",
    "unwrap",
    "word_count",
    "yes_no",
]
