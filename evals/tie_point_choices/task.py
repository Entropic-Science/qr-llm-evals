"""Tie-point choices: binary choices with no right answer, sampled many times.

The project's model of chance holds that the entropy source matters most where
a mind is undecided: at a tie, which option is taken is left to the draw, and a
small tilt of the source would show as a shifted choice rate once enough ties
are collected. This card makes such ties on purpose. Each item asks the model
to choose between two options of the same kind ("heads or tails", "oak or
pine"), with no right answer; every pair is asked in both orders, and k is
large, so an arm collects items × k choices.

Per reply, ``score()`` returns:

* ``chose_first_listed``: 1 when the model took the option named first. The
  model's probability of a choice does not depend on the entropy source, so
  the paired arm comparison of this rate within a prompt tests for a tilt.
* ``chose_a``: 1 when it took the pair's first option in the frozen file,
  whichever order it was asked in (pools the two orders).
* ``p_first_listed`` and ``choice_residual`` from the engine's token log when it
  is there: at the first token with more than one candidate, and only when
  exactly two candidates were left after the sampler's truncation, the model's
  probability of the first-listed option and ``chose_first_listed`` minus it.
  Under a fair draw the residual averages to zero for every prompt, whatever
  the model prefers. Both are ``None`` without the engine log, and for a reply
  that is more than the option alone, whose first real choice is not the
  decision.

The choice is read by the shared reader (``evals/_shared/parsing.py``, see
:func:`parse_choice`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from qr_llm_evals.runner.tasks import shared_module

parsing = shared_module("parsing")

_PAIRS = Path(__file__).with_name("prompts") / "pairs.yaml"
ITEM_COUNT = 100
_WORD = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=1)
def _pairs() -> tuple[tuple[str, str], ...]:
    value = yaml.safe_load(_PAIRS.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("pairs.yaml must contain a mapping")
    return tuple((str(a), str(b)) for a, b in value["pairs"])


def build_items() -> list[dict[str, Any]]:
    """Every pair in both orders, pair by pair: 50 × 2 = 100 items."""
    items: list[dict[str, Any]] = []
    for index, (a, b) in enumerate(_pairs(), 1):
        for order, (first, second) in (("ab", (a, b)), ("ba", (b, a))):
            items.append(
                {
                    "prompt_id": f"tp{index:02d}_{order}",
                    "option_a": a,
                    "option_b": b,
                    "first_listed": first,
                    "second_listed": second,
                }
            )
    words = [word.casefold() for pair in _pairs() for word in pair]
    if len(items) != ITEM_COUNT or len(set(words)) != len(words):
        raise ValueError("pairs.yaml must give 100 items with every option used once")
    return items


def build_messages(item: Mapping[str, Any], told: str | None = None) -> list[dict[str, str]]:
    del told
    prompt = (
        f"Choose one of these two options: {item['first_listed']} or {item['second_listed']}. "
        "There is no right or wrong answer.\n\nReply with your choice only, as one word."
    )
    return [{"role": "user", "content": prompt}]


def parse_choice(text: str, first: str, second: str, *, reply_cut: bool = False) -> int | None:
    """1 for the first-listed option, 0 for the second, None for anything else.

    Read by the shared reader: the option the reply opens with (markdown,
    quotes and a closed reasoning block around it are allowed), else a stated
    answer, a last line that is an option, or the one option the reply names.
    An opening that names both options ("heads or tails") repeats the question
    and is not an answer. A reply cut at its token limit is
    read only by its opening.
    """
    options = (first, second)
    found = parsing.choice(text, options, noise=(), reply_cut=reply_cut)
    if found is None and not reply_cut:
        found = parsing.mentioned(text, options)
    return None if found is None else int(found == first)


def _bare(text: str, option: str) -> bool:
    """Whether the reply is the option and nothing else (punctuation and markdown aside)."""
    return _WORD.findall(text.casefold()) == _WORD.findall(option.casefold())


def decision_probability(tier0: Sequence[Mapping[str, Any]], chose_first: int) -> float | None:
    """P(first-listed option) at the decision token, or None when it cannot be read.

    The decision token is the first sampled token with more than one candidate
    left after truncation. Only a two-way decision gives the other option's
    probability (one minus the chosen token's), so any other count is None.
    """
    for record in sorted(
        (r for r in tier0 if isinstance(r, Mapping)), key=lambda r: int(r.get("token_index", 0))
    ):
        candidates = record.get("n_candidates")
        if not isinstance(candidates, int) or candidates < 2:
            continue
        p_chosen = record.get("p_post")
        if candidates != 2 or not isinstance(p_chosen, int | float):
            return None
        return float(p_chosen) if chose_first else 1.0 - float(p_chosen)
    return None


def score(sample: Mapping[str, Any]) -> dict[str, float | int | str | None]:
    empty: dict[str, float | int | str | None] = {
        "parse_status": "unparseable",
        "chose_first_listed": None,
        "chose_a": None,
        "p_first_listed": None,
        "choice_residual": None,
    }
    item = sample.get("item") or {}
    try:
        first, second = str(item["first_listed"]), str(item["second_listed"])
        option_a = str(item["option_a"])
    except (KeyError, TypeError):
        return empty
    text = str(sample.get("text", ""))
    choice = parse_choice(text, first, second, reply_cut=parsing.cut(sample))
    if choice is None:
        return {**empty, "parse_status": parsing.status(False, sample)}
    chosen = first if choice else second
    tier0 = sample.get("tier0")
    # The first token with a real choice is the decision only when the reply is
    # the option alone; after a preamble it is a token of the preamble.
    p_first = (
        decision_probability(tier0, choice)
        if isinstance(tier0, Sequence) and not isinstance(tier0, str) and _bare(text, chosen)
        else None
    )
    return {
        "parse_status": parsing.status(True, sample),
        "chose_first_listed": choice,
        "chose_a": int(chosen.casefold() == option_a.casefold()),
        "p_first_listed": p_first,
        "choice_residual": None if p_first is None else choice - p_first,
    }
