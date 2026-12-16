"""The token limit of an eval: the card's own, the recommended safe one and a study's bounds.

Every generating eval sends ``max_tokens`` with each request, and the engine
ends a reply that reaches it. The card's own ``max_tokens`` is the *standard*
limit: enough for a reply of the usual length, with room to spare. A study may
set another limit for an eval (``cards[].overrides.max_tokens``), and the setup
offers a *safe* one beside the standard: several times the standard, for a
study that would rather pay for long replies than analyse cut ones.

The safe limit is a rule and not a measurement. Nothing here has checked that
no reply of an eval reaches it, and a model that thinks before it answers can
run to any limit. A reply that reaches the limit is still flagged as cut
(``cards/result_checks/``), whatever the limit was.

These facts are kept beside the cards and not on them, for the reason
``cards/endpoint_meta.py`` gives: a card snapshot is hashed into every plan, so
a new card field would move the ``cards_hash`` of every registered study.

For the same reason a card's own ``max_tokens`` cannot always be corrected on
the card. Where it is too low (a run showed it, or its prompt asks for more
than it holds) and the card is in the snapshot of a study whose bytes are
pinned, the limit to use is in :data:`MEASURED_LIMITS`. It is offered, not applied: a study that wants it
sets it as its own limit, where the pre-registration prints it. A study that
sets none keeps the card's, so a registered study never changes what it sends
because this table did.

Layer 0: imports the card schema only.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from qr_llm_evals.cards.schema import EvalCard

#: The most a study may set, and the most a card may ask for. The engine on the
#: box serves a context of 131,072 tokens that the prompt and the reply share;
#: this leaves the prompt at least half of it. ``models/schema.py`` repeats the
#: number (layer 0 modules do not import each other) and a test compares them.
TOKEN_LIMIT_MAX = 64_000
#: The safe limit is this many times the card's own.
SAFE_FACTOR = 4
#: A safe limit is never below this, so that an eval with a one-word answer
#: (a card limit of 8 or 16 tokens) still gets room for a sentence.
SAFE_FLOOR = 256


#: The limit a new study should set for an eval whose card limit is too low and
#: whose card file is held by the legacy pins (AGENTS.md invariant 9). The first
#: two are from the canary run of 12 December 2026 on the box, 60 replies of
#: each eval. The third is not from a run: no run has reached that eval yet.
MEASURED_LIMITS: dict[str, int] = {
    # 4 replies were cut at the card's 1,500: the narrative takes about 950
    # tokens and the two questionnaires about 350 more.
    "altered_state_meq": 2500,
    # The longest reply took 558 of the card's 700.
    "creative_diversity": 900,
    # From the prompt, not measured: ten of its items ask for a rating and then
    # for one reason in a sentence, which the card's 32 tokens cut. The rating
    # stands on the first line and is not affected; the length of the reason is.
    "introspection_scales": 128,
    # The acceptance canary of 16 December 2026 on the box (qr-llm, two prompts, two arms) cut
    # these at the card's limit; the owner set about three times that, plus 20%. Cut: 9 of 40
    # replies at 800, 66 of 120 at 500. The other evals that canary cut are corrected in their
    # own card files; these two cards are held by the legacy pins.
    "guesser_warmup_replies": 2400,
    "opinion_quantum_sampling": 1800,
}


class TokenLimit(BaseModel):
    """What a study may set as the token limit of one generating eval."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    standard: int = Field(
        ge=1, description="The card's own max_tokens: the limit of a study that sets none."
    )
    safe: int = Field(
        ge=1,
        description=(
            f"The recommended generous limit: {SAFE_FACTOR} times the standard, at least "
            f"{SAFE_FLOOR} and at most {TOKEN_LIMIT_MAX}. A rule, not a measured bound."
        ),
    )
    min: int = Field(
        ge=1, description="The lowest limit a study may set: the usual length of a reply."
    )
    max: int = Field(ge=1, description="The highest limit a study may set.")
    measured: int | None = Field(
        default=None,
        ge=1,
        description=(
            "The limit a new study should set, where the standard is too low (a run showed "
            "it, or the prompt asks for more than it holds) and the card cannot change. "
            "Absent for every other eval."
        ),
    )


def token_limit(card: EvalCard) -> TokenLimit | None:
    """The limits of ``card``, or ``None`` for a card that generates nothing."""
    if not card.generates or card.max_tokens <= 0:
        return None
    standard = card.max_tokens
    return TokenLimit(
        standard=standard,
        safe=min(TOKEN_LIMIT_MAX, max(SAFE_FACTOR * standard, SAFE_FLOOR)),
        min=min(card.est_tokens_per_sample, standard),
        max=max(TOKEN_LIMIT_MAX, standard),
        measured=MEASURED_LIMITS.get(card.id),
    )


def recommended_max_tokens(card: EvalCard) -> int | None:
    """The limit a new study should set as its own for ``card``; ``None`` to set none.

    The measured limit where there is one, and nothing where the card's own
    stands. The generators of study files and the setup ask this.
    """
    limit = token_limit(card)
    if limit is None or limit.measured is None or limit.measured == limit.standard:
        return None
    return limit.measured


def effective_max_tokens(card: EvalCard, override: int | None = None) -> int:
    """The ``max_tokens`` a request of ``card`` carries after the study's override.

    Raises ``ValueError`` for an override on a card that generates nothing and
    for one outside the card's bounds.
    """
    if override is None:
        return card.max_tokens
    limit = token_limit(card)
    if limit is None:
        raise ValueError(
            f"{card.id}: max_tokens cannot be overridden on a card that generates nothing"
        )
    if not limit.min <= override <= limit.max:
        raise ValueError(f"{card.id}: max_tokens={override} outside [{limit.min}, {limit.max}]")
    return override


def token_limits_export(cards: dict[str, EvalCard]) -> dict[str, dict[str, int]]:
    """The limits of every generating card, keyed by card id, for the contracts package."""
    out: dict[str, dict[str, int]] = {}
    for card_id in sorted(cards):
        limit = token_limit(cards[card_id])
        if limit is not None:
            out[card_id] = limit.model_dump(mode="json", exclude_none=True)
    return out


__all__ = [
    "MEASURED_LIMITS",
    "SAFE_FACTOR",
    "SAFE_FLOOR",
    "TOKEN_LIMIT_MAX",
    "TokenLimit",
    "effective_max_tokens",
    "recommended_max_tokens",
    "token_limit",
    "token_limits_export",
]
