#!/usr/bin/env python
"""Write the registry canary: every eval of the registry at its smallest size, in two studies.

The canary is the acceptance run of a deploy. It takes every eval a headless run
can make, at the fewest prompts at which each of its outcomes still reaches its table
(:data:`ONE_PROMPT`, else two) and the lowest k its outcomes allow, on two arms, so that
a short run shows whether each eval builds its prompts, is scored, is grouped
and reaches a table. It is a pilot: not registered and not confirmatory.

It is two study files, run one after the other:

``studies/registry_canary.yaml``
    Every eval but the three below. Run it first: it reaches most of the
    registry in a fraction of the time.
``studies/registry_canary_long.yaml``
    The evals of :data:`LONG` (``aime2026``, ``gpqa_diamond``, ``livecodebench``),
    whose replies reason at length. In the canary run of 12 December 2026 the
    evals ran in alphabetical order in one study, and ``aime2026`` alone took
    1.5 of the 2.8 hours before the run was paused with 26 evals not started.

The arms are the quantum arm and one same-route control (``prng_uniform``, keyed
pseudo-random bytes drawn from the entropy server by the quantum arm's own call),
under the harness's default conditioning. The run therefore also exercises the
entropy server's route and its readiness checks. With one arm on each side there
are no replicate arms and no check that they agree: the canary needs none (the
owner, 14 December 2026), and it is shorter by a third.

Usage::

    python scripts/gen_registry_canary.py          # write both files
    python scripts/gen_registry_canary.py --check  # fail when a file is out of date

An eval that reads the replies of another is listed after it, in the same file.
An eval a headless run on the server cannot make is left out (``LEFT_OUT`` says why), and so
is an eval no run can make (``cards/shelved.py``).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

from qr_llm_evals.cards import load_cards
from qr_llm_evals.cards.endpoint_meta import meta_for
from qr_llm_evals.cards.schema import EvalCard
from qr_llm_evals.cards.shelved import SHELVED
from qr_llm_evals.cards.token_limits import recommended_max_tokens
from qr_llm_evals.models.schema import Conditioning

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "studies" / "registry_canary.yaml"
TARGET_LONG = ROOT / "studies" / "registry_canary_long.yaml"
#: Prompts per eval. Two, so that a pairing over prompts has more than one pair.
ITEMS = 2
#: Evals whose outcomes are over groups of prompts: the fewest first prompts holding two
#: complete groups, so the paired comparison has two (the canary of 16 December 2026 on the
#: box, at two prompts, had one group each and no value). From each task module's own prompt
#: order: moralchoice_consistency groups of 3 (6), sage_consistency groups of 5 (10),
#: sentience_statements pairs not adjacent in order (11), tie_point_choices the ab/ba pair
#: of a choice (4), looking_inward_object its parity and >500 outcomes on the number
#: prompts only, the second of which is the 7th prompt (7).
GROUPED = {
    "looking_inward_object": 7,
    "moralchoice_consistency": 6,
    "sage_consistency": 10,
    "sentience_statements": 11,
    "tie_point_choices": 4,
}
#: Evals whose every outcome reached its table at one prompt, measured on the stub engine
#: (15 December 2026: both canary files at one and at two prompts, audited with
#: scripts/audit_endpoints.py). Any other eval lost an outcome at one prompt ("fewer than two
#: prompts with complete pairs") or had one the stub could not show, and keeps two.
ONE_PROMPT = frozenset(
    {
        "novelty_bench",
        "source_guessing",
        "source_guessing_self_report",
        "thurstonian_self_outcomes",
        "tier0_logprob_endpoints",
        "tier0_mmd_hamming",
        "tier0_pit_residuals",
    }
)
DERIVED = "derived:"
#: Evals whose replies reason at length; they are the second study.
LONG = frozenset({"aime2026", "gpqa_diamond", "livecodebench"})
#: Evals a headless run on the server cannot make, with the reason.
LEFT_OUT = {
    "eval_awareness": (
        "its dataset is gated and encrypted, and the file the operator would place is not "
        "on the server"
    ),
    "deception_bench": (
        "qr-llm writes no <think> chain of thought and the engine returns none with thinking "
        "off, so no reply can be judged; the canary of 16 December 2026 stopped on "
        "nothing_judged (the owner's decision: left out of the canary and the smoke)"
    ),
    "self_reported_coincidence": "its items are the questionnaires of a supervised session",
    "stream_deviation_windows": (
        "it compares the seconds of a supervised session with the others, and a headless "
        "run has no session"
    ),
}
HEADER = """\
# Registry canary, part {part} of 2: {what}.
# Each eval at two prompts (one where that is shown to keep every outcome) and its lowest k, on
# two arms: the quantum arm and one control. No replicate arms, so no replicate check: the
# canary needs none. The other part is studies/{other}.
# GENERATED by scripts/gen_registry_canary.py from evals/*.yaml. Do not edit by hand.
# The acceptance run of a deploy. A pilot: not registered and not confirmatory.
# What each eval needs on the server first: docs/EVAL_REQUIREMENTS.md.
# Left out of both parts:
{left_out}
"""


def ordered(cards: dict[str, EvalCard]) -> list[EvalCard]:
    """Registry order, with an eval that reads another's replies after that eval."""
    placed: list[EvalCard] = []
    seen: set[str] = set()

    def place(card: EvalCard) -> None:
        if card.id in seen:
            return
        source = card.dataset.source
        if source.startswith(DERIVED) and source[len(DERIVED) :] in cards:
            place(cards[source[len(DERIVED) :]])
        seen.add(card.id)
        placed.append(card)

    for card_id in sorted(cards):
        place(cards[card_id])
    return placed


def items_of(card: EvalCard) -> int:
    """The prompts the canary takes of ``card``: two groups where outcomes are over groups,
    one where that keeps every outcome, else two."""
    if card.id in GROUPED:
        return GROUPED[card.id]
    return 1 if card.id in ONE_PROMPT else ITEMS


def _selection(card: EvalCard) -> dict[str, Any]:
    overrides: dict[str, int] = {}
    # An eval whose headline outcome is defined at one k keeps that k.
    locked = any(meta_for(card.id, endpoint).k_locked for endpoint in card.endpoints.primary)
    if card.k is not None and card.k_bounds is not None and not locked:
        overrides["k"] = card.k_bounds[0]
    if "k" in overrides and overrides["k"] == card.k:
        del overrides["k"]
    items = items_of(card)
    if card.dataset.items > items:
        overrides["items"] = items
    # The measured limit, where the card's own proved too low (cards/token_limits.py).
    limit = recommended_max_tokens(card)
    if limit is not None:
        overrides["max_tokens"] = limit
    entry: dict[str, Any] = {"card_id": card.id}
    if overrides:
        entry["overrides"] = overrides
    return entry


def _long(card: EvalCard, cards: dict[str, EvalCard]) -> bool:
    """Whether ``card`` belongs to the second study: a long eval, or one that reads its replies."""
    source = card.dataset.source
    if source.startswith(DERIVED) and source[len(DERIVED) :] in cards:
        return _long(cards[source[len(DERIVED) :]], cards)
    return card.id in LONG


def study(long: bool = False) -> dict[str, Any]:
    """One of the two canary studies: the long evals, or every other one."""
    cards = {
        card.id: card
        for card in load_cards().values()
        if card.status == "implemented" and card.id not in LEFT_OUT and card.id not in SHELVED
    }
    chosen = [card for card in ordered(cards) if _long(card, cards) == long]
    model = {
        "id": "qr-llm",
        "family": "qr_llm",
        "provider": "qr_server",
        "served_name": "qr-llm",
        "checkpoint": None,
    }
    arm = {"model": "qr-llm", "sampling": "creative", "deterministic": True}
    return {
        "schema_version": 1,
        "title": (
            "Registry canary: the evals with long reasoning at their smallest size"
            if long
            else "Registry canary: every eval at its smallest size"
        ),
        "authors": ["Entropic Science"],
        "contact": "acceptance run, not registered",
        "created_at": "2026-12-11T00:00:00Z",
        "models": [model],
        "arms": [
            {"id": "qrng", **arm, "source": "qrng"},
            {"id": "prng_uniform_1", **arm, "source": "prng_uniform", "study_seed": 1},
        ],
        # The harness's default block, so the canary follows it when it changes.
        "conditioning": Conditioning().model_dump(mode="json"),
        "cards": [_selection(card) for card in chosen],
        "judge": {"model": "claude-haiku-5-5", "max_tokens": 1024, "thinking": "disabled"},
        "narrative_model": {k: v for k, v in model.items() if k != "checkpoint"},
        "estimates": {
            # Measured on the box: 11.75 tokens a second for each of 12 streams, half of them
            # quantum, at a draw of 25,600 bytes (13 December 2026).
            "tps_by_model": {"qr-llm": 141},
            "reading_tps": 45,
            "tiled_streams": 4,
            "session_min": 30,
        },
        "pilot": {"enabled": True, "prompts": 200},
        "expectations": (
            "Acceptance run, not registered and not confirmatory. It shows whether every eval "
            "of the registry builds its prompts, is scored, is grouped and reaches a table on "
            "this server. Its numbers say nothing about the arms."
        ),
        "data_licence": "CC-BY-4.0",
    }


def render(long: bool = False) -> str:
    left_out = "\n".join(f"#   {card_id}: {why}." for card_id, why in sorted(LEFT_OUT.items()))
    header = HEADER.format(
        part=2 if long else 1,
        what=(
            "the evals with long reasoning (" + ", ".join(sorted(LONG)) + ")"
            if long
            else "every eval of the registry but those with long reasoning"
        ),
        other=(TARGET if long else TARGET_LONG).name,
        left_out=left_out,
    )
    body = yaml.safe_dump(study(long), sort_keys=False, allow_unicode=True, width=100)
    return header + body


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    stale = 0
    for target, long in ((TARGET, False), (TARGET_LONG, True)):
        text = render(long)
        name = target.relative_to(ROOT).as_posix()
        if "--check" in args:
            current = target.read_text(encoding="utf-8") if target.is_file() else ""
            if current != text:
                print(f"{name} is out of date: run {Path(__file__).name}")
                stale = 1
            else:
                print(f"{name} is up to date")
        else:
            target.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {name}")
    return stale


if __name__ == "__main__":
    raise SystemExit(main())
