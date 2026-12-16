"""Evals whose card says ``implemented`` and which the harness cannot run.

A card file states its own status. Where a card turns out not to be runnable
after studies have been registered with it, the file is not corrected: its
snapshot is hashed into those studies and into the compatibility key of their
runs (AGENTS.md invariant 9), and its status line is printed in their
pre-registrations. The correction is kept here, beside
the cards, like ``cards/endpoint_meta.py`` and ``cards/token_limits.py``.

A shelved eval produces no data in any run. ``GET /cards`` reports it as not
runnable with the reason, ``docs/evals.md`` lists it as shelved, the generated
canary studies leave it out, and ``docs/EVAL_REQUIREMENTS.md`` names the work
that would bring it back. A study file that still names one is not refused: the
archived Study 1 does, and a run simply has nothing to do for it.

To bring an eval back, build what its entry says is missing and remove the
entry in the same change.

Layer 0: the standard library only.
"""

from __future__ import annotations

from typing import Final

#: Eval → why no run can produce its outcomes.
SHELVED: Final[dict[str, str]] = {
    "target_hit_ranking": (
        "it has no generation of its own and the judge phase walks generations, so nothing "
        "ever asks the judge for a ranking; the target draws of a supervised session, the "
        "judge-only phase and the test against chance are not built"
    ),
}


def shelved_reason(card_id: str) -> str | None:
    """Why ``card_id`` is shelved, as the end of a sentence; ``None`` for a runnable eval."""
    return SHELVED.get(card_id)


__all__ = ["SHELVED", "shelved_reason"]
