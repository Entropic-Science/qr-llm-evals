"""The compatibility key of a run (AGENTS.md invariant 9).

Every run records ``Run.compat``, a flat set of versions of what makes the data
a reply produces and how it is read:

* ``sampler``, ``entropy_server``, ``token_log``: the qr-sampler in the engine,
  the entropy server and the token-log layout, as readiness read them;
* ``checks``: :data:`~qr_llm_evals.cards.result_checks.CHECKS_VERSION`, raised
  by any change to how a reply is read;
* ``schedule``: :data:`~qr_llm_evals.cards.schedule.SCHEDULE_VERSION`;
* ``envelope``: a hash of the envelopes the arms send, without the seed and
  the arm id;
* ``card:<eval_id>``: a hash of each selected eval card.

Two runs are comparable when their keys are equal; :func:`comparable` lists the
keys that differ. Nothing pools runs, so nothing refuses on it across runs. A
run is not resumed under other checks or another schedule
(:func:`resume_changes`), because one run would then be read or sent by two
rules.

Layer 0: imports only the catalogue and the schedule of this package and the
root hashing module.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from qr_llm_evals.cards.result_checks import CHECKS_VERSION
from qr_llm_evals.cards.schedule import SCHEDULE_VERSION
from qr_llm_evals.hashing import canonical_json, canonical_sha256

#: The keys every run records, beside one ``card:<eval_id>`` for each eval.
COMPAT_KEYS: tuple[str, ...] = (
    "sampler",
    "entropy_server",
    "token_log",
    "checks",
    "schedule",
    "envelope",
)
CARD_PREFIX = "card:"
#: What the engine did not report.
UNKNOWN = "unknown"
#: The keys this harness owns: a run is resumed only under the same ones.
HARNESS_KEYS: tuple[str, ...] = ("checks", "schedule")
#: Keys of the envelope that differ between requests of one arm, or name it.
_NOT_ENVELOPE = frozenset({"qr_seed"})


def envelope_hash(envelopes: Iterable[Mapping[str, Any]]) -> str:
    """The hash of the distinct envelopes the arms send, without the seed.

    The arm ids are not part of it: two studies whose arms send the same
    envelopes under other names have the same hash.
    """
    distinct = sorted(
        {canonical_json({k: v for k, v in e.items() if k not in _NOT_ENVELOPE}) for e in envelopes}
    )
    return canonical_sha256(distinct)[:16]


def card_hash(card: Mapping[str, Any]) -> str:
    """The hash of one eval card as dumped JSON."""
    return canonical_sha256(dict(card))[:16]


def harness_compat() -> dict[str, str]:
    """The keys this harness decides by itself."""
    return {"checks": str(CHECKS_VERSION), "schedule": str(SCHEDULE_VERSION)}


def compat_key(
    *,
    sampler: str | None,
    entropy_server: str | None,
    token_log: int | None,
    envelopes: Iterable[Mapping[str, Any]],
    cards: Mapping[str, Mapping[str, Any]],
) -> dict[str, str]:
    """The compatibility key of a run, as ``Run.compat`` stores it."""
    key = {
        "sampler": sampler or UNKNOWN,
        "entropy_server": entropy_server or UNKNOWN,
        "token_log": UNKNOWN if token_log is None else str(token_log),
        **harness_compat(),
        "envelope": envelope_hash(envelopes),
    }
    for card_id in sorted(cards):
        key[f"{CARD_PREFIX}{card_id}"] = card_hash(cards[card_id])
    return key


def comparable(a: Mapping[str, str], b: Mapping[str, str]) -> list[str]:
    """The keys on which ``a`` and ``b`` differ, sorted; empty when they are comparable."""
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def resume_changes(recorded: Mapping[str, str], current: Mapping[str, str]) -> list[str]:
    """The harness keys on which a recorded run differs from this harness."""
    return [k for k in HARNESS_KEYS if k in recorded and recorded[k] != current.get(k)]


def resume_refusal(changed: Iterable[str]) -> str:
    """Why a run is not resumed under this harness, as a sentence."""
    names = ", ".join(changed)
    return (
        f"This run started under another {names} version than this harness has. Its replies "
        "so far were sent and read by the earlier rules, which its pre-registration states, "
        "so the rest cannot be: finish it on a release with the same versions, or start the "
        "study again as a new run."
    )


__all__ = [
    "CARD_PREFIX",
    "COMPAT_KEYS",
    "HARNESS_KEYS",
    "UNKNOWN",
    "card_hash",
    "comparable",
    "compat_key",
    "envelope_hash",
    "harness_compat",
    "resume_changes",
    "resume_refusal",
]
