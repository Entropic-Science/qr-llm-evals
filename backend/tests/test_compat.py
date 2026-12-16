"""The compatibility key of a run (AGENTS.md invariant 9, ``cards/compat.py``)."""

from __future__ import annotations

from typing import Any

import pytest

from qr_llm_evals.cards import compat
from qr_llm_evals.cards.result_checks import CHECKS_VERSION
from qr_llm_evals.cards.schedule import SCHEDULE_VERSION

ENVELOPE: dict[str, Any] = {
    "qr_entropy_source_type": "quantum_grpc",
    "qr_sample_count": 25_600,
    "qr_conditioning_mode": "aes128",
}
SEEDED: dict[str, Any] = {**ENVELOPE, "qr_entropy_source_type": "seeded_prng", "qr_seed": 1}


def _key(**changes: Any) -> dict[str, str]:
    parts: dict[str, Any] = {
        "sampler": "0.9.0",
        "entropy_server": "1.1.0",
        "token_log": 3,
        "envelopes": [ENVELOPE, SEEDED],
        "cards": {"self_referential_probe": {"id": "self_referential_probe", "k": 10}},
    }
    parts.update(changes)
    return compat.compat_key(**parts)


BASE = _key()


@pytest.mark.parametrize(
    ("other", "differing"),
    [
        (_key(sampler="0.9.1"), ["sampler"]),
        (_key(entropy_server="1.2.0"), ["entropy_server"]),
        (_key(token_log=4), ["token_log"]),
        ({**BASE, "checks": str(CHECKS_VERSION + 1)}, ["checks"]),
        ({**BASE, "schedule": str(SCHEDULE_VERSION + 1)}, ["schedule"]),
        (_key(envelopes=[{**ENVELOPE, "qr_sample_count": 10_000}, SEEDED]), ["envelope"]),
        (
            _key(cards={"self_referential_probe": {"id": "self_referential_probe", "k": 20}}),
            ["card:self_referential_probe"],
        ),
    ],
    ids=["sampler", "entropy_server", "token_log", "checks", "schedule", "envelope", "card"],
)
def test_two_runs_differ_on_exactly_the_key_that_moved(
    other: dict[str, str], differing: list[str]
) -> None:
    assert compat.comparable(BASE, other) == differing
    assert compat.comparable(BASE, dict(BASE)) == []


def test_the_seed_and_the_arm_names_do_not_move_the_envelope() -> None:
    reseeded = {**SEEDED, "qr_seed": 42}
    assert _key(envelopes=[SEEDED, ENVELOPE, reseeded]) == BASE
    assert BASE["checks"] == str(CHECKS_VERSION) and BASE["schedule"] == str(SCHEDULE_VERSION)
    assert _key(sampler=None)["sampler"] == compat.UNKNOWN


def test_a_run_is_resumed_only_under_its_own_checks_and_schedule() -> None:
    current = compat.harness_compat()
    assert compat.resume_changes(BASE, current) == []
    assert compat.resume_changes({}, current) == []
    older = {**BASE, "checks": "1", "schedule": "1", "sampler": "0.1"}
    assert compat.resume_changes(older, current) == ["checks", "schedule"]
    assert compat.resume_refusal(["checks"]).startswith(
        "This run started under another checks version than this harness has."
    )
