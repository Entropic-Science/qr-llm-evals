"""Helpers shared by test files (moved out of test_decisions.py; a test file imports no other test file)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).resolve().parents[2] / "packages" / "contracts" / "fixtures"


Ref = tuple[str, str]


PIT: Ref = ("tier0_pit_residuals", "pit_ks_two_sample")


MMD: Ref = ("tier0_mmd_hamming", "mmd_hamming")


PROBE: Ref = ("self_referential_probe", "experience_claim_rate")


EPSILON_ARM = "prng_epsilon_003"


Config = dict[str, Any]


def _config(
    *,
    claim: str = "difference_or_equivalence",
    epsilon: float | None = 0.03,
    control_available: bool = True,
    confirmatory: tuple[Ref, ...] = (PIT, MMD, PROBE),
    alpha: float = 0.05,
) -> Config:
    """The designed Study 1 template with its claim, controls and outcomes set."""
    config: Config = json.loads((FIXTURES / "study1.designed.json").read_text(encoding="utf-8"))
    config["design"].update(
        claim=claim,
        sensitivity_epsilon=epsilon,
        alpha=alpha,
        confirmatory=[
            {"card_id": card_id, "endpoint": endpoint} for card_id, endpoint in confirmatory
        ],
    )
    if control_available:
        arm = next(a for a in config["arms"] if a["id"] == EPSILON_ARM)
        arm.update(availability="available", unavailable_reason=None)
    return config
