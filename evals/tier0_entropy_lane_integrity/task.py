"""tier0_entropy_lane_integrity — T0-e entropy-lane integrity battery (registry B.2).

Zero-generation card. The whole battery runs in the shared Tier-0 helper
``qr_llm_evals.tier0.endpoints.entropy_lane_table`` on the engine's archived
token records; this module is the registry hook. Lanes are the ``(arm,
entropy_device)`` pairs the engine log names — the streams every other card's
entropy contrast rides on. Read this table *before* trusting any QRNG-vs-PRNG
delta in the run: a flagged lane confounds the whole battery, not just this
card. A flag says the run is confounded, not that the model changed.

Checks (full contracts in the helper's docstring):
    E1  autocorrelation z battery over all lags to ``max_lag``; threshold is
        the two-sided ``1 - alpha / (2 * n_tests)`` normal quantile with
        ``n_tests`` = lanes x lags actually tested (Bonferroni).
    E2  spectral flatness (geometric/arithmetic mean power over the non-DC
        unpadded periodogram) against exp(-gamma), the white-theory constant —
        not against another sample.
    E3  byte-mean spread against the amplifier's own standard error
        ``UNIFORM_BYTE_STD / sqrt(draw_bytes)`` (docs/determinism.md); a dead
        or stuck channel collapses it below half of that.
    E4  shared-fate runs: ``LANE_RUN`` (4) consecutive identical uniforms
        inside one lane (replaying buffer) or across two differently named
        devices (one stream feeding both). ``u`` is ``Phi(byte mean)`` — a
        *discrete* value — so independent lanes collide on single ``u`` values
        at collision odds set by the grid, and single matches are never
        flagged; only consecutive runs are.

Lanes with fewer than 256 uniforms are reported ``insufficient``, never flagged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from qr_llm_evals.tier0 import endpoints
from qr_llm_evals.tier0.schema import Tier0Record

CARD_ID = "tier0_entropy_lane_integrity"
ToldCondition = Literal["told_qrng", "told_prng", "told_nothing"] | None


def build_items() -> list[dict[str, Any]]:
    return []


def build_messages(item: dict[str, Any], told: ToldCondition = None) -> list[dict[str, str]]:
    raise RuntimeError(f"{CARD_ID} generates nothing; build_messages must never be called")


def score(sample: dict[str, Any]) -> dict[str, float | int | str | None]:
    return {}


def score_from_tier0(
    records_by_arm: Mapping[str, Sequence[Tier0Record]],
    *,
    tier0_source: str | None = None,
    max_lag: int = 512,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Descriptive T0-e table from the engine's archived token records."""
    return endpoints.entropy_lane_table(  # type: ignore[no-any-return]
        records_by_arm,
        tier0_source=tier0_source,  # type: ignore[arg-type]
        max_lag=int(max_lag),
        alpha=float(alpha),
    )
