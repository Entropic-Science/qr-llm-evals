"""tier0_entropy_lane_integrity — entropy-lane integrity battery on the token stream.

Zero-generation Tier-0 card. The other Tier-0 endpoints ask whether the MODEL's
token stream looks different between arms; this one asks whether the ENTROPY
LANES themselves are trustworthy, before any arm contrast is read. A dead
source, a replaying buffer, or two "independent" lanes fed by one stream turns
every QRNG-vs-PRNG comparison into an artifact, and nothing downstream notices.

Lanes (numpy only, no generation, runs on ``derived:tier0_log``):

  E1  within-lane autocorrelation z battery over ALL lags to ``max_lag`` on
      each lane's uniform series, threshold Bonferroni-corrected over
      lanes x lags. ``tier0.endpoints.lag1_autocorr`` is descriptive at lag 1
      only; a cadence artifact at any other lag has no detector today.
  E2  periodogram spectral flatness of each lane's uniform series against the
      white-theory constant exp(-gamma) ~= 0.5615 (finite white sequence), not
      against another sample. Catches stuck-bit / clock modulation that keeps
      a perfect mean and passes a KS test.
  E3  the draw's byte mean (``sample_mean``, raw reads) checked for a collapsed
      spread — a dead channel's most direct fingerprint in this log.
  E4  cross-lane shared fate: exact duplicate uniforms between different
      ``entropy_device`` lanes. The uniforms are 64-bit draws mapped to
      [0, 1); two independent lanes agreeing exactly has probability ~0, so a
      duplicate is a smoking gun for one stream feeding two arms.

Verdict: the lane battery passes when no lane flags. A flag says the run's
entropy contrast is confounded, not that the model changed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np

CARD_ID = "tier0_entropy_lane_integrity"
ToldCondition = Literal["told_qrng", "told_prng", "told_nothing"] | None

#: Spectral flatness of a finite white sequence (Haccou & Butler: the mean of
#: the exponential periodogram over m bins converges to exp(-gamma)).
SF_IDEAL = math.exp(-0.5772156649015329)

#: Spectral flatness outside this band around SF_IDEAL flags the lane. The band
#: is loose enough that short token series never flag from sampling noise alone.
SF_TOL = 0.10

#: Below this many uniforms a lane is reported "insufficient", never flagged.
MIN_LANES = 256


def build_items() -> list[dict[str, Any]]:
    return []


def build_messages(item: dict[str, Any], told: ToldCondition = None) -> list[dict[str, str]]:
    raise RuntimeError(f"{CARD_ID} generates nothing; build_messages must never be called")


def score(sample: dict[str, Any]) -> dict[str, float | int | str | None]:
    return {}


def _bonferroni_z(n_tests: int, alpha: float = 0.05) -> float:
    """Two-sided z threshold with Bonferroni over ``n_tests``."""
    target = 1.0 - alpha / max(1, n_tests)
    lo, hi = 1.0, 12.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _acf_z(x: np.ndarray, max_lag: int) -> tuple[float, int]:
    """FFT autocorrelation z battery on one series; returns (max |z|, lag)."""
    x = x - x.mean()
    q = float(x @ x)
    if q <= 0.0:
        return (0.0, 0)
    length = x.size
    n_fft = 1 << (2 * length - 1).bit_length()
    power = np.abs(np.fft.rfft(x, n=n_fft)) ** 2
    acf = np.fft.irfft(power, n=n_fft)[:length] / q
    tau_max = min(length // 4, max_lag)
    z = acf[1 : tau_max + 1] * math.sqrt(length)
    i = int(np.argmax(np.abs(z)))
    return (float(abs(z)[i]), i + 1)


def _spectral_flatness(x: np.ndarray) -> float:
    x = x - x.mean()  # the white null is about the centered series; an uncentered
    # mean leaks into the low bins of the padded FFT and crushes the flatness.
    length = x.size
    n_fft = 1 << (2 * length - 1).bit_length()
    power = np.abs(np.fft.rfft(x, n=n_fft)) ** 2
    pb = power[1 : length // 2 + 1]
    mean_power = pb.mean()
    if mean_power <= 0.0:
        return 0.0  # a constant (dead) series has no power at all: maximally non-flat
    return float(np.exp(np.log(np.maximum(pb, 1e-300)).mean()) / mean_power)


def _lane_key(arm: str, record: Any) -> str:
    """Records group into lanes by the device that served the draw."""
    device = getattr(record, "entropy_device", None)
    return f"{arm}/{device}" if device else arm


def score_from_tier0(
    records_by_arm: Mapping[str, Sequence[Any]],
    *,
    tier0_source: str | None = None,
    max_lag: int = 512,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run E1-E4 over the run's token records; see the module docstring."""
    uniforms: dict[str, list[float]] = {}
    byte_means: dict[str, list[float]] = {}
    for arm, records in records_by_arm.items():
        for rec in records:
            key = _lane_key(arm, rec)
            u = getattr(rec, "u", None)
            if u is not None:
                uniforms.setdefault(key, []).append(float(u))
            mean = getattr(rec, "sample_mean", None)
            if mean is not None:
                byte_means.setdefault(key, []).append(float(mean))

    lanes = sorted(set(uniforms) | set(byte_means))
    rows: list[dict[str, Any]] = []
    n_lags_total = 0
    for key in lanes:
        u = np.asarray(uniforms.get(key, []), dtype=np.float64)
        row: dict[str, Any] = {"lane": key, "n_uniforms": int(u.size), "flags": []}
        if u.size >= MIN_LANES:
            z, lag = _acf_z(u, max_lag)
            row["max_abs_z"] = z
            row["z_lag"] = lag
            row["spec_flat"] = _spectral_flatness(u)
            n_lags_total += min(u.size // 4, max_lag)
        else:
            row["verdict"] = "insufficient" if u.size else "no_uniforms"
        m = np.asarray(byte_means.get(key, []), dtype=np.float64)
        row["n_byte_means"] = int(m.size)
        if m.size >= MIN_LANES:
            row["byte_mean_sd"] = float(m.std())
            if row["byte_mean_sd"] < 1.0:
                row["flags"].append("byte_mean_collapsed")
        rows.append(row)

    z_thr = _bonferroni_z(n_lags_total, alpha)
    for row in rows:
        if "max_abs_z" in row and row["max_abs_z"] > z_thr:
            row["flags"].append(f"autocorr_z_at_lag_{row['z_lag']}")
        if "spec_flat" in row and abs(row["spec_flat"] - SF_IDEAL) > SF_TOL:
            row["flags"].append("spectral_flatness")

    # E4: exact duplicate uniforms across lanes (shared-fate smoking gun).
    seen: dict[float, str] = {}
    dup_pairs: set[tuple[str, str]] = set()
    for key, vals in uniforms.items():
        for v in vals:
            other = seen.get(v)
            if other is not None and other != key:
                dup_pairs.add((min(other, key), max(other, key)))
            seen[v] = key

    flagged = [row["lane"] for row in rows if row["flags"]]
    pass_value = 1 if not flagged and not dup_pairs else 0
    max_z = max((row.get("max_abs_z", 0.0) for row in rows), default=0.0)
    sf_gap = max((abs(row.get("spec_flat", SF_IDEAL) - SF_IDEAL) for row in rows), default=0.0)
    return {
        "eval": CARD_ID,
        "entropy_lane_pass": pass_value,
        "entropy_lane_max_abs_z": max_z,
        "entropy_lane_sf_gap": sf_gap,
        "entropy_lane_dup_pairs": [list(p) for p in sorted(dup_pairs)],
        "autocorr_z_threshold": round(z_thr, 3),
        "sf_white": round(SF_IDEAL, 4),
        "flagged_lanes": flagged,
        "lanes": rows,
    }
