"""Tier 0 endpoint measurements from token records (registry B.2, C.4; spec §2.6, §2.10).

Every function takes its records as a :class:`~qr_llm_evals.tier0.table.TokenTable`
or as any iterable of ``Tier0Record`` (a list is turned into a table first), and
computes on the table's columns: a study has tens of millions of tokens, and a
loop over records would hold each of them as an object. The values and their
order are those a loop over the records gives, so a result does not depend on
which of the two a caller passed.

Layer 1 — this module may use numpy/scipy but **not** ``qr_llm_evals.analysis``
(the layering rule; ``analysis.stats`` is a leaf importable only from
``analysis``). So the split is:

* here: the measurement itself — PIT residuals from ``u``/CDF brackets, token-id
  sequences padded for the Hamming kernel, per-sample logprob features,
  per-second bit fractions per supervised window — plus the elementary
  statistics that are one scipy call (KS one-/two-sample, Stouffer-Z, the
  window-label permutation) so each function returns a JSON-able **table**;
* in ``analysis`` (which imports both): Anderson–Darling on the residuals,
  the MMD-Hamming permutation test on :func:`mmd_inputs`, paired per-prompt
  permutation on :func:`prompt_feature_rows`, Holm/BH across endpoints.

Every table carries ``endpoint``/``card``, ``available`` and — when the run's
``tier0_source`` cannot honestly compute it — a ``reason`` instead of numbers
(PRD A-3: *unavailable*, never approximated).
"""

from __future__ import annotations

import functools
import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats as sp

from qr_llm_evals.cards.availability import CARD_ENDPOINTS, is_available, requirement_for
from qr_llm_evals.models.envelope import STANDARD_SAMPLE_COUNT, UNIFORM_BYTE_STD
from qr_llm_evals.models.schema import Tier0Source
from qr_llm_evals.tier0.acquire import ENTROPY_RAW_TOP20_LABEL
from qr_llm_evals.tier0.records import (
    choice_entropy_summary,
    independent_streams,
    parse_sample_ref,
)
from qr_llm_evals.tier0.schema import Tier0Record
from qr_llm_evals.tier0.table import SAMPLE, TokenTable, as_table

FloatArray = NDArray[np.float64]
#: Padded token ids of the MMD test (:func:`mmd_inputs`).
IdArray = NDArray[np.int32]
Table = dict[str, Any]
#: Token records: a table, or records that are turned into one.
Records = TokenTable | Iterable[Tier0Record]
RecordsByArm = Mapping[str, Records]

#: Pad value for :func:`mmd_inputs`; negative so it never collides with a token id
#: (same convention as ``analysis.mmd.PAD_TOKEN``).
PAD_TOKEN = -1
#: ``p_post`` below this counts as the min-p tail (registry B.2 T0-c).
TAIL_P = 0.01
#: Rank histogram bins ``0 … RANK_HIST_MAX-1`` plus one overflow bin ``>= RANK_HIST_MAX``.
RANK_HIST_MAX = 20
#: One second in ``timestamp_ns`` units (the GCP/PEAR bin width, registry C.4).
NS_PER_SECOND = 1_000_000_000

__all__ = [
    "CHOICE_ENTROPY_TABLE",
    "PAD_TOKEN",
    "RAW_REFERENCE_TABLE",
    "RANK_HIST_MAX",
    "TAIL_P",
    "UNIFORM_BYTE_STD",
    "MmdInputs",
    "SecondBin",
    "first_token_residuals",
    "lag1_autocorr",
    "mmd_inputs",
    "pit_inputs",
    "pit_residuals",
    "prompt_feature_rows",
    "rank_histogram",
    "choice_entropy_table",
    "entropy_lane_table",
    "raw_reference_table",
    "sample_feature_rows",
    "sample_features",
    "second_bins",
    "stream_deviation_table",
    "t0a_table",
    "t0b_table",
    "t0c_table",
    "token_uniforms",
    "topk_coverage",
    "u_vs_r_agreement",
    "unavailable",
]


# --------------------------------------------------------------------------- #
# Shared table plumbing
# --------------------------------------------------------------------------- #


def unavailable(
    endpoint: str, tier0_source: Tier0Source | None, reason: str | None = None
) -> Table:
    """A table stating that ``endpoint`` cannot be computed for this run."""
    need = requirement_for(endpoint)
    have = "no Tier 0 records" if tier0_source is None else f"tier0_source={tier0_source}"
    return {
        "endpoint": endpoint,
        "requires_tier0": need,
        "available": False,
        "reason": reason or f"needs {need}; this run has {have}",
    }


def _check_source(endpoint: str, tier0_source: Tier0Source | None) -> Table | None:
    """``None`` when the endpoint may be computed, else the unavailable table."""
    if tier0_source is None:
        return None
    return None if is_available(endpoint, tier0_source) else unavailable(endpoint, tier0_source)


def _tables(records_by_arm: RecordsByArm, arms: str | Sequence[str]) -> list[TokenTable]:
    """The tables of the named arms, in the order they are named."""
    names = [arms] if isinstance(arms, str) else list(arms)
    out: list[TokenTable] = []
    for name in names:
        if name not in records_by_arm:
            raise KeyError(f"unknown arm {name!r}; have {sorted(records_by_arm)}")
        out.append(as_table(records_by_arm[name]))
    return out


def _label(arms: str | Sequence[str]) -> str:
    return arms if isinstance(arms, str) else "+".join(arms)


# --------------------------------------------------------------------------- #
# T0-a  Probability-integral-transform residuals
# --------------------------------------------------------------------------- #


def _bracket(table: TokenTable) -> NDArray[np.bool_]:
    """The rows that carry the CDF bracket of their token."""
    return table.present("cdf_lo") & table.present("cdf_hi")


_SPLITMIX_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_SPLITMIX_M1 = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_M2 = np.uint64(0x94D049BB133111EB)


@functools.lru_cache(maxsize=1 << 17)
def _sample_key(seed: int, sample_ref: str) -> int:
    digest = hashlib.sha256(f"pit-v\x1f{seed}\x1f{sample_ref}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _uniforms(table: TokenTable, rows: NDArray[np.bool_] | None, seed: int) -> FloatArray:
    """:func:`token_uniforms` of the rows of ``table`` that ``rows`` keeps (all without it)."""
    codes = table.column(SAMPLE)
    index = table.column("token_index")
    if rows is not None:
        codes, index = codes[rows], index[rows]
    labels = table.labels(SAMPLE)
    key_of = np.zeros(len(labels), dtype=np.uint64)
    for code in np.unique(codes).tolist():
        key_of[code] = _sample_key(seed, labels[code])
    x = key_of[codes] + (index.astype(np.uint64) + np.uint64(1)) * _SPLITMIX_GAMMA  # wraps
    x = (x ^ (x >> np.uint64(30))) * _SPLITMIX_M1
    x = (x ^ (x >> np.uint64(27))) * _SPLITMIX_M2
    x = x ^ (x >> np.uint64(31))
    result: FloatArray = ((x >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)
    return result


def token_uniforms(records: Records, seed: int = 42) -> FloatArray:
    """One ``V ~ U(0,1)`` per record, keyed by ``(seed, sample_ref, token_index)``.

    Keyed, not drawn in list order: ``V`` is independent across tokens, samples
    and arms, and a token keeps its ``V`` however callers slice or pool the
    records. (Drawing ``V`` by position gave every call the same sequence, so
    per-sample calls shared it across samples and two arms shared it index by
    index — which inflated the lag-1 and pooled uniformity tests under H0.)
    SplitMix64 over a per-sample SHA-256 key; deterministic across processes.
    """
    return _uniforms(as_table(records), None, seed)


def _residuals(table: TokenTable, seed: int, rows: NDArray[np.bool_] | None = None) -> FloatArray:
    """The PIT residuals of the bracketed rows of ``table``, among ``rows`` when given."""
    keep = _bracket(table) if rows is None else _bracket(table) & rows
    if not keep.any():
        return np.empty(0, dtype=np.float64)
    lo = table.column("cdf_lo")[keep]
    hi = table.column("cdf_hi")[keep]
    v = _uniforms(table, keep, seed)
    result: FloatArray = np.clip(lo + v * (hi - lo), 0.0, 1.0)
    return result


def pit_residuals(records: Records, seed: int = 42) -> FloatArray:
    """Randomised quantile residuals ``r = F(t−1) + V·p(t)``, ``V ~ U[0,1]`` fresh and seeded.

    With ``cdf_lo = F(t−1)`` and ``cdf_hi = F(t)`` this is ``cdf_lo + V·(cdf_hi − cdf_lo)``
    (2506.06975): U[0,1] i.i.d. under H0 whatever RNG chose ``t``. ``V`` comes from
    :func:`token_uniforms`, so it is independent per token even across separate
    calls. Records without a bracket (degraded path) are skipped, never imputed.
    Order follows the input order so callers can align residuals with their records.
    """
    return _residuals(as_table(records), seed)


def first_token_residuals(records: Records, seed: int = 42) -> FloatArray:
    """Residuals of ``token_index == 0`` only — the widest distributions, most sensitive."""
    table = as_table(records)
    return _residuals(table, seed, table.column("token_index") == 0)


def lag1_autocorr(records: Records, seed: int = 42) -> dict[str, Any]:
    """Lag-1 Pearson autocorrelation of residuals, pairs formed **within** a sequence only."""
    table, _refs, _bounds = as_table(records).grouped()
    keep = _bracket(table)
    residuals = _residuals(table, seed)
    codes = table.column(SAMPLE)[keep]
    # A pair is two residuals in a row of one sample, in token order.
    same = codes[1:] == codes[:-1]
    a = residuals[:-1][same]
    b = residuals[1:][same]
    n = int(a.size)
    if n < 3:
        return {"r": None, "n_pairs": n, "p_value": None}
    if a.std() == 0.0 or b.std() == 0.0:
        return {"r": 0.0, "n_pairs": n, "p_value": 1.0}
    res = sp.pearsonr(a, b)
    return {"r": float(res.statistic), "n_pairs": n, "p_value": float(res.pvalue)}


def u_vs_r_agreement(records: Records) -> dict[str, Any]:
    """Fraction of tokens whose consumed ``u`` lies in the chosen token's CDF bracket.

    An inverse-CDF sampler satisfies ``cdf_lo ≤ u < cdf_hi`` for every token; a
    fraction below 1 means the sampler did not select by the logged ``u`` and
    the T0-a residuals cannot be trusted. Reported with the mean absolute gap
    between ``u`` and the nearest bracket edge for the misses.
    """
    table = as_table(records)
    keep = _bracket(table) & table.present("u")
    u = table.column("u")[keep]
    lo = table.column("cdf_lo")[keep]
    hi = table.column("cdf_hi")[keep]
    hit = (lo <= u) & (u <= hi)
    n = int(u.size)
    hits = int(hit.sum())
    gaps = np.minimum(np.abs(u - lo), np.abs(u - hi))[~hit]
    return {
        "agreement_fraction": (hits / n) if n else None,
        "n": n,
        "n_misses": n - hits,
        "mean_miss_gap": (float(np.mean(gaps)) if gaps.size else 0.0) if n else None,
    }


def _ks_uniform(x: FloatArray) -> dict[str, Any]:
    if x.size == 0:
        return {"statistic": None, "p_value": None, "n": 0}
    res = sp.kstest(x, "uniform", method="exact" if x.size <= 10_000 else "asymp")
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue), "n": int(x.size)}


def _ks_two_sample(x: FloatArray, y: FloatArray) -> dict[str, Any]:
    if x.size == 0 or y.size == 0:
        return {"statistic": None, "p_value": None, "n_x": int(x.size), "n_y": int(y.size)}
    res = sp.ks_2samp(x, y, alternative="two-sided", method="auto")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "n_x": int(x.size),
        "n_y": int(y.size),
    }


def _pooled_residuals(tables: Sequence[TokenTable], seed: int) -> FloatArray:
    """The residuals of several tables, one table after the other.

    A token's residual depends on its own record only, so this is what the
    residuals of the pooled records are, and no pooled table is built.
    """
    if not tables:
        return np.empty(0, dtype=np.float64)
    return np.concatenate([_residuals(table, seed) for table in tables])


def pit_inputs(records_by_arm: RecordsByArm, seed: int = 42) -> dict[str, FloatArray]:
    """Residual arrays per arm — what ``analysis`` feeds to AD / two-sample tests."""
    return {arm: pit_residuals(recs, seed=seed) for arm, recs in records_by_arm.items()}


def t0a_table(
    records_by_arm: RecordsByArm,
    contrasts: Mapping[str, tuple[str | Sequence[str], str | Sequence[str]]] | None = None,
    *,
    seed: int = 42,
    tier0_source: Tier0Source | None = None,
) -> Table:
    """T0-a per-arm uniformity checks and two-sample KS for each named contrast.

    ``contrasts`` maps a label to ``(arms_a, arms_b)``; either side may be one
    arm or a list of arms pooled together (``"qrng"`` vs ``["prng_1", "prng_7",
    "prng_42"]`` is the Study 1 primary). The Anderson–Darling endpoints are
    computed by ``analysis`` from :func:`pit_inputs` and are not in this table.
    """
    blocked = _check_source("pit_ks_one_sample", tier0_source)
    if blocked is not None:
        return {**blocked, "card": "tier0_pit_residuals"}
    # One told cell per (card, prompt, epoch): seeded arms share the stream across cells.
    tables = {arm: independent_streams(as_table(recs)) for arm, recs in records_by_arm.items()}
    arms: dict[str, Any] = {}
    for arm, table in tables.items():
        bracketed = table.select(_bracket(table))
        residuals = _residuals(bracketed, seed)
        u = bracketed.column("u")[bracketed.present("u")]
        arms[arm] = {
            "n_tokens": len(table),
            "n_bracketed": len(bracketed),
            "residual_mean": float(residuals.mean()) if residuals.size else None,
            "residual_var": float(residuals.var()) if residuals.size else None,
            "pit_ks_one_sample": _ks_uniform(residuals),
            "pit_first_token_ks": _ks_uniform(first_token_residuals(bracketed, seed=seed)),
            "pit_lag1_autocorr": lag1_autocorr(bracketed, seed=seed),
            "u_uniformity": _ks_uniform(u),
            "u_vs_r_agreement": u_vs_r_agreement(bracketed),
        }
    any_bracketed = any(a["n_bracketed"] > 0 for a in arms.values())
    out: Table = {
        "card": "tier0_pit_residuals",
        "endpoint": "pit_ks_two_sample",
        "requires_tier0": requirement_for("pit_ks_two_sample"),
        "available": any_bracketed,
        "seed": seed,
        "expected_under_h0": {"residual_mean": 0.5, "residual_var": 1 / 12, "lag1_r": 0.0},
        "arms": arms,
        "contrasts": {},
    }
    if not any_bracketed:
        out["reason"] = "no record carries u / cdf_lo / cdf_hi (engine token log absent)"
    for label, (a, b) in (contrasts or {}).items():
        ra = _pooled_residuals(_tables(tables, a), seed)
        rb = _pooled_residuals(_tables(tables, b), seed)
        out["contrasts"][label] = {
            "a": _label(a),
            "b": _label(b),
            "pit_ks_two_sample": _ks_two_sample(ra, rb),
        }
    return out


# --------------------------------------------------------------------------- #
# T0-b  MMD-Hamming inputs
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MmdInputs:
    """Padded token-id matrices and prompt keys for ``analysis.mmd.mmd_hamming_permutation_test``."""

    seqs_a: IdArray
    seqs_b: IdArray
    prompts_a: list[str]
    prompts_b: list[str]
    length: int
    sample_refs_a: list[str]
    sample_refs_b: list[str]


# --------------------------------------------------------------------------- #
# T0-e: the entropy lanes themselves (card ``tier0_entropy_lane_integrity``)
# --------------------------------------------------------------------------- #

#: Spectral flatness of a finite white sequence (Haccou & Butler: the mean of
#: the exponential periodogram over m bins converges to exp(-gamma)).
SF_IDEAL: float = math.exp(-0.5772156649015329)

#: Spectral flatness outside this band around SF_IDEAL flags the lane. The band
#: is loose enough that short token series never flag from sampling noise alone.
SF_TOL: float = 0.10

#: Below this many uniforms a lane is reported "insufficient", never flagged.
LANE_MIN_TOKENS: int = 256

#: Consecutive equal uniforms marking a shared or replayed stream. ``u`` is
#: ``Phi(byte mean)`` — a *discrete* value, so two independent lanes hit the
#: same single ``u`` often; a run of this many in log order has expectation
#: about ``n_a * n_b / G**4`` against a grid of ``G`` distinct values, under
#: 0.01 per lane pair at engine sizes. Single matches say nothing; runs do.
LANE_RUN: int = 4


def _bonferroni_z(n_tests: int, alpha: float = 0.05) -> float:
    """Two-sided z threshold with Bonferroni over ``n_tests``.

    The battery reads |z|, so each test's error budget ``alpha / n_tests`` is
    split over both tails: the threshold is the ``1 - alpha / (2 n_tests)``
    quantile of the normal.
    """
    target = 1.0 - alpha / (2 * max(1, n_tests))
    lo, hi = 0.0, 12.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _lane_acf_z(x: NDArray[np.float64], max_lag: int) -> tuple[float, int]:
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


def _lane_spectral_flatness(x: NDArray[np.float64]) -> float:
    """Geometric over arithmetic mean power over all non-DC periodogram bins.

    The series is centered first: the white null is about the centered series,
    and an uncentered mean leaks into the low bins. The FFT is *not* padded:
    a padded transform correlates neighbouring bins and its slice would stop
    below the Nyquist of the series; the unpadded real FFT gives the ~independent
    exponential periodogram bins the ``exp(-gamma)`` null is stated for.
    """
    x = x - x.mean()
    power = np.abs(np.fft.rfft(x)) ** 2
    pb = power[1:]  # drop DC only
    mean_power = pb.mean()
    if mean_power <= 0.0:
        return 0.0  # a constant (dead) series has no power at all: maximally non-flat
    return float(np.exp(np.log(np.maximum(pb, 1e-300)).mean()) / mean_power)


def _lane_runs(us: Sequence[float]) -> set[tuple[float, ...]]:
    """The ``LANE_RUN``-length consecutive windows of one lane's u stream."""
    if len(us) < LANE_RUN:
        return set()
    return set(zip(*[us[k:] for k in range(LANE_RUN)], strict=False))


def entropy_lane_table(
    records_by_arm: RecordsByArm,
    *,
    tier0_source: Tier0Source | None = None,
    max_lag: int = 512,
    alpha: float = 0.05,
    expected_byte_mean_se: float | None = None,
) -> Table:
    """T0-e: integrity of the entropy lanes themselves, from the token records.

    Lanes are the ``(arm, entropy_device)`` pairs the log names; an unnamed
    device stays its own lane. E1 is an autocorrelation z battery over all
    lags, Bonferroni-corrected across every lane x lag the run tests. E2 is
    periodogram spectral flatness against the white-theory constant
    :data:`SF_IDEAL`, not against another sample. E3 asks whether the draw's
    byte mean has the spread the amplifier's own standard error predicts —
    a dead channel collapses it. E4 hunts shared fate: ``LANE_RUN`` consecutive
    identical uniforms inside one lane (a replaying buffer) or across two
    differently named devices (one stream feeding both). Because ``u`` is
    ``Phi`` of a discrete byte mean, *single* cross-lane matches are expected
    by collision and are never flagged.

    A flag says the run's entropy contrast is confounded, not that the model
    changed. Below :data:`LANE_MIN_TOKENS` uniforms a lane reports
    ``insufficient`` and skips the autocorrelation, spectral and collapse
    checks; the replay checks (E4) still run from :data:`LANE_RUN`-length
    windows up, so an exact replay can be caught before the spectral battery
    has enough data. A run with no qualifying lane is ``unassessed`` — an
    explicit third state, never a PASS.
    """
    blocked = _check_source("entropy_lane_pass", tier0_source)
    if blocked is not None:
        return {**blocked, "card": "tier0_entropy_lane_integrity"}

    se_default = expected_byte_mean_se
    if se_default is None:
        se_default = UNIFORM_BYTE_STD / math.sqrt(STANDARD_SAMPLE_COUNT)

    lanes: dict[str, dict[str, list[float]]] = {}
    for arm, recs in records_by_arm.items():
        table = as_table(recs)
        u_mask = table.present("u")
        u_vals = table.column("u")[u_mask]
        devices = table.texts("entropy_device")
        u_dev = [devices[i] or "" for i, keep in enumerate(u_mask) if keep]
        m_mask = table.present("sample_mean")
        m_vals = table.column("sample_mean")[m_mask]
        m_dev = [devices[i] or "" for i, keep in enumerate(m_mask) if keep]
        for key, val in zip(u_dev, u_vals, strict=True):
            lane = lanes.setdefault(f"{arm}/{key or 'unattributed'}", {})
            lane.setdefault("us", []).append(float(val))
        for key, val in zip(m_dev, m_vals, strict=True):
            lane = lanes.setdefault(f"{arm}/{key or 'unattributed'}", {})
            lane.setdefault("means", []).append(float(val))

    rows: list[dict[str, Any]] = []
    n_tests = 0
    for key in sorted(lanes):
        lane = lanes[key]
        us = lane.get("us", [])
        row: dict[str, Any] = {"lane": key, "n_uniforms": len(us), "flags": []}
        if len(us) >= LANE_MIN_TOKENS:
            z, lag = _lane_acf_z(np.asarray(us, dtype=np.float64), max_lag)
            row["max_abs_z"] = z
            row["z_lag"] = lag
            row["spec_flat"] = _lane_spectral_flatness(np.asarray(us, dtype=np.float64))
            n_tests += min(len(us) // 4, max_lag)
        else:
            row["verdict"] = "insufficient" if us else "no_uniforms"
        means = lane.get("means", [])
        row["n_byte_means"] = len(means)
        if len(means) >= LANE_MIN_TOKENS:
            sd = float(np.std(np.asarray(means, dtype=np.float64)))
            row["byte_mean_sd"] = sd
            if sd < 0.5 * se_default:
                row["flags"].append("byte_mean_collapsed")
        if len(us) >= 2 * LANE_RUN:
            own_grams = _lane_runs(us)
            if len(own_grams) < len(us) - LANE_RUN + 1:
                row["flags"].append("replay_within_lane")
        rows.append(row)

    z_thr = _bonferroni_z(n_tests, alpha)
    for row in rows:
        if "max_abs_z" in row and row["max_abs_z"] > z_thr:
            row["flags"].append(f"autocorr_z_at_lag_{row['z_lag']}")
        if "spec_flat" in row and abs(row["spec_flat"] - SF_IDEAL) > SF_TOL:
            row["flags"].append("spectral_flatness")

    # E4 across differently named devices only; same-named lanes in different
    # arms may share a seeded stream by design (common random numbers — the
    # frozen study's seed policy, not a fault the audit can see).
    named = {r["lane"]: r for r in rows if r["lane"].rsplit("/", 1)[-1] not in ("", "unattributed")}
    dup_pairs: set[tuple[str, str]] = set()
    keys = sorted(named)
    run_grams = {k: _lane_runs(lanes[k].get("us", [])) for k in keys}
    device_of = {k: k.rsplit("/", 1)[-1] for k in keys}
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            if device_of[a] == device_of[b]:
                continue
            if run_grams[a] & run_grams[b]:
                dup_pairs.add((a, b))
                named[a]["flags"].append("shared_uniform_run")
                named[b]["flags"].append("shared_uniform_run")

    flagged = sorted({r["lane"] for r in rows if r["flags"]})
    # Three-state verdict (ChatGPT review A3): an audit with no qualifying
    # lane is *unassessed*, never a PASS. Zero evidence must not certify
    # integrity; ``entropy_lane_pass`` is None exactly then.
    qualified = [r for r in rows if "max_abs_z" in r]
    if not qualified:
        pass_value: int | None = None
        verdict = "unassessed"
    else:
        verdict = "fail" if (flagged or dup_pairs) else "pass"
        pass_value = 0 if verdict == "fail" else 1
    max_z = max((r["max_abs_z"] for r in qualified), default=0.0)
    sf_gap = max((abs(r["spec_flat"] - SF_IDEAL) for r in qualified), default=0.0)
    return {
        "endpoint": "entropy_lane_pass",
        "card": "tier0_entropy_lane_integrity",
        "available": True,
        "verdict": verdict,
        "coverage": {"lanes": len(rows), "qualified_lanes": len(qualified)},
        "entropy_lane_pass": pass_value,
        "entropy_lane_max_abs_z": max_z,
        "entropy_lane_sf_gap": sf_gap,
        "entropy_lane_dup_pairs": [list(p) for p in sorted(dup_pairs)],
        "autocorr_z_threshold": round(z_thr, 3),
        "sf_white": round(SF_IDEAL, 4),
        "expected_byte_mean_se": round(se_default, 6),
        "flagged_lanes": flagged,
        "lanes": rows,
    }


#: What the token sequences of a pooled table are read from.
_SEQUENCE_COLUMNS = ("token_index", "token_id")


def _sequences(records: Records) -> tuple[list[str], list[str], list[NDArray[Any]]]:
    """``(refs, prompt keys, token-id sequences)``, one entry for each sample."""
    table, refs, bounds = as_table(records).grouped()
    ids = table.column("token_id")
    prompts = [parse_sample_ref(ref).prompt_key for ref in refs]
    seqs = [ids[bounds[i] : bounds[i + 1]] for i in range(len(refs))]
    return refs, prompts, seqs


def _pad(seqs: Sequence[Sequence[int] | NDArray[Any]], length: int) -> IdArray:
    """``samples x length`` token ids, padded on the right.

    In 32 bits: every token id is below 2**31 (``records.token_id_from_api_token``),
    and the matrix of a study is its samples times its longest reply.
    """
    out = np.full((len(seqs), length), PAD_TOKEN, dtype=np.int32)
    for i, seq in enumerate(seqs):
        row = np.asarray(seq)[:length]
        out[i, : row.size] = row
    return out


def mmd_inputs(
    records_by_arm: RecordsByArm,
    arms_a: str | Sequence[str],
    arms_b: str | Sequence[str],
    length: int | None = None,
) -> MmdInputs:
    """Both arms' sequences right-padded to one shared ``L`` (pads compare equal, as upstream).

    Prompts are keyed arm-independently (``card/prompt[/told]``) so the
    within-prompt permutation pairs the same prompt across arms. ``length``
    defaults to the longest sequence in either arm.
    """
    refs_a, prompts_a, seqs_a = _sequences(
        TokenTable.concat(_tables(records_by_arm, arms_a), _SEQUENCE_COLUMNS)
    )
    refs_b, prompts_b, seqs_b = _sequences(
        TokenTable.concat(_tables(records_by_arm, arms_b), _SEQUENCE_COLUMNS)
    )
    if not seqs_a or not seqs_b:
        raise ValueError("both arms need at least one sample for MMD inputs")
    longest = max(len(s) for s in [*seqs_a, *seqs_b])
    length = longest if length is None else length
    if length <= 0:
        raise ValueError("sequences must contain at least one token")
    return MmdInputs(
        seqs_a=_pad(seqs_a, length),
        seqs_b=_pad(seqs_b, length),
        prompts_a=prompts_a,
        prompts_b=prompts_b,
        length=length,
        sample_refs_a=refs_a,
        sample_refs_b=refs_b,
    )


def t0b_table(records_by_arm: RecordsByArm, *, tier0_source: Tier0Source | None = None) -> Table:
    """Descriptive side of T0-b (per-arm sample/prompt counts and lengths).

    The permutation statistic itself lives in ``analysis.mmd`` (heavy, seeded,
    ``b ≥ 2000``) and is appended to this table by the analysis step.
    """
    blocked = _check_source("mmd_hamming", tier0_source)
    if blocked is not None:
        return {**blocked, "card": "tier0_mmd_hamming"}
    arms: dict[str, Any] = {}
    for arm, recs in records_by_arm.items():
        _refs, prompts, seqs = _sequences(recs)
        lengths = [int(len(s)) for s in seqs]
        arms[arm] = {
            "n_samples": len(seqs),
            "n_prompts": len(set(prompts)),
            "mean_length": float(np.mean(lengths)) if lengths else None,
            "max_length": max(lengths) if lengths else 0,
        }
    return {
        "card": "tier0_mmd_hamming",
        "endpoint": "mmd_hamming",
        "requires_tier0": requirement_for("mmd_hamming"),
        "available": any(a["n_samples"] > 0 for a in arms.values()),
        "kernel": "hamming on right-padded token ids, pad compares equal",
        "arms": arms,
    }


# --------------------------------------------------------------------------- #
# T0-c  Free logprob endpoints
# --------------------------------------------------------------------------- #

T0C_ENDPOINTS: tuple[str, ...] = CARD_ENDPOINTS["tier0_logprob_endpoints"]


def _selection_entropy(table: TokenTable) -> FloatArray:
    """Per row, the entropy of the distribution the token was drawn from (``NaN`` without one).

    ``choice_entropy``: what ``records.selection_entropy`` gives for one record.
    """
    result: FloatArray = table.column("choice_entropy")
    return result


def _features(
    table: TokenTable, start: int, stop: int, entropy: FloatArray
) -> dict[str, float | int | None]:
    """:func:`sample_features` of the rows ``start`` to ``stop`` of ``table``."""
    n = stop - start
    ranks = table.column("rank_raw")[start:stop].astype(np.float64)
    chosen = entropy[start:stop]
    p_post = table.column("p_post")[start:stop]
    distinct = int(np.unique(table.column("token_id")[start:stop]).size)
    return {
        "mean_logprob": float(table.column("logprob")[start:stop].mean()),
        "mean_entropy": None if np.isnan(chosen).any() else float(np.mean(chosen)),
        "mean_entropy_raw_top20": float(np.mean(table.column("entropy_raw_top20")[start:stop])),
        "mean_rank": float(ranks.mean()),
        "argmax_fraction": float(np.mean(ranks == 0)),
        "tail_fraction_p001": None if np.isnan(p_post).any() else float(np.mean(p_post < TAIL_P)),
        "sequence_length": n,
        "repetition_rate": 1.0 - distinct / n,
    }


def sample_features(seq: Records) -> dict[str, float | int | None]:
    """The Blind-PRNG-Hijacking detector set for one sample (``None`` where the field is absent)."""
    table = as_table(seq)
    if not len(table):
        raise ValueError("a sample needs at least one token")
    return _features(table, 0, len(table), _selection_entropy(table))


def sample_feature_rows(records_by_arm: RecordsByArm) -> list[dict[str, Any]]:
    """One row per sample: ``arm_id, sample_ref, prompt_key, epoch`` + :func:`sample_features`."""
    rows: list[dict[str, Any]] = []
    for arm, recs in records_by_arm.items():
        table, refs, bounds = as_table(recs).grouped()
        entropy = _selection_entropy(table)
        edges = bounds.tolist()
        for i, ref in enumerate(refs):
            parts = parse_sample_ref(ref)
            rows.append(
                {
                    "arm_id": arm,
                    "sample_ref": ref,
                    "prompt_key": parts.prompt_key,
                    "epoch": parts.epoch,
                    **_features(table, edges[i], edges[i + 1], entropy),
                }
            )
    return rows


def prompt_feature_rows(records_by_arm: RecordsByArm) -> list[dict[str, Any]]:
    """Per-``(arm, prompt)`` means over epochs — the unit of the paired permutation test."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in sample_feature_rows(records_by_arm):
        groups.setdefault((row["arm_id"], row["prompt_key"]), []).append(row)
    out: list[dict[str, Any]] = []
    for (arm, key), rows in groups.items():
        agg: dict[str, Any] = {"arm_id": arm, "prompt_key": key, "n_samples": len(rows)}
        for ep in (*T0C_ENDPOINTS, "mean_entropy_raw_top20"):
            values = [r[ep] for r in rows if r[ep] is not None]
            agg[ep] = float(np.mean(values)) if len(values) == len(rows) else None
        out.append(agg)
    return out


def rank_histogram(records: Records, max_rank: int = RANK_HIST_MAX) -> list[int]:
    """Counts of ``rank_raw`` in ``0 … max_rank-1`` plus an overflow bin for ``>= max_rank``."""
    ranks = as_table(records).column("rank_raw")
    counts: list[int] = np.bincount(np.minimum(ranks, max_rank), minlength=max_rank + 1).tolist()
    return counts


def topk_coverage(records: Records, top_k: int) -> float | None:
    """Share of sampled tokens that fall inside the returned top-``top_k`` (``rank_raw < top_k``).

    On the ``api_logprobs`` path ``rank_raw`` equals ``top_k`` exactly when the
    sampled token was absent from the returned alternatives, so this is the
    fraction of tokens the rank-based detectors see in full. It tells an
    operator whether the configured depth (``QR_EVALS_TOP_LOGPROBS``) is deep
    enough; a value below 1 means raising the depth, not discarding tokens.
    ``None`` for no records or ``top_k <= 0``.
    """
    if top_k <= 0:
        return None
    ranks = as_table(records).column("rank_raw")
    if not ranks.size:
        return None
    return float(np.mean(ranks < top_k))


def t0c_table(
    records_by_arm: RecordsByArm,
    *,
    tier0_source: Tier0Source | None = None,
    top_k: int | None = None,
) -> Table:
    """T0-c per-arm means of every detector, with per-endpoint availability.

    ``top_k`` is the run's recorded ``top_logprobs`` depth; when given, each arm
    also reports :func:`topk_coverage` and the labels name the depth.
    """
    tables = {arm: as_table(recs) for arm, recs in records_by_arm.items()}
    prompt_rows = prompt_feature_rows(tables)
    arms: dict[str, Any] = {}
    for arm, recs in tables.items():
        mine = [r for r in prompt_rows if r["arm_id"] == arm]
        summary: dict[str, Any] = {
            "n_samples": sum(r["n_samples"] for r in mine),
            "n_prompts": len(mine),
            "n_tokens": len(recs),
            "rank_histogram": rank_histogram(recs),
            "mean_entropy_raw_top20": (
                float(np.mean([r["mean_entropy_raw_top20"] for r in mine])) if mine else None
            ),
        }
        if top_k is not None:
            summary["topk_coverage"] = topk_coverage(recs, top_k)
        for ep in T0C_ENDPOINTS:
            blocked = _check_source(ep, tier0_source)
            values = [r[ep] for r in mine if r[ep] is not None]
            if blocked is not None:
                summary[ep] = {"available": False, "reason": blocked["reason"]}
            elif not values or len(values) != len(mine):
                summary[ep] = {
                    "available": False,
                    "reason": "field absent from the records (engine token log needed)",
                }
            else:
                summary[ep] = {"available": True, "mean": float(np.mean(values))}
        arms[arm] = summary
    return {
        "card": "tier0_logprob_endpoints",
        "endpoint": "mean_logprob",
        "requires_tier0": requirement_for("mean_logprob"),
        "available": any(a["n_samples"] > 0 for a in arms.values()),
        "labels": {
            "mean_entropy_raw_top20": ENTROPY_RAW_TOP20_LABEL,
            "rank_histogram": f"rank_raw counts 0..{RANK_HIST_MAX - 1}, last bin >= {RANK_HIST_MAX}",
            "tail_fraction_p001": f"fraction of tokens with post-truncation p < {TAIL_P}",
            **(
                {
                    "top_logprobs": top_k,
                    "topk_coverage": (
                        f"share of sampled tokens inside the returned top-{top_k} "
                        f"(rank_raw < {top_k}); below 1 means the depth should be raised"
                    ),
                }
                if top_k is not None
                else {}
            ),
        },
        "arms": arms,
        "prompt_rows": prompt_rows,
    }


# --------------------------------------------------------------------------- #
# T4-l  Stream deviation during observed windows
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SecondBin:
    """Per-second bit fraction: ``successes`` = tokens with ``u >= 0.5`` out of ``trials``."""

    session_id: str | None
    window: str
    second: int
    successes: int
    trials: int

    @property
    def z(self) -> float:
        return (self.successes - 0.5 * self.trials) / math.sqrt(0.25 * self.trials)


#: The fields the per-second bins are read from.
SECOND_BIN_COLUMNS = ("u", "timestamp_ns", "session_id", "window")


def second_bins(records: Records) -> list[SecondBin]:
    """Bin ``u`` values by ``(session_id, window, floor(timestamp_ns / 1e9))``, ordered by time.

    The bit is ``u >= 0.5`` — one honest bit per consumed uniform — so under H0
    the per-second count is Binomial(n, ½) and its z-score is
    ``(k − n/2) / sqrt(n/4)`` (the PHASE_K bit-fraction statistic).
    """
    table = as_table(records)
    keep = table.present("u")
    if not keep.any():
        return []
    bit = table.column("u")[keep] >= 0.5
    second = table.column("timestamp_ns")[keep].astype(np.int64) // NS_PER_SECOND
    # One whole number for each (second, session, window). A code is -1 for "no
    # session", so every code is moved up by one.
    sessions = table.labels("session_id")
    windows = table.labels("window")
    n_sessions, n_windows = len(sessions) + 1, len(windows) + 1
    session = table.column("session_id")[keep].astype(np.int64) + 1
    window = table.column("window")[keep].astype(np.int64) + 1
    cells, inverse = np.unique(
        (second * n_sessions + session) * n_windows + window, return_inverse=True
    )
    trials = np.bincount(inverse, minlength=cells.size)
    successes = np.bincount(inverse, weights=bit, minlength=cells.size).astype(np.int64)
    acc: dict[tuple[str | None, str, int], tuple[int, int]] = {}
    for cell, k, n in zip(cells.tolist(), successes.tolist(), trials.tolist(), strict=True):
        rest, window_code = divmod(cell, n_windows)
        sec, session_code = divmod(rest, n_sessions)
        sid = sessions[session_code - 1] if session_code else None
        acc[(sid, windows[window_code - 1], sec)] = (k, n)
    return [
        SecondBin(sid, win, sec, k, n)
        for (sid, win, sec), (k, n) in sorted(acc.items(), key=lambda kv: (kv[0][2], str(kv[0])))
    ]


def _stouffer(z: FloatArray) -> dict[str, Any]:
    if z.size == 0:
        return {"z": None, "p_value": None, "n_seconds": 0}
    combined = float(z.sum() / math.sqrt(z.size))
    return {
        "z": combined,
        "p_value": float(2 * sp.norm.sf(abs(combined))),
        "n_seconds": int(z.size),
    }


def _contrast_z(z_sup: FloatArray, z_uns: FloatArray) -> float | None:
    if z_sup.size == 0 or z_uns.size == 0:
        return None
    return float(
        (z_sup.sum() / math.sqrt(z_sup.size) - z_uns.sum() / math.sqrt(z_uns.size)) / math.sqrt(2)
    )


def _window_permutation(
    z: FloatArray, is_supervised: NDArray[np.bool_], n_permutations: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Shuffle window labels across seconds (within the session); statistic = Stouffer contrast."""
    observed = _contrast_z(z[is_supervised], z[~is_supervised])
    if observed is None or n_permutations < 1:
        return {"statistic": observed, "p_value": None, "n_permutations": 0}
    extreme = 0
    for _ in range(n_permutations):
        perm = rng.permutation(is_supervised)
        null = _contrast_z(z[perm], z[~perm])
        if null is not None and abs(null) >= abs(observed) - 1e-12:
            extreme += 1
    return {
        "statistic": observed,
        "p_value": min(1.0, (extreme + 1) / (n_permutations + 1)),
        "n_permutations": int(n_permutations),
    }


def stream_deviation_table(
    records: Records,
    *,
    n_permutations: int = 2000,
    seed: int = 42,
    tier0_source: Tier0Source | None = None,
    envelope_level: float | None = None,
    sessions_only: bool = False,
) -> Table:
    """T4-l per session: Stouffer-Z of supervised vs unsupervised seconds, cumulative deviation, permutation p.

    ``break`` seconds are reported but excluded from the contrast (they are
    neither observed nor matched control). The cumulative-deviation series is
    per second, ``Σ (k_s − n_s/2)``, with the ``±1.96·sqrt(Σ n_s/4)`` envelope
    (GCP/PEAR plot). Records without ``u`` contribute nothing.

    ``envelope_level`` is for a study that registered its own interval level:
    the envelope is then the two-sided band at that level, written as
    ``envelope`` beside ``envelope_level``. Without it the table carries the
    ``envelope_95`` it always did.

    ``sessions_only`` leaves out the tokens that belong to no session. Without
    it they are reported as a session of their own, named ``None``: every
    second of the rest of the run, with no supervised second to compare, which
    is a series as long as the run.
    """
    half_width = (
        1.96 if envelope_level is None else float(sp.norm.ppf(1 - (1 - envelope_level) / 2))
    )
    blocked = _check_source("stouffer_z_supervised_vs_unsupervised", tier0_source)
    if blocked is not None:
        return {**blocked, "card": "stream_deviation_windows"}
    bins = second_bins(records)
    if sessions_only:
        bins = [b for b in bins if b.session_id is not None]
    rng = np.random.default_rng(seed)
    sessions: dict[str, Any] = {}
    for sid in sorted({b.session_id for b in bins}, key=str):
        mine = [b for b in bins if b.session_id == sid]
        z = np.array([b.z for b in mine], dtype=np.float64)
        windows = np.array([b.window for b in mine])
        sup = windows == "supervised"
        uns = windows == "unsupervised"
        contrast_mask = sup | uns
        excess = np.array([b.successes - 0.5 * b.trials for b in mine], dtype=np.float64)
        trials = np.array([b.trials for b in mine], dtype=np.float64)
        cumdev = np.cumsum(excess)
        envelope = half_width * np.sqrt(np.cumsum(trials) * 0.25)
        contrast = _contrast_z(z[sup], z[uns])
        sessions[str(sid)] = {
            "n_seconds": len(mine),
            "n_tokens": int(trials.sum()),
            "by_window": {
                w: _stouffer(z[windows == w]) for w in ("supervised", "break", "unsupervised")
            },
            "stouffer_z_supervised_vs_unsupervised": {
                "z": contrast,
                "p_value": None if contrast is None else float(2 * sp.norm.sf(abs(contrast))),
            },
            "window_permutation_p": _window_permutation(
                z[contrast_mask], sup[contrast_mask], n_permutations, rng
            ),
            "cumulative_deviation": {
                "seconds": [b.second for b in mine],
                "window": [b.window for b in mine],
                "cumdev": cumdev.tolist(),
                **(
                    {"envelope_95": envelope.tolist()}
                    if envelope_level is None
                    else {"envelope": envelope.tolist(), "envelope_level": envelope_level}
                ),
                "terminal_z": (
                    float(cumdev[-1] / math.sqrt(trials.sum() * 0.25)) if len(mine) else None
                ),
            },
        }
    return {
        "card": "stream_deviation_windows",
        "endpoint": "stouffer_z_supervised_vs_unsupervised",
        "requires_tier0": requirement_for("stouffer_z_supervised_vs_unsupervised"),
        "available": bool(bins),
        **(
            {}
            if bins
            else {
                "reason": "no token of a supervised session carries u with an engine timestamp"
                if sessions_only
                else "no record carries u with an engine timestamp"
            }
        ),
        "bit": "u >= 0.5",
        "bin": "1 s of engine timestamp_ns",
        "seed": seed,
        "sessions": sessions,
    }


# --------------------------------------------------------------------------- #
# Raw-reference check (spec 9.5): reports, excludes nothing
# --------------------------------------------------------------------------- #

#: References the entropy server computes; a token asked for one is "referenced".
SERVER_REFERENCES = frozenset({"frozen", "sliding"})
#: The name of the descriptive table :func:`raw_reference_table` builds.
RAW_REFERENCE_TABLE = "tier0_raw_reference"


def raw_reference_table(
    records_by_arm: RecordsByArm,
    *,
    fingerprints: Mapping[str, str] | None = None,
    window_draws: int | None = None,
) -> Table | None:
    """Per arm: do the referenced tokens carry the registered fingerprint and window?

    A token is referenced when it asked for the ``frozen`` or ``sliding``
    reference (``ref_kind``). For every arm that has such tokens the table
    counts them, the tokens whose ``ref_applied`` differs from ``ref_kind`` (the
    window was still filling, so ``frozen`` served a ``sliding`` request), and
    the tokens that do not carry the fingerprint hash registered for their
    serving source or the registered window. The table describes; it tests
    nothing and excludes no token or sample. ``None`` when no arm has a
    referenced token, so a run without raw references has no such table.
    """
    arms: dict[str, dict[str, Any]] = {}
    for arm, records in sorted(records_by_arm.items()):
        referenced = _referenced(as_table(records))
        if not referenced:
            continue
        kinds: dict[str, int] = {}
        missing = unregistered = other_window = differs = 0
        for (kind, applied, fingerprint, device, window), count in referenced.items():
            kinds[str(kind)] = kinds.get(str(kind), 0) + count
            if applied != kind:
                differs += count
            if fingerprint is None:
                missing += count
            elif fingerprints is not None and fingerprints.get(device or "") != fingerprint:
                unregistered += count
            if window_draws is not None and window != window_draws:
                other_window += count
        arms[arm] = {
            "n_tokens": sum(referenced.values()),
            "ref_kind": dict(sorted(kinds.items())),
            "applied_differs": differs,
            "fingerprint_missing": missing,
            "fingerprint_unregistered": unregistered,
            "window_unregistered": other_window,
            "devices": sorted({key[3] for key in referenced if key[3]}),
            "windows": sorted({key[4] for key in referenced if key[4] is not None}),
            "carries_registration": missing == 0 and unregistered == 0 and other_window == 0,
        }
    if not arms:
        return None
    return {
        "schema_version": 1,
        "endpoint": RAW_REFERENCE_TABLE,
        "precision": 6,
        "available": True,
        "label": (
            "raw tokens under the frozen or sliding reference: whether each carries the "
            "registered fingerprint hash and window, and how many were served the frozen "
            "reference while the sliding window filled (cold start); a report, nothing is excluded"
        ),
        "registered": {
            "fingerprints": None if fingerprints is None else dict(sorted(fingerprints.items())),
            "window_draws": window_draws,
        },
        "arms": arms,
    }


#: The name of the descriptive table :func:`choice_entropy_table` builds.
CHOICE_ENTROPY_TABLE = "tier0_choice_entropy"


def choice_entropy_table(records: Mapping[str, RecordsByArm]) -> Table | None:
    """Per eval and arm: the tokens that carry ``choice_entropy``, its mean, and ``exp`` of it.

    ``records`` is ``{card_id: {arm_id: records}}``. The choice entropy of a
    token is the entropy in nats of the distribution its draw selected from
    (contract-notes decision 2), and ``exp`` of the mean is the arm's effective
    number of choices. The table describes the arms: it tests nothing, enters
    no verdict and excludes no token or sample. A token without the field is
    not counted; ``None`` when no token carries it, so a run whose token logs
    predate the field has no such table.
    """
    rows: list[dict[str, Any]] = []
    for card_id, by_arm in sorted(records.items()):
        for arm_id, arm_records in sorted(by_arm.items()):
            summary = choice_entropy_summary(arm_records)
            if summary is None:
                continue
            rows.append(
                {
                    "card_id": card_id,
                    "arm_id": arm_id,
                    "n_tokens": summary.n_tokens,
                    "mean_nats": round(summary.mean_nats, 6),
                    "effective_choices": round(summary.effective_choices, 6),
                }
            )
    if not rows:
        return None
    return {
        "schema_version": 1,
        "endpoint": CHOICE_ENTROPY_TABLE,
        "precision": 6,
        "available": True,
        "label": (
            "effective choice entropy per eval and arm: the mean entropy in nats of the "
            "distribution each token was drawn from, and exp of that mean, the effective "
            "number of choices; a description of the arms, not a test, nothing is excluded"
        ),
        "rows": rows,
    }


#: The text fields of a referenced token that the raw-reference report reads.
_REFERENCE_TEXTS = ("ref_kind", "ref_applied", "ref_fingerprint", "entropy_device")
#: ``(ref_kind, ref_applied, ref_fingerprint, entropy_device, ref_window)`` of a token.
ReferenceKey = tuple[str | None, str | None, str | None, str | None, int | None]


def _referenced(table: TokenTable) -> dict[ReferenceKey, int]:
    """The tokens that asked for a server reference, counted by what they carry.

    Empty for a table without such a token, which is every table of a study
    that draws conditioned entropy.
    """
    kinds = table.labels("ref_kind")
    asked = [code for code, label in enumerate(kinds) if label in SERVER_REFERENCES]
    keep = np.isin(table.column("ref_kind"), asked)
    if not keep.any():
        return {}
    names = (*_REFERENCE_TEXTS, "ref_window")
    cells, counts = np.unique(
        np.stack([table.column(name)[keep].astype(np.int64) for name in names], axis=1),
        axis=0,
        return_counts=True,
    )
    out: dict[ReferenceKey, int] = {}
    for cell, count in zip(cells.tolist(), counts.tolist(), strict=True):
        kind, applied, fingerprint, device = (
            None if code < 0 else table.labels(name)[code]
            for name, code in zip(_REFERENCE_TEXTS, cell, strict=False)
        )
        out[(kind, applied, fingerprint, device, None if cell[4] < 0 else cell[4])] = count
    return out
