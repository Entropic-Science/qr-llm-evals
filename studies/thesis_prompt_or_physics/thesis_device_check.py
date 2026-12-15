#!/usr/bin/env python
"""A card on its own, with no model attached ("Prompt or Physics?" thesis).

Before the study, each card is characterised by itself: its bytes are read in blocks of the
size the sampler draws per token (4,800 by default, the study's draw size) and turned into
``u`` exactly as qr-sampler's ``zscore_mean`` amplifier does
(``u = Φ((M − μ0) / (σ0 / √N))``). The report says what the card's natural flaws look like,
in the units the study's sampler check uses:

* byte level: mean and standard deviation (with 95% intervals), the bias of each of the
  eight bits, a chi-square test of the 256 byte frequencies, and the lag-1 correlation of
  consecutive bytes and of consecutive block means;
* ``u`` level: the KS distance of the blocks' ``u`` from uniform with its one-sided DKW
  upper bound (the statistic of the thesis check H0), and the mean and standard deviation
  of ``z``;
* the prediction: the KS distance of ``u`` implied by the mean and standard deviation of
  the blocks' ``z`` (``z ~ N(δ, s²)``), with the upper end of its 95% range. This uses every
  block and also catches bytes that are correlated within a block.

Bytes come from a file written by ``thesis_device_dump.py`` (``--bytes``), or, as a fair
reference, from a seeded generator (``--philox-seed``: block ``k`` is
``Philox(key=seed, counter=[0, 0, 0, k])``). The dump's records say which card served the
bytes (``<file>.card``) and how they were conditioned (``<file>.conditioning``); the report
carries both. ``--card`` checks one card on its own and refuses a file that is not that
card's. A raw dump that named a reference has the reference of every draw beside it
(``<file>.reference.jsonl``): ``u`` is then computed against the mean and standard error the
server applied to that draw, as the sampler does, instead of against the ideal byte.

The checks that come before any study is locked (the ``r77`` block of the report), each run
per card:

1. On AES-conditioned bytes the thesis check H0 passes: the KS distance of ``u`` from
   uniform plus its DKW margin is below the tolerance (0.005).
2. Half the card's measured min-entropy of a 16-byte block is at least the bits the
   conditioning serves of each block (40 at the study's 88 discarded). The min-entropy is
   ``block_min_entropy_bits`` of the card's version 2 fingerprint (``--fingerprint``,
   written by Qbert0G's ``characterise.py``). If half of it is below, the report names the
   smallest allowed discard that would satisfy it, and the registered discard is raised to
   match.

    python studies/thesis_prompt_or_physics/thesis_device_check.py --card dragonfly-0 \\
        --bytes dragonfly-0-aes.bin --fingerprint fingerprint.json --out dragonfly-0-aes.json
    python studies/thesis_prompt_or_physics/thesis_device_check.py --philox-seed 42 --blocks 100000 --out reference.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

#: The amplifier's reference of a study with the conditioning block: the mean and
#: the standard deviation of one uniform byte, sqrt((256**2 - 1) / 12). The
#: harness pins the deviation on every arm (models/envelope.py, UNIFORM_BYTE_STD;
#: a test compares the two). Until December 2026 this was 255 / sqrt(12) = 73.612.
POPULATION_MEAN = 127.5
POPULATION_STD = 73.90027063549903
#: The standard draw of a study with the conditioning block (thesis_device_dump.REQUEST_BYTES).
SAMPLE_COUNT = 4_800
TOLERANCE = 0.005
#: Bits of a 16-byte AES block, and the discards a study may register (spec 2.1).
AES_BLOCK_BITS = 128
DISCARD_BITS_ALLOWED = (64, 72, 80, 88, 96, 104, 112, 120)
#: Exact standard deviation of a uniform byte {0..255}: sqrt((256² − 1) / 12).
FAIR_BYTE_SD = math.sqrt((256**2 - 1) / 12)


def blocks_from_file(path: Path, block: int, limit: int | None) -> Iterator[np.ndarray]:
    chunk_blocks = max(1, 2_000_000 // block)
    done = 0
    with path.open("rb") as fh:
        while limit is None or done < limit:
            want = chunk_blocks if limit is None else min(chunk_blocks, limit - done)
            raw = fh.read(want * block)
            n = len(raw) // block
            if n == 0:
                return
            yield np.frombuffer(raw[: n * block], dtype=np.uint8).reshape(n, block)
            done += n


def blocks_from_philox(seed: int, block: int, n_blocks: int) -> Iterator[np.ndarray]:
    chunk = 200
    for start in range(0, n_blocks, chunk):
        rows = [
            np.frombuffer(
                np.random.Generator(np.random.Philox(key=seed, counter=[0, 0, 0, k])).bytes(block),
                dtype=np.uint8,
            )
            for k in range(start, min(n_blocks, start + chunk))
        ]
        yield np.stack(rows)


def predicted_gap(delta: float, scale: float) -> float:
    """``sup_t |Φ((t − δ)/s) − Φ(t)|``: KS distance of ``u`` when ``z ~ N(δ, s²)``."""
    t = np.linspace(-8.0, 8.0, 32_001)
    return float(np.max(np.abs(stats.norm.cdf((t - delta) / scale) - stats.norm.cdf(t))))


def read_record(path: Path, suffix: str) -> str | None:
    """A record the dump wrote beside its file (``.card``, ``.conditioning``), or None."""
    record = path.with_name(path.name + suffix)
    return record.read_text(encoding="utf-8").strip() if record.is_file() else None


def read_references(path: Path) -> list[tuple[float, float]] | None:
    """Per draw, the (mean, standard error) the server applied, from ``<file>.reference.jsonl``.

    None when the dump wrote no such file, or when it named no reference the server applied
    (``ideal``): then ``u`` is computed against the ideal byte.
    """
    record = path.with_name(path.name + ".reference.jsonl")
    if not record.is_file():
        return None
    out: list[tuple[float, float]] = []
    for line in record.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("ref_applied") or not row.get("ref_se"):
            return None
        out.append((float(row["ref_mean"]), float(row["ref_se"])))
    return out


def min_entropy_check(fingerprint: Mapping[str, Any], conditioning: str) -> dict[str, Any]:
    """R77: half the block's measured min-entropy against the bits served of each block."""
    bits = float(fingerprint["block_min_entropy_bits"])
    half = bits / 2
    discard = int(conditioning.split(";")[2]) if conditioning.startswith("aes128;") else 80
    served = AES_BLOCK_BITS - discard
    needed = next((d for d in DISCARD_BITS_ALLOWED if AES_BLOCK_BITS - d <= half), None)
    return {
        "block_min_entropy_bits": bits,
        "half": half,
        "discard_bits": discard,
        "served_bits": served,
        "passed": half >= served,
        "discard_bits_needed": needed,
        "note": (
            "half the min-entropy covers the bits served"
            if half >= served
            else (
                f"raise the registered discard to {needed} bits"
                if needed is not None
                else "no allowed discard serves few enough bits for this card"
            )
        ),
    }


def characterise(
    chunks: Iterator[np.ndarray],
    *,
    mean0: float = POPULATION_MEAN,
    std0: float = POPULATION_STD,
    tolerance: float = TOLERANCE,
    alpha: float = 0.05,
    references: list[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """The card's report. ``references`` gives each block's applied (mean, standard error)."""
    counts = np.zeros(256, dtype=np.int64)
    lag_sum = 0.0
    lag_n = 0
    prev_last: int | None = None
    block_means: list[np.ndarray] = []
    block = None
    for chunk in chunks:
        block = chunk.shape[1]
        counts += np.bincount(chunk.ravel(), minlength=256)
        flat = chunk.ravel().astype(np.float64) - 127.5
        lag_sum += float(np.dot(flat[:-1], flat[1:]))
        lag_n += flat.size - 1
        if prev_last is not None:
            lag_sum += (prev_last - 127.5) * flat[0]
            lag_n += 1
        prev_last = int(chunk.ravel()[-1])
        block_means.append(chunk.mean(axis=1))
    if block is None:
        raise SystemExit("no complete block of bytes")
    n_bytes = int(counts.sum())
    values = np.arange(256, dtype=np.float64)
    mean = float(np.dot(counts, values) / n_bytes)
    var = float(np.dot(counts, (values - mean) ** 2) / (n_bytes - 1))
    sd = math.sqrt(var)
    fourth = float(np.dot(counts, (values - mean) ** 4) / n_bytes)
    kurt = fourth / var**2
    se_mean = sd / math.sqrt(n_bytes)
    se_sd = sd * math.sqrt(max(kurt - 1.0, 0.0) / (4.0 * n_bytes))
    zq = float(stats.norm.ppf(1 - alpha / 2))
    bits = []
    for b in range(8):
        ones = int(counts[((np.arange(256) >> b) & 1).astype(bool)].sum())
        p = ones / n_bytes
        bits.append({"bit": b, "p_one": p, "z": (p - 0.5) / math.sqrt(0.25 / n_bytes)})
    chi = stats.chisquare(counts)
    m = np.concatenate(block_means)
    sem0 = std0 / math.sqrt(block)
    if references is not None:
        if len(references) < m.size:
            raise SystemExit(
                f"the reference file has {len(references)} draws for {m.size} blocks of bytes"
            )
        ref = np.asarray(references[: m.size], dtype=np.float64)
        z = (m - ref[:, 0]) / ref[:, 1]
    else:
        z = (m - mean0) / sem0
    u = stats.norm.cdf(z)
    ks = stats.kstest(u, "uniform", method="asymp")
    dkw = math.sqrt(math.log(2 / alpha) / (2 * u.size))
    lag_means = float(np.corrcoef(m[:-1], m[1:])[0, 1]) if m.size > 2 else None

    def gap(mu: float, sigma: float) -> float:
        return predicted_gap((mu - mean0) / sem0, sigma / std0)

    # From the bytes, assuming they are independent within a block.
    corners = [
        gap(mu, sg)
        for mu in (mean - zq * se_mean, mean + zq * se_mean)
        for sg in (sd - zq * se_sd, sd + zq * se_sd)
    ]
    # From the blocks' z directly: catches within-block dependence as well.
    mean_z = float(np.mean(z))
    sd_z = float(np.std(z, ddof=1))
    se_mz = sd_z / math.sqrt(z.size)
    se_sz = sd_z / math.sqrt(2.0 * (z.size - 1))
    z_corners = [
        predicted_gap(dz, sz)
        for dz in (mean_z - zq * se_mz, mean_z + zq * se_mz)
        for sz in (sd_z - zq * se_sz, sd_z + zq * se_sz)
    ]
    predicted = predicted_gap(mean_z, sd_z)
    predicted_upper = max(z_corners)
    measured_upper = float(ks.statistic) + dkw
    return {
        "schema_version": 1,
        "block_size": int(block),
        "n_blocks": int(m.size),
        "n_bytes": n_bytes,
        "amplifier": {"population_mean": mean0, "population_std": std0},
        "bytes": {
            "mean": mean,
            "mean_ci": [mean - zq * se_mean, mean + zq * se_mean],
            "sd": sd,
            "sd_ci": [sd - zq * se_sd, sd + zq * se_sd],
            "fair_sd": FAIR_BYTE_SD,
            "bits": bits,
            "max_bit_bias": max(abs(b["p_one"] - 0.5) for b in bits),
            "chi_square": float(chi.statistic),
            "chi_square_p": float(chi.pvalue),
            "lag1_bytes": lag_sum / lag_n / var if lag_n else None,
            "lag1_block_means": lag_means,
        },
        "u": {
            "ks_distance": float(ks.statistic),
            "ks_p_exact_uniform": float(ks.pvalue),
            "dkw_margin": dkw,
            "upper_bound": measured_upper,
            "mean_z": mean_z,
            "mean_z_ci": [mean_z - zq * se_mz, mean_z + zq * se_mz],
            "sd_z": sd_z,
            "sd_z_ci": [sd_z - zq * se_sz, sd_z + zq * se_sz],
        },
        "prediction": {
            "ks_distance": predicted,
            "ks_distance_upper": predicted_upper,
            "from_bytes_if_independent": {
                "z_shift": (mean - mean0) / sem0,
                "z_scale": sd / std0,
                "ks_distance": gap(mean, sd),
                "ks_distance_upper": max(corners),
            },
            "note": "z ~ N(δ, s²); δ and s from the blocks' z (their 95% ranges give the upper end)",
        },
        "u_against": "the reference applied to each draw" if references else "the ideal byte",
        "tolerance": tolerance,
        "within_tolerance": bool(predicted_upper < tolerance),
        "h0": {
            "statistic": "KS distance of u from uniform + DKW margin (the thesis check H0)",
            "upper_bound": measured_upper,
            "passed": bool(measured_upper < tolerance),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bytes", type=Path, help="file written by thesis_device_dump.py")
    source.add_argument("--philox-seed", type=int, help="fair reference: a seeded generator")
    parser.add_argument(
        "--card", help="the card the file must hold (its .card record); checks one card"
    )
    parser.add_argument(
        "--fingerprint",
        type=Path,
        help="the card's version 2 fingerprint: half its block min-entropy against the bits served",
    )
    parser.add_argument("--blocks", type=int, help="blocks to read (default: the whole file)")
    parser.add_argument("--block-size", type=int, default=SAMPLE_COUNT)
    parser.add_argument("--population-mean", type=float, default=POPULATION_MEAN)
    parser.add_argument("--population-std", type=float, default=POPULATION_STD)
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    card: str | None = None
    conditioning = "raw"
    references = None
    if args.bytes is not None:
        card = read_record(args.bytes, ".card") or None
        conditioning = read_record(args.bytes, ".conditioning") or "raw"
        if args.card is not None and card != args.card:
            raise SystemExit(
                f"error: {args.bytes} holds bytes of {card or 'no pinned card'!r}, not "
                f"{args.card!r}; dump each card with thesis_device_dump.py --card"
            )
        if conditioning == "raw":
            references = read_references(args.bytes)
        chunks = blocks_from_file(args.bytes, args.block_size, args.blocks)
        origin = str(args.bytes)
    else:
        if args.card is not None:
            raise SystemExit("error: --card needs --bytes")
        chunks = blocks_from_philox(args.philox_seed, args.block_size, args.blocks or 10_000)
        origin = f"philox seed {args.philox_seed}"
    report = characterise(
        chunks,
        mean0=args.population_mean,
        std0=args.population_std,
        tolerance=args.tolerance,
        references=references,
    )
    report["source"] = origin
    report["card"] = card
    report["conditioning"] = conditioning
    r77: dict[str, Any] = {"card": card, "conditioning": conditioning}
    if conditioning.startswith("aes128;"):
        r77["h0_on_aes_bytes"] = report["h0"]
    if args.fingerprint is not None:
        fingerprint = json.loads(args.fingerprint.read_text(encoding="utf-8"))
        r77["min_entropy"] = min_entropy_check(fingerprint, conditioning)
    report["r77"] = r77
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
