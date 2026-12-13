"""Token records as columns (audit E-01).

A study has tens of millions of token records, and the analysis used to hold
each as an object. A :class:`TokenTable` holds them as one array for each
field. These tests hold the table to what the analysis relies on: nothing is
lost, order is kept, a slice costs no memory, and every measurement gives the
value it gave on a list of records, to the last digit.
"""

from __future__ import annotations

import hashlib
import math
import random
import tracemalloc
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from qr_llm_evals.tier0 import endpoints
from qr_llm_evals.tier0.records import (
    choice_entropy_summary,
    group_by_sample,
    independent_streams,
    parse_sample_ref,
    selection_entropy,
    token_sequences,
)
from qr_llm_evals.tier0.schema import Tier0Record
from qr_llm_evals.tier0.table import COLUMN_KINDS, SAMPLE, TokenTable, TokenTableBuilder, as_table

FP = "f" * 64
TOLD = (None, "told_nothing", "told_qrng", "told_prng")


def _records(seed: int, *, arm: str = "qrng", samples: int = 40) -> list[Tier0Record]:
    """Records with every kind of field, set on some samples and not on others."""
    rng = random.Random(seed)
    out: list[Tier0Record] = []
    for sample in range(samples):
        told = TOLD[sample % len(TOLD)]
        ref = f"{arm}/card{sample % 3}/p{sample % 7}/{sample // 7}" + (f"/{told}" if told else "")
        engine = sample % 5 != 0  # one sample in five has API-path records: no u, no bracket
        raw = sample % 4 == 1  # a raw draw under a server reference
        session = f"sess_{sample % 2}" if sample % 6 == 0 else None
        for index in range(rng.randint(1, 30)):
            lo = rng.random() * 0.5
            hi = lo + rng.random() * 0.5
            # One token in twenty was not chosen by its u.
            u = (lo + rng.random() * (hi - lo)) if rng.random() > 0.05 else rng.random()
            out.append(
                Tier0Record(
                    sample_ref=ref,
                    token_index=index,
                    token_id=rng.choice([7, 11, 13, rng.randrange(2**31)]),
                    logprob=-rng.random() * 4,
                    rank_raw=rng.choice([0, 0, 0, 1, 2, 25]),
                    p_post=rng.choice([0.004, rng.random()]) if engine else None,
                    rank_post=rng.randrange(3) if engine else None,
                    n_candidates=rng.randrange(1, 50) if engine else None,
                    entropy_post=rng.random() if sample % 9 == 2 else None,
                    entropy_raw_top20=rng.random() * 2,
                    temperature=1.2 if engine else None,
                    u=u if engine else None,
                    cdf_lo=lo if engine else None,
                    cdf_hi=hi if engine else None,
                    top_entries=[(7, 0.75), (11, 0.25)] if index == 0 else None,
                    timestamp_ns=1_797_000_000_000_000_000 + sample * 10**9 + index * 4 * 10**8,
                    session_id=session,
                    window=rng.choice(["supervised", "break"]) if session else "unsupervised",
                    is_fallback=(rng.random() < 0.1) if engine else None,
                    entropy_device=rng.choice(["dragonfly-0", "dragonfly-1"]) if engine else None,
                    ref_kind=rng.choice(["frozen", "sliding"]) if raw else None,
                    ref_applied=rng.choice(["frozen", "sliding"]) if raw else None,
                    ref_fingerprint=rng.choice([FP, "0" * 64, None]) if raw else None,
                    ref_window=rng.choice([4096, 2048, None]) if raw else None,
                    z_frozen=rng.gauss(0, 1) if raw else None,
                    choice_entropy=rng.random() * 2 if engine and sample % 9 != 2 else None,
                )
            )
    return out


def _shuffled(records: Sequence[Tier0Record], seed: int) -> list[Tier0Record]:
    """The records with the samples woven into each other, in an order of their own."""
    out = list(records)
    random.Random(seed).shuffle(out)
    return out


# ── the table itself ─────────────────────────────────────────────────────────


def test_every_field_of_a_record_has_a_column() -> None:
    """A field added to the record must get a column, or a table would drop it."""
    assert list(COLUMN_KINDS) == list(Tier0Record.model_fields)


@pytest.mark.parametrize("seed", range(3))
def test_the_records_come_back_equal_and_in_order(seed: int) -> None:
    records = _shuffled(_records(seed), seed)
    table = TokenTable.from_records(records)
    assert len(table) == len(records)
    assert list(table) == records
    assert table[0] == records[0] and table[-1] == records[-1] and table[17] == records[17]
    assert as_table(table) is table and list(as_table(iter(records))) == records
    with pytest.raises(IndexError):
        table[len(records)]


def test_a_missing_value_stays_missing_and_an_unused_field_has_no_array() -> None:
    records = _records(1)
    table = TokenTable.from_records(records)
    assert np.array_equal(table.present("u"), [r.u is not None for r in records])
    assert np.array_equal(table.present("ref_window"), [r.ref_window is not None for r in records])
    assert np.array_equal(
        table.present("is_fallback"), [r.is_fallback is not None for r in records]
    )
    assert np.array_equal(table.present("session_id"), [r.session_id is not None for r in records])
    assert np.array_equal(
        table.present("top_entries"), [r.top_entries is not None for r in records]
    )
    assert table.texts("entropy_device") == [r.entropy_device for r in records]
    # No record sets these, so the table holds nothing for them and reads them as missing.
    for name in ("min_p", "keying", "ref_fill"):
        assert name not in table._columns
        assert not table.present(name).any() and len(table.column(name)) == len(records)
    assert np.isnan(table.column("min_p")).all() and (table.column("ref_fill") == -1).all()


def test_a_table_is_built_a_chunk_at_a_time_and_holds_the_same(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A field that only later records set, and one that only earlier ones set."""
    from qr_llm_evals.tier0 import table as table_module

    monkeypatch.setattr(table_module, "_CHUNK", 7)
    early, late = _records(2, samples=4), _records(3, arm="prng", samples=4)
    early = [r.model_copy(update={"z_frozen": 0.5, "ref_fill": None}) for r in early]
    late = [r.model_copy(update={"z_frozen": None, "ref_fill": 2**40}) for r in late]
    builder = TokenTableBuilder()
    for record in (*early, *late):
        builder.add(record)
    assert len(builder) == len(early) + len(late)
    table = builder.build()
    assert list(table) == [*early, *late]
    # A whole number that needs 64 bits keeps them; the others are held in 32.
    assert table.column("ref_fill").dtype == np.int64
    assert table.column("token_index").dtype == np.int32
    assert table.column("timestamp_ns").dtype == np.int64


def test_a_slice_shares_the_arrays_and_slices_side_by_side_join_without_a_copy() -> None:
    records = _records(4)
    table = TokenTable.from_records(records)
    a, b, c = table[:100], table[100:250], table[250:]
    assert list(b) == records[100:250]
    assert np.shares_memory(b.column("logprob"), table.column("logprob"))
    # The evals of an arm are slices of the arm's table: its whole stream is that table.
    assert TokenTable.concat([a, b, c]) is table
    joined = TokenTable.concat([a, b])
    assert list(joined) == records[:250]
    assert np.shares_memory(joined.column("u"), table.column("u"))
    assert list(b[10:20]) == records[110:120]
    assert TokenTable.concat([a[:50], a[50:], b]).column("u").base is not None
    # Out of order, or with a gap, the rows are copied, in the order asked for.
    swapped = TokenTable.concat([b, a])
    assert list(swapped) == records[100:250] + records[:100]
    assert not np.shares_memory(swapped.column("u"), table.column("u"))
    assert list(TokenTable.concat([a, c])) == records[:100] + records[250:]
    assert len(TokenTable.concat([])) == 0 and TokenTable.concat([b]) is b


def test_tables_of_different_arms_join_with_their_texts_and_missing_fields() -> None:
    left = _records(5, arm="qrng")
    right = [r.model_copy(update={"entropy_device": None, "keying": "seed"}) for r in _records(6)]
    right = [r.model_copy(update={"sample_ref": "prng" + r.sample_ref[4:]}) for r in right]
    joined = TokenTable.concat([TokenTable.from_records(left), TokenTable.from_records(right)])
    assert list(joined) == left + right
    few = TokenTable.concat(
        [TokenTable.from_records(left), TokenTable.from_records(right)], ("token_id", "keying")
    )
    assert set(few._columns) == {SAMPLE, "token_id", "keying"}
    assert few.column("token_id").tolist() == [r.token_id for r in left + right]
    assert few.texts("keying") == [r.keying for r in left + right]
    assert few.texts(SAMPLE) == [r.sample_ref for r in left + right]


@pytest.mark.parametrize("seed", range(4))
def test_grouping_gives_what_grouping_a_list_of_records_gives(seed: int) -> None:
    """Samples in the order they first appear, each in token order, equal indexes as given."""
    records = _shuffled(_records(seed), seed)
    records += [records[3].model_copy(update={"token_id": 99})]  # a second row for one token
    by_sample = group_by_sample(records)
    table, refs, bounds = TokenTable.from_records(records).grouped()
    assert refs == list(by_sample)
    assert [bounds[i + 1] - bounds[i] for i in range(len(refs))] == [
        len(seq) for seq in by_sample.values()
    ]
    assert list(table) == [record for seq in by_sample.values() for record in seq]
    # A stored run is in that order already: nothing is sorted or copied.
    again = TokenTable.from_records(list(table))
    assert again.grouped()[0] is again
    # The order is that of the rows, not of the codes a table gave its samples: rows
    # taken out of a table in another order are grouped by where they stand now.
    backwards = TokenTable.from_records(records).select(np.arange(len(records))[::-1])
    turned = group_by_sample(records[::-1])
    table, refs, _bounds = backwards.grouped()
    assert refs == list(turned) != list(by_sample)
    assert list(table) == [record for seq in turned.values() for record in seq]


def test_samples_are_dropped_by_name_and_counted_among_rows() -> None:
    records = _records(7)
    table = TokenTable.from_records(records)
    gone = {records[0].sample_ref, records[-1].sample_ref, "no/such/sample/0"}
    assert list(table.without(gone)) == [r for r in records if r.sample_ref not in gone]
    assert table.without({"no/such/sample/0"}) is table
    assert table.sample_refs() == list(dict.fromkeys(r.sample_ref for r in records))
    bracketed = table.present("cdf_lo")
    assert table.sample_count() == len({r.sample_ref for r in records})
    assert table.sample_count(bracketed) == len(
        {r.sample_ref for r in records if r.cdf_lo is not None}
    )
    assert table.sample_refs(bracketed) == list(
        dict.fromkeys(r.sample_ref for r in records if r.cdf_lo is not None)
    )
    assert table.select(np.ones(len(table), dtype=np.bool_)) is table


def test_a_table_takes_a_fraction_of_the_memory_of_its_records() -> None:
    """Measured on the canary: 1,277 bytes a token as records, 144 as a table."""
    template = _records(8, samples=1)[0].model_dump()
    n = 4_000

    def rows() -> list[Tier0Record]:
        return [
            Tier0Record.model_validate(
                {**template, "token_index": i, "top_entries": None, "logprob": -i / n}
            )
            for i in range(n)
        ]

    tracemalloc.start()
    held = rows()
    as_objects, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    table = TokenTable.from_records(held)
    del held
    tracemalloc.start()
    builder = TokenTableBuilder()
    for record in rows():
        builder.add(record)
    built = builder.build()
    as_columns, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert list(built) == list(table)
    assert table.nbytes / n < 160
    assert as_columns * 4 < as_objects, (as_columns / n, as_objects / n)


# ── the measurements: the value a loop over the records gives ────────────────
#
# The functions below are the definitions, written one record at a time as the
# harness had them before the columns. The archived tables of older studies are
# pinned byte for byte, and a float sum depends on the order of its terms, so
# "close" is not enough: every comparison here is exact.


def _key(seed: int, ref: str) -> int:
    digest = hashlib.sha256(f"pit-v\x1f{seed}\x1f{ref}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def ref_uniforms(records: Sequence[Tier0Record], seed: int) -> np.ndarray:
    keys = np.array([_key(seed, r.sample_ref) for r in records], dtype=np.uint64)
    index = np.array([r.token_index for r in records], dtype=np.uint64)
    x = keys + (index + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return ((x >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)


def ref_residuals(records: Sequence[Tier0Record], seed: int) -> np.ndarray:
    recs = [r for r in records if r.cdf_lo is not None and r.cdf_hi is not None]
    if not recs:
        return np.empty(0)
    lo = np.array([r.cdf_lo for r in recs], dtype=np.float64)
    hi = np.array([r.cdf_hi for r in recs], dtype=np.float64)
    return np.clip(lo + ref_uniforms(recs, seed) * (hi - lo), 0.0, 1.0)


def ref_lag1_pairs(records: Sequence[Tier0Record], seed: int) -> tuple[list[float], list[float]]:
    left: list[float] = []
    right: list[float] = []
    for seq in group_by_sample(records).values():
        res = ref_residuals(seq, seed)
        if res.size >= 2:
            left.extend(res[:-1].tolist())
            right.extend(res[1:].tolist())
    return left, right


def ref_agreement(records: Sequence[Tier0Record]) -> dict[str, Any]:
    hits = n = 0
    gaps: list[float] = []
    for r in records:
        if r.u is None or r.cdf_lo is None or r.cdf_hi is None:
            continue
        n += 1
        if r.cdf_lo <= r.u <= r.cdf_hi:
            hits += 1
        else:
            gaps.append(min(abs(r.u - r.cdf_lo), abs(r.u - r.cdf_hi)))
    return {
        "agreement_fraction": (hits / n) if n else None,
        "n": n,
        "n_misses": n - hits,
        "mean_miss_gap": (float(np.mean(gaps)) if gaps else 0.0) if n else None,
    }


def ref_features(seq: Sequence[Tier0Record]) -> dict[str, Any]:
    n = len(seq)
    logprobs = np.array([r.logprob for r in seq], dtype=np.float64)
    ranks = np.array([r.rank_raw for r in seq], dtype=np.float64)
    ent_post = [h for h in map(selection_entropy, seq) if h is not None]
    p_post = [r.p_post for r in seq if r.p_post is not None]
    return {
        "mean_logprob": float(logprobs.mean()),
        "mean_entropy": float(np.mean(ent_post)) if len(ent_post) == n else None,
        "mean_entropy_raw_top20": float(np.mean([r.entropy_raw_top20 for r in seq])),
        "mean_rank": float(ranks.mean()),
        "argmax_fraction": float(np.mean(ranks == 0)),
        "tail_fraction_p001": (
            float(np.mean([p < endpoints.TAIL_P for p in p_post])) if len(p_post) == n else None
        ),
        "sequence_length": n,
        "repetition_rate": 1.0 - len({r.token_id for r in seq}) / n,
    }


def ref_second_bins(records: Sequence[Tier0Record]) -> list[tuple[Any, ...]]:
    acc: dict[tuple[str | None, str, int], list[int]] = {}
    for r in records:
        if r.u is None:
            continue
        cell = acc.setdefault((r.session_id, r.window, r.timestamp_ns // 10**9), [0, 0])
        cell[0] += int(r.u >= 0.5)
        cell[1] += 1
    return [
        (sid, win, sec, k, n)
        for (sid, win, sec), (k, n) in sorted(acc.items(), key=lambda kv: (kv[0][2], str(kv[0])))
    ]


def ref_raw_reference(
    records: Sequence[Tier0Record], fingerprints: dict[str, str] | None, window: int | None
) -> dict[str, Any] | None:
    referenced = [r for r in records if r.ref_kind in endpoints.SERVER_REFERENCES]
    if not referenced:
        return None
    missing = sum(1 for r in referenced if r.ref_fingerprint is None)
    unregistered = (
        0
        if fingerprints is None
        else sum(
            1
            for r in referenced
            if r.ref_fingerprint is not None
            and fingerprints.get(r.entropy_device or "") != r.ref_fingerprint
        )
    )
    other = 0 if window is None else sum(1 for r in referenced if r.ref_window != window)
    kinds: dict[str, int] = {}
    for r in referenced:
        kinds[str(r.ref_kind)] = kinds.get(str(r.ref_kind), 0) + 1
    return {
        "n_tokens": len(referenced),
        "ref_kind": dict(sorted(kinds.items())),
        "applied_differs": sum(1 for r in referenced if r.ref_applied != r.ref_kind),
        "fingerprint_missing": missing,
        "fingerprint_unregistered": unregistered,
        "window_unregistered": other,
        "devices": sorted({r.entropy_device for r in referenced if r.entropy_device}),
        "windows": sorted({r.ref_window for r in referenced if r.ref_window is not None}),
        "carries_registration": missing == 0 and unregistered == 0 and other == 0,
    }


ORDERS = ["stored", "shuffled"]


@pytest.fixture(params=[(seed, order) for seed in range(3) for order in ORDERS], ids=str)
def records(request: pytest.FixtureRequest) -> list[Tier0Record]:
    seed, order = request.param
    made = _records(seed)
    return made if order == "stored" else _shuffled(made, seed)


def test_pit_residuals_and_their_uniforms(records: list[Tier0Record]) -> None:
    table = TokenTable.from_records(records)
    for seed in (42, 7):
        assert np.array_equal(endpoints.token_uniforms(table, seed), ref_uniforms(records, seed))
        assert np.array_equal(endpoints.pit_residuals(table, seed), ref_residuals(records, seed))
        firsts = [r for r in records if r.token_index == 0]
        assert np.array_equal(
            endpoints.first_token_residuals(table, seed), ref_residuals(firsts, seed)
        )
    # A list of records is read as the table of them.
    assert np.array_equal(endpoints.pit_residuals(records), endpoints.pit_residuals(table))


def test_lag1_pairs_stay_inside_a_sample(records: list[Tier0Record]) -> None:
    from scipy import stats as sp

    left, right = ref_lag1_pairs(records, 42)
    expected = sp.pearsonr(np.asarray(left), np.asarray(right))
    found = endpoints.lag1_autocorr(TokenTable.from_records(records), 42)
    assert found == {
        "r": float(expected.statistic),
        "n_pairs": len(left),
        "p_value": float(expected.pvalue),
    }
    few = [r for r in records if r.token_index == 0]
    assert endpoints.lag1_autocorr(few) == {"r": None, "n_pairs": 0, "p_value": None}


def test_u_against_its_bracket(records: list[Tier0Record]) -> None:
    found = endpoints.u_vs_r_agreement(TokenTable.from_records(records))
    assert found == ref_agreement(records) and found["n_misses"] > 0
    assert endpoints.u_vs_r_agreement([]) == ref_agreement([])


def test_sample_features_and_their_rows(records: list[Tier0Record]) -> None:
    by_sample = group_by_sample(records)
    rows = endpoints.sample_feature_rows({"qrng": TokenTable.from_records(records)})
    assert [row["sample_ref"] for row in rows] == list(by_sample)
    for row, (ref, seq) in zip(rows, by_sample.items(), strict=True):
        parts = parse_sample_ref(ref)
        expected = {
            "arm_id": "qrng",
            "sample_ref": ref,
            "prompt_key": parts.prompt_key,
            "epoch": parts.epoch,
            **ref_features(seq),
        }
        assert row == expected
        assert endpoints.sample_features(seq) == ref_features(seq)
    # Both absent and present values occur, or the comparison above proves little.
    assert {row["mean_entropy"] is None for row in rows} == {True, False}
    assert {row["tail_fraction_p001"] is None for row in rows} == {True, False}
    with pytest.raises(ValueError, match="at least one token"):
        endpoints.sample_features([])


def test_rank_counts_and_coverage(records: list[Tier0Record]) -> None:
    table = TokenTable.from_records(records)
    counts = [0] * (endpoints.RANK_HIST_MAX + 1)
    for r in records:
        counts[min(r.rank_raw, endpoints.RANK_HIST_MAX)] += 1
    assert endpoints.rank_histogram(table) == counts and counts[-1] > 0
    assert endpoints.topk_coverage(table, 2) == float(np.mean([r.rank_raw < 2 for r in records]))
    assert endpoints.topk_coverage(table, 0) is None and endpoints.topk_coverage([], 5) is None


def test_second_bins(records: list[Tier0Record]) -> None:
    bins = endpoints.second_bins(TokenTable.from_records(records))
    found = [(b.session_id, b.window, b.second, b.successes, b.trials) for b in bins]
    assert found == ref_second_bins(records)
    assert {b.session_id for b in bins} == {None, "sess_0"}
    assert all(type(b.second) is int and type(b.trials) is int for b in bins)
    assert endpoints.second_bins([r for r in records if r.u is None]) == []


@pytest.mark.parametrize(
    ("fingerprints", "window"),
    [(None, None), ({"dragonfly-0": FP, "dragonfly-1": "0" * 64}, 4096), ({}, 2048)],
)
def test_the_raw_reference_report(
    records: list[Tier0Record], fingerprints: dict[str, str] | None, window: int | None
) -> None:
    table = endpoints.raw_reference_table(
        {"qrng": TokenTable.from_records(records), "none": TokenTable.from_records([])},
        fingerprints=fingerprints,
        window_draws=window,
    )
    assert table is not None
    assert table["arms"] == {"qrng": ref_raw_reference(records, fingerprints, window)}
    unreferenced = [r for r in records if r.ref_kind is None]
    assert endpoints.raw_reference_table({"qrng": unreferenced}) is None


def test_choice_entropy_and_the_helpers_of_records(records: list[Tier0Record]) -> None:
    table = TokenTable.from_records(records)
    values = [r.choice_entropy for r in records if r.choice_entropy is not None]
    summary = choice_entropy_summary(table)
    assert summary is not None and summary == choice_entropy_summary(records)
    assert (summary.n_tokens, summary.mean_nats) == (len(values), math.fsum(values) / len(values))
    assert choice_entropy_summary(TokenTable.from_records([])) is None
    assert token_sequences(table) == token_sequences(records)
    kept = independent_streams(table)
    assert isinstance(kept, TokenTable) and list(kept) == independent_streams(records)
    assert 0 < len(kept) < len(table)
    untold = TokenTable.from_records([r for r in records if r.sample_ref.count("/") == 3])
    assert independent_streams(untold) is untold


def test_mmd_inputs_pool_arms_in_the_order_named(records: list[Tier0Record]) -> None:
    other = [r.model_copy(update={"sample_ref": "prng" + r.sample_ref[4:]}) for r in records]
    by_arm = {"qrng": TokenTable.from_records(records), "prng": TokenTable.from_records(other)}
    inputs = endpoints.mmd_inputs(by_arm, ["prng", "qrng"], "qrng", length=12)
    pooled = group_by_sample([*other, *records])
    assert inputs.sample_refs_a == list(pooled)
    assert inputs.prompts_a == [parse_sample_ref(ref).prompt_key for ref in pooled]
    for row, seq in zip(inputs.seqs_a, pooled.values(), strict=True):
        ids = [r.token_id for r in seq][:12]
        assert row.tolist() == ids + [endpoints.PAD_TOKEN] * (12 - len(ids))
    assert inputs.seqs_b.shape == (len(group_by_sample(records)), 12)
    with pytest.raises(KeyError, match="unknown arm"):
        endpoints.mmd_inputs(by_arm, "qrng", "missing")


def test_the_pit_table_of_several_arms(records: list[Tier0Record]) -> None:
    """The whole T0-a table from tables equals the one from lists, key for key."""
    other = [r.model_copy(update={"sample_ref": "prng" + r.sample_ref[4:]}) for r in records]
    lists = {"qrng": records, "prng": other}
    tables = {arm: TokenTable.from_records(recs) for arm, recs in lists.items()}
    contrasts = {"source": ("qrng", ["prng", "qrng"])}
    found = endpoints.t0a_table(tables, contrasts, seed=3)
    assert found == endpoints.t0a_table(lists, contrasts, seed=3)
    kept = independent_streams(records)
    bracketed = [r for r in kept if r.cdf_lo is not None]
    arm = found["arms"]["qrng"]
    assert (arm["n_tokens"], arm["n_bracketed"]) == (len(kept), len(bracketed))
    assert arm["residual_mean"] == float(ref_residuals(bracketed, 3).mean())
    assert arm["u_vs_r_agreement"] == ref_agreement(bracketed)
    assert found["contrasts"]["source"]["pit_ks_two_sample"]["n_y"] == 2 * len(bracketed)
