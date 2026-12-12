"""Tier 0 contract tests (spec §5.2 'Tier 0'): record builders from both fixtures,
the availability matrix, PIT uniformity on a synthetic sampler, MMD planted
shift / seed-vs-seed null, and the T4-l window join."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from qr_llm_evals.analysis import mmd, stats
from qr_llm_evals.cards import load_cards
from qr_llm_evals.tier0 import acquire, availability, endpoints, records
from qr_llm_evals.tier0.schema import Tier0Record

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "tier0"
ENGINE_LOG = FIXTURES / "engine_log.jsonl"
API_LOGPROBS = json.loads((FIXTURES / "api_logprobs.json").read_text(encoding="utf-8"))
SAMPLE_REF = API_LOGPROBS["sample_ref"]
CHUNKS = API_LOGPROBS["chunks"]

TIER0_CARDS = (
    "tier0_pit_residuals",
    "tier0_mmd_hamming",
    "tier0_logprob_endpoints",
    "stream_deviation_windows",
)


def _load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


synth = _load_module(FIXTURES / "synthetic_sampler.py", "synthetic_sampler")


# ── records helpers ─────────────────────────────────────────────────────────


def test_parse_sample_ref_and_prompt_key() -> None:
    parts = records.parse_sample_ref("qrng/creative_diversity/p001/3/told_qrng")
    assert (parts.arm_id, parts.card_id, parts.prompt_id, parts.epoch) == (
        "qrng",
        "creative_diversity",
        "p001",
        3,
    )
    assert parts.prompt_key == "creative_diversity/p001/told_qrng"
    assert records.prompt_key("prng_1/creative_diversity/p001/0") == "creative_diversity/p001"
    for bad in ("a/b/c", "a/b/c/x", "a//c/0", "a/b/c/-1"):
        with pytest.raises(ValueError):
            records.parse_sample_ref(bad)


def test_token_id_from_api_token() -> None:
    assert records.token_id_from_api_token("token_id:1234") == 1234
    hashed = records.token_id_from_api_token(" river")
    assert hashed == records.token_id_from_api_token(" river")
    assert hashed >= 1 << 30
    assert hashed != records.token_id_from_api_token(" rivers")


# ── acquisition: degraded (api_logprobs) path ───────────────────────────────


def test_build_records_degraded_path_from_api_fixture() -> None:
    recs = acquire.build_records(SAMPLE_REF, CHUNKS, None, timestamp_ns=7, session_id="s1")
    assert [r.token_index for r in recs] == [0, 1, 2, 3, 4]
    assert all(r.sample_ref == SAMPLE_REF and r.timestamp_ns == 7 for r in recs)
    assert [r.rank_raw for r in recs] == [0, 2, 0, 1, 5]  # last token is below every top-5 alt
    assert all(r.u is None and r.cdf_lo is None and r.p_post is None for r in recs)
    assert all(r.entropy_post is None and r.top_entries is None for r in recs)
    assert all(r.entropy_raw_top20 > 0 for r in recs)
    assert all(r.session_id == "s1" for r in recs)
    assert recs[0].logprob == pytest.approx(-0.223143551)
    assert recs[0].token_id == records.token_id_from_api_token("The")


def test_build_records_accepts_token_logprob_objects() -> None:
    from qr_llm_evals.client.sse import TokenLogprob, TopLogprob

    objs = [
        TokenLogprob(
            token=c["token"],
            logprob=c["logprob"],
            top_logprobs=tuple(TopLogprob(t, lp) for t, lp in c["top_logprobs"]),
        )
        for c in CHUNKS
    ]
    from_objs = acquire.build_records(SAMPLE_REF, objs)
    from_dicts = acquire.build_records(SAMPLE_REF, CHUNKS)
    assert from_objs == from_dicts


def test_positive_logprob_is_rejected() -> None:
    with pytest.raises(acquire.AcquisitionError, match="positive"):
        acquire.build_records(SAMPLE_REF, [{"token": "x", "logprob": 0.5}])


# ── acquisition: engine_log path ────────────────────────────────────────────


def test_build_records_engine_log_path_from_fixture() -> None:
    recs = acquire.build_records(SAMPLE_REF, CHUNKS, ENGINE_LOG, window="supervised")
    assert len(recs) == 5
    first, last = recs[0], recs[-1]
    assert first.token_id == 791 and last.token_id == 4400  # engine ids, not text hashes
    assert first.logprob == pytest.approx(-0.223143551)  # raw logprob from the API
    assert first.rank_raw == 0 and last.rank_raw == 5  # raw rank from the API
    assert (first.u, first.cdf_lo, first.cdf_hi) == (0.2677, 0.0, 0.80)
    assert first.p_post == 0.80 and first.rank_post == 0 and first.n_candidates == 3
    assert first.choice_entropy == 0.74 and first.temperature == 1.0 and first.min_p == 0.1
    assert all(r.entropy_post is None for r in recs)  # nothing writes it
    assert first.top_entries == [(791, 0.80), (32, 0.15), (644, 0.05)]
    assert first.timestamp_ns == 1757800000000000000
    assert first.is_fallback is False and last.is_fallback is True
    # The source is in the log's header; no record names it.
    assert all(r.entropy_source_used is None for r in recs)
    assert all(r.window == "supervised" for r in recs)
    assert endpoints.u_vs_r_agreement(recs)["agreement_fraction"] == 1.0
    # Round-trips through the JSONL form the store writes.
    rows = records.records_to_rows(recs)
    assert records.records_from_rows(rows) == recs


def test_engine_log_shorter_than_the_reply_is_an_error() -> None:
    longer = [*CHUNKS, CHUNKS[-1]]
    with pytest.raises(acquire.AcquisitionError, match="engine log has 5 tokens"):
        acquire.build_records(SAMPLE_REF, longer, ENGINE_LOG)


def test_engine_log_rows_past_the_reply_are_dropped() -> None:
    """The engine samples a few tokens after the one that ends the reply and
    discards them; the log has them, the reply does not."""
    recs = acquire.build_records(SAMPLE_REF, CHUNKS[:4], ENGINE_LOG)
    full = acquire.build_records(SAMPLE_REF, CHUNKS, ENGINE_LOG)
    assert [r.token_index for r in recs] == [0, 1, 2, 3]
    assert recs == full[:4]


def test_engine_log_without_api_needs_raw_logprob(tmp_path: Path) -> None:
    with pytest.raises(acquire.AcquisitionError, match="no raw logprob"):
        acquire.build_records(SAMPLE_REF, [], ENGINE_LOG)
    rows = acquire.parse_engine_log(ENGINE_LOG)
    path = _write_log(
        tmp_path / "with_logprob.jsonl", [{**r, "logprob": -1.0, "rank_raw": 0} for r in rows]
    )
    recs = acquire.build_records(SAMPLE_REF, [], path)
    assert [r.logprob for r in recs] == [-1.0] * 5


def test_parse_engine_log_rejects_gaps_and_non_dep1_lines(tmp_path: Path) -> None:
    rows = acquire.parse_engine_log(ENGINE_LOG)
    gap = tmp_path / "gap.jsonl"
    gap.write_text(
        "\n".join(json.dumps(r) for r in rows if r["token_index"] != 2) + "\n", encoding="utf-8"
    )
    with pytest.raises(acquire.AcquisitionError, match="gap or duplicate"):
        acquire.parse_engine_log(gap)
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"token_id": 1}\n', encoding="utf-8")
    with pytest.raises(acquire.AcquisitionError, match="not a DEP-1 record"):
        acquire.parse_engine_log(bad)
    assert acquire.engine_log_path(tmp_path, SAMPLE_REF).name == (
        "qrng__creative_diversity__p001__0.jsonl"
    )


# ── availability matrix ─────────────────────────────────────────────────────


def test_availability_matrix_matches_cards() -> None:
    cards = load_cards()
    for card_id in TIER0_CARDS:
        card = cards[card_id]
        assert tuple(card.endpoints.all) == availability.CARD_ENDPOINTS[card_id]
        assert card.status == "implemented"
        # The card's declared floor is the weakest requirement among its endpoints.
        needs = {availability.requirement_for(ep) for ep in card.endpoints.all}
        assert card.endpoints.requires_tier0 == (
            "api_logprobs" if "api_logprobs" in needs else "engine_log"
        )
    assert set(availability.ENDPOINT_REQUIREMENTS) == {
        ep for eps in availability.CARD_ENDPOINTS.values() for ep in eps
    }


def test_endpoints_for_each_source() -> None:
    engine = availability.endpoints_for("engine_log")
    assert set(engine.values()) == {"available"}
    degraded = availability.endpoints_for("api_logprobs")
    assert availability.available_endpoints("api_logprobs") == {
        "mmd_hamming",
        "mmd_hamming_seed_vs_seed",
        "mean_logprob",
        "mean_rank",
        "argmax_fraction",
        "sequence_length",
        "repetition_rate",
    }
    assert degraded["pit_ks_two_sample"] == "unavailable"
    assert degraded["stouffer_z_supervised_vs_unsupervised"] == "unavailable"
    assert set(availability.endpoints_for(None).values()) == {"unavailable"}
    assert availability.card_status("tier0_pit_residuals", "api_logprobs") == "unavailable"
    assert availability.card_status("tier0_logprob_endpoints", "api_logprobs") == "partial"
    assert availability.card_status("tier0_mmd_hamming", "api_logprobs") == "available"
    with pytest.raises(KeyError, match="unknown Tier 0 endpoint"):
        availability.is_available("nope", "engine_log")


# ── T0-a: PIT residuals on the synthetic sampler ────────────────────────────


@pytest.fixture(scope="module")
def arms() -> dict[str, list[Tier0Record]]:
    return {
        "qrng": synth.synthesize("qrng", seed=1),
        "prng_7": synth.synthesize("prng_7", seed=7),
        "prng_42": synth.synthesize("prng_42", seed=42),
        "biased": synth.synthesize("biased", seed=3, epsilon=1.5),
    }


def test_pit_residuals_uniform_for_unbiased_and_not_for_biased(
    arms: dict[str, list[Tier0Record]],
) -> None:
    inputs = endpoints.pit_inputs(arms)
    assert inputs["qrng"].size == 5 * 4 * 24
    assert stats.ks_uniform(inputs["qrng"])["p_value"] > 0.01
    assert stats.anderson_darling_uniform(inputs["qrng"])["p_value"] > 0.01
    assert stats.ks_uniform(inputs["biased"])["p_value"] < 1e-6
    assert stats.ks_two_sample(inputs["qrng"], inputs["prng_7"])["p_value"] > 0.01
    assert stats.ks_two_sample(inputs["qrng"], inputs["biased"])["p_value"] < 1e-6
    # Deterministic under the seed; different V under another seed.
    np.testing.assert_array_equal(endpoints.pit_residuals(arms["qrng"]), inputs["qrng"])
    assert not np.array_equal(endpoints.pit_residuals(arms["qrng"], seed=9), inputs["qrng"])


def test_t0a_table_arms_and_contrasts(arms: dict[str, list[Tier0Record]]) -> None:
    table = endpoints.t0a_table(
        arms,
        {"qrng_vs_prng": ("qrng", ["prng_7", "prng_42"]), "qrng_vs_biased": ("qrng", "biased")},
        tier0_source="engine_log",
    )
    assert table["available"] and table["card"] == "tier0_pit_residuals"
    q = table["arms"]["qrng"]
    assert q["n_bracketed"] == q["n_tokens"]
    assert q["residual_mean"] == pytest.approx(0.5, abs=0.03)
    assert q["u_vs_r_agreement"]["agreement_fraction"] == 1.0
    assert q["u_uniformity"]["p_value"] > 0.01
    assert q["pit_first_token_ks"]["n"] == 5 * 4
    assert abs(q["pit_lag1_autocorr"]["r"]) < 0.1
    assert table["contrasts"]["qrng_vs_prng"]["b"] == "prng_7+prng_42"
    assert table["contrasts"]["qrng_vs_prng"]["pit_ks_two_sample"]["p_value"] > 0.01
    assert table["contrasts"]["qrng_vs_biased"]["pit_ks_two_sample"]["p_value"] < 1e-6
    json.dumps(table)  # tables are JSON-able


def test_t0a_unavailable_on_degraded_path() -> None:
    degraded = {"qrng": acquire.build_records(SAMPLE_REF, CHUNKS)}
    table = endpoints.t0a_table(degraded, tier0_source="api_logprobs")
    assert table["available"] is False and "engine_log" in table["reason"]
    # Even without a declared source, records lacking brackets yield no numbers.
    table = endpoints.t0a_table(degraded)
    assert table["available"] is False and table["arms"]["qrng"]["n_bracketed"] == 0
    assert table["arms"]["qrng"]["pit_ks_one_sample"]["statistic"] is None


# ── T0-b: MMD-Hamming on the synthetic sampler ──────────────────────────────


def test_mmd_inputs_pairs_prompts_across_arms(arms: dict[str, list[Tier0Record]]) -> None:
    inputs = endpoints.mmd_inputs(arms, "qrng", ["prng_7", "prng_42"])
    assert inputs.seqs_a.shape == (20, 24) and inputs.seqs_b.shape == (40, 24)
    assert set(inputs.prompts_a) == set(inputs.prompts_b)
    assert inputs.prompts_a[0] == "creative_diversity/p1"
    assert not (inputs.seqs_a == endpoints.PAD_TOKEN).any()
    with pytest.raises(ValueError, match="at least one sample"):
        endpoints.mmd_inputs({"a": [], "b": arms["qrng"]}, "a", "b")


def test_mmd_detects_planted_shift_and_is_null_seed_vs_seed(
    arms: dict[str, list[Tier0Record]],
) -> None:
    shifted = endpoints.mmd_inputs(arms, "qrng", "biased")
    res = mmd.mmd_hamming_permutation_test(
        shifted.seqs_a, shifted.seqs_b, shifted.prompts_a, shifted.prompts_b, n_permutations=300
    )
    assert res["p_value"] < 0.05 and res["n_prompts"] == 5
    null = endpoints.mmd_inputs(arms, "prng_7", "prng_42")
    res_null = mmd.mmd_hamming_permutation_test(
        null.seqs_a, null.seqs_b, null.prompts_a, null.prompts_b, n_permutations=300
    )
    assert res_null["p_value"] > 0.05


def test_t0b_table_descriptives(arms: dict[str, list[Tier0Record]]) -> None:
    table = endpoints.t0b_table(arms, tier0_source="api_logprobs")
    assert table["available"] and table["arms"]["qrng"] == {
        "n_samples": 20,
        "n_prompts": 5,
        "mean_length": 24.0,
        "max_length": 24,
    }


# ── T0-c: logprob endpoints ─────────────────────────────────────────────────


def test_sample_features_known_answer() -> None:
    recs = acquire.build_records(SAMPLE_REF, CHUNKS, ENGINE_LOG)
    feats = endpoints.sample_features(recs)
    assert feats["sequence_length"] == 5
    assert feats["mean_rank"] == pytest.approx((0 + 2 + 0 + 1 + 5) / 5)
    assert feats["argmax_fraction"] == pytest.approx(2 / 5)
    assert feats["mean_logprob"] == pytest.approx(np.mean([c["logprob"] for c in CHUNKS]))
    assert feats["mean_entropy"] == pytest.approx(np.mean([0.74, 1.21, 0.62, 1.02, 1.35]))
    assert feats["tail_fraction_p001"] == 0.0
    assert feats["repetition_rate"] == 0.0
    degraded = endpoints.sample_features(acquire.build_records(SAMPLE_REF, CHUNKS))
    assert degraded["mean_entropy"] is None and degraded["tail_fraction_p001"] is None
    assert endpoints.rank_histogram(recs)[:6] == [2, 1, 1, 0, 0, 1]


def test_t0c_table_availability_per_endpoint(arms: dict[str, list[Tier0Record]]) -> None:
    full = endpoints.t0c_table({"qrng": arms["qrng"]}, tier0_source="engine_log")
    q = full["arms"]["qrng"]
    assert q["n_samples"] == 20 and q["n_prompts"] == 5 and q["n_tokens"] == 480
    assert all(q[ep]["available"] for ep in endpoints.T0C_ENDPOINTS)
    assert len(q["rank_histogram"]) == endpoints.RANK_HIST_MAX + 1
    assert "truncated" in full["labels"]["mean_entropy_raw_top20"]
    rows = full["prompt_rows"]
    assert len(rows) == 5 and all(r["n_samples"] == 4 for r in rows)

    degraded = endpoints.t0c_table(
        {"qrng": acquire.build_records(SAMPLE_REF, CHUNKS)}, tier0_source="api_logprobs"
    )
    d = degraded["arms"]["qrng"]
    assert d["mean_logprob"]["available"] and d["sequence_length"]["available"]
    assert not d["mean_entropy"]["available"] and "engine_log" in d["mean_entropy"]["reason"]
    assert not d["tail_fraction_p001"]["available"]


# ── T4-l: stream deviation per window ───────────────────────────────────────


def test_stream_deviation_window_join() -> None:
    recs = synth.synthesize(
        "qrng_sup",
        seed=11,
        epochs=6,
        tokens=30,
        session_id="sess1",
        window_by_epoch=("supervised", "unsupervised", "break"),
    )
    bins = endpoints.second_bins(recs)
    assert {b.window for b in bins} == {"supervised", "unsupervised", "break"}
    assert sum(b.trials for b in bins) == len(recs)
    assert all(b.session_id == "sess1" for b in bins)
    assert bins == sorted(bins, key=lambda b: b.second)

    table = endpoints.stream_deviation_table(recs, n_permutations=200, tier0_source="engine_log")
    assert table["available"] and list(table["sessions"]) == ["sess1"]
    s = table["sessions"]["sess1"]
    assert s["n_tokens"] == len(recs)
    assert s["by_window"]["supervised"]["n_seconds"] > 0
    assert s["by_window"]["unsupervised"]["n_seconds"] > 0
    z = s["stouffer_z_supervised_vs_unsupervised"]["z"]
    assert abs(z) < 3.5 and 0 < s["stouffer_z_supervised_vs_unsupervised"]["p_value"] <= 1
    perm = s["window_permutation_p"]
    assert perm["statistic"] == pytest.approx(z) and 0 < perm["p_value"] <= 1
    cd = s["cumulative_deviation"]
    assert len(cd["cumdev"]) == len(cd["envelope_95"]) == s["n_seconds"]
    assert abs(cd["terminal_z"]) < 3.5
    json.dumps(table)


def test_stream_deviation_unavailable_without_u() -> None:
    degraded = acquire.build_records(SAMPLE_REF, CHUNKS, session_id="s")
    assert endpoints.stream_deviation_table(degraded, tier0_source="api_logprobs")["available"] is (
        False
    )
    table = endpoints.stream_deviation_table(degraded)
    assert table["available"] is False and table["sessions"] == {}


# ── the four zero-generation task modules ───────────────────────────────────


@pytest.mark.parametrize("card_id", TIER0_CARDS)
def test_task_modules_are_zero_generation(card_id: str) -> None:
    module = _load_module(REPO_ROOT / "evals" / card_id / "task.py", f"task_{card_id}")
    assert card_id == module.CARD_ID
    assert module.build_items() == []
    assert module.score({"item": {}, "text": ""}) == {}
    with pytest.raises(RuntimeError, match="generates nothing"):
        module.build_messages({})


def test_task_modules_score_from_tier0(arms: dict[str, list[Tier0Record]]) -> None:
    load = lambda cid: _load_module(REPO_ROOT / "evals" / cid / "task.py", f"t_{cid}")  # noqa: E731
    pit = load("tier0_pit_residuals").score_from_tier0(
        arms, contrasts={"q_vs_p": ("qrng", ["prng_7", "prng_42"])}, tier0_source="engine_log"
    )
    assert pit["card"] == "tier0_pit_residuals" and "q_vs_p" in pit["contrasts"]
    mmd_task = load("tier0_mmd_hamming")
    assert mmd_task.score_from_tier0(arms, permutations=2000)["n_permutations"] == 2000
    assert mmd_task.mmd_inputs(arms, "qrng", "prng_7").length == 24
    logprob_task = load("tier0_logprob_endpoints")
    assert logprob_task.score_from_tier0(arms)["card"] == "tier0_logprob_endpoints"
    sample = {"tier0": records.records_to_rows(arms["qrng"][:24])}
    assert logprob_task.score(sample)["sequence_length"] == 24
    stream = load("stream_deviation_windows").score_from_tier0(arms["qrng"], permutations=10)
    assert stream["card"] == "stream_deviation_windows"


# ── a log written by qr-sampler itself ───────────────────────────────────────

SAMPLER_LOG = FIXTURES / "sampler_token_log.jsonl"


def test_a_log_written_by_qr_sampler_parses_into_records() -> None:
    """``sampler_token_log.jsonl`` was produced by qr-sampler's own writer
    (``qr_sampler.logging.token_log``) for a six-token seeded request."""
    rows = acquire.parse_engine_log(SAMPLER_LOG)
    assert [r["token_index"] for r in rows] == list(range(6))
    api = [{"token": f"t{i}", "logprob": -0.5, "top_logprobs": []} for i in range(6)]
    recs = acquire.build_records("qrng/card/p0/0", api, SAMPLER_LOG)
    assert len(recs) == 6
    for rec in recs:
        assert rec.u is not None and rec.cdf_lo is not None and rec.cdf_hi is not None
        assert rec.cdf_lo <= rec.u < rec.cdf_hi or rec.cdf_hi == 1.0
        assert rec.p_post == pytest.approx(rec.cdf_hi - rec.cdf_lo, abs=1e-6)
        assert rec.temperature is not None and rec.n_candidates == 64
        assert rec.is_fallback is False
    first, later = recs[0], recs[1:]
    # only the first token carries the candidate list
    assert first.top_entries is not None
    assert sum(p for _, p in first.top_entries) >= 0.999
    assert first.token_id in {token for token, _ in first.top_entries}
    assert all(r.top_entries is None for r in later)
    # the header: the layout this reader requires, and where the request was routed
    header = acquire.read_engine_log(SAMPLER_LOG).header
    assert header is not None and header.log_version in acquire.SUPPORTED_LOG_VERSIONS
    assert header.entropy_source == "seeded_prng" and header.sampler_version
    assert all(r.entropy_source_used is None for r in recs)
    # wall-clock time in nanoseconds since the epoch, not a counter of the machine
    assert all(r.timestamp_ns > 1_700_000_000 * 10**9 for r in recs)
    # the amplifier's own numbers are in the row: one uniform byte at 4,800 bytes
    assert rows[0]["sample_count"] == 4800
    assert rows[0]["ref_se"] == pytest.approx(73.90027063549903 / 4800**0.5, rel=1e-12)
    # the bracket rebuilt from the logged candidates is the logged bracket
    position = 0.0
    for token, prob in first.top_entries:
        if token == first.token_id:
            break
        position += prob
    assert position == pytest.approx(first.cdf_lo, abs=1e-6)
    # a later row is small: no candidate list, no timings
    assert max(len(json.dumps(r)) for r in rows[1:]) < 700


def test_a_sampler_log_shorter_than_the_reply_is_refused() -> None:
    api = [{"token": "t", "logprob": -0.5, "top_logprobs": []}] * 7
    with pytest.raises(acquire.AcquisitionError, match="6 tokens but the API returned 7"):
        acquire.build_records("ref", api, SAMPLER_LOG)
    # one row more than the reply: the row after the end is dropped
    assert len(acquire.build_records("ref", api[:5], SAMPLER_LOG)) == 5


def test_shared_fields_set_keeps_records_equal_and_much_smaller() -> None:
    import tracemalloc

    api = [{"token": f"t{i}", "logprob": -0.5, "top_logprobs": []} for i in range(6)]
    template = acquire.build_records("ref", api, SAMPLER_LOG)[1].model_dump()

    def load(shared: bool, n: int = 4000) -> tuple[list[Tier0Record], float]:
        pool: records.FieldsSetPool = {}
        tracemalloc.start()
        out = []
        for i in range(n):
            rec = Tier0Record.model_validate({**template, "token_index": i})
            out.append(records.share_fields_set(rec, pool) if shared else rec)
        size, _peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        if shared:
            assert len(pool) == 1, "one shape, one shared set"
        return out, size / n

    plain, plain_bytes = load(shared=False)
    lean, lean_bytes = load(shared=True)
    # nothing about a record changes: equality, dump and the fields that were set
    assert lean == plain
    assert lean[7].model_dump_json() == plain[7].model_dump_json()
    assert lean[7].model_fields_set == plain[7].model_fields_set
    assert lean[7].model_dump(exclude_unset=True) == plain[7].model_dump(exclude_unset=True)
    # a copy gets its own set, so changing a copy cannot leak into its siblings
    copy = lean[0].model_copy(update={"session_id": "s"})
    assert copy.model_fields_set is not lean[1].model_fields_set
    assert lean_bytes < plain_bytes / 3, (plain_bytes, lean_bytes)


def test_a_half_written_last_row_is_ignored_but_a_broken_row_is_not(tmp_path: Path) -> None:
    lines = SAMPLER_LOG.read_text(encoding="utf-8").splitlines(keepends=True)
    # the engine is still writing a row for a token sampled after the reply ended
    growing = tmp_path / "growing.jsonl"
    growing.write_text("".join(lines) + '{"token_index":6,"token_id":5,"times', encoding="utf-8")
    assert len(acquire.parse_engine_log(growing)) == 6
    # a complete line that is not JSON is damage, wherever it is
    broken = tmp_path / "broken.jsonl"
    broken.write_text("".join(lines[:3]) + "not json\n" + "".join(lines[3:]), encoding="utf-8")
    with pytest.raises(acquire.AcquisitionError, match="invalid JSON"):
        acquire.parse_engine_log(broken)


# ── every failure of build_records is an AcquisitionError ────────────────────


def test_an_api_token_without_a_log_probability_is_its_own_error() -> None:
    tokens = [{"token": "a", "logprob": -0.5}, {"token": "b", "logprob": None}]
    with pytest.raises(acquire.MissingLogprobError, match="token 1 came back without") as err:
        acquire.build_records("arm/card/p1/0", tokens)
    assert isinstance(err.value, acquire.AcquisitionError)


@pytest.mark.parametrize(
    ("bad", "names"),
    [
        ({"u_value": "abc"}, "ValueError"),
        ({"u_value": 1.5}, "(u)"),
        ({"u_value": float("inf")}, "(u)"),
        ({"cdf_lo": 0.9, "cdf_hi": 0.1}, "(record)"),
        ({"token_prob": 1.2}, "(p_post)"),
        ({"num_candidates": 0}, "(n_candidates)"),
        ({"token_id": -1}, "(token_id)"),
        ({"top_entries": [[1]]}, "ValueError"),
        ({"logprob": float("-inf")}, "logprob"),
        ({"choice_entropy": float("inf")}, "choice_entropy"),
        ({"top_entries": [[1, float("inf")]]}, "top_entries"),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_a_log_row_a_record_cannot_hold_is_an_acquisition_error(
    tmp_path: Path, bad: dict[str, object], names: str
) -> None:
    """A schema error, a type error and a number that is not finite used to leave
    ``build_records`` as other exception types, which ended the whole run."""
    row = {
        "token_index": 0,
        "token_id": 5,
        "timestamp_ns": 1,
        "logprob": -0.5,
        "token_rank": 0,
        "u_value": 0.25,
        "cdf_lo": 0.0,
        "cdf_hi": 0.5,
        **bad,
    }
    path = _write_log(tmp_path / "log.jsonl", [row])
    with pytest.raises(acquire.AcquisitionError) as err:
        acquire.build_records("arm/card/p1/0", [], path)
    message = str(err.value)
    assert names in message and "abc" not in message
    assert not isinstance(err.value, acquire.MissingLogprobError)


def test_a_healthy_log_row_still_builds_a_record(tmp_path: Path) -> None:
    row = {"token_index": 0, "token_id": 5, "timestamp_ns": 1, "logprob": -0.5, "token_rank": 0}
    path = _write_log(tmp_path / "log.jsonl", [row])
    (record,) = acquire.build_records("arm/card/p1/0", [], path)
    assert record.logprob == -0.5 and record.u is None


# ── the entropy of the distribution a token was drawn from ───────────────────


def _token_log_row(index: int, **extra: object) -> dict[str, object]:
    """A row as qr-sampler's token log writes it (``logging/token_log.py``, ``sober_row``)."""
    row: dict[str, object] = {
        "token_index": index,
        "token_id": 100 + index,
        "timestamp_ns": 1_000 + index,
        "u_value": 0.25,
        "cdf_lo": 0.0,
        "cdf_hi": 0.5,
        "token_rank": 0,
        "token_prob": 0.5,
        "temperature_used": 1.0,
        "min_p_used": 0.1,
        "num_candidates": 2,
        "choice_entropy": 0.5 + index / 10,
        "entropy_is_fallback": False,
        "sample_mean": 127.5,
        "sample_count": 4800,
        "entropy_device": "card0",
        "keying": None,
        "logprob": -0.7,
        **extra,
    }
    if index == 0:
        row["top_entries"] = [[100, 0.5], [7, 0.5]]
    return row


#: The header qr-sampler writes as the first line of a token log.
_HEADER: dict[str, object] = {
    "event": "header",
    "log_version": 2,
    "sampler_version": "0.9.0+test",
    "entropy_source": "quantum_grpc",
}
_NO_HEADER = object()


def _write_log(path: Path, rows: Sequence[Mapping[str, object]], header: object = _HEADER) -> Path:
    """A token log: the header (``_NO_HEADER`` for a log of layout 1) and the rows."""
    lines = [] if header is _NO_HEADER else [header]
    path.write_text("".join(json.dumps(row) + "\n" for row in [*lines, *rows]), encoding="utf-8")
    return path


def test_mean_entropy_is_computed_from_the_token_log_as_the_engine_writes_it(
    tmp_path: Path,
) -> None:
    """The canary's records had no entropy at all: the builder read a key the log never had."""
    ref = "qrng/creative_diversity/p1/0"
    log = _write_log(tmp_path / "log.jsonl", [_token_log_row(i) for i in range(4)])
    recs = acquire.build_records(ref, [], log)
    assert [r.choice_entropy for r in recs] == [0.5, 0.6, 0.7, 0.8]
    assert all(r.entropy_post is None for r in recs)
    # The engine names the source once, on the first token; the fallback bit is on every one.
    assert all(r.entropy_source_used is None for r in recs)
    assert [r.is_fallback for r in recs] == [False] * 4
    features = endpoints.sample_features(recs)
    assert features["mean_entropy"] == pytest.approx(0.65)
    table = endpoints.t0c_table({"qrng": recs}, tier0_source="engine_log")
    assert table["arms"]["qrng"]["mean_entropy"] == {"available": True, "mean": pytest.approx(0.65)}


def test_the_entropy_before_truncation_is_not_read_as_the_entropy_after_it(tmp_path: Path) -> None:
    """``shannon_entropy`` is the model's distribution before the sampler acts. A log that
    carried only that would not give ``mean_entropy``, which is defined after truncation."""
    rows = [_token_log_row(i, shannon_entropy=3.0) for i in range(2)]
    for row in rows:
        del row["choice_entropy"]
    recs = acquire.build_records("qrng/c/p1/0", [], _write_log(tmp_path / "log.jsonl", rows))
    assert all(r.entropy_post is None and r.choice_entropy is None for r in recs)
    assert endpoints.sample_features(recs)["mean_entropy"] is None


def test_an_archived_record_keeps_its_entropy_after_truncation() -> None:
    """The legacy bundles hold ``entropy_post``; their ``mean_entropy`` must not move."""
    base = {
        "sample_ref": "a/c/p1/0",
        "token_id": 1,
        "logprob": -0.1,
        "rank_raw": 0,
        "entropy_raw_top20": 0.1,
        "timestamp_ns": 1,
    }
    old = [Tier0Record(**base, token_index=i, entropy_post=0.2 * (i + 1)) for i in range(2)]
    assert [records.selection_entropy(r) for r in old] == pytest.approx([0.2, 0.4])
    assert endpoints.sample_features(old)["mean_entropy"] == pytest.approx(0.3)
    new = Tier0Record(**base, token_index=0, choice_entropy=0.9)
    assert records.selection_entropy(new) == 0.9
    api_only = Tier0Record(**base, token_index=0)
    assert records.selection_entropy(api_only) is None


def test_a_stored_token_record_has_no_key_for_a_field_without_a_value(tmp_path: Path) -> None:
    """Token records are nearly all the bytes of a run; an unused field is not written as null."""
    log = _write_log(tmp_path / "log.jsonl", [_token_log_row(i) for i in range(2)])
    rows = records.records_to_rows(acquire.build_records("qrng/c/p1/0", [], log))
    assert all(value is not None for row in rows for value in row.values())
    assert not any("entropy_source_used" in row for row in rows)
    assert "entropy_post" not in rows[0] and "ref_kind" not in rows[0]
    assert records.records_from_rows(rows) == acquire.build_records("qrng/c/p1/0", [], log)


# ── the log's layout, and what the request asked for (audit R-09, D-02) ─────


def test_a_log_without_a_header_is_refused(tmp_path: Path) -> None:
    """A log of layout 1 (a qr-sampler from before December 2026).

    Its ``timestamp_ns`` is a counter of the engine's machine and it lacks keys
    this reader stores; read all the same, it gave records with wrong times
    and empty fields, and nothing said so.
    """
    rows = [_token_log_row(i) for i in range(3)]
    old = _write_log(tmp_path / "old.jsonl", rows, header=_NO_HEADER)
    assert len(acquire.parse_engine_log(old)) == 3  # the rows themselves parse
    assert acquire.read_engine_log(old).header is None
    with pytest.raises(acquire.AcquisitionError, match="no header row"):
        acquire.build_records("qrng/c/p1/0", [], old)
    assert len(acquire.build_records("qrng/c/p1/0", [], _write_log(tmp_path / "new.jsonl", rows)))


@pytest.mark.parametrize("version", [1, 3, None, "2", True])
def test_a_log_of_a_layout_this_reader_does_not_know_is_refused(
    tmp_path: Path, version: object
) -> None:
    header = {**_HEADER, "log_version": version}
    log = _write_log(tmp_path / "log.jsonl", [_token_log_row(0)], header=header)
    with pytest.raises(acquire.AcquisitionError, match="layout version"):
        acquire.build_records("qrng/c/p1/0", [], log)


def test_the_header_and_other_event_rows_hold_no_position(tmp_path: Path) -> None:
    rows: list[dict[str, object]] = [
        _token_log_row(0),
        {"event": "freeze", "token_index": 1, "frozen_ms": 40},
        _token_log_row(1),
        {"event": "something_newer", "note": "a reader skips what it does not know"},
        _token_log_row(2),
    ]
    log = _write_log(tmp_path / "log.jsonl", rows)
    read = acquire.read_engine_log(log)
    assert [r["token_index"] for r in read.rows] == [0, 1, 2]
    assert read.header == acquire.LogHeader(2, "0.9.0+test", "quantum_grpc")
    assert len(acquire.build_records("qrng/c/p1/0", [], log)) == 3
    freezes = acquire.read_freezes(log)
    assert freezes is not None and (freezes.count, freezes.total_ms) == (1, 40)


def test_a_log_of_another_lane_than_the_request_asked_for_is_refused(tmp_path: Path) -> None:
    """The engine routed the reply to another source than the arm's.

    The rows of such a log look healthy (no fallback, a uniform in its
    bracket); only the header says the sample is not the arm's.
    """
    rows = [_token_log_row(i) for i in range(2)]
    log = _write_log(tmp_path / "log.jsonl", rows, header={**_HEADER, "entropy_source": "system"})
    asked = acquire.LogExpectation.of_request(
        {"qr_entropy_source_type": "quantum_grpc", "qr_sample_count": 4800}
    )
    with pytest.raises(acquire.AcquisitionError, match="routed the request to 'system'"):
        acquire.build_records("qrng/c/p1/0", [], log, expect=asked)
    assert len(acquire.build_records("qrng/c/p1/0", [], log)) == 2  # nothing asked, nothing checked
    same = _write_log(tmp_path / "same.jsonl", rows)
    assert len(acquire.build_records("qrng/c/p1/0", [], same, expect=asked)) == 2


def test_a_token_drawn_from_another_number_of_bytes_is_refused(tmp_path: Path) -> None:
    """A draw shorter than the study's changes how far a bias moves ``u``."""
    rows = [_token_log_row(0), _token_log_row(1, sample_count=2400), _token_log_row(2)]
    log = _write_log(tmp_path / "log.jsonl", rows)
    asked = acquire.LogExpectation(sample_count=4800)
    with pytest.raises(acquire.AcquisitionError, match=r"\[1\].*2400 bytes.*asked for 4800"):
        acquire.build_records("qrng/c/p1/0", [], log, expect=asked)
    # A row past the end of the reply is not the reply's and is not judged.
    api = [{"token": "a", "logprob": -0.5}]
    assert len(acquire.build_records("qrng/c/p1/0", api, log, expect=asked)) == 1
    # The server-draw path reads no bytes and says so with null.
    drawless = _write_log(
        tmp_path / "draw.jsonl", [_token_log_row(0, sample_count=None, sample_mean=None)]
    )
    assert len(acquire.build_records("qrng/c/p1/0", [], drawless, expect=asked)) == 1


def test_the_expectation_of_a_request_is_read_from_its_arguments() -> None:
    of = acquire.LogExpectation.of_request
    assert of({"qr_entropy_source_type": "qbert_prng_uniform", "qr_sample_count": 4800}) == (
        acquire.LogExpectation("qbert_prng_uniform", 4800)
    )
    # A greedy arm and a provider arm send neither: nothing is expected.
    assert of({"qr_bypass": True}) == of(None) == acquire.LogExpectation()
    assert of({"qr_sample_count": True}).sample_count is None
