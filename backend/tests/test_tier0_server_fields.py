"""What the entropy server reports per token reaches the records (spec 5.6, 9.5; R25, R34, R71).

The token record gains the serving card or control, the applied conditioning,
the keying, the draw's mean and the reference fields; the provenance of a
sample gains what the request asked of the entropy and the sources that served
it. All are optional: older logs and rows read as before and keep their bytes.
The Tier 0 raw-reference check reports and leaves nothing out.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from qr_llm_evals.models.envelope import build_envelope
from qr_llm_evals.models.provenance import envelope_conditioning, provenance_fields
from qr_llm_evals.models.schema import Arm, Conditioning, ModelRef
from qr_llm_evals.store.artifacts import dump_row, iter_jsonl
from qr_llm_evals.store.schema import Provenance
from qr_llm_evals.tier0.acquire import build_records
from qr_llm_evals.tier0.endpoints import RAW_REFERENCE_TABLE, raw_reference_table
from qr_llm_evals.tier0.records import read_tier0_jsonl, records_to_rows
from qr_llm_evals.tier0.schema import Tier0Record
from run_check_helpers import CARD, card, log_config, log_row, orchestrator, run_store, study
from stub_engine import StubEngine

REF = "qrng/stub_free/p01/0"
FP = "f" * 64
SERVER_ROW = {
    "sample_mean": 127.31,
    "sample_count": 4800,
    "entropy_device": "dragonfly-1",
    "keying": None,
    "ref_kind": "sliding",
    "ref_applied": "frozen",
    "ref_mean": 127.5,
    "ref_se": 1.066,
    "z_frozen": -0.178,
    "z_sliding": None,
    "ref_fingerprint": FP,
    "ref_window": 4096,
    "ref_fill": 1200,
}
NEW_FIELDS = {
    "entropy_device",
    "conditioning",
    "keying",
    "sample_mean",
    "ref_kind",
    "ref_applied",
    "ref_mean",
    "ref_se",
    "z_frozen",
    "z_sliding",
    "ref_fingerprint",
    "ref_window",
    "ref_fill",
}


API = [{"token": "a", "logprob": -0.5, "top_logprobs": []} for _ in range(3)]


def _write_log(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


# ── Tier0Record ──────────────────────────────────────────────────────────────


def test_the_record_has_every_new_field_and_none_is_required() -> None:
    assert set(Tier0Record.model_fields) >= NEW_FIELDS
    assert not any(Tier0Record.model_fields[name].is_required() for name in NEW_FIELDS)


def test_the_server_fields_are_read_from_the_token_log_and_round_trip(tmp_path: Path) -> None:
    rows = [log_row(i, **SERVER_ROW) for i in range(3)]
    rows[1]["conditioning"] = "aes128;" + "0" * 32 + ";80"
    records = build_records(REF, API, _write_log(tmp_path / "log.jsonl", rows))
    first = records[0]
    assert first.entropy_device == "dragonfly-1" and first.sample_mean == 127.31
    assert (first.ref_kind, first.ref_applied) == ("sliding", "frozen")
    assert first.ref_fingerprint == FP and (first.ref_window, first.ref_fill) == (4096, 1200)
    assert first.z_frozen == -0.178
    # a null in the log stays unset, so the stored row has no key for it
    assert first.z_sliding is None and first.keying is None and first.conditioning is None
    assert records[1].conditioning == "aes128;" + "0" * 32 + ";80"

    stored = records_to_rows(records)
    assert "z_sliding" not in stored[0] and "keying" not in stored[0]
    out = tmp_path / "tier0.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in stored), encoding="utf-8")
    assert read_tier0_jsonl(out) == records


def test_an_older_token_log_gives_the_records_it_always_gave(tmp_path: Path) -> None:
    # A log from before the sampler reported what served a draw.
    rows = [{k: v for k, v in log_row(i).items() if k != "entropy_device"} for i in range(3)]
    records = build_records(REF, API, _write_log(tmp_path / "old.jsonl", rows))
    for record in records:
        assert not NEW_FIELDS & record.model_fields_set
        assert not NEW_FIELDS & set(record.model_dump(exclude_none=True))
    # and an older tier0.jsonl row (written before the fields existed) still validates
    old = records_to_rows(records)[0]
    assert Tier0Record.model_validate(old) == records[0]


# ── Provenance ───────────────────────────────────────────────────────────────


def test_envelope_conditioning_is_the_canonical_string_or_raw_with_the_reference() -> None:
    assert envelope_conditioning(
        {
            "qr_conditioning_mode": "aes128",
            "qr_conditioning_key": "AB" * 16,
            "qr_conditioning_discard_bits": 80,
        }
    ) == ("aes128;" + "ab" * 16 + ";80")
    assert envelope_conditioning({"qr_conditioning_mode": "raw"}) == "raw:ideal"
    assert (
        envelope_conditioning({"qr_conditioning_mode": "raw", "qr_reference": "sliding"})
        == "raw:sliding"
    )
    assert envelope_conditioning({"qr_bypass": True}) is None
    assert envelope_conditioning({}) is None


def test_the_canonical_string_equals_the_studys() -> None:
    block = Conditioning()
    arm = Arm(id="qrng", model="qr-llm", sampling="creative", source="qrng")
    from qr_llm_evals.models.envelope import SampleContext

    ctx = SampleContext(card_id="c", prompt_id="p", epoch=0, max_tokens=8)
    assert envelope_conditioning(build_envelope(arm, ctx, conditioning=block)) == block.canonical()


def test_provenance_without_the_new_fields_keeps_its_bytes() -> None:
    model = ModelRef(id="qr-llm", family="qr_llm", provider="qr_server", served_name="qr-llm")
    arm = Arm(id="greedy", model="qr-llm", sampling="greedy", source="prng_system")
    fields = provenance_fields(arm, model, {"qr_bypass": True}, qr_seed=None, pipeline_pinned=True)
    assert fields["conditioning"] is None and fields["entropy_devices"] is None
    prov = Provenance.model_validate(fields)
    assert "conditioning" not in dump_row(prov) and "entropy_devices" not in dump_row(prov)
    with_devices = Provenance.model_validate(
        {**fields, "conditioning": "raw:ideal", "entropy_devices": ["dragonfly-0"]}
    )
    assert dump_row(with_devices)["entropy_devices"] == ["dragonfly-0"]


def test_a_run_records_the_serving_sources_and_the_asked_entropy(tmp_path: Path) -> None:
    config = study()
    log_dir = tmp_path / "token-log"
    rs = run_store(tmp_path / "data", config)
    engine = StubEngine(token_log_dir=log_dir)
    orch = orchestrator(
        rs, config, {CARD: card(judged=False)}, engine, runner_config=log_config(log_dir)
    )
    orch.run_generation()

    gens = list(iter_jsonl(rs.arm_card("qrng", CARD).generations_jsonl))
    assert gens and all(g["provenance"]["entropy_devices"] == ["dragonfly-0"] for g in gens)
    assert all(g["provenance"]["conditioning"] == "raw:ideal" for g in gens)
    seeded = list(iter_jsonl(rs.arm_card("prng_seed_7", CARD).generations_jsonl))
    # the in-engine source names no device, so the key is left out
    assert seeded and all("entropy_devices" not in g["provenance"] for g in seeded)
    tier0 = list(rs.iter_tier0_rows("qrng", CARD))
    assert tier0 and all(r["entropy_device"] == "dragonfly-0" for r in tier0)
    assert all(isinstance(r["sample_mean"], float) for r in tier0)
    # every request named its reply
    assert all(b["vllm_xargs"]["qr_request_id"] == b["request_id"] for b in engine.requests)


# ── the Tier 0 raw-reference check (spec 9.5) ────────────────────────────────


def _record(index: int, **over: Any) -> Tier0Record:
    base: dict[str, Any] = {
        "sample_ref": REF,
        "token_index": index,
        "token_id": 100 + index,
        "logprob": -0.5,
        "rank_raw": 0,
        "entropy_raw_top20": 0.5,
        "timestamp_ns": index,
        "entropy_device": "dragonfly-0",
        "ref_kind": "sliding",
        "ref_applied": "sliding",
        "ref_fingerprint": FP,
        "ref_window": 4096,
    }
    base.update(over)
    return Tier0Record.model_validate(base)


def test_the_raw_check_counts_cold_starts_and_registration_and_excludes_nothing() -> None:
    records = {
        "qrng_raw": [
            _record(0, ref_applied="frozen"),
            _record(1),
            _record(2, ref_fingerprint="e" * 64),
            _record(3, ref_window=1024),
        ],
        "prng_seed_7": [_record(0, ref_kind="ideal", ref_applied="ideal")],
    }
    before = {arm: list(values) for arm, values in records.items()}
    table = raw_reference_table(records, fingerprints={"dragonfly-0": FP}, window_draws=4096)
    assert table is not None and table["endpoint"] == RAW_REFERENCE_TABLE
    assert set(table["arms"]) == {"qrng_raw"}  # ideal tokens are not referenced
    arm = table["arms"]["qrng_raw"]
    assert arm["n_tokens"] == 4 and arm["applied_differs"] == 1
    assert arm["fingerprint_unregistered"] == 1 and arm["window_unregistered"] == 1
    assert arm["fingerprint_missing"] == 0 and not arm["carries_registration"]
    assert arm["windows"] == [1024, 4096] and arm["devices"] == ["dragonfly-0"]
    assert records == before


def test_the_raw_check_passes_on_registered_tokens_and_is_absent_without_them() -> None:
    clean = {"qrng_raw": [_record(i) for i in range(3)]}
    table = raw_reference_table(clean, fingerprints={"dragonfly-0": FP}, window_draws=4096)
    assert table is not None and table["arms"]["qrng_raw"]["carries_registration"]
    unregistered = raw_reference_table(clean)
    assert unregistered is not None and unregistered["arms"]["qrng_raw"]["carries_registration"]
    missing = raw_reference_table({"a": [_record(0, ref_fingerprint=None)]})
    assert missing is not None and missing["arms"]["a"]["fingerprint_missing"] == 1
    plain = {"qrng": [_record(0, ref_kind=None, ref_applied=None, ref_fingerprint=None)]}
    assert raw_reference_table(plain) is None


def test_the_analysis_writes_the_raw_check_only_for_referenced_tokens(tmp_path: Path) -> None:
    from qr_llm_evals.analysis.endpoints import AnalysisData, _raw_reference_table

    def data(records: list[Tier0Record], conditioning: dict[str, Any] | None) -> AnalysisData:
        return AnalysisData(
            run_dir=tmp_path,
            tier0_source="engine_log",
            scores={},
            tier0={"stub_free": {"qrng_raw": records}},
            questionnaires=[],
            conditioning=conditioning,
        )

    block = {"mode": "raw", "reference": "sliding", "window_draws": 4096,
             "fingerprints": {"dragonfly-0": FP}}  # fmt: skip
    table = _raw_reference_table(data([_record(0), _record(1)], block))
    assert table is not None
    assert table["registered"] == {"fingerprints": {"dragonfly-0": FP}, "window_draws": 4096}
    assert table["arms"]["qrng_raw"]["carries_registration"]
    plain = [_record(0, ref_kind=None, ref_applied=None)]
    assert _raw_reference_table(data(plain, None)) is None


def test_load_data_reads_the_frozen_studys_block(tmp_path: Path) -> None:
    from qr_llm_evals.analysis.endpoints import load_data

    run_dir = tmp_path / "studies" / "s1" / "runs" / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text("{}", encoding="utf-8")
    assert load_data(run_dir).conditioning is None
    (tmp_path / "studies" / "s1" / "study.json").write_text(
        json.dumps({"config": {"conditioning": {"mode": "raw", "window_draws": 4096}}}),
        encoding="utf-8",
    )
    assert load_data(run_dir).conditioning == {"mode": "raw", "window_draws": 4096}
