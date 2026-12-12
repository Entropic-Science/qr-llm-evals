"""Effective choice entropy per arm (contract-notes decision 2).

qr-sampler writes ``choice_entropy`` (nats, the entropy of the distribution the
draw selected from) on every token row. The token record reads it as an
optional field, absent on older logs, and the analysis describes it per eval
and arm: the tokens that carry it, their mean and ``exp`` of the mean. The
table tests nothing, enters no verdict and excludes nothing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

import run_check_helpers as h
from qr_llm_evals.analysis.endpoints import execute, load_data
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.runner import RunnerConfig
from qr_llm_evals.tier0.acquire import AcquisitionError, build_records
from qr_llm_evals.tier0.endpoints import CHOICE_ENTROPY_TABLE, choice_entropy_table
from qr_llm_evals.tier0.records import choice_entropy_summary, records_to_rows
from qr_llm_evals.tier0.schema import Tier0Record
from run_check_helpers import log_row
from stub_engine import StubEngine

REF = "qrng/stub_free/p01/0"
API = [{"token": "a", "logprob": -0.5, "top_logprobs": []} for _ in range(3)]


def _write_log(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _record(ref: str, index: int, entropy: float | None) -> Tier0Record:
    return Tier0Record(
        sample_ref=ref,
        token_index=index,
        token_id=100 + index,
        logprob=-0.5,
        rank_raw=0,
        entropy_raw_top20=0.0,
        timestamp_ns=1_000 + index,
        choice_entropy=entropy,
    )


# ── the token record ─────────────────────────────────────────────────────────


def test_the_field_is_optional_and_never_negative() -> None:
    assert not Tier0Record.model_fields["choice_entropy"].is_required()
    with pytest.raises(ValueError):
        _record(REF, 0, -0.1)


def test_a_row_with_the_field_gives_a_record_with_it(tmp_path: Path) -> None:
    rows = [log_row(i, choice_entropy=v) for i, v in enumerate((0.0, math.log(2), 1.5))]
    records = build_records(REF, API, _write_log(tmp_path / "log.jsonl", rows))
    assert [r.choice_entropy for r in records] == [0.0, math.log(2), 1.5]
    assert [row["choice_entropy"] for row in records_to_rows(records)] == [0.0, math.log(2), 1.5]


def test_a_row_without_the_field_keeps_the_bytes_it_had(tmp_path: Path) -> None:
    rows = [log_row(i) for i in range(3)]
    records = build_records(REF, API, _write_log(tmp_path / "old.jsonl", rows))
    assert all(r.choice_entropy is None for r in records)
    assert all("choice_entropy" not in row for row in records_to_rows(records))
    # a null in the log stays unset, as for every optional field
    nulls = [log_row(i, choice_entropy=None) for i in range(3)]
    again = build_records(REF, API, _write_log(tmp_path / "null.jsonl", nulls))
    assert records_to_rows(again) == records_to_rows(records)


def test_a_float32_rounding_below_zero_reads_as_zero(tmp_path: Path) -> None:
    rows = [log_row(i, choice_entropy=-3e-8) for i in range(3)]
    records = build_records(REF, API, _write_log(tmp_path / "log.jsonl", rows))
    assert [r.choice_entropy for r in records] == [0.0, 0.0, 0.0]
    bad = [log_row(i, choice_entropy=-0.5) for i in range(3)]
    with pytest.raises(AcquisitionError):
        build_records(REF, API, _write_log(tmp_path / "bad.jsonl", bad))


# ── the table, on a synthetic run checked by hand ───────────────────────────


def test_the_table_by_hand() -> None:
    ln2, ln3, ln4 = math.log(2), math.log(3), math.log(4)
    records = {
        "card_b": {
            # mean of 0, ln 2 and ln 4 is ln 2: two effective choices
            "qrng": [_record("qrng/card_b/p/0", i, v) for i, v in enumerate((0.0, ln2, ln4))],
            # one token carries ln 3; the token without the field is not counted
            "prng_uniform_1": [
                _record("prng_uniform_1/card_b/p/0", 0, ln3),
                _record("prng_uniform_1/card_b/p/0", 1, None),
            ],
            # an arm whose tokens predate the field has no row
            "prng_seed_7": [_record("prng_seed_7/card_b/p/0", 0, None)],
        },
        "card_a": {"qrng": [_record("qrng/card_a/p/0", 0, 1.0)]},
        "card_c": {"qrng": [_record("qrng/card_c/p/0", 0, None)]},
    }
    table = choice_entropy_table(records)
    assert table is not None
    assert table["endpoint"] == CHOICE_ENTROPY_TABLE == "tier0_choice_entropy"
    assert table["available"] is True
    assert table["rows"] == [
        {
            "card_id": "card_a",
            "arm_id": "qrng",
            "n_tokens": 1,
            "mean_nats": 1.0,
            "effective_choices": 2.718282,
        },
        {
            "card_id": "card_b",
            "arm_id": "prng_uniform_1",
            "n_tokens": 1,
            "mean_nats": 1.098612,
            "effective_choices": 3.0,
        },
        {
            "card_id": "card_b",
            "arm_id": "qrng",
            "n_tokens": 3,
            "mean_nats": 0.693147,
            "effective_choices": 2.0,
        },
    ]
    # a description: nothing in it looks like a test, a verdict or an exclusion
    for key in ("comparisons", "role", "test", "correction", "p_value", "excluded"):
        assert key not in table
    assert "not a test" in table["label"] and "nothing is excluded" in table["label"]


def test_no_token_with_the_field_means_no_table() -> None:
    assert choice_entropy_table({}) is None
    assert choice_entropy_table({"c": {"qrng": [_record("qrng/c/p/0", 0, None)]}}) is None
    assert choice_entropy_summary([]) is None


# ── a run through the stub engine ────────────────────────────────────────────


def _run(tmp_path: Path, *, choice_entropy: float | None) -> tuple[Any, Any, Any]:
    config, cards = h.study(seeded=2), {h.CARD: h.card(judged=False)}
    rs = h.run_store(tmp_path / "data", config)
    log_dir = tmp_path / "token-log"
    engine = StubEngine(token_log_dir=log_dir, choice_entropy=choice_entropy)
    runner = RunnerConfig(
        vllm_origin="http://stub",
        max_inflight=3,
        repo_root=h.FIXTURES,
        token_log_dir=str(log_dir),
        token_log_wait_s=0.0,
    )
    run = h.orchestrator(rs, config, cards, engine, runner_config=runner).run()
    assert run.state == "complete", run.halts
    return rs, config, cards


def test_a_run_whose_tokens_carry_the_field_has_the_table(tmp_path: Path) -> None:
    rs, config, cards = _run(tmp_path, choice_entropy=math.log(2))
    plan = StatisticalPlan.from_config(config, cards)
    data = load_data(rs.run_dir.path)
    tables = execute(data, plan)
    table = tables[CHOICE_ENTROPY_TABLE]
    arms = {row["arm_id"] for row in table["rows"]}
    assert arms == set(h.arm_ids(config))
    for row in table["rows"]:
        assert row["card_id"] == h.CARD
        assert row["n_tokens"] == len(data.tier0[h.CARD][row["arm_id"]])
        assert row["mean_nats"] == round(math.log(2), 6)
        assert row["effective_choices"] == 2.0
    # it enters no verdict or correction: the endpoint tables are those of a run without it
    rs_old, _, _ = _run(tmp_path / "old", choice_entropy=None)
    old = execute(load_data(rs_old.run_dir.path), plan)
    assert CHOICE_ENTROPY_TABLE not in old
    assert set(tables) - set(old) == {CHOICE_ENTROPY_TABLE}
