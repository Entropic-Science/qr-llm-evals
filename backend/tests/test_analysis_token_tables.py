"""The analysis loads token records as columns, from either file (audit E-01, E-02).

A full study has tens of millions of token records. The load used to keep one
object for each, and built the pooled stream of an arm again for every outcome
that reads it. Now an arm's records are one table, an eval's are a slice of
it, and the pooled stream is that table. A run that stored its records as
plain lines, in frames, or as both is the same run to the analysis.
"""

from __future__ import annotations

import json
import random
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from qr_llm_evals.analysis.endpoints import (
    AnalysisData,
    _generations_bracketed,
    _generations_present,
    _pooled,
    _tier0_for,
    exclude_tainted,
    load_data,
)
from qr_llm_evals.store.frames import append_frame
from qr_llm_evals.tier0.records import independent_streams
from qr_llm_evals.tier0.schema import Tier0Record
from qr_llm_evals.tier0.table import TokenTable

ARMS = ("prng_seed_7", "qrng")
CARDS = ("creative_diversity", "self_referential_probe")
PROMPTS = 4
EPOCHS = 2


def _ref(arm: str, card: str, prompt: int, epoch: int) -> str:
    told = "/told_qrng" if card == "self_referential_probe" and prompt % 2 else ""
    return f"{arm}/{card}/p{prompt}/{epoch}{told}"


def _tokens(ref: str, n: int) -> list[dict[str, Any]]:
    rng = random.Random(ref)
    rows = []
    for index in range(n):
        lo = rng.random() * 0.5
        rows.append(
            {
                "sample_ref": ref,
                "token_index": index,
                "token_id": rng.randrange(50_000),
                "logprob": -rng.random(),
                "rank_raw": rng.randrange(3),
                "p_post": rng.random(),
                "entropy_raw_top20": rng.random(),
                "u": lo + rng.random() * 0.4,
                "cdf_lo": lo,
                "cdf_hi": lo + 0.4,
                "timestamp_ns": 1_797_000_000_000_000_000 + index,
                "is_fallback": False,
                "choice_entropy": rng.random(),
            }
        )
    return rows


def _run(root: Path, stored: str, *, tokens: int = 5) -> Path:
    """A run of two arms and two evals; ``stored`` is ``plain``, ``frames`` or ``both``.

    ``both`` is a run begun before the frames and resumed after: the first
    repetition of every prompt is in the plain file, the second in the frames.
    """
    run_dir = root / "studies" / "s_test" / "runs" / "run1"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"tier0_source": "engine_log"}), encoding="utf-8")
    for arm in ARMS:
        for card in CARDS:
            folder = run_dir / "arms" / arm / "cards" / card
            folder.mkdir(parents=True)
            generations = []
            plain: list[dict[str, Any]] = []
            # Stored order: every prompt's first repetition, then every prompt's second.
            for epoch in range(EPOCHS):
                for prompt in range(PROMPTS):
                    ref = _ref(arm, card, prompt, epoch)
                    generations.append({"sample_ref": ref, "finish_reason": "stop"})
                    rows = _tokens(ref, tokens)
                    if stored == "plain" or (stored == "both" and epoch == 0):
                        plain.extend(rows)
                    else:
                        append_frame(folder / "tier0.jsonl.zst", rows)
            (folder / "generations.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in generations), encoding="utf-8"
            )
            if plain:
                (folder / "tier0.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in plain), encoding="utf-8"
                )
    return run_dir


def _expected(arm: str, card: str, tokens: int = 5) -> list[Tier0Record]:
    return [
        Tier0Record.model_validate(row)
        for epoch in range(EPOCHS)
        for prompt in range(PROMPTS)
        for row in _tokens(_ref(arm, card, prompt, epoch), tokens)
    ]


@pytest.mark.parametrize("stored", ["plain", "frames", "both"])
def test_a_run_is_the_same_run_however_its_token_records_are_stored(
    tmp_path: Path, stored: str
) -> None:
    data = load_data(_run(tmp_path, stored))
    assert list(data.tier0) == list(CARDS)
    for card in CARDS:
        assert list(data.tier0[card]) == list(ARMS)
        for arm in ARMS:
            table = data.tier0[card][arm]
            assert isinstance(table, TokenTable)
            assert list(table) == _expected(arm, card)
    assert _generations_present(data) == dict.fromkeys(CARDS, dict.fromkeys(ARMS, 8))
    assert _generations_bracketed(data) == _generations_present(data)


def test_the_stream_of_an_arm_is_the_table_its_evals_were_loaded_into(tmp_path: Path) -> None:
    """Several outcomes read every token of an arm. That is no second copy of the run,
    and it is put together once, not again for each outcome."""
    data = load_data(_run(tmp_path, "frames"))
    pooled = _pooled(data)
    assert list(pooled) == list(ARMS)
    for arm in ARMS:
        assert list(pooled[arm]) == [r for card in CARDS for r in _expected(arm, card)]
        for card in CARDS:
            assert np.shares_memory(pooled[arm].column("u"), data.tier0[card][arm].column("u"))
    assert _pooled(data) is pooled
    # An outcome on the whole stream is given the pooled tables; an eval's own outcome its own.
    assert _tier0_for(data, "stream_deviation_windows") is pooled
    assert _tier0_for(data, CARDS[0]) is data.tier0[CARDS[0]]
    # The tests that take tokens as independent keep one told cell, on every arm alike.
    thinned = _tier0_for(data, "tier0_pit_residuals")
    assert thinned is _pooled(data, independent=True) is not pooled
    for arm in ARMS:
        assert list(thinned[arm]) == independent_streams(list(pooled[arm]))
        assert 0 < len(thinned[arm]) < len(pooled[arm])


def test_loading_a_run_holds_columns_and_not_an_object_for_each_token(tmp_path: Path) -> None:
    """Measured on the canary: 1,277 bytes a token before, 144 now. A study of 40 million
    tokens is 51 GB against 6, and the server has about 14 GB for an analysis."""
    run_dir = _run(tmp_path, "frames", tokens=600)
    tracemalloc.start()
    data = load_data(run_dir)
    held, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    tokens = sum(len(table) for arms in data.tier0.values() for table in arms.values())
    assert tokens == len(ARMS) * len(CARDS) * PROMPTS * EPOCHS * 600
    assert held / tokens < 200, held / tokens
    # While it loads it holds one chunk of records beside the columns, not the run's.
    assert peak / tokens < 1200, peak / tokens


def test_setting_samples_aside_copies_only_the_tables_that_hold_them(tmp_path: Path) -> None:
    run_dir = _run(tmp_path, "frames")
    gone = _ref("qrng", CARDS[1], 2, 1)
    (run_dir / "taints.jsonl").write_text(
        json.dumps({"sample_ref": gone, "kind": "qrng_degraded"}) + "\n", encoding="utf-8"
    )
    everything = load_data(run_dir, include_tainted=True)
    clean = exclude_tainted(everything)
    direct = load_data(run_dir)
    for card in CARDS:
        for arm in ARMS:
            assert list(clean.tier0[card][arm]) == list(direct.tier0[card][arm])
            touched = (arm, card) == ("qrng", CARDS[1])
            assert (clean.tier0[card][arm] is everything.tier0[card][arm]) is not touched
    assert gone not in clean.tier0[CARDS[1]]["qrng"].sample_refs()
    assert gone in everything.tier0[CARDS[1]]["qrng"].sample_refs()
    # The pooled stream of the clean view is its own, and has no row of the sample.
    assert gone not in _pooled(clean)["qrng"].sample_refs()
    assert gone in _pooled(everything)["qrng"].sample_refs()


def test_records_given_by_hand_are_turned_into_tables() -> None:
    """A study's own decision code and the tests build their data from lists of records."""
    records = _expected("qrng", CARDS[0])
    data = AnalysisData(
        run_dir=Path("unused"),
        tier0_source="engine_log",
        scores={},
        tier0={CARDS[0]: {"qrng": records}},  # type: ignore[dict-item]
        questionnaires=[],
    )
    table = data.tier0[CARDS[0]]["qrng"]
    assert isinstance(table, TokenTable) and list(table) == records
    assert _pooled(data)["qrng"] is table


def test_a_row_that_is_not_a_token_record_is_left_out(tmp_path: Path) -> None:
    run_dir = _run(tmp_path, "frames")
    folder = run_dir / "arms" / "qrng" / "cards" / CARDS[0]
    good = _tokens(_ref("qrng", CARDS[0], 0, 0), 5)
    append_frame(folder / "tier0.jsonl.zst", [{**good[0], "logprob": 0.5}, {"sample_ref": 7}])
    data = load_data(run_dir)
    assert list(data.tier0[CARDS[0]]["qrng"]) == _expected("qrng", CARDS[0])
