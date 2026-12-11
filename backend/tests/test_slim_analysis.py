"""The analysis runs on a slim bundle: a study without its token records."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from qr_llm_evals.analysis.run import load_plan, run
from qr_llm_evals.cards import load_cards
from qr_llm_evals.store.bundle import SLIM_SKIPPED_NAMES, SLIM_SKIPPED_SUFFIXES

BUNDLE = Path(__file__).parent / "fixtures" / "bundle_wide"


def _tables(bundle: Path, analysis_id: str, run_id: str) -> dict[str, dict[str, object]]:
    folder = bundle / "runs" / run_id / "analysis" / analysis_id / "tables"
    return {
        p.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))
    }


def test_the_analysis_of_a_slim_bundle_lacks_only_what_the_token_records_give(
    tmp_path: Path,
) -> None:
    plan = load_plan(BUNDLE / "prereg-plan.json")
    run_id = next(p.name for p in (BUNDLE / "runs").iterdir() if p.is_dir())
    full, slim = tmp_path / "full", tmp_path / "slim"
    shutil.copytree(BUNDLE, full)
    shutil.copytree(BUNDLE, slim)
    removed = [
        path
        for path in slim.rglob("*")
        if path.is_file()
        and (path.name in SLIM_SKIPPED_NAMES or path.suffix in SLIM_SKIPPED_SUFFIXES)
    ]
    assert removed, "the fixture has no token records to leave out"
    for path in removed:
        path.unlink()

    analysis_id = run(full, plan, run_id=run_id)
    assert run(slim, plan, run_id=run_id) == analysis_id
    with_records, without = (_tables(b, analysis_id, run_id) for b in (full, slim))
    # A table that is only written from token records is absent; no other table is.
    absent = set(with_records) - set(without)
    assert not set(without) - set(with_records)
    assert all(name.startswith("tier0_") for name in absent), absent
    # Every other table either does not need the token records and is the same, or differs.
    same = {name for name in without if with_records[name] == without[name]}
    differ = set(without) - same
    assert same, "no table survived without the token records"
    assert absent or differ, "the token records changed no table, so the fixture tests nothing"
    # What differs belongs to an eval on the token stream or to one that guesses the source,
    # which reads the token records of the replies it guesses on.
    cards = load_cards()
    for name in differ:
        card = cards.get(name.split("--")[0])
        on_the_stream = card is not None and card.dataset.source == "derived:tier0_log"
        assert on_the_stream or name.startswith(("tier0_", "source_guessing")), name
