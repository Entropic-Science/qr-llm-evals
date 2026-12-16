"""A run that did not complete can be analysed, and nothing of that analysis reads as a result."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from qr_llm_evals.analysis import decisions, partial
from qr_llm_evals.analysis.cli import main
from qr_llm_evals.analysis.run import load_plan, run

FIXTURE = Path(__file__).parent / "fixtures" / "bundle_mini"
#: The first 16 hex digits of the plan hash of ``bundle_mini/prereg-plan.json``
#: (``load_plan(...).plan_hash[:16]``); moved in 5b-2 when the plan lost ``pilot_quantile``.
PLAN_ID = "b9dc3f9e7b73f069"
FULL_ID, PARTIAL_ID = f"a_{PLAN_ID}", f"p_{PLAN_ID}"
RUN = "run_mini"


def _bundle(tmp_path: Path, state: str | None, **fields: Any) -> Path:
    """A copy of the archived run whose ``run.json`` says ``state`` (or says none)."""
    bundle = tmp_path / "bundle"
    shutil.copytree(FIXTURE, bundle)
    path = bundle / "runs" / RUN / "run.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if state is not None:
        record["state"] = state
    record.update(fields)
    path.write_text(json.dumps(record), encoding="utf-8")
    return bundle


def _tables(directory: Path) -> dict[str, dict[str, Any]]:
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json"))
    }


def _analysis(bundle: Path, analysis_id: str) -> Path:
    return bundle / "runs" / RUN / "analysis" / analysis_id


PROGRESS = {"by_arm": {"qrng": {"by_card": {"c": {"done": 7, "total": 20, "aborted": 0}}}}}


def test_a_paused_run_gets_a_partial_analysis_that_says_so_everywhere(tmp_path: Path) -> None:
    """Both the route and the group command took a complete run only, so the canary's
    partial data could be looked at only on a copy whose ``run.json`` was edited to say
    ``complete``: an analysis that then looked exactly like a result."""
    bundle = _bundle(tmp_path, "paused", progress=PROGRESS)
    plan = load_plan(bundle / "prereg-plan.json")
    assert run(bundle, plan, run_id=RUN) == PARTIAL_ID
    output = _analysis(bundle, PARTIAL_ID)
    # Its own folder: the analysis of the completed run has another name.
    assert output.is_dir() and not _analysis(bundle, FULL_ID).exists()

    # Every table says what it is, in a sentence and in a field.
    tables = _tables(output / "tables")
    assert tables
    for name, table in tables.items():
        block = table[partial.PARTIAL_KEY]
        assert block["run_state"] == "paused", name
        assert block["note"] == (
            "Partial analysis: the run is paused and did not complete. Computed from the "
            "replies that were stored when the analysis was made. Not a result of the study."
        )
    # The numbers are those the plan computes from the stored replies: nothing else moved.
    golden = _tables(bundle / "golden" / "tables")
    assert {
        name: {key: value for key, value in table.items() if key != partial.PARTIAL_KEY}
        for name, table in tables.items()
    } == golden

    # Every figure carries the sentence on its face.
    figures = sorted((output / "figures").glob("*.svg"))
    assert figures
    for figure in figures:
        assert "PARTIAL ANALYSIS (run paused): not a result of the study" in figure.read_text(
            encoding="utf-8"
        ), figure.name

    # The manifest names the state and how much of the run there was.
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest[partial.PARTIAL_KEY] == {
        "run_state": "paused",
        "note": partial.note("paused"),
        "replies_stored": 7,
        "replies_planned": 20,
    }
    # No model writes about a partial run: the narrative is a fixed text.
    narrative = (output / "narrative.md").read_text(encoding="utf-8")
    assert narrative == partial.narrative("paused")
    assert "Not a result of the study" in narrative and "narrative" not in manifest


@pytest.mark.parametrize("state", sorted(decisions.UNFINISHED_STATES))
def test_every_state_before_complete_is_partial(tmp_path: Path, state: str) -> None:
    bundle = _bundle(tmp_path, state)
    assert run(bundle, load_plan(bundle / "prereg-plan.json"), run_id=RUN) == PARTIAL_ID
    table = next(iter(_tables(_analysis(bundle, PARTIAL_ID) / "tables").values()))
    assert table[partial.PARTIAL_KEY]["run_state"] == state


@pytest.mark.parametrize("state", [None, "complete", "analysing"])
def test_a_completed_run_is_analysed_as_it_always_was(tmp_path: Path, state: str | None) -> None:
    """``None`` is an archived run from before the field; ``analysing`` is what the server
    writes while it analyses a complete run."""
    bundle = _bundle(tmp_path, state)
    assert run(bundle, load_plan(bundle / "prereg-plan.json"), run_id=RUN) == FULL_ID
    output = _analysis(bundle, FULL_ID)
    tables = _tables(output / "tables")
    assert tables == _tables(bundle / "golden" / "tables")
    assert all(partial.PARTIAL_KEY not in table for table in tables.values())
    assert partial.PARTIAL_KEY not in json.loads((output / "manifest.json").read_text("utf-8"))
    assert not (output / "narrative.md").exists()
    assert all(
        "PARTIAL ANALYSIS" not in figure.read_text(encoding="utf-8")
        for figure in (output / "figures").glob("*.svg")
    )


def test_the_partial_analysis_and_the_result_never_share_a_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle = _bundle(tmp_path, "aborted")
    plan = load_plan(bundle / "prereg-plan.json")
    assert run(bundle, plan, run_id=RUN) == PARTIAL_ID
    # The offline command labels it too: it reads the state from the run's own record.
    assert main(["--bundle", str(bundle), "--run", RUN]) == 0
    assert capsys.readouterr().out.strip() == PARTIAL_ID

    # The run is resumed and completes. Its analysis is written beside the partial one.
    path = bundle / "runs" / RUN / "run.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**record, "state": "complete"}), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in (_analysis(bundle, PARTIAL_ID) / "tables").iterdir()}
    assert run(bundle, plan, run_id=RUN) == FULL_ID
    assert _tables(_analysis(bundle, FULL_ID) / "tables") == _tables(bundle / "golden" / "tables")
    after = {p.name: p.read_bytes() for p in (_analysis(bundle, PARTIAL_ID) / "tables").iterdir()}
    assert after == before  # still there, still labelled, untouched


def test_the_two_kinds_of_analysis_are_told_apart_by_their_id() -> None:
    assert partial.analysis_id("ab" * 32, partial=False) == "a_abababababababab"
    assert partial.analysis_id("ab" * 32, partial=True) == "p_abababababababab"
    assert partial.is_partial_id("p_abababababababab")
    assert not partial.is_partial_id("a_abababababababab")


def test_a_run_that_did_not_complete_confirms_nothing(tmp_path: Path) -> None:
    """The verdict table of a designed study says it in its own fields: it takes no extra key."""
    for state in sorted(decisions.UNFINISHED_STATES):
        for kind in ("full", "pilot"):
            run_dir = tmp_path / state / kind
            run_dir.mkdir(parents=True)
            record = {"run_id": kind, "kind": kind, "state": state, "created_at": "2026-10-01"}
            (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
            assert decisions.unfinished_state(run_dir) == state
            assert decisions.non_confirmatory_reason(run_dir) == "partial_run"
    done = tmp_path / "done"
    done.mkdir()
    (done / "run.json").write_text(json.dumps({"kind": "pilot", "state": "complete"}), "utf-8")
    assert decisions.unfinished_state(done) is None
    assert decisions.non_confirmatory_reason(done) == "pilot_run"
    assert {decisions.TABLE_NAME} == partial.SELF_LABELLED
