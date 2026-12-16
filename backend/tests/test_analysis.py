"""S24: frozen-plan analysis, deterministic tables, honest gaps and SVG output."""

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from qr_llm_evals.analysis.cli import main
from qr_llm_evals.analysis.run import load_plan, run

FIXTURE = Path(__file__).parent / "fixtures" / "bundle_mini"
#: ``a_`` and the first 16 hex digits of the plan hash of ``bundle_mini/prereg-plan.json``.
ANALYSIS_ID = "a_b9dc3f9e7b73f069"


def _copy(tmp_path: Path) -> Path:
    bundle = tmp_path / "bundle_mini"
    shutil.copytree(FIXTURE, bundle)
    return bundle


def _table_bytes(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.glob("*.json"))}


@pytest.fixture(scope="module")
def analysed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """bundle_mini analysed once. The tests that use it only read it."""
    bundle = _copy(tmp_path_factory.mktemp("analysed"))
    assert run(bundle, load_plan(bundle / "prereg-plan.json"), run_id="run_mini") == ANALYSIS_ID
    return bundle


def test_cli_reanalysis_gives_the_golden_tables(
    analysed: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # ``golden/tables`` are the tables ``run()`` gives this bundle (regenerated in 5b-2,
    # when the plan of a study without a design became estimates only). Here the CLI
    # analyses a copy that already holds its analysis: it overwrites the deterministic
    # analysis id with the same table bytes.
    bundle = tmp_path / "bundle_mini"
    shutil.copytree(analysed, bundle)
    actual = bundle / "runs" / "run_mini" / "analysis" / ANALYSIS_ID / "tables"
    before = _table_bytes(actual)
    assert before == _table_bytes(FIXTURE / "golden" / "tables")
    assert main(["--bundle", str(bundle), "--run", "run_mini"]) == 0
    assert capsys.readouterr().out.strip() == ANALYSIS_ID
    assert _table_bytes(actual) == before


def test_plan_object_identity_with_prereg(tmp_path: Path) -> None:
    bundle = _copy(tmp_path)
    plan = load_plan(bundle / "prereg-plan.json")
    changed = plan.model_copy(update={"config_hash": "not-the-preregistered-plan"})
    with pytest.raises(ValueError, match="does not equal"):
        run(bundle, changed, run_id="run_mini")


def test_unavailable_endpoint_is_labelled_not_zeroed(analysed: Path) -> None:
    path = (
        analysed
        / "runs"
        / "run_mini"
        / "analysis"
        / ANALYSIS_ID
        / "tables"
        / "unpredictabench--not_yet_scored.json"
    )
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table["available"] is False
    assert "unavailable" in table["reason"]
    assert all(item["available"] is False and "effect" not in item for item in table["comparisons"])


def test_primary_figures_are_valid_svg_with_controls(analysed: Path) -> None:
    output = analysed / "runs" / "run_mini" / "analysis" / ANALYSIS_ID
    figures = sorted((output / "figures").glob("*.svg"))
    assert len(figures) == 2
    for path in figures:
        assert ET.parse(path).getroot().tag.endswith("svg")
    for path in (output / "tables").glob("*.json"):
        table = json.loads(path.read_text(encoding="utf-8"))
        if table.get("role") == "primary":
            assert len(table["controls"]) == 3


def test_manifest_hashes_inputs_and_records_tool_versions(analysed: Path) -> None:
    plan = load_plan(analysed / "prereg-plan.json")
    manifest_path = analysed / "runs" / "run_mini" / "analysis" / ANALYSIS_ID / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["plan_hash"] == plan.plan_hash
    assert manifest["inputs"]["runs/run_mini/run.json"]
    assert manifest["tools"]["python"]
