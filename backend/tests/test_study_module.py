"""A study's own decision report: the block of the study file and the process that runs it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from qr_llm_evals.analysis import study_module
from qr_llm_evals.analysis.study_module import StudyModuleError
from qr_llm_evals.cards import REPO_ROOT
from qr_llm_evals.models.schema import (
    DECISION_SETTINGS_MAX_BYTES,
    StudyConfig,
    canonical_json,
    config_hash,
)

FAKE_ROOT = Path(__file__).parent / "fixtures" / "registry"
FAKE = "fake_decision"


def _study(**decision_settings: Any) -> dict[str, Any]:
    config = yaml.safe_load((REPO_ROOT / "studies" / "study1.yaml").read_text(encoding="utf-8"))
    return {**config, "decision": {"module": FAKE, "settings": decision_settings}}


def _run(tmp_path: Path, study: dict[str, Any], *, state: str = "complete") -> tuple[Path, Path]:
    """A run folder with an analysis folder, as far as a report needs them."""
    study_dir = tmp_path / "studies" / "s_test"
    run_dir = study_dir / "runs" / "run_1"
    analysis_dir = run_dir / "analysis" / "a_test"
    (analysis_dir / "tables").mkdir(parents=True)
    (study_dir / "study.json").write_text(json.dumps({"config": study}), encoding="utf-8")
    (run_dir / "run.json").write_text(json.dumps({"state": state}), encoding="utf-8")
    plan = json.loads(
        (Path(__file__).parent / "fixtures" / "bundle_mini" / "prereg-plan.json").read_text(
            encoding="utf-8"
        )
    )
    (analysis_dir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (analysis_dir / "tables" / "one.json").write_text("{}", encoding="utf-8")
    return run_dir, analysis_dir


# ── the block of the study file ──────────────────────────────────────────────


def test_a_study_without_the_block_is_written_without_it() -> None:
    """Invariant 9: the block is never serialized when absent, so no older hash moves."""
    plain = {k: v for k, v in _study().items() if k != "decision"}
    study = StudyConfig.model_validate(plain)
    assert study.decision is None
    assert "decision" not in study.model_dump(mode="json")
    assert '"decision"' not in canonical_json(study)


def test_the_block_is_frozen_with_the_study() -> None:
    plain = StudyConfig.model_validate({k: v for k, v in _study().items() if k != "decision"})
    first = StudyConfig.model_validate(_study(threshold=0.05))
    second = StudyConfig.model_validate(_study(threshold=0.06))
    assert first.model_dump(mode="json")["decision"] == {
        "module": FAKE,
        "settings": {"threshold": 0.05},
    }
    assert len({config_hash(plain), config_hash(first), config_hash(second)}) == 3


@pytest.mark.parametrize(
    "module", ["../evals", "studies/x", "Thesis", "", "x" * 65, "1st", "a-b", "a.b"]
)
def test_a_module_is_named_and_never_given_as_a_path(module: str) -> None:
    config = _study()
    config["decision"]["module"] = module
    with pytest.raises(ValidationError):
        StudyConfig.model_validate(config)
    with pytest.raises(StudyModuleError, match="not the name of a decision module"):
        study_module.find(module, FAKE_ROOT)


def test_settings_are_plain_json_of_a_bounded_size() -> None:
    with pytest.raises(ValidationError, match="plain JSON"):
        StudyConfig.model_validate(_study(threshold=float("nan")))
    with pytest.raises(ValidationError, match="larger than"):
        StudyConfig.model_validate(_study(text="x" * DECISION_SETTINGS_MAX_BYTES))
    with pytest.raises(ValidationError):
        StudyConfig.model_validate({**_study(), "decision": {"module": FAKE}})
    with pytest.raises(ValidationError):
        StudyConfig.model_validate(
            {**_study(), "decision": {"module": FAKE, "settings": {}, "path": "x"}}
        )


# ── the module and its process ───────────────────────────────────────────────


def test_only_a_deployed_module_is_found() -> None:
    assert study_module.find(FAKE, FAKE_ROOT).directory == FAKE_ROOT / "studies" / FAKE
    with pytest.raises(StudyModuleError, match="no decision module 'ghost' is deployed"):
        study_module.find("ghost", FAKE_ROOT)
    # The repository's own: the thesis study.
    assert study_module.find("thesis_prompt_or_physics").directory.is_dir()


def test_check_returns_what_the_module_finds() -> None:
    module = study_module.find(FAKE, FAKE_ROOT)
    assert study_module.check(module, _study(threshold=0.05)) == []
    assert study_module.check(module, _study(refuse=["threshold is missing"])) == [
        "threshold is missing"
    ]


def test_a_folder_that_lacks_a_function_is_not_a_module() -> None:
    half = study_module.find("half_a_module", FAKE_ROOT)
    with pytest.raises(StudyModuleError, match=r"lacks \['report', 'registration'\]"):
        study_module.check(half, _study())


def test_registration_is_the_modules_text() -> None:
    module = study_module.find(FAKE, FAKE_ROOT)
    text = study_module.registration(module, _study(), {"config_hash": "c" * 64}, "abc1234")
    assert text.startswith("# Registration: ") and f"- config_hash: {'c' * 64}" in text
    assert "- commit: abc1234" in text


def test_a_report_is_written_beside_the_tables_and_recorded(tmp_path: Path) -> None:
    run_dir, analysis_dir = _run(tmp_path, _study(threshold=0.05))
    status = study_module.run_report(FAKE, run_dir, analysis_dir, repo_root=FAKE_ROOT)
    assert status["status"] == "complete", status
    assert (status["module"], status["title"], status["summary"]) == (
        FAKE,
        "A fake decision",
        "summary.md",
    )
    assert status["files"] == ["numbers.json", "summary.md"] and status["figures"] == ["one"]
    assert status["partial"] is None and "reason" not in status
    out = study_module.report_dir(analysis_dir)
    numbers = json.loads((out / "numbers.json").read_text(encoding="utf-8"))
    # The module got the analysis's plan and tables, the frozen study, and its own neighbour.
    assert numbers["tables"] == ["one"] and numbers["threshold"] == 0.05
    assert numbers["run"] == "run_1" and len(numbers["plan_hash"]) == 64
    assert numbers["greeting"].startswith("hello") and numbers["not_a_result"] is None
    assert study_module.read_status(analysis_dir) == status


def test_the_report_of_a_run_that_did_not_complete_says_so(tmp_path: Path) -> None:
    run_dir, analysis_dir = _run(tmp_path, _study(threshold=0.05), state="paused")
    status = study_module.run_report(FAKE, run_dir, analysis_dir, repo_root=FAKE_ROOT)
    assert status["status"] == "complete"
    assert status["partial"]["run_state"] == "paused"
    assert "Not a result of the study" in status["partial"]["note"]
    summary = (study_module.report_dir(analysis_dir) / "summary.md").read_text(encoding="utf-8")
    assert summary.startswith("Not a result: the run is paused.")


@pytest.mark.parametrize(
    ("settings", "reason"),
    [
        (
            {"fail": "the constants do not fit the-judge-key"},
            "RuntimeError: the constants do not fit",
        ),
        ({"no_summary": True}, "report wrote no summary.md"),
        ({"sleep": 60}, "was stopped after 1 s"),
    ],
)
def test_a_report_that_fails_is_recorded_and_raises_nothing(
    tmp_path: Path, settings: dict[str, Any], reason: str
) -> None:
    """The analysis stands without it: no exception, and nothing listed that could be served."""
    run_dir, analysis_dir = _run(tmp_path, _study(**settings))
    # A report of an earlier analysis of this run lies there already.
    first = study_module.run_report(
        FAKE, *_run_again(run_dir, analysis_dir, _study()), repo_root=FAKE_ROOT
    )
    assert first["status"] == "complete"
    (run_dir.parent.parent / "study.json").write_text(
        json.dumps({"config": _study(**settings)}), encoding="utf-8"
    )
    status = study_module.run_report(
        FAKE,
        run_dir,
        analysis_dir,
        repo_root=FAKE_ROOT,
        redact=lambda text: text.replace("the-judge-key", "[redacted]"),
        timeout=1.0 if "sleep" in settings else 60.0,
    )
    assert status["status"] == "failed" and reason in status["reason"], status
    assert "the-judge-key" not in json.dumps(status)
    assert status["files"] == [] and status["figures"] == []
    assert study_module.read_status(analysis_dir) == status


def _run_again(run_dir: Path, analysis_dir: Path, study: dict[str, Any]) -> tuple[Path, Path]:
    (run_dir.parent.parent / "study.json").write_text(
        json.dumps({"config": study}), encoding="utf-8"
    )
    return run_dir, analysis_dir


def test_a_module_that_is_not_deployed_any_more_fails_the_report_only(tmp_path: Path) -> None:
    run_dir, analysis_dir = _run(tmp_path, _study())
    status = study_module.run_report("ghost", run_dir, analysis_dir, repo_root=FAKE_ROOT)
    assert status["status"] == "failed" and "no decision module 'ghost'" in status["reason"]


def test_an_analysis_without_a_report_has_no_record(tmp_path: Path) -> None:
    _, analysis_dir = _run(tmp_path, _study())
    assert study_module.read_status(analysis_dir) is None
