"""Where the definitions cut out of the large modules live (audit M-03).

Each cut is a move of whole definitions. The module a name came from still
passes it on, so an import written before the cut finds the same object.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

from qr_llm_evals.analysis import data as analysis_data
from qr_llm_evals.analysis import endpoints as analysis_endpoints
from qr_llm_evals.prereg import entropy_text
from qr_llm_evals.runner import config as runner_config
from qr_llm_evals.runner import entropy_probe, orchestrator, sample

SRC = Path(__file__).resolve().parents[1] / "src" / "qr_llm_evals"

# ``qr_llm_evals.prereg.render`` as an attribute is the function the package exports.
prereg_render = importlib.import_module("qr_llm_evals.prereg.render")

#: (the module a name was cut from, the module that defines it now, the names)
MOVES = [
    (orchestrator, runner_config, ["RunnerConfig"]),
    (orchestrator, entropy_probe, ["ENTROPY_HEALTH_PATH", "EntropyProbe", "EntropyStatus"]),
    (
        orchestrator,
        sample,
        [
            "DELTA_MIN_INTERVAL_S",
            "DispatchHooks",
            "SampleJob",
            "SampleOutcome",
            "TokenFallback",
            "WindowTagger",
            "request_class_of",
            "sample_tps",
        ],
    ),
    (
        analysis_endpoints,
        analysis_data,
        [
            "GROUP_SCORER",
            "GROUP_SUMMARY_FILE",
            "JUDGE_SCORE_FIELD",
            "AnalysisData",
            "exclude_tainted",
            "load_data",
            "tainted_refs",
        ],
    ),
    (
        prereg_render,
        entropy_text,
        [
            "SHARED_CARDS_LIMIT",
            "creative_sentence",
            "entropy_paragraphs",
            "registered_rules_section",
            "schedule_paragraphs",
            "seed_sentence",
        ],
    ),
]


def _defined_in(module_file: str) -> set[str]:
    tree = ast.parse(Path(module_file).read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


@pytest.mark.parametrize(("old", "new", "names"), MOVES, ids=lambda v: getattr(v, "__name__", ""))
def test_a_moved_name_has_one_definition_and_the_old_module_passes_it_on(
    old: object, new: object, names: list[str]
) -> None:
    old_file, new_file = old.__file__, new.__file__  # type: ignore[attr-defined]
    defined_old, defined_new = _defined_in(old_file), _defined_in(new_file)
    for name in names:
        assert name in defined_new, f"{name} is not defined in {new_file}"
        assert name not in defined_old, f"{name} is defined a second time in {old_file}"
        assert getattr(old, name) is getattr(new, name)


def test_the_runner_package_still_exports_what_the_orchestrator_passed_on() -> None:
    from qr_llm_evals import runner

    assert runner.RunnerConfig is runner_config.RunnerConfig
    assert runner.SampleJob is sample.SampleJob
    assert runner.EntropyProbe is entropy_probe.EntropyProbe


def test_the_cut_modules_import_nothing_of_the_module_they_came_from() -> None:
    """A cut that imported its origin back would be a cycle, not a split."""
    for new, origin in (
        ("runner/sample.py", "qr_llm_evals.runner.orchestrator"),
        ("runner/entropy_probe.py", "qr_llm_evals.runner.orchestrator"),
        ("runner/config.py", "qr_llm_evals.runner.orchestrator"),
        ("analysis/data.py", "qr_llm_evals.analysis.endpoints"),
        ("prereg/entropy_text.py", "qr_llm_evals.prereg.render"),
    ):
        tree = ast.parse((SRC / new).read_text(encoding="utf-8"))
        imported = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        } | {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        assert origin not in imported, f"{new} imports {origin}"
