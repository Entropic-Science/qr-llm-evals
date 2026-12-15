"""Where the definitions cut out of the large modules live (audit M-03).

Each cut is a move of whole definitions. The module a name came from still
passes it on, so an import written before the cut finds the same object.
"""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path
from typing import Any

import pytest

from qr_llm_evals import runner
from qr_llm_evals.analysis import data as analysis_data
from qr_llm_evals.analysis import endpoints as analysis_endpoints
from qr_llm_evals.cards import result_checks
from qr_llm_evals.cards.result_checks import breaker, catalogue, detectors
from qr_llm_evals.prereg import entropy_text
from qr_llm_evals.runner import (
    check_feed,
    control,
    entropy_probe,
    headless,
    inspect_dispatch,
    lines,
    orchestrator,
    repair,
    reply,
    sample,
)
from qr_llm_evals.runner import config as runner_config

SRC = Path(__file__).resolve().parents[1] / "src" / "qr_llm_evals"

# ``qr_llm_evals.prereg.render`` as an attribute is the function the package exports.
prereg_render = importlib.import_module("qr_llm_evals.prereg.render")

#: (the module a name was cut from, the module that defines it now, the names)
MOVES = [
    (orchestrator, control, ["CheckStopped", "StartRefused"]),
    (orchestrator, repair, ["FLAG_DETAIL_MAX"]),
    (runner, headless, ["run_headless"]),
    (result_checks, catalogue, ["CHECKS_VERSION", "FLAG_KINDS", "STOP_RULES", "FlagKind"]),
    (result_checks, detectors, ["entropy_tally", "fallback_verdict", "parse_score"]),
    (result_checks, breaker, ["Breaker", "PhaseCell", "Trip"]),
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


#: The modules that hold methods of ``Orchestrator`` moved whole as functions of ``orch``.
METHOD_MODULES = (check_feed, inspect_dispatch, lines, reply)


@pytest.mark.parametrize("module", METHOD_MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_a_moved_method_is_called_by_a_method_of_its_name_and_defined_once(module: Any) -> None:
    """The class keeps each moved method as a call of the function, so callers and tests still
    find it on the object; its body lives in one place only."""
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    moved = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    cls = next(
        node
        for node in ast.parse(Path(orchestrator.__file__).read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef) and node.name == "Orchestrator"
    )
    kept: dict[str, str] = {}
    for node in cls.body:
        if isinstance(node, ast.FunctionDef):
            kept[node.name] = ast.unparse(node)
        elif isinstance(node, ast.Assign):
            kept |= {t.id: ast.unparse(node) for t in node.targets if isinstance(t, ast.Name)}
    short = module.__name__.rsplit(".", 1)[-1]
    for name in moved:
        assert re.search(rf"\b_{short}\.{name}\b", kept[name]), name
        assert kept[name].count("\n") <= 12, name
