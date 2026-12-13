"""A decision module for the tests of ``qr_llm_evals.analysis.study_module``.

It does what a module must and nothing of a real study. Its settings steer it,
so a test can make it refuse a study, fail, take long or write no summary.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from neighbour import GREETING  # a module may import the files beside it

from qr_llm_evals.analysis.decisions import unfinished_state

TITLE = "A fake decision"
SUMMARY = "summary.md"
SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"><title>{}</title></svg>\n'


def _settings(study: Mapping[str, Any]) -> Mapping[str, Any]:
    return study["decision"]["settings"]


def check(study: Mapping[str, Any]) -> list[str]:
    print("a module may print; the answer is still read")
    return [str(problem) for problem in _settings(study).get("refuse", [])]


def report(
    *, run_dir: Path, plan: Any, study: Mapping[str, Any], tables: Mapping[str, Any], out: Path
) -> None:
    settings = _settings(study)
    if settings.get("fail"):
        raise RuntimeError(str(settings["fail"]))
    time.sleep(float(settings.get("sleep", 0)))
    if settings.get("no_summary"):
        return
    state = unfinished_state(run_dir)
    numbers = {
        "greeting": GREETING,
        "plan_hash": plan.plan_hash,
        "run": run_dir.name,
        "tables": sorted(tables),
        "threshold": settings.get("threshold"),
        "not_a_result": state,
    }
    (out / "numbers.json").write_text(json.dumps(numbers, sort_keys=True), encoding="utf-8")
    note = "" if state is None else f"Not a result: the run is {state}.\n\n"
    (out / SUMMARY).write_text(
        f"{note}# {TITLE}\n\nThreshold {settings.get('threshold')}.\n", encoding="utf-8"
    )
    (out / "figures").mkdir(exist_ok=True)
    (out / "figures" / "one.svg").write_text(SVG.format(state or "result"), encoding="utf-8")


def registration(*, study: Mapping[str, Any], hashes: Mapping[str, str], commit: str | None) -> str:
    lines = [f"# Registration: {study['title']}", ""]
    lines += [f"- {key}: {value}" for key, value in sorted(hashes.items())]
    lines += [f"- commit: {commit}", ""]
    return "\n".join(lines)
