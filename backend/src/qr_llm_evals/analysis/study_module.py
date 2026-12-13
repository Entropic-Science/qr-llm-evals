"""A study's own decision report: the module under ``studies/`` and the process that runs it.

A study may compute a decision report beside the harness's own analysis: its
own hypotheses, checks and decision rules, with constants it registered. The
code for it is not part of this package. It is a folder of ``studies/`` in the
repository, named by the study's ``decision.module``, that holds a file
``study_module.py`` with:

``TITLE``
    The heading the report is shown under.
``SUMMARY``
    The name of the Markdown file among the report's files that a reader is
    shown first.
``check(study) -> list[str]``
    What is wrong with the study for this module, above all with
    ``decision.settings``; empty when nothing is. Asked before a study is
    frozen, so it must not need a run.
``report(*, run_dir, plan, study, tables, out) -> None``
    Compute the report of the run in ``run_dir`` and write it under ``out``:
    JSON and Markdown files, and SVG figures under ``out/figures``. ``plan``
    is the plan the analysis ran, ``tables`` are the tables it wrote and
    ``study`` is the frozen study. For a run that did not complete
    (:func:`qr_llm_evals.analysis.decisions.unfinished_state`), every file
    must say that it is not a result.
``registration(*, study, hashes, commit) -> str``
    The text to file on a public registry for the frozen study: its hashes,
    what each one fixes and how anyone recomputes it.

``study`` is the study configuration as dumped JSON in all three.

**The server never imports such a module.** It runs this file as a program
(``python -m qr_llm_evals.analysis.study_module``), which loads the module and
calls one of the three functions. So the package depends on no study, a module
may import its own neighbours and anything of the package, and a report that
fails or runs out of memory ends its own process and nothing else: the server,
a run that is generating and the keys it holds are untouched. The parent's
side is :func:`find`, :func:`check`, :func:`registration` and
:func:`run_report`; the child's side is :func:`main`.

Only a module that is in the deployed repository can be named. A study file
gives a name, never a path, and no code can be uploaded.

Nothing here reads a flag, a caution or a stop of a run.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import re
import subprocess  # nosec B404 - runs this interpreter on this package, see _run_child
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from qr_llm_evals.analysis import partial
from qr_llm_evals.analysis.decisions import unfinished_state
from qr_llm_evals.cards import REPO_ROOT
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.store.artifacts import read_json, write_json

#: The folder of the repository that holds the studies' own code.
STUDIES_DIR = "studies"
#: The file of a study folder that makes it a decision module.
MODULE_FILE = "study_module.py"
#: Where a report lies inside its analysis folder, and the record of how it went.
REPORT_DIR = "study_report"
STATUS_FILE = "report.json"
FIGURES_DIR = "figures"
STATUS_SCHEMA = 1
#: What a module must offer.
FUNCTIONS = ("check", "report", "registration")
MODULE_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
#: A check or a registration text reads the study and nothing else.
QUICK_TIMEOUT_S = 120.0
#: A report reads every token record of the run. It holds the one analysis slot
#: of the process while it runs, so it is stopped when it takes longer than this.
REPORT_TIMEOUT_S = 4 * 3600.0
#: How much of a failed child's last words the status record keeps.
_REASON_CHARS = 500


class StudyModuleError(Exception):
    """A decision module is missing, broken or failed. The message is for the operator."""


@dataclass(frozen=True)
class StudyModule:
    """A decision module of the deployed repository."""

    name: str
    directory: Path


def find(name: str, repo_root: Path | None = None) -> StudyModule:
    """The decision module ``name`` of the repository (the deployed one unless given).

    Raises :class:`StudyModuleError` when the name is not a module name or no
    such module is deployed.
    """
    if not MODULE_NAME.fullmatch(name):
        raise StudyModuleError(f"{name!r} is not the name of a decision module")
    directory = (REPO_ROOT if repo_root is None else repo_root) / STUDIES_DIR / name
    if not (directory / MODULE_FILE).is_file():
        raise StudyModuleError(
            f"no decision module {name!r} is deployed "
            f"({STUDIES_DIR}/{name}/{MODULE_FILE} does not exist)"
        )
    return StudyModule(name=name, directory=directory)


# ── the parent's side ────────────────────────────────────────────────────────


def _child_env() -> dict[str, str]:
    """The child's environment: the parent's, with UTF-8 text and no bytecode files.

    The environment of the service holds addresses, limits and paths and no
    secret (provider keys live in memory only; AGENTS.md invariant 3), so it
    is passed on as it is.
    """
    return {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def _last_words(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][-_REASON_CHARS:] if lines else ""


def _run_child(
    module: StudyModule,
    command: str,
    args: list[str],
    *,
    payload: Mapping[str, Any] | None,
    timeout: float,
) -> str:
    """Run one command of the child and return what it printed.

    Raises :class:`StudyModuleError` with the child's last line when it failed
    or took longer than ``timeout``.
    """
    argv = [
        sys.executable,
        "-m",
        __name__,
        command,
        "--module-dir",
        str(module.directory),
        *args,
    ]
    try:
        done = subprocess.run(  # noqa: S603  # nosec B603 - fixed argv, no shell
            argv,
            input=None if payload is None else json.dumps(payload),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=_child_env(),
            check=False,
        )
    except subprocess.TimeoutExpired as err:
        raise StudyModuleError(
            f"decision module {module.name!r}: {command} was stopped after {timeout:.0f} s"
        ) from err
    except OSError as err:
        raise StudyModuleError(
            f"decision module {module.name!r}: {command} could not be started ({err})"
        ) from err
    if done.returncode != 0:
        said = _last_words(done.stderr) or f"exit status {done.returncode}"
        raise StudyModuleError(f"decision module {module.name!r}: {command} failed: {said}")
    return done.stdout


def _answer(module: StudyModule, command: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    printed = _run_child(module, command, [], payload=payload, timeout=QUICK_TIMEOUT_S)
    try:
        answer = json.loads(printed)
    except json.JSONDecodeError as err:
        raise StudyModuleError(
            f"decision module {module.name!r}: {command} gave no answer"
        ) from err
    if not isinstance(answer, dict):
        raise StudyModuleError(f"decision module {module.name!r}: {command} gave no answer")
    return answer


def check(module: StudyModule, study: Mapping[str, Any]) -> list[str]:
    """What ``module`` finds wrong with ``study``; empty when it accepts the study."""
    problems = _answer(module, "check", {"study": dict(study)}).get("problems")
    if not isinstance(problems, list):
        raise StudyModuleError(f"decision module {module.name!r}: check gave no list of problems")
    return [str(problem) for problem in problems]


def registration(
    module: StudyModule,
    study: Mapping[str, Any],
    hashes: Mapping[str, str],
    commit: str | None,
) -> str:
    """The registration text of the frozen ``study`` with its ``hashes``."""
    payload = {"study": dict(study), "hashes": dict(hashes), "commit": commit}
    text = _answer(module, "registration", payload).get("text")
    if not isinstance(text, str) or not text.strip():
        raise StudyModuleError(f"decision module {module.name!r}: registration gave no text")
    return text


def report_dir(analysis_dir: Path) -> Path:
    return analysis_dir / REPORT_DIR


def read_status(analysis_dir: Path) -> dict[str, Any] | None:
    """The record of the report of an analysis, or ``None`` when it has none."""
    path = report_dir(analysis_dir) / STATUS_FILE
    if not path.is_file():
        return None
    try:
        status = read_json(path)
    except (OSError, ValueError):
        return None
    return status if isinstance(status, dict) else None


def _report_files(out: Path) -> tuple[list[Path], list[Path]]:
    """The files and the figures of the report in ``out``, without its record."""
    files = sorted(
        path
        for path in out.iterdir()
        if path.is_file() and path.suffix in {".json", ".md"} and path.name != STATUS_FILE
    )
    figures = out / FIGURES_DIR
    return files, sorted(figures.glob("*.svg")) if figures.is_dir() else []


def _listing(out: Path) -> dict[str, list[str]]:
    files, figures = _report_files(out)
    return {"files": [path.name for path in files], "figures": [path.stem for path in figures]}


def _clear(out: Path) -> None:
    """Remove the files of an earlier report of this analysis.

    A report is computed again when its analysis is (a partial analysis of a
    run that has more replies now, under the same name). What the new one does
    not write must not be left from the old one and be taken for its own.
    These files are derived from the run and are computed again from it; no
    reply, score or table is touched.
    """
    files, figures = _report_files(out)
    for path in (*files, *figures):
        path.unlink()


def run_report(
    name: str,
    run_dir: Path,
    analysis_dir: Path,
    *,
    repo_root: Path | None = None,
    redact: Callable[[str], str] = str,
    timeout: float = REPORT_TIMEOUT_S,
) -> dict[str, Any]:
    """Compute the report of module ``name`` for the analysis in ``analysis_dir``.

    The child writes the report's files under ``analysis_dir/study_report``;
    this writes ``report.json`` beside them, the record of how it went, and
    returns it. A report that failed (the module is not deployed any more, it
    raised, it ran out of time or memory) is recorded as failed with the
    reason and raises nothing: the analysis it belongs to stands without it.
    ``redact`` is applied to the reason before it is stored.
    """
    out = report_dir(analysis_dir)
    out.mkdir(parents=True, exist_ok=True)
    unfinished = unfinished_state(run_dir)
    status: dict[str, Any] = {
        "schema_version": STATUS_SCHEMA,
        "module": name,
        "status": "running",
        "title": None,
        "summary": None,
        "files": [],
        "figures": [],
        partial.PARTIAL_KEY: None if unfinished is None else partial.label(unfinished),
    }
    # Written first, and the earlier report's files removed, so that a report left
    # over from an earlier analysis of this run is never taken for the one that is
    # being computed, or for one that failed.
    write_json(out / STATUS_FILE, status)
    _clear(out)
    started = time.monotonic()
    try:
        module = find(name, repo_root)
        printed = _run_child(
            module,
            "report",
            ["--run-dir", str(run_dir), "--analysis-dir", str(analysis_dir)],
            payload=None,
            timeout=timeout,
        )
        described = json.loads(printed)
        status.update(
            status="complete",
            title=str(described["title"]),
            summary=str(described["summary"]),
            **_listing(out),
        )
        if status["summary"] not in status["files"]:
            raise StudyModuleError(f"decision module {name!r}: report wrote no {status['summary']}")
    except (StudyModuleError, ValueError, KeyError, TypeError, OSError) as err:
        status.update(status="failed", reason=redact(str(err))[:_REASON_CHARS])
    status["seconds"] = round(time.monotonic() - started, 1)
    write_json(out / STATUS_FILE, status)
    return status


# ── the child's side ─────────────────────────────────────────────────────────


def load(directory: Path) -> ModuleType:
    """Import ``study_module.py`` of ``directory`` and check that it offers what a module must.

    The folder is put first on the import path, so the module can import the
    files beside it. Called in the child process only.
    """
    path = directory / MODULE_FILE
    spec = importlib.util.spec_from_file_location("qr_study_module", path)
    if spec is None or spec.loader is None:
        raise StudyModuleError(f"cannot build an import spec for {path}")
    sys.path.insert(0, str(directory))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    missing = [name for name in FUNCTIONS if not callable(getattr(module, name, None))]
    missing += [
        name for name in ("TITLE", "SUMMARY") if not isinstance(getattr(module, name, None), str)
    ]
    if missing:
        raise StudyModuleError(f"{path} lacks {missing}")
    return module


def _prefer_this_process_when_memory_runs_out() -> None:
    """Ask the kernel to end this process first when memory runs out (Linux only).

    A report loads every token record of a run. If that is more than the
    machine has, the process that goes should be this one, not the server
    that started it.
    """
    with contextlib.suppress(OSError):
        Path("/proc/self/oom_score_adj").write_text("1000", encoding="ascii")


def _child_report(module: ModuleType, run_dir: Path, analysis_dir: Path) -> dict[str, Any]:
    plan = StatisticalPlan.model_validate_json(
        (analysis_dir / "plan.json").read_text(encoding="utf-8")
    )
    study = read_json(run_dir.parent.parent / "study.json")["config"]
    tables = {
        path.stem: read_json(path) for path in sorted((analysis_dir / "tables").glob("*.json"))
    }
    module.report(
        run_dir=run_dir, plan=plan, study=study, tables=tables, out=report_dir(analysis_dir)
    )
    return {"title": module.TITLE, "summary": module.SUMMARY}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m qr_llm_evals.analysis.study_module",
        description="Run one function of a study's decision module (started by the server).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "registration", "report"):
        command = sub.add_parser(name)
        command.add_argument("--module-dir", type=Path, required=True)
        if name == "report":
            command.add_argument("--run-dir", type=Path, required=True)
            command.add_argument("--analysis-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    _prefer_this_process_when_memory_runs_out()
    payload = json.loads(sys.stdin.read()) if args.command != "report" else {}
    # Whatever the module prints goes to the error stream: the answer is the
    # only thing on the output.
    with contextlib.redirect_stdout(sys.stderr):
        module = load(args.module_dir)
        if args.command == "check":
            answer: dict[str, Any] = {"problems": list(module.check(payload["study"]))}
        elif args.command == "registration":
            answer = {
                "text": module.registration(
                    study=payload["study"], hashes=payload["hashes"], commit=payload.get("commit")
                )
            }
        else:
            answer = _child_report(module, args.run_dir, args.analysis_dir)
    sys.stdout.write(json.dumps(answer))
    return 0


__all__ = [
    "FIGURES_DIR",
    "MODULE_FILE",
    "REPORT_DIR",
    "REPORT_TIMEOUT_S",
    "STATUS_FILE",
    "STUDIES_DIR",
    "StudyModule",
    "StudyModuleError",
    "check",
    "find",
    "load",
    "main",
    "read_status",
    "registration",
    "report_dir",
    "run_report",
]

if __name__ == "__main__":
    raise SystemExit(main())
