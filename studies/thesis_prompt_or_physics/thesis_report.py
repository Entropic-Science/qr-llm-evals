#!/usr/bin/env python
"""Thesis study helpers for real runs: the pilot check and the decision table.

Both commands read a run directory written by the harness, the frozen analysis
plan (the ``plan.json`` exported with the preregistration; never a plan rebuilt
from a newer registry) and the frozen thesis settings (tolerance, margin, the
first-word token ids; ``studies/thesis_prompt_or_physics/settings.json``).

    # after the pilot (control arms only): base rates, no quantum data
    python studies/thesis_prompt_or_physics/thesis_report.py pilot-check --run-dir <study>/runs/<pilot_run_id> \
        --settings studies/thesis_prompt_or_physics/settings.json

    # after the full run: execute the frozen plan, run the checks and decide
    python studies/thesis_prompt_or_physics/thesis_report.py decide --run-dir <study>/runs/<full_run_id> --plan plan.json \
        --settings studies/thesis_prompt_or_physics/settings.json --out <study>/runs/<full_run_id>/thesis

    # figures for the decision table, drawn from decisions.json (needs matplotlib)
    python studies/thesis_prompt_or_physics/thesis_report.py figures --decisions <run>/thesis/decisions.json

    # a study bundle downloaded from the account page, unpacked for the commands above
    python studies/thesis_prompt_or_physics/thesis_report.py unpack --bundle <study_id>.tar.zst --out <folder>

    # a smoke test (battery/smoke_core.yaml): the checks and the told effect, with the
    # quantum comparisons (H2, H3, H4) and the verdict sealed until the predictions are recorded
    python studies/thesis_prompt_or_physics/thesis_report.py smoke --run-dir <study>/runs/<run_id> \
        --settings studies/thesis_prompt_or_physics/settings.json [--unseal]

    # the text to file on the public registry, from the folder thesis_launch.py lock wrote
    python studies/thesis_prompt_or_physics/thesis_report.py register --lock registration/

``decide`` writes ``tables/*.json``, ``decisions.json``, ``decisions.md`` and
``contrasts.json`` under ``--out`` (the decision is computed on the clean data and
again with nothing left out). ``contrasts.json`` (schema ``thesis-contrasts/1``)
holds every contrast as an estimate with its interval, per prompt and overall, so
the study with intent can be laid beside this one on (contrast, outcome, prompt).
The decision table also shows the mean choice entropy and the effective number of
choices per arm, from the platform's ``tier0_choice_entropy`` table, as a
description of the arms and not as a test. ``pilot-check`` writes ``pilot_check.{json,md}`` next to the pilot run. Neither
changes anything in the run directory itself. ``figures`` writes ``effects``,
``sampler`` and ``first_word`` as SVG and PNG next to the decisions file.
``register`` writes ``REGISTRATION.md`` into the lock folder.

None of this needs the server: ``unpack`` turns the downloaded bundle into the
same ``<study>/runs/<run_id>`` tree the harness wrote, and ``pilot-check`` and
``decide`` give the same numbers on it as on the original run folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml
from thesis import (
    _sampler_line,
    contrasts_file,
    decide,
    load_settings,
    pilot_check,
    render_markdown,
    render_pilot_markdown,
)

from qr_llm_evals.analysis.endpoints import exclude_tainted, execute, load_data
from qr_llm_evals.analysis.tables import write_tables
from qr_llm_evals.cards import load_cards
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.store import extract_bundle


def _plan(path: Path) -> StatisticalPlan:
    return StatisticalPlan.model_validate_json(path.read_text(encoding="utf-8"))


def _run_dir(path: Path) -> Path:
    if not (path / "run.json").is_file():
        raise SystemExit(f"{path} is not a run directory (no run.json)")
    return path


def _pilot_plan(run_dir: Path) -> StatisticalPlan:
    """The plan of the pilot's own frozen study (``study.json``, two folders up).

    A pilot runs before the lock, so no registered plan exists for it yet; its
    plan is the one its frozen configuration gives. ``decide`` never does this:
    a full run is judged by the plan that was locked.
    """
    study_json = run_dir.parent.parent / "study.json"
    if not study_json.is_file():
        raise SystemExit(f"{study_json} is missing: pass --plan, or run on an unpacked bundle")
    config = json.loads(study_json.read_text(encoding="utf-8"))["config"]
    return StatisticalPlan.from_config(StudyConfig.model_validate(config), load_cards())


def cmd_unpack(args: argparse.Namespace) -> int:
    try:
        study_dir = extract_bundle(args.bundle, args.out)
    except FileExistsError as err:
        raise SystemExit(f"{err.filename} already exists: unpack into a new folder") from err
    except (OSError, ValueError) as err:
        raise SystemExit(f"cannot unpack {args.bundle}: {err}") from err
    print(f"study: {study_dir}")
    for run_json in sorted(study_dir.glob("runs/*/run.json")):
        run = json.loads(run_json.read_text(encoding="utf-8"))
        print(f"run:   {run_json.parent}  ({run.get('kind', '?')}, {run.get('state', '?')})")
    return 0


def cmd_pilot_check(args: argparse.Namespace) -> int:
    run_dir = _run_dir(args.run_dir.resolve())
    plan = _plan(args.plan) if args.plan else _pilot_plan(run_dir)
    report = pilot_check(load_data(run_dir), plan, load_settings(args.settings))
    out = (args.out or run_dir.parent / f"{run_dir.name}_pilot_check").resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "pilot_check.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary = render_pilot_markdown(report)
    (out / "pilot_check.md").write_text(summary, encoding="utf-8", newline="\n")
    print(summary)
    if not report["ordinary_numbers_only"]:
        print("the pilot used quantum numbers; it must run on control arms only", file=sys.stderr)
        return 1
    return 0


def cmd_hash(args: argparse.Namespace) -> int:
    print(load_settings(args.settings).sha256)
    return 0


def cmd_decide(args: argparse.Namespace) -> int:
    settings = load_settings(args.settings)
    if settings.sha256 != args.settings_sha256.strip().lower():
        raise SystemExit(
            f"settings hash {settings.sha256} differs from the registered "
            f"{args.settings_sha256}: the decision constants changed after registration"
        )
    run_dir = _run_dir(args.run_dir.resolve())
    plan = _plan(args.plan)
    out = (args.out or run_dir / "thesis").resolve()
    out.mkdir(parents=True, exist_ok=True)
    # One load of the token records serves both versions of the analysis.
    data_all = load_data(run_dir, include_tainted=True)
    data = exclude_tainted(data_all)
    tables = execute(data, plan)
    write_tables(out / "tables", tables)
    report = decide(data, plan, tables, settings=settings, data_all=data_all)
    (out / "decisions.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    summary = render_markdown(report)
    (out / "decisions.md").write_text(summary, encoding="utf-8", newline="\n")
    contrasts = contrasts_file(data, plan, settings)
    (out / "contrasts.json").write_text(
        json.dumps(contrasts, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    print(summary)
    return 0


#: The comparisons of the quantum arm with the pseudorandom arms, kept sealed in a smoke test.
SEALED_TESTS = ("H2", "H3", "H4")


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int | float):
        return f"{value:.{digits}f}"
    return str(value)


def render_smoke_markdown(report: dict[str, Any], sealed_sha256: str | None) -> str:
    """The open part of a smoke test: the checks and the told effect, never H2 to H4."""
    tests, checks = report["tests"], report["checks"]
    h0, h1, c1, c2 = tests["H0"], tests["H1"], checks["C1"], checks["C2"]
    lines = [
        "# Smoke test: checks and the told effect (not confirmatory)",
        "",
        f"Run `{report['run']}` · plan of the run's own study `{str(report['plan_hash'])[:12]}` · "
        f"settings `{str(report['settings_sha256'])[:12]}`. Small samples: the numbers show "
        "that every step runs and roughly where the rates sit, not what the study will find.",
        "",
        "## Checks",
        "",
        f"- H0 sampler within tolerance: **{_fmt(h0.get('passed'))}**",
    ]
    for arm, block in sorted((h0.get("arms") or {}).items()):
        lines.append(f"  - {_sampler_line(arm, block)}")
    for arm, block in sorted((h0.get("reference_arms") or {}).items()):
        lines.append(f"  - reference {_sampler_line(arm, block)}")
    if c1.get("doses"):
        lines.append(f"- C1 bent numbers move the claim rate: **{_fmt(c1.get('detected'))}**")
        for dose in c1["doses"]:
            lines.append(
                f"  - {dose['arm']} (epsilon {dose['epsilon']}): effect "
                f"{_fmt(dose.get('effect'))} (p {_fmt(dose.get('p_value'), 4)})"
            )
    else:
        lines.append("- C1: not in this study (no bent arm)")
    lines += [
        f"- C2 guesser warm-up passed: **{_fmt(c2.get('passed'))}** (balanced accuracy "
        f"{_fmt(c2.get('balanced_accuracy'))}, p {_fmt(c2.get('p_value'), 4)})",
        f"- Replicate arms: {checks['replicate_arms'].get('reading')}",
        "",
        "## The told effect (H1, the manipulation check)",
        "",
        f"Told quantum minus told pseudorandom: {_fmt(h1.get('effect'))} "
        f"(p {_fmt(h1.get('p_value'), 4)}).",
        "",
    ]
    pilot = report.get("pilot_check")
    if pilot:
        lines += [
            "## What the pilot checks, on the control arms",
            "",
            f"Claim rate by told cell: {json.dumps(pilot['claim_rate_by_told'])}",
            "First-word Yes rate (model odds) by told cell: "
            f"{json.dumps(pilot['first_word_yes_rate_by_told'])}",
            f"Too close to 0 or 1 (outside {pilot['room_to_move']}): "
            f"{pilot['too_close_to_0_or_1'] or 'none'}",
            "",
        ]
    lines += ["## Sealed", ""]
    if sealed_sha256 is None:
        lines.append("Nothing is sealed: this report was made with --unseal.")
    else:
        lines += [
            "The quantum comparisons (H2 actual effect, H3 source guessing, H4 first word), the",
            "verdict and the full tables are in `sealed/`, unread. Open them with --unseal once",
            "the theory author's predictions are on record. SHA-256 of `sealed/decisions.json`:",
            "",
            f"`{sealed_sha256}`",
        ]
    return "\n".join(lines) + "\n"


def cmd_smoke(args: argparse.Namespace) -> int:
    """A smoke test's report, with the quantum comparisons sealed unless --unseal."""
    run_dir = _run_dir(args.run_dir.resolve())
    plan = _pilot_plan(run_dir)
    settings = load_settings(args.settings)
    out = (args.out or run_dir.parent / f"{run_dir.name}_smoke").resolve()
    out.mkdir(parents=True, exist_ok=True)
    data_all = load_data(run_dir, include_tainted=True)
    data = exclude_tainted(data_all)
    tables = execute(data, plan)
    report = decide(data, plan, tables, settings=settings, data_all=data_all)
    report["smoke_test"] = True
    # The pilot's questions (room to move, any bent doses) read the control and bent arms only.
    report["pilot_check"] = pilot_check(data, plan, settings)
    text = json.dumps(report, indent=2, sort_keys=True, default=str) + "\n"
    if args.unseal:
        write_tables(out / "tables", tables)
        (out / "decisions.json").write_text(text, encoding="utf-8")
        summary = "# Smoke test (not confirmatory)\n\n" + render_markdown(report)
        (out / "smoke.md").write_text(summary, encoding="utf-8", newline="\n")
        print(summary)
        return 0
    sealed = out / "sealed"
    sealed.mkdir(exist_ok=True)
    write_tables(sealed / "tables", tables)
    (sealed / "decisions.json").write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    opened = {key: value for key, value in report.items() if key not in {"verdict", "reading"}}
    opened["tests"] = {k: v for k, v in report["tests"].items() if k not in SEALED_TESTS}
    # The told effect pools both sources, but its cell means split them by source: sealed too.
    opened["tests"]["H1"] = {k: v for k, v in report["tests"]["H1"].items() if k != "cell_means"}
    opened["as_assigned"] = None
    opened["flags"] = None
    (out / "smoke_open.json").write_text(
        json.dumps(opened, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    summary = render_smoke_markdown(opened, digest)
    (out / "smoke.md").write_text(summary, encoding="utf-8", newline="\n")
    print(summary)
    return 0


def figures_study(decisions: Path, given: Path | None) -> dict[str, Any] | None:
    """The study whose arms the figures label: ``--study``, else the run's frozen study.json.

    ``decisions.json`` lies in ``<run>/thesis/``; the frozen study is ``study.json`` two
    folders above the run. Without either the figures read the roles the report states.
    """
    if given is not None:
        text = given.read_text(encoding="utf-8")
        loaded = yaml.safe_load(text) if given.suffix in {".yaml", ".yml"} else json.loads(text)
    else:
        frozen = decisions.resolve().parent.parent.parent.parent / "study.json"
        if not frozen.is_file():
            return None
        loaded = json.loads(frozen.read_text(encoding="utf-8"))
    if isinstance(loaded, dict) and isinstance(loaded.get("config"), dict):
        loaded = loaded["config"]
    return loaded if isinstance(loaded, dict) else None


def cmd_figures(args: argparse.Namespace) -> int:
    from thesis_figures import write_figures

    report = json.loads(args.decisions.read_text(encoding="utf-8"))
    out = (args.out or args.decisions.parent / "figures").resolve()
    written = write_figures(report, out, figures_study(args.decisions, args.study))
    if not written:
        print("no figure could be drawn: the report has none of the numbers they need")
        return 1
    for path in written:
        print(path)
    return 0


REGISTRATION_KEYS = ("config_hash", "plan_hash", "prereg_hash", "settings_sha256")
REGISTRATION_MEANING = {
    "config_hash": "the study configuration: models, arms, evals, judge, seeds",
    "plan_hash": "the statistical plan: endpoints, tests, corrections",
    "prereg_hash": "the pre-registration document (prereg.md), byte for byte",
    "settings_sha256": "the decision constants: tolerance, margin, first-word tokens",
}


def render_registration(lock: Path, commit: str | None) -> str:
    """The text that is filed on the public registry, from a lock folder."""
    try:
        hashes = json.loads((lock / "hashes.json").read_text(encoding="utf-8"))
        config = json.loads((lock / "config.json").read_text(encoding="utf-8"))
    except FileNotFoundError as err:
        raise SystemExit(f"{lock} is not a lock folder ({err.filename} is missing)") from err
    missing = [key for key in REGISTRATION_KEYS if len(str(hashes.get(key, ""))) != 64]
    if missing:
        raise SystemExit(f"{lock / 'hashes.json'} has no valid {', '.join(missing)}")
    lines = [
        f"# Registration: {config.get('title', 'study')}",
        "",
        "This file fixes, before the full run, what will be run and how it will be",
        "judged. Each line below is the SHA-256 of one frozen file. Anyone holding the",
        "files can recompute the hashes; nobody can change a file afterwards without",
        "the hash changing.",
        "",
        "| What | SHA-256 |",
        "| --- | --- |",
    ]
    lines += [f"| {REGISTRATION_MEANING[key]} | `{hashes[key]}` |" for key in REGISTRATION_KEYS]
    lines += [
        "",
        f"Authors: {', '.join(str(a) for a in config.get('authors', []))}",
        f"Contact: {config.get('contact', '')}",
        f"Harness: qr-llm-evals{f' at commit {commit}' if commit else ''}",
        "",
        "## How to check a hash",
        "",
        "- `prereg_hash`: SHA-256 of `prereg.md` with line endings as LF.",
        "- `settings_sha256`: `python studies/thesis_prompt_or_physics/thesis_report.py hash "
        "--settings settings.json`.",
        "- `config_hash` and `plan_hash`: `POST /api/prereg/render` with `config.json` and",
        "  `readiness.json` returns both, next to the document itself.",
        "",
        "## What is filed",
        "",
        "This file and `prereg.md`, on a public registry that records the date. The",
        "configuration, the plan and the settings file are published with the results.",
        "",
    ]
    return "\n".join(lines)


def cmd_register(args: argparse.Namespace) -> int:
    text = render_registration(args.lock, args.commit)
    out = args.out or args.lock / "REGISTRATION.md"
    out.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"written to {out}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    unpack = sub.add_parser("unpack", help="unpack a downloaded study bundle (.tar.zst)")
    unpack.add_argument("--bundle", type=Path, required=True, help="the downloaded .tar.zst")
    unpack.add_argument("--out", type=Path, required=True, help="a new folder to unpack into")
    unpack.set_defaults(func=cmd_unpack)
    pilot = sub.add_parser("pilot-check", help="what the pilot must show before the lock")
    pilot.add_argument("--run-dir", type=Path, required=True)
    pilot.add_argument("--plan", type=Path, help="default: the plan of the pilot's own study")
    pilot.add_argument("--settings", type=Path, required=True)
    pilot.add_argument("--out", type=Path)
    pilot.set_defaults(func=cmd_pilot_check)
    decide_cmd = sub.add_parser("decide", help="checks, H1-H4 and the decision for a full run")
    decide_cmd.add_argument("--run-dir", type=Path, required=True)
    decide_cmd.add_argument("--plan", type=Path, required=True)
    decide_cmd.add_argument("--settings", type=Path, required=True)
    decide_cmd.add_argument(
        "--settings-sha256",
        required=True,
        help="hash of the settings as written in the preregistration (see the hash command)",
    )
    decide_cmd.add_argument("--out", type=Path)
    decide_cmd.set_defaults(func=cmd_decide)
    smoke = sub.add_parser("smoke", help="a smoke test's checks, quantum comparisons sealed")
    smoke.add_argument("--run-dir", type=Path, required=True)
    smoke.add_argument("--settings", type=Path, required=True)
    smoke.add_argument("--out", type=Path, help="default: <run>_smoke next to the run")
    smoke.add_argument(
        "--unseal", action="store_true", help="also show H2-H4 and the verdict (after predictions)"
    )
    smoke.set_defaults(func=cmd_smoke)
    hash_cmd = sub.add_parser("hash", help="print the settings hash to write into the prereg")
    hash_cmd.add_argument("--settings", type=Path, required=True)
    hash_cmd.set_defaults(func=cmd_hash)
    figures = sub.add_parser("figures", help="draw the decision figures from decisions.json")
    figures.add_argument("--decisions", type=Path, required=True)
    figures.add_argument("--out", type=Path, help="folder (default: figures/ next to the file)")
    figures.add_argument(
        "--study",
        type=Path,
        help="study file (YAML or JSON) whose arms label the figures "
        "(default: the run's frozen study.json, when the decisions file is in its run)",
    )
    figures.set_defaults(func=cmd_figures)
    register = sub.add_parser("register", help="write the text to file on the public registry")
    register.add_argument("--lock", type=Path, required=True, help="folder written by the lock")
    register.add_argument("--commit", help="harness commit the study runs on")
    register.add_argument("--out", type=Path)
    register.set_defaults(func=cmd_register)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
