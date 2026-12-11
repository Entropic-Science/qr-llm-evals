#!/usr/bin/env python
"""Compare the tables of an analysed run with the register of outcomes.

``docs/EVAL_REQUIREMENTS.md`` ("Outcomes") says for every outcome of every eval
whether a run produces a value for it. This script reads the tables of one
analysis and reports each outcome of the study's evals whose table disagrees:

* the register calls it available (``per reply``, ``per group``, ``judged``,
  ``token stream``, or ``other name`` with "available:" in the last column) and
  the table is missing or has no value;
* the register says no run produces it and the table has a value.

An outcome of a ``special block`` without a value is printed as a note and does
not fail the audit: several of those blocks are computed only in a designed
study or from supervised sessions, and the register says which.

Usage::

    python scripts/audit_endpoints.py <study folder or unpacked bundle> [--run-id ID]
    python scripts/audit_endpoints.py <study folder> --tables <folder of table JSON files>

Without ``--run-id`` the study must have one run; the newest analysis of the run
is read. It reads files and writes nothing. Exit code 0 when the tables agree
with the register, 1 when an outcome disagrees, 2 when the input cannot be read.

A value is a comparison or a control that is available, or a special block. A
small run can lack a value for a reason of its size (too few prompts for a
pairing, too few replies for a test); the table's own reason is printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REGISTER = ROOT / "docs" / "EVAL_REQUIREMENTS.md"
#: Statuses of the register for which a run stores a value a table reads.
AVAILABLE = frozenset({"per reply", "per group", "judged", "token stream"})
#: A value in a block of its own; some are computed only in some studies, so a miss is a note.
SPECIAL = "special block"
#: Stored under another name or as text; the register's last column says whether it is read.
RENAMED = "other name"
EXIT_OK, EXIT_DISAGREES, EXIT_UNREADABLE = 0, 1, 2


def register_outcomes(text: str) -> dict[tuple[str, str], tuple[str, str]]:
    """``(eval, outcome) -> (status, what the register says about it)`` from the register."""
    lines = text.split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith("| Eval | Outcome |"))
    header = [cell.strip() for cell in lines[start].strip("|").split("|")]
    out: dict[tuple[str, str], tuple[str, str]] = {}
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        row = dict(zip(header, (cell.strip() for cell in line.strip("|").split("|")), strict=True))
        key = (row["Eval"].strip("`"), row["Outcome"].strip("`"))
        out[key] = (row["Status"].strip("`"), row["To make it available"])
    return out


def has_value(table: dict[str, Any]) -> bool:
    """True when the table holds a comparison or control with a value, or a special block."""
    rows = [*(table.get("comparisons") or []), *(table.get("controls") or [])]
    return any(row.get("available") for row in rows) or bool(table.get("special"))


def reasons(table: dict[str, Any]) -> str:
    """Why the table has no value, in its own words."""
    rows = [*(table.get("comparisons") or []), *(table.get("controls") or [])]
    found = sorted({str(row["reason"]) for row in rows if row.get("reason")})
    if table.get("reason"):
        found.insert(0, str(table["reason"]))
    return "; ".join(found) or "no reason given"


def tables_dir(study_dir: Path, run_id: str | None) -> Path:
    runs = sorted(p for p in (study_dir / "runs").iterdir() if p.is_dir())
    if run_id is not None:
        runs = [p for p in runs if p.name == run_id]
    if len(runs) != 1:
        raise FileNotFoundError(
            f"{study_dir} has {len(runs)} matching runs; name one with --run-id"
        )
    analyses = [p for p in (runs[0] / "analysis").glob("*/tables") if p.is_dir()]
    if not analyses:
        raise FileNotFoundError(f"run {runs[0].name} has no analysis; analyse it first")
    return max(analyses, key=lambda p: p.stat().st_mtime)


def audit(
    card_ids: list[str], tables: Path, register: dict[tuple[str, str], tuple[str, str]]
) -> list[str]:
    """One line per outcome whose table disagrees with the register, and the notes."""
    lines: list[str] = []
    for (card_id, outcome), (status, note) in sorted(register.items()):
        if card_id not in card_ids:
            continue
        path = tables / f"{card_id}--{outcome}.json"
        table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        valued = table is not None and has_value(table)
        # A value stored under another name is read where the register says "available:";
        # "available as ..." names rows of another table, which this script does not look for.
        expected = status in AVAILABLE or (status == RENAMED and note.startswith("available:"))
        if status == RENAMED and note.startswith("available") and not expected:
            continue
        if expected and not valued:
            why = "no table" if table is None else reasons(table)
            lines.append(f"MISSING  {card_id}/{outcome} ({status}): {why}")
        elif status == SPECIAL and not valued:
            lines.append(f"NOTE     {card_id}/{outcome} ({status}) has no value; register: {note}")
        elif not expected and status != SPECIAL and valued:
            lines.append(f"EXTRA    {card_id}/{outcome} ({status}): the table has a value")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("study", type=Path, help="a study folder or an unpacked bundle")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--tables", type=Path, default=None, help="read these tables instead")
    args = parser.parse_args(argv)
    try:
        study = json.loads((args.study / "study.json").read_text(encoding="utf-8"))
        tables = args.tables or tables_dir(args.study, args.run_id)
        if "config" in study:
            card_ids = [selection["card_id"] for selection in study["config"]["cards"]]
        else:
            # An archive that kept only the study's id: audit the evals that have a table.
            card_ids = sorted({path.name.split("--")[0] for path in tables.glob("*--*.json")})
        register = register_outcomes(REGISTER.read_text(encoding="utf-8"))
    except (OSError, KeyError, ValueError, StopIteration) as error:
        print(f"cannot audit: {error}", file=sys.stderr)
        return EXIT_UNREADABLE
    unknown = sorted(set(card_ids) - {card_id for card_id, _ in register})
    lines = audit(card_ids, tables, register)
    checked = sum(1 for card_id, _ in register if card_id in card_ids)
    print(f"{checked} outcomes of {len(card_ids)} evals, tables in {tables}")
    for card_id in unknown:
        print(f"UNKNOWN  {card_id}: the register has no outcome of this eval")
    for line in lines:
        print(line)
    wrong = [line for line in lines if not line.startswith("NOTE")]
    print(
        f"{len(wrong)} disagree with the register"
        if wrong
        else "the tables agree with the register"
    )
    return EXIT_DISAGREES if wrong or unknown else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
