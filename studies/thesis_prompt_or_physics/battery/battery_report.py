#!/usr/bin/env python
"""The battery's smoke-test report: each eval's sensitivity to the bent control.

    python studies/thesis_prompt_or_physics/battery/battery_report.py \
        --run-dir <unpacked study folder or run folder> [--out <folder>] [--unseal]

It runs the harness's own analysis on the run (the plan of the run's own study, as for a
pilot) and writes, per eval and endpoint, how far the strongly bent arm moved the outcome
from seed 42: the eval's sensitivity to a known tilt of the random numbers. That number is
blind to the quantum question, so it may guide which evals the final run keeps. The quantum
comparisons (quantum arm minus seed 42) go to ``sealed/`` with their SHA-256 and are shown
only with --unseal, once the theory author's predictions are on record.

Writes ``battery.md`` and ``battery.json`` (and ``sealed/``) under --out (default: next to
the run, ``<run>_battery``). Needs the repository's environment, like thesis_report.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from plan_costs import calibrate, find_run  # noqa: E402

from qr_llm_evals.analysis.endpoints import exclude_tainted, execute, load_data  # noqa: E402
from qr_llm_evals.cards import load_cards  # noqa: E402
from qr_llm_evals.cards.statistical_plan import StatisticalPlan  # noqa: E402
from qr_llm_evals.models.schema import StudyConfig  # noqa: E402


def own_plan(run_dir: Path) -> StatisticalPlan:
    """The plan of the run's own frozen study (``study.json`` two folders up)."""
    study_json = run_dir.parent.parent / "study.json"
    if not study_json.is_file():
        raise SystemExit(f"{study_json} is missing: run this on an unpacked study bundle")
    config = json.loads(study_json.read_text(encoding="utf-8"))["config"]
    return StatisticalPlan.from_config(StudyConfig.model_validate(config), load_cards())


def _pick(comparison: dict[str, Any]) -> dict[str, Any]:
    keys = ("available", "reason", "effect", "mean_a", "mean_b", "ci_lower", "ci_upper",
            "p_value", "n_prompts", "n_pairs")  # fmt: skip
    return {key: comparison.get(key) for key in keys if key in comparison}


def summarise(tables: dict[str, Any], primary: set[str]) -> list[dict[str, Any]]:
    """One row per endpoint: the bent contrast (open) and the source contrast (sealed)."""
    rows = []
    for name, table in sorted(tables.items()):
        card_id, _, endpoint = name.partition("--")
        if not isinstance(table, dict):
            continue
        comparisons = table.get("comparisons") or []
        bent = [c for c in comparisons if c.get("kind") == "epsilon"]
        source = [c for c in comparisons if c.get("kind") == "source"]
        rows.append(
            {
                "card_id": card_id,
                "endpoint": endpoint,
                "primary": name in primary,
                "bent": [_pick(c) | {"epsilon": c.get("epsilon")} for c in bent],
                "source": [_pick(c) for c in source],
            }
        )
    return rows


def _num(value: Any, digits: int = 3) -> str:
    return "n/a" if not isinstance(value, int | float) else f"{value:.{digits}f}"


def render(rows: list[dict[str, Any]], tokens: dict[str, Any], sealed: str | None) -> str:
    lines = [
        "# Battery smoke test: sensitivity to the bent control (not confirmatory)",
        "",
        "Bent minus seed 42 on each endpoint (epsilon 0.50, the strong bend). A small p here",
        "means the eval can register a change in the random numbers at this sample size; a",
        "large one means it did not, at this n. Small samples throughout.",
        "",
        "| Eval | Endpoint | Primary | Seed 42 mean | Bent - seed | 95% CI | p | Prompts |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        for c in row["bent"] or [{"available": False, "reason": "no bent arm"}]:
            if not c.get("available"):
                lines.append(
                    f"| `{row['card_id']}` | {row['endpoint']} | {'yes' if row['primary'] else ''} "
                    f"| | unavailable: {c.get('reason', '')} | | | |"
                )
                continue
            lines.append(
                f"| `{row['card_id']}` | {row['endpoint']} | {'yes' if row['primary'] else ''} | "
                f"{_num(c.get('mean_b'))} | {_num(c.get('effect'))} | "
                f"{_num(c.get('ci_lower'))} to {_num(c.get('ci_upper'))} | "
                f"{_num(c.get('p_value'), 4)} | {c.get('n_prompts', '')} |"
            )
    lines += [
        "",
        "## Tokens per reply (for the cost plan)",
        "",
        f"Generated {tokens['output_tokens']:,} and read {tokens['input_tokens']:,} tokens in "
        f"{tokens['wall_hours']:.2f} hours: "
        f"{tokens['throughput_output_tokens_per_hour'] or 0:,} generated tokens an hour.",
        "",
        "| Eval | Replies | Generated per reply | Read per reply |",
        "| --- | --- | --- | --- |",
    ]
    for card_id, m in tokens["cards"].items():
        lines.append(
            f"| `{card_id}` | {m['samples']} | {m['output_tokens_per_sample']} | "
            f"{m['input_tokens_per_sample']} |"
        )
    lines += ["", "## Sealed", ""]
    if sealed is None:
        lines.append(
            "Nothing is sealed: made with --unseal (tables.json and battery.json hold all)."
        )
    else:
        lines += [
            "The quantum arm minus seed 42 on every endpoint, and the guessing cards' tests, are",
            "in `sealed/tables.json`, unread.",
            f"SHA-256: `{sealed}`. Open with --unseal once the predictions are on record.",
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--unseal", action="store_true", help="show the quantum comparisons too")
    args = parser.parse_args(argv)

    run_dir = find_run(args.run_dir.resolve())
    plan = own_plan(run_dir)
    primary = {f"{e.card_id}--{e.endpoint}" for e in plan.endpoints if e.role == "primary"}
    tables = execute(exclude_tainted(load_data(run_dir, include_tainted=True)), plan)
    rows = summarise(tables, primary)
    tokens = calibrate(run_dir)
    out = (args.out or run_dir.parent / f"{run_dir.name}_battery").resolve()
    out.mkdir(parents=True, exist_ok=True)

    sealed_sha: str | None = None
    if not args.unseal:
        # Every table holds the quantum rows (and the guessing cards' chance tests), so the
        # whole set is sealed; only the bent rows are copied out.
        (out / "sealed").mkdir(exist_ok=True)
        text = json.dumps(tables, indent=2, sort_keys=True, default=str) + "\n"
        (out / "sealed" / "tables.json").write_text(text, encoding="utf-8")
        sealed_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        rows = [{k: v for k, v in r.items() if k != "source"} for r in rows]
    else:
        (out / "tables.json").write_text(
            json.dumps(tables, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
        )
    (out / "battery.json").write_text(
        json.dumps({"rows": rows, "tokens": tokens, "sealed_sha256": sealed_sha}, indent=2) + "\n",
        encoding="utf-8",
    )
    text = render(rows, tokens, sealed_sha)
    (out / "battery.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"written to {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
