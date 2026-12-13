"""The thesis study as a decision module: what the server runs for a study that names it.

A study file names this folder in its ``decision`` block and holds the
decision constants there::

    decision:
      module: thesis_prompt_or_physics
      settings: {tolerance: 0.005, margin: 0.05, ...}

The server never imports this file. It starts
``python -m qr_llm_evals.analysis.study_module``, which loads it and calls one
of the three functions below (that module's docstring is the contract). Each
of them ends in the code the commands of ``thesis_report.py`` run, so the
server stores what ``decide`` and ``figures`` write from the downloaded study,
byte for byte, and the registration text is the one ``register`` prints.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from thesis import MODULE, registered_block, registered_settings, settings_problems
from thesis_figures import write_figures
from thesis_report import registration_text, write_decision

from qr_llm_evals.cards.statistical_plan import StatisticalPlan

#: The heading the report is shown under.
TITLE = "Prompt or Physics? The study's own decision"
#: The file of the report a reader is shown first.
SUMMARY = "decisions.md"


def check(study: Mapping[str, Any]) -> list[str]:
    """What stops ``study`` from being registered with this module; empty when nothing does."""
    block = registered_block(study)
    if block is None:
        return [f"decision.module is not {MODULE!r}"]
    return settings_problems(block)


def report(
    *,
    run_dir: Path,
    plan: StatisticalPlan,
    study: Mapping[str, Any],
    tables: dict[str, dict[str, Any]],
    out: Path,
) -> None:
    """The decision report of a run and its figures, under ``out``.

    The constants are those the frozen study registered. The figures are SVG
    only here: the page shows that, and ``thesis_report.py figures`` draws the
    PNG files from the stored ``decisions.json`` for anyone who wants them.
    """
    settings = registered_settings(study)
    if settings is None:
        raise ValueError(f"the study does not name the decision module {MODULE!r}")
    decision = write_decision(run_dir, plan, settings, out, tables=tables)
    write_figures(decision, out / "figures", study, formats=("svg",))


def registration(*, study: Mapping[str, Any], hashes: Mapping[str, str], commit: str | None) -> str:
    """The text to file on a public registry for the frozen ``study``.

    ``hashes`` are the study's ``config_hash``, ``plan_hash`` and
    ``prereg_hash``; the hash of the decision constants is added here.
    """
    settings = registered_settings(study)
    if settings is None:
        raise ValueError(f"the study does not name the decision module {MODULE!r}")
    return registration_text(dict(study), {**hashes, "settings_sha256": settings.sha256}, commit)
