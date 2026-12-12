"""Run the group phase of a completed run again: ``python -m qr_llm_evals.runner.groups <run_id>``.

For the operator. A group whose model was not on the machine when the run
finished has no value (``runner.group_phase``). After the ``[metrics]`` extra
or a checkpoint is installed, this command computes the groups that are still
open. It computes nothing a second time, generates nothing and judges
nothing, and it refuses a run that is not ``complete``: a run that is still
going computes its groups itself when it ends.

Exit code 0 when no group failed, 1 when one did, 2 when the run was refused.
"""

from __future__ import annotations

import sys
from pathlib import Path

from qr_llm_evals.cards.loader import load_cards
from qr_llm_evals.config import load_settings
from qr_llm_evals.runner.group_phase import GroupPhase, card_plans
from qr_llm_evals.store.store import Store

EXIT_OK, EXIT_FAILED, EXIT_REFUSED = 0, 1, 2


def run_groups(store: Store, run_id: str) -> tuple[int, str]:
    """Compute the open groups of ``run_id``; returns the exit code and one line to print."""
    run_store = store.find_run(run_id)
    if run_store is None:
        return EXIT_REFUSED, f"run {run_id} is not in the data folder"
    run = run_store.read_run()
    if run.state != "complete":
        return EXIT_REFUSED, f"run {run_id} is {run.state}; only a complete run is taken"
    plans = card_plans(run_store, store.load_study(run.study_id), load_cards())
    totals = GroupPhase(run_store).run(plans)
    line = ", ".join(f"{count} {name}" for name, count in totals.items())
    return (EXIT_FAILED if totals["failed"] else EXIT_OK), f"run {run_id}: {line}"


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1 or args[0].startswith("-"):
        print("usage: python -m qr_llm_evals.runner.groups <run_id>", file=sys.stderr)
        return EXIT_REFUSED
    code, line = run_groups(Store(Path(load_settings().data_dir)), args[0])
    print(line, file=sys.stderr if code == EXIT_REFUSED else sys.stdout)
    return code


if __name__ == "__main__":  # pragma: no cover - process entry
    raise SystemExit(main())
