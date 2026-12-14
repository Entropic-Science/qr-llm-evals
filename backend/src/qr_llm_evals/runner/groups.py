"""Run the group phase of a run that is not going: ``python -m qr_llm_evals.runner.groups <run_id>``.

For the operator. A group whose model was not on the machine when the run
finished has no value (``runner.group_phase``). After the ``[metrics]`` extra
or a checkpoint is installed, this command computes the groups that are still
open. It computes nothing a second time, generates nothing and judges
nothing.

It takes a run that is ``complete``, ``paused``, ``needs_keys`` or ``aborted``. For
a run that did not complete it computes the groups that already have all their replies, so
that a partial analysis can read them; a group that misses a reply stays
open and is computed when a resume has generated it. It refuses a run in any
other state: a run that is still going computes its groups itself when it ends.

Exit code 0 when no group failed, 1 when one did, 2 when the run was refused.
"""

from __future__ import annotations

import sys
from pathlib import Path

from qr_llm_evals.cards.loader import load_cards
from qr_llm_evals.config import load_settings
from qr_llm_evals.runner.group_phase import GroupPhase, GroupsBusy, card_plans
from qr_llm_evals.store.store import Store

EXIT_OK, EXIT_FAILED, EXIT_REFUSED = 0, 1, 2
#: The states of a run nothing is writing to.
AT_REST = ("complete", "paused", "needs_keys", "aborted")


def run_groups(store: Store, run_id: str) -> tuple[int, str]:
    """Compute the open groups of ``run_id``; returns the exit code and one line to print."""
    run_store = store.find_run(run_id)
    if run_store is None:
        return EXIT_REFUSED, f"run {run_id} is not in the data folder"
    run = run_store.read_run()
    if run.state not in AT_REST:
        return (
            EXIT_REFUSED,
            f"run {run_id} is {run.state}; only a run at rest is taken ({', '.join(AT_REST)})",
        )
    plans = card_plans(run_store, store.load_study(run.study_id), load_cards())
    try:
        totals = GroupPhase(run_store).run(plans)
    except GroupsBusy as err:
        return EXIT_REFUSED, str(err)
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
