"""``python -m qr_llm_evals.store reindex`` — rebuild the index from the run folders.

The files are canonical and ``index.sqlite`` is derived from them. The nightly
backup therefore copies the folders and not the index, and a run folder that
is put back from a backup is not listed until its index rows are written
again. This command writes them for every run under ``QR_EVALS_DATA_DIR``::

    sudo systemd-run --quiet --wait --pipe --collect -p User=qr-llm-evals \\
        -p EnvironmentFile=/etc/qr-llm-evals/qr-llm-evals.env \\
        -p EnvironmentFile=/opt/qr-llm-evals/current/release.env \\
        /opt/qr-llm-evals/current/.venv/bin/python -m qr_llm_evals.store reindex

It reads the run folders and writes only the index. Run it while the service
is stopped (``docs/SETUP_GUIDE.md``, "Restoring run artifacts"). A run whose
record cannot be read is named and left as it is, and the exit code is 1.
"""

from __future__ import annotations

import sys

from qr_llm_evals.config import load_settings
from qr_llm_evals.store.artifacts import read_json
from qr_llm_evals.store.store import Store

USAGE = "usage: python -m qr_llm_evals.store reindex"


def index_study(store: Store, study_id: str) -> None:
    """Write the index row of a frozen study from its ``study.json``.

    A run's row refers to it. The file is read as plain JSON, so a study the
    current release no longer accepts (a retired conditioning) is indexed too.
    """
    meta = read_json(store.root.study(study_id).study_json)
    config = meta.get("config")
    if not isinstance(config, dict):
        raise ValueError("study.json has no config")
    prereg_hash = meta.get("prereg_hash")
    store.index.upsert_study(
        study_id,
        title=str(config.get("title", "")),
        config_hash=str(meta["config_hash"]),
        prereg_hash=None if prereg_hash is None else str(prereg_hash),
        created_at=str(config.get("created_at") or meta.get("frozen_at") or ""),
    )


def reindex(store: Store) -> tuple[list[str], list[str]]:
    """Index every study and run under the store's root again.

    Returns the run ids done and one line per study or run that failed.
    """
    done: list[str] = []
    failed: list[str] = []
    found_studies: set[str] = set()
    found_runs: set[str] = set()
    for study_id in store.study_ids():
        found_studies.add(study_id)
        found_runs.update(store.root.study(study_id).run_ids())
        try:
            index_study(store, study_id)
        except (OSError, ValueError, KeyError) as err:
            failed.append(f"{study_id}: {type(err).__name__}: {err}")
            continue
        for run_id in store.root.study(study_id).run_ids():
            try:
                store.reindex_run(study_id, run_id)
            except (OSError, ValueError) as err:
                failed.append(f"{study_id}/{run_id}: {type(err).__name__}: {err}")
            else:
                done.append(run_id)
    # A folder removed from the disk leaves no dead entry in the lists.
    store.index.forget_absent(found_studies, found_runs)
    return done, failed


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args != ["reindex"]:
        print(USAGE, file=sys.stderr)
        return 2
    with Store.from_settings(load_settings()) as store:
        done, failed = reindex(store)
    for line in failed:
        print(f"[FAIL] {line}", file=sys.stderr)
    print(f"reindexed {len(done)} runs; {len(failed)} studies or runs could not be read")
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover - process entry
    raise SystemExit(main())
