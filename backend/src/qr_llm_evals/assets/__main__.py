"""``python -m qr_llm_evals.assets list | fetch [ids] | verify [ids]``.

``list`` and ``verify`` read the store; ``fetch`` is the one command that
downloads. On the box the store is owned by root, so ``fetch`` runs as root
(``docs/SETUP_GUIDE.md``). ``verify`` exits 1 when an asset that ``fetch``
could install is missing or differs; a file the operator has not placed is
reported and does not fail the command.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from qr_llm_evals.assets.catalogue import load_catalogue
from qr_llm_evals.assets.store import assets_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m qr_llm_evals.assets", description=__doc__)
    parser.add_argument("--root", type=Path, help="the store (default: QR_EVALS_ASSETS_DIR)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="every asset of the catalogue and its state")
    fetch_parser = commands.add_parser("fetch", help="download assets into the store")
    fetch_parser.add_argument("ids", nargs="*", help="asset ids (default: everything fetchable)")
    verify_parser = commands.add_parser("verify", help="check the stored assets")
    verify_parser.add_argument("ids", nargs="*", help="asset ids (default: all)")
    args = parser.parse_args(argv)

    # The download code is imported only by the commands, never by a run.
    from qr_llm_evals.assets import fetch as fetching  # noqa: PLC0415

    catalogue = load_catalogue()
    root = args.root or assets_dir()
    if args.command == "fetch":
        try:
            done = fetching.fetch(catalogue, root, args.ids or None)
        except (KeyError, ValueError, RuntimeError) as error:
            print(f"error: {error.args[0] if error.args else error}", file=sys.stderr)
            return 1
        for asset_id, what in done:
            print(f"{asset_id}: {what}")
        return 0
    reports = fetching.verify(catalogue, root, getattr(args, "ids", None) or None)
    width = max((len(report.id) for report in reports), default=0)
    for report in reports:
        detail = f"  {report.detail}" if report.detail else ""
        cards = ",".join(report.cards)
        print(f"{report.id:<{width}}  {report.kind:<8}  {report.state:<10}  {cards}{detail}")
    failed = [report.id for report in reports if report.state in ("missing", "corrupt")]
    if args.command == "verify" and failed:
        print(f"{len(failed)} asset(s) to fetch: {' '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
