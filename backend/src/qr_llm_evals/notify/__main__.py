"""``python -m qr_llm_evals.notify <test|watch>``: the operator's two commands.

``test`` sends one mail to the operator's address (and to ``--to``), so the
relay, the login and the sender address can be checked before a run depends
on them. ``watch`` is one pass of the box watchdog (``notify/watch.py``).

Exit status of ``test``: 0 sent, 1 not sent, 2 mail is switched off. ``watch``
ends with 0 whatever it finds: a problem on the box is reported by mail and in
the journal, and is not a failure of the watchdog's own unit.
"""

from __future__ import annotations

import argparse
import logging
import socket
import sys
from collections.abc import Sequence
from pathlib import Path

from qr_llm_evals.config import Settings, load_settings
from qr_llm_evals.notify.mail import Mail, Mailer, MailError, build_mailer, valid_address
from qr_llm_evals.notify.messages import trial_notice
from qr_llm_evals.notify.watch import Watch, run_pass


def send_test(settings: Settings, mailer: Mailer, extra: Sequence[str] = ()) -> int:
    if not mailer.enabled or settings.admin_email is None:
        print("mail is switched off (QR_EVALS_MAIL_ENABLED); nothing was sent")
        return 2
    bad = [address for address in extra if not valid_address(address)]
    if bad:
        print(f"not an address: {', '.join(bad)}")
        return 1
    to = tuple(dict.fromkeys((settings.admin_email, *extra)))
    notice = trial_notice(socket.gethostname())
    try:
        mailer.send(Mail(to, notice.subject, notice.body))
    except MailError as err:
        print(f"not sent: {err}")
        return 1
    print(f"sent to {', '.join(to)}")
    return 0


def watch_once(settings: Settings, mailer: Mailer, state_file: Path | None = None) -> int:
    result = run_pass(Watch(settings), mailer, state_file or Path(settings.watch_state_file))
    if not result.problems:
        print("in order")
    for name, detail in result.problems.items():
        print(f"{name}: {detail}")
    if result.mailed is False:
        print("the notice could not be sent; the next pass tries again")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m qr_llm_evals.notify")
    commands = parser.add_subparsers(dest="command", required=True)
    test = commands.add_parser("test", help="send one test mail to the operator")
    test.add_argument("--to", action="append", default=[], help="a further address")
    watch = commands.add_parser("watch", help="one pass of the box watchdog")
    watch.add_argument("--state", type=Path, default=None, help="state file (default: settings)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = load_settings()
    mailer = build_mailer(settings)
    if args.command == "test":
        return send_test(settings, mailer, args.to)
    return watch_once(settings, mailer, args.state)


if __name__ == "__main__":
    sys.exit(main())
