"""Notices by mail: the transport, the outbox, the texts and the box watchdog.

Layer 1: imports ``config`` and ``cards`` (the catalogue's labels and
thresholds) and nothing else of the harness. The run's side of it, who is
told about which run, is ``api/notices.py``.

``python -m qr_llm_evals.notify test`` sends one test mail;
``python -m qr_llm_evals.notify watch`` is one pass of the box watchdog.
"""

from qr_llm_evals.notify.mail import (
    Mail,
    Mailer,
    MailError,
    NullMailer,
    SmtpMailer,
    build_mailer,
    valid_address,
)
from qr_llm_evals.notify.outbox import Delivery, Outbox

__all__ = [
    "Delivery",
    "Mail",
    "MailError",
    "Mailer",
    "NullMailer",
    "Outbox",
    "SmtpMailer",
    "build_mailer",
    "valid_address",
]
