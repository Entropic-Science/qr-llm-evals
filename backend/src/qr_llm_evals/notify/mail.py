"""The mail transport: one message to a relay over SMTP, with the standard library.

The harness runs no mail server. A notice is handed to the SMTP submission
endpoint of a relay (a transactional mail service) with ``smtplib``: port 587
with STARTTLS, or port 465 with TLS from the first byte. A connection that
cannot be encrypted is refused, so neither the login nor a notice ever
crosses the network in the clear.

**The password is never configuration.** The settings hold the *path* of a
file; :class:`SmtpMailer` reads the file each time it sends and keeps the
password in no attribute, so nothing that is logged, printed or stored can
hold it (AGENTS.md invariant 3), and a rotated key needs no restart. On a
POSIX system a password file that every user can read is refused.

**A failure names a step and a class, never a text from outside.** What an
SMTP server answers is text from outside the harness. :class:`MailError`
carries the step that failed, the class of the error and the server's
three-digit code, and nothing else.
"""

from __future__ import annotations

import os
import re
import smtplib
import ssl
import stat
from collections.abc import Callable
from dataclasses import dataclass
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path
from typing import Any, Protocol

from qr_llm_evals.config import Settings

#: Seconds a connection to the relay may take at each step.
SMTP_TIMEOUT_S = 20.0
#: The port on which TLS starts with the connection instead of with STARTTLS.
IMPLICIT_TLS_PORT = 465
#: The longest address the harness accepts (RFC 5321 path limit).
ADDRESS_MAX = 254

_ADDRESS = re.compile(r"[^@\s<>()\[\],;:\"\\]+@[^@\s<>()\[\],;:\"\\]+\.[^@\s<>()\[\],;:\"\\.]+")


def valid_address(text: str) -> bool:
    """True for a plain ``name@host.tld`` address: no display name, list, space or control."""
    return len(text) <= ADDRESS_MAX and text.isprintable() and _ADDRESS.fullmatch(text) is not None


@dataclass(frozen=True, slots=True)
class Mail:
    """One notice: who gets it, a one-line subject and a plain-text body."""

    to: tuple[str, ...]
    subject: str
    body: str


class MailError(Exception):
    """A mail the relay did not take: ``step: ErrorClass [code]``, nothing from outside."""


class Mailer(Protocol):
    """Hands one mail to whatever delivers it; raises :class:`MailError` when it cannot."""

    @property
    def enabled(self) -> bool: ...

    def send(self, mail: Mail) -> None: ...


class NullMailer:
    """Mail is switched off: every mail is dropped."""

    enabled = False

    def send(self, mail: Mail) -> None:
        return None


def read_password(path: str | Path) -> str:
    """The password in ``path``, without the line end. Refuses a file every user can read."""
    file = Path(path)
    if os.name == "posix" and file.stat().st_mode & stat.S_IROTH:
        raise PermissionError("the password file is readable by every user")
    password = file.read_text(encoding="utf-8").strip()
    if not password:
        raise ValueError("the password file is empty")
    return password


#: Opens the connection: ``(host, port, timeout, context) -> smtplib.SMTP``. Tests pass a fake.
SmtpFactory = Callable[[str, int, float, ssl.SSLContext], Any]


def _connect(host: str, port: int, timeout: float, context: ssl.SSLContext) -> smtplib.SMTP:
    if port == IMPLICIT_TLS_PORT:
        return smtplib.SMTP_SSL(host, port, timeout=timeout, context=context)
    smtp = smtplib.SMTP(host, port, timeout=timeout)
    try:
        # Raises when the server does not offer it: no login and no notice in the clear.
        smtp.starttls(context=context)
    except BaseException:
        smtp.close()
        raise
    return smtp


class SmtpMailer:
    """Sends through an SMTP relay. Holds the path of the password file, never the password."""

    enabled = True

    def __init__(
        self,
        host: str,
        port: int,
        sender: str,
        *,
        user: str | None = None,
        password_file: str | None = None,
        timeout: float = SMTP_TIMEOUT_S,
        connect: SmtpFactory = _connect,
    ) -> None:
        self.host = host
        self.port = port
        self.sender = sender
        self.user = user
        self.password_file = password_file
        self._timeout = timeout
        self._connect = connect

    def _message(self, mail: Mail) -> EmailMessage:
        message = EmailMessage()
        message["From"] = self.sender
        message["To"] = ", ".join(mail.to)
        # One line: a header may not carry a line break.
        message["Subject"] = " ".join(mail.subject.split())
        message["Date"] = formatdate(localtime=False)
        message["Message-ID"] = make_msgid(domain=self.sender.rsplit("@", 1)[-1])
        message["Auto-Submitted"] = "auto-generated"
        message.set_content(mail.body)
        return message

    def send(self, mail: Mail) -> None:
        recipients = [address for address in mail.to if valid_address(address)]
        if not recipients:
            raise MailError("recipients: no valid address")
        step = "message"
        try:
            message = self._message(Mail(tuple(recipients), mail.subject, mail.body))
            password: str | None = None
            if self.user is not None:
                step = "password file"
                if self.password_file is None:
                    raise FileNotFoundError("no password file is configured")
                password = read_password(self.password_file)
            step = "connect"
            smtp = self._connect(self.host, self.port, self._timeout, ssl.create_default_context())
            try:
                if self.user is not None and password is not None:
                    step = "login"
                    smtp.login(self.user, password)
                step = "send"
                refused = smtp.send_message(message, self.sender, recipients)
                if refused:
                    raise smtplib.SMTPRecipientsRefused(refused)
            finally:
                try:
                    smtp.quit()
                except (OSError, smtplib.SMTPException):
                    smtp.close()
        except (OSError, ValueError, smtplib.SMTPException) as err:
            code = getattr(err, "smtp_code", None)
            suffix = f" {code}" if isinstance(code, int) else ""
            # ``from None``: the chained error may quote the server's reply.
            raise MailError(f"{step}: {type(err).__name__}{suffix}") from None


def build_mailer(settings: Settings, *, connect: SmtpFactory = _connect) -> Mailer:
    """The mailer the settings describe: :class:`NullMailer` unless mail is switched on."""
    if not settings.mail_enabled or settings.smtp_host is None or settings.mail_from is None:
        return NullMailer()
    return SmtpMailer(
        settings.smtp_host,
        settings.smtp_port,
        settings.mail_from,
        user=settings.smtp_user,
        password_file=settings.smtp_password_file,
        connect=connect,
    )


__all__ = [
    "ADDRESS_MAX",
    "IMPLICIT_TLS_PORT",
    "SMTP_TIMEOUT_S",
    "Mail",
    "MailError",
    "Mailer",
    "NullMailer",
    "SmtpFactory",
    "SmtpMailer",
    "build_mailer",
    "read_password",
    "valid_address",
]
