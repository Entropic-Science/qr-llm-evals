"""Provider keys an account saved for its future runs (the table ``saved_keys``).

A user may tick "Save this key for future runs" when he launches, and later
launch with the saved key instead of pasting it again. What the database holds
is AES-GCM ciphertext under the **server key**, a 32-byte key in a file of its
own (``QR_EVALS_KEY_ENCRYPTION_FILE``, ``0640 root:qr-llm-evals``): the path is
configuration, the key is read at each use and kept in no attribute, setting,
log line or record. The row's user id and provider are the associated data, so
a ciphertext copied to another account's row does not decrypt. Besides the
ciphertext a row keeps an 8-hex fingerprint (the start of the key's SHA-256)
and the key's last four characters, which the web app shows; never the key.

A decrypted key goes straight into the run's ``SecretBag`` (invariant 3); this
module returns it and keeps no copy. Without the key file the feature is off:
:meth:`SavedKeys.enabled` is false and every other method refuses.

Delete removes the row: the key is the user's secret, not paid-for data
(invariant 4 is about runs).

Layer 0, beside :mod:`~qr_llm_evals.accounts.approvals`: it shares the
connection of :class:`~qr_llm_evals.accounts.service.Accounts`.
"""

from __future__ import annotations

import secrets
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, get_args

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from qr_llm_evals.accounts.service import AccountError, Accounts
from qr_llm_evals.hashing import sha256_hex

#: The keys an account can save. Only the judge's for now: the study judge runs
#: on the launching user's Anthropic key.
SavedProvider = Literal["anthropic"]
SAVED_PROVIDERS: tuple[SavedProvider, ...] = get_args(SavedProvider)
SERVER_KEY_BYTES = 32
NONCE_BYTES = 12

Clock = Callable[[], datetime]


class SavedKeyError(AccountError):
    """The feature is off, the server key cannot be read, or no key is saved."""


class SavedKeysOff(SavedKeyError):
    pass


class NoSavedKey(SavedKeyError):
    pass


@dataclass(frozen=True, slots=True)
class SavedKey:
    """What may be said about a saved key: never the key."""

    provider: SavedProvider
    fingerprint: str
    last4: str
    saved_at: datetime


def read_server_key(path: Path) -> bytes:
    """The server key: 64 hex characters (``openssl rand -hex 32``), whitespace ignored.

    The error names the path and what is wrong, never the content.
    """
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError as err:
        raise SavedKeyError(f"the key file {path} cannot be read ({type(err).__name__})") from err
    try:
        key = bytes.fromhex(text)
    except ValueError:
        key = b""
    if len(key) != SERVER_KEY_BYTES:
        raise SavedKeyError(f"the key file {path} must hold {SERVER_KEY_BYTES * 2} hex characters")
    return key


def _aad(user_id: str, provider: str) -> bytes:
    return f"qr-llm-evals saved key v1\x00{user_id}\x00{provider}".encode()


class SavedKeys:
    """The saved keys, on the accounts database, under the key in ``key_file``."""

    def __init__(
        self,
        accounts: Accounts,
        key_file: str | Path | None,
        *,
        clock: Clock = lambda: datetime.now(UTC),
    ) -> None:
        self._accounts = accounts
        self._key_file = Path(key_file) if key_file else None
        self._clock = clock

    @property
    def enabled(self) -> bool:
        """A key file is configured and exists. Whether it is valid is found out at use."""
        return self._key_file is not None and self._key_file.is_file()

    def _cipher(self) -> AESGCM:
        if self._key_file is None or not self.enabled:
            raise SavedKeysOff("this server does not save keys")
        return AESGCM(read_server_key(self._key_file))

    def of(self, user_id: str) -> list[SavedKey]:
        with self._accounts._lock:
            rows = self._accounts._conn.execute(
                "SELECT provider, fingerprint, last4, saved_at FROM saved_keys "
                "WHERE user_id = ? ORDER BY provider",
                (user_id,),
            ).fetchall()
        return [
            SavedKey(
                provider=r["provider"],
                fingerprint=r["fingerprint"],
                last4=r["last4"],
                saved_at=datetime.fromisoformat(r["saved_at"]),
            )
            for r in rows
        ]

    def save(self, user_id: str, provider: SavedProvider, key: str) -> SavedKey:
        """Save ``key`` for the account, replacing the one it had for ``provider``."""
        if provider not in SAVED_PROVIDERS:
            raise SavedKeyError(f"a key for {provider!r} cannot be saved")
        plain = key.strip()
        if len(plain) < 8:
            raise SavedKeyError("that is too short to be a key")
        cipher = self._cipher()
        nonce = secrets.token_bytes(NONCE_BYTES)
        sealed = cipher.encrypt(nonce, plain.encode(), _aad(user_id, provider))
        saved = SavedKey(
            provider=provider,
            fingerprint=sha256_hex(plain)[:8],
            last4=plain[-4:],
            saved_at=self._clock().astimezone(UTC),
        )
        with self._accounts._tx() as conn:
            conn.execute(
                "INSERT INTO saved_keys "
                "(user_id, provider, ciphertext, nonce, fingerprint, last4, saved_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (user_id, provider) DO UPDATE SET ciphertext = excluded.ciphertext, "
                "nonce = excluded.nonce, fingerprint = excluded.fingerprint, "
                "last4 = excluded.last4, saved_at = excluded.saved_at",
                (
                    user_id,
                    provider,
                    sealed,
                    nonce,
                    saved.fingerprint,
                    saved.last4,
                    saved.saved_at.isoformat(),
                ),
            )
        return saved

    def reveal(self, user_id: str, provider: SavedProvider) -> str:
        """The saved key in plain text, for the run's ``SecretBag`` and nothing else."""
        cipher = self._cipher()
        with self._accounts._lock:
            row = self._accounts._conn.execute(
                "SELECT ciphertext, nonce FROM saved_keys WHERE user_id = ? AND provider = ?",
                (user_id, provider),
            ).fetchone()
        if row is None:
            raise NoSavedKey(f"this account has no saved {provider} key")
        try:
            plain = cipher.decrypt(
                bytes(row["nonce"]), bytes(row["ciphertext"]), _aad(user_id, provider)
            )
        except InvalidTag as err:
            # Another server key, or a row that was changed: save the key again.
            raise SavedKeyError(
                f"the saved {provider} key cannot be read with this server's key; save it again"
            ) from err
        return plain.decode()

    def delete(self, user_id: str, provider: SavedProvider) -> bool:
        """Remove the saved key; ``False`` when there was none."""
        with self._accounts._tx() as conn:
            cur = conn.execute(
                "DELETE FROM saved_keys WHERE user_id = ? AND provider = ?", (user_id, provider)
            )
        return cur.rowcount > 0
