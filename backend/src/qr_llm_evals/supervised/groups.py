"""Join codes, observer tokens and heartbeat-backed pseudonymous group presence.

An observer has no account. What makes one observer the same person from one
request to the next is a secret, the **observer token**: the server issues it
at the first join and the browser keeps it. The observer's public id is
derived from the token (:func:`observer_id_for`), so the server proves who is
asking by hashing what was presented and keeps no secret of its own. The id
appears in the session record and in the bundle; the token never does.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import threading
from dataclasses import dataclass

from qr_llm_evals.supervised.schema import ObserverPresence

JOIN_CODE_LENGTH = 8
JOIN_ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
HEARTBEAT_INTERVAL_S = 15.0
PRESENCE_TTL_S = HEARTBEAT_INTERVAL_S * 2


OBSERVER_TOKEN_PREFIX = "obst_"  # nosec B105 - the prefix of a token, not a credential
OBSERVER_TOKEN_BYTES = 32
OBSERVER_ID_PREFIX = "obs_"
#: Hex digits of the token's SHA-256 kept in the id: 128 bits, so finding a
#: second token with somebody's id is out of reach.
OBSERVER_ID_HEX = 32
_OBSERVER_TOKEN = re.compile(r"^obst_[A-Za-z0-9_-]{43}$")


def new_join_code() -> str:
    return "".join(secrets.choice(JOIN_ALPHABET) for _ in range(JOIN_CODE_LENGTH))


def new_observer_token() -> str:
    return OBSERVER_TOKEN_PREFIX + secrets.token_urlsafe(OBSERVER_TOKEN_BYTES)


def is_observer_token(value: str) -> bool:
    """Whether ``value`` has the shape of a token :func:`new_observer_token` issues."""
    return _OBSERVER_TOKEN.fullmatch(value) is not None


def observer_id_for(token: str) -> str:
    """The public, pseudonymous id of the observer who holds ``token``."""
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return OBSERVER_ID_PREFIX + digest[:OBSERVER_ID_HEX]


@dataclass(slots=True)
class _Heartbeat:
    name: str
    at: float
    left: bool = False


class PresenceTracker:
    def __init__(self, *, ttl_s: float = PRESENCE_TTL_S) -> None:
        if ttl_s <= 0:
            raise ValueError("presence TTL must be positive")
        self.ttl_s = ttl_s
        self._items: dict[str, _Heartbeat] = {}
        self._lock = threading.Lock()

    def heartbeat(self, observer_id: str, name: str, now: float) -> bool:
        """Record presence and return whether the visible set changed."""
        with self._lock:
            before = self._present_ids(now)
            self._items[observer_id] = _Heartbeat(name=name, at=now)
            return before != self._present_ids(now)

    def mark_left(self, observer_id: str, now: float) -> bool:
        with self._lock:
            before = self._present_ids(now)
            item = self._items.get(observer_id)
            if item is not None:
                item.left = True
            return before != self._present_ids(now)

    def present(self, now: float) -> list[ObserverPresence]:
        with self._lock:
            return [
                ObserverPresence(observer_id=observer_id, name=item.name)
                for observer_id, item in sorted(self._items.items())
                if not item.left and now - item.at <= self.ttl_s
            ]

    def _present_ids(self, now: float) -> tuple[str, ...]:
        return tuple(
            observer_id
            for observer_id, item in sorted(self._items.items())
            if not item.left and now - item.at <= self.ttl_s
        )


__all__ = [
    "HEARTBEAT_INTERVAL_S",
    "JOIN_ALPHABET",
    "JOIN_CODE_LENGTH",
    "OBSERVER_ID_PREFIX",
    "OBSERVER_TOKEN_PREFIX",
    "PRESENCE_TTL_S",
    "PresenceTracker",
    "is_observer_token",
    "new_join_code",
    "new_observer_token",
    "observer_id_for",
]
