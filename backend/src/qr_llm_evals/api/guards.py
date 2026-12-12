"""Small protections of the open surface (audit S-08).

* :class:`BodyLimitMiddleware`: a request body larger than
  :data:`MAX_BODY_BYTES` is refused with ``413`` before it is parsed.
* :class:`KnownClients`: the addresses an account has signed in from. The
  login route holds guesses against one username back with a bucket all
  addresses share, which by itself would let anybody lock that user out. An
  address the account has already signed in from is not held back by that
  bucket (it still has the bucket of its own address).
* :func:`resolve_addresses`: the addresses a hostname resolves to, with a time
  limit, for the check of a custom model's base URL.

Nothing here reads the environment; the limits are constants of the harness.
"""

from __future__ import annotations

import socket
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from qr_llm_evals.api.errors import error_response

#: The largest request body. A study file with every eval is about 100 kB and
#: a questionnaire's free text is at most 20 kB, so this is generous.
MAX_BODY_BYTES = 2 * 1024 * 1024

#: Seconds a hostname lookup may take.
RESOLVE_TIMEOUT_S = 3.0

AddressResolver = Callable[[str], list[str]]


def _too_large(limit: int) -> str:
    return f"request body is larger than {limit:,} bytes"


class BodyLimitMiddleware:
    """Refuse a body over ``max_bytes``: by its ``Content-Length``, else while it is read."""

    def __init__(self, app: ASGIApp, *, max_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope.get("headers") or ()).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > self.max_bytes:
            await error_response(413, _too_large(self.max_bytes))(scope, receive, send)
            return
        seen = 0

        async def limited() -> Message:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.max_bytes:
                    # Raised into whatever reads the body. FastAPI passes an
                    # HTTPException on as it is, and the app's handler renders it.
                    raise HTTPException(413, _too_large(self.max_bytes))
            return message

        await self.app(scope, limited, send)


class KnownClients:
    """``username -> addresses that signed in to it`` for this process; bounded."""

    def __init__(self, *, per_user: int = 16, users: int = 4096) -> None:
        self._per_user = per_user
        self._users = users
        self._known: OrderedDict[str, OrderedDict[str, None]] = OrderedDict()
        self._lock = threading.Lock()

    def add(self, username: str, address: str) -> None:
        with self._lock:
            addresses = self._known.setdefault(username, OrderedDict())
            self._known.move_to_end(username)
            addresses[address] = None
            addresses.move_to_end(address)
            while len(addresses) > self._per_user:
                addresses.popitem(last=False)
            while len(self._known) > self._users:
                self._known.popitem(last=False)

    def has(self, username: str, address: str) -> bool:
        with self._lock:
            return address in self._known.get(username, ())


def resolve_addresses(host: str) -> list[str]:
    """The IP addresses ``host`` resolves to; ``LookupError`` when it does not, or not in time."""
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="resolve")
    try:
        found = pool.submit(socket.getaddrinfo, host, 443, type=socket.SOCK_STREAM).result(
            RESOLVE_TIMEOUT_S
        )
    except FutureTimeout as err:
        raise LookupError(f"{host} did not resolve within {RESOLVE_TIMEOUT_S:g}s") from err
    except OSError as err:
        raise LookupError(f"{host} does not resolve") from err
    finally:
        pool.shutdown(wait=False)
    return sorted({str(info[4][0]) for info in found})


__all__ = [
    "MAX_BODY_BYTES",
    "RESOLVE_TIMEOUT_S",
    "AddressResolver",
    "BodyLimitMiddleware",
    "KnownClients",
    "resolve_addresses",
]
