"""Canonical JSON and SHA-256, the one definition every layer uses.

A root module: it imports nothing of the harness, so every layer may import it
(``backend/tests/test_layering.py``).

Every hash the harness registers is the SHA-256 of UTF-8 bytes, printed as 64
lower-case hexadecimal characters. Where the bytes are JSON they are canonical:
sorted keys and no whitespace. Two details differ between the documents that
are hashed, and each is pinned, so a caller states them:

* ``ensure_ascii``: a study, a plan and the messages of a request keep their
  characters as UTF-8; the sampling envelope escapes them, as it always did.
* ``allow_nan``: forbidden everywhere but in the messages of a request.

A document that is hashed as text (a pre-registration) is hashed over its LF
bytes (:func:`text_sha256`), so a checkout with CRLF line endings gives the
same hash.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def sha256_hex(text: str) -> str:
    """SHA-256 of the UTF-8 bytes of ``text``, as lower-case hex."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(value: Any, *, ensure_ascii: bool = False, allow_nan: bool = False) -> str:
    """``value`` as JSON with sorted keys and no whitespace."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=ensure_ascii,
        allow_nan=allow_nan,
    )


def canonical_sha256(value: Any, *, ensure_ascii: bool = False, allow_nan: bool = False) -> str:
    """:func:`sha256_hex` of :func:`canonical_json`."""
    return sha256_hex(canonical_json(value, ensure_ascii=ensure_ascii, allow_nan=allow_nan))


def normalize_lf(text: str) -> str:
    """``text`` with every line ending as LF."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def text_sha256(text: str) -> str:
    """SHA-256 of the UTF-8 LF bytes of a document (what ``sha256sum`` prints for the file)."""
    return sha256_hex(normalize_lf(text))


__all__ = ["canonical_json", "canonical_sha256", "normalize_lf", "sha256_hex", "text_sha256"]
