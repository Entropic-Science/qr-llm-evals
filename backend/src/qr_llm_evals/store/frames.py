"""JSON lines in zstd frames: how the token records of a run are stored (audit E-02).

The token records are nearly all the bytes of a run: one row for each token of
each reply. As plain JSON lines they took 435 bytes a token on the canary of
December 2026, and 68 as written here.

The file is still JSON lines. Every append is one zstd frame that holds the
rows of that append, one row on a line, and the frames follow each other in
the file. A file of frames is a valid zstd file, so any tool reads it::

    zstd -dc tier0.jsonl.zst | head

What an append-only file of lines promised is kept:

* An append is one write, flushed and ``fsync``-ed. A killed process loses at
  most the frame it was writing.
* Every frame carries a checksum of its content, and its rows are handed out
  only when the whole frame was read and the checksum holds. So the rows of an
  append are read all or not at all: a reply never has a part of its records.
* A last frame that cannot be read is being written, or was cut by a crash,
  and is skipped. A frame that cannot be read anywhere else is damage. It is
  skipped too, because nothing can be read from it, but never silently: the
  reader logs it once and hands its byte offset to a caller that asks. The
  reader finds the frame after it by the four bytes every frame begins with.

A run made before this format has its token records in a plain ``tier0.jsonl``.
:func:`iter_token_rows` reads the plain file and then the file of frames, so
such a run is read as it always was, and a run that was begun before and
resumed after has its rows in both.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import IO

import zstandard

from qr_llm_evals.store.artifacts import Row, RowLike, encode_line, iter_jsonl, note_damage
from qr_llm_evals.store.paths import TOKEN_FILE_NAMES, TOKEN_FRAMES_NAME, TOKEN_ROWS_NAME

#: Measured on the canary's records: level 9 writes 73 MB a second, and no level
#: up to 12 is more than 2% smaller. A long reply is 750 KB of rows, about 10 ms.
FRAME_LEVEL = 9
#: The four bytes a zstd frame begins with (RFC 8878, 3.1.1).
FRAME_MAGIC = b"\x28\xb5\x2f\xfd"
#: How much of the file is read, and how much is given to the decoder, at a time.
_READ_BYTES = 1 << 20
_FEED_BYTES = 1 << 15


def encode_frame(rows: Iterable[RowLike]) -> tuple[bytes, int]:
    """``rows`` as one frame, and how many there are; ``(b"", 0)`` for none.

    Every row is encoded before the frame is made, so a row that cannot be
    written leaves nothing to append.
    """
    lines = [encode_line(row) for row in rows]
    if not lines:
        return b"", 0
    compressor = zstandard.ZstdCompressor(
        level=FRAME_LEVEL, write_checksum=True, write_content_size=True
    )
    return compressor.compress("".join(lines).encode("utf-8")), len(lines)


def append_frame(path: Path, rows: Iterable[RowLike]) -> int:
    """Append ``rows`` to ``path`` as one frame, fsync, close; how many rows were written."""
    frame, count = encode_frame(rows)
    if not count:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as fh:
        fh.write(frame)
        fh.flush()
        os.fsync(fh.fileno())
    return count


def _next_frame(data: bytes, fh: IO[bytes]) -> tuple[bytes, int] | None:
    """Go on from the next frame start after the first byte of ``data``.

    Returns the bytes from that start on and how many bytes were passed over,
    or ``None`` when the rest of the file holds no frame start. A frame start
    is looked for, not a frame: the four bytes can also occur inside a damaged
    frame, and the caller finds that out when it decodes from there.
    """
    passed = 0
    begin = 1
    while True:
        at = data.find(FRAME_MAGIC, begin)
        if at >= 0:
            return data[at:], passed + at
        more = fh.read(_READ_BYTES)
        if not more:
            return None
        # The four bytes may lie across two reads, so the last three are kept.
        drop = max(len(data) - (len(FRAME_MAGIC) - 1), begin)
        passed += drop
        data = data[drop:] + more
        begin = 0


def iter_frames(path: Path, *, unreadable: list[int] | None = None) -> Iterator[bytes]:
    """The content of every frame of ``path`` that can be read, in file order.

    A frame is handed out when all of it was read and its checksum holds. The
    byte offset of a frame that cannot be read and is followed by one that can
    is appended to ``unreadable`` when the caller gives a list, and logged once.
    """
    if not path.is_file():
        return
    decompressor = zstandard.ZstdDecompressor()
    with open(path, "rb") as fh:
        data = fh.read(_READ_BYTES)
        at = 0  # where the frame being read begins in ``data``
        offset = 0  # where ``data`` begins in the file
        pending: int | None = None  # a frame that could not be read, if it is not the last
        while at < len(data):
            frame = decompressor.decompressobj()
            parts: list[bytes] = []
            fed = at
            try:
                while not frame.eof:
                    if fed >= len(data):
                        more = fh.read(_READ_BYTES)
                        if not more:
                            break
                        data, offset, fed, at = data[at:] + more, offset + at, fed - at, 0
                    piece = data[fed : fed + _FEED_BYTES]
                    parts.append(frame.decompress(piece))
                    fed += len(piece)
            except zstandard.ZstdError:
                pass
            if frame.eof:
                if pending is not None:
                    note_damage(path, pending, unreadable, frame=True)
                    pending = None
                yield b"".join(parts)
                at = fed - len(frame.unused_data)
                if at >= len(data):
                    data, offset, at = fh.read(_READ_BYTES), offset + at, 0
                continue
            # Cut, damaged, or not a frame at all: go on from the next frame start.
            if pending is None:
                pending = offset + at
            found = _next_frame(data[at:], fh)
            if found is None:
                return
            offset += at + found[1]
            data, at = found[0], 0


def iter_framed_rows(path: Path, *, unreadable: list[int] | None = None) -> Iterator[Row]:
    """The rows of a file of frames; see :func:`iter_frames` for what is skipped."""
    for content in iter_frames(path, unreadable=unreadable):
        for line in content.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                yield row


def iter_token_rows(folder: Path, *, unreadable: list[int] | None = None) -> Iterator[Row]:
    """The token rows stored in ``folder``: the plain file's, then the frames'.

    ``folder`` is the folder of an arm's eval, or its ``set_aside`` folder.
    """
    yield from iter_jsonl(folder / TOKEN_ROWS_NAME, unreadable=unreadable)
    yield from iter_framed_rows(folder / TOKEN_FRAMES_NAME, unreadable=unreadable)


def has_token_rows(folder: Path) -> bool:
    """Whether ``folder`` holds a token file with something in it."""
    for name in TOKEN_FILE_NAMES:
        try:
            if (folder / name).stat().st_size > 0:
                return True
        except OSError:
            continue
    return False


__all__ = [
    "FRAME_LEVEL",
    "append_frame",
    "encode_frame",
    "has_token_rows",
    "iter_framed_rows",
    "iter_frames",
    "iter_token_rows",
]
