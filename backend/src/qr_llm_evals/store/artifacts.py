"""Append-only JSONL artifacts and the resume set (spec §2.5, D-4).

Writers only ever *append*. The rows of one call are written in one write,
flushed, and ``fsync``-ed on close (and on :meth:`JsonlWriter.sync`), so a
killed process loses at most the rows it was writing. A file whose last line
was cut that way gets a line break before the next row, so the row that
follows is not joined to the fragment and lost with it.

Readers are tolerant of exactly that: a last line that cannot be read is being
written or was cut by a crash, and is skipped. A line that cannot be read
anywhere else is a damaged row. It is skipped too, because nothing can be
read from it, but never silently: the reader logs it once and hands its line
number to a caller that asks (:func:`iter_jsonl`), and the health summary of a
run counts such lines (``store/health.py``).

Resume follows the ``item_key`` pattern of qr-llm-research: the runner reads
``generations.jsonl`` back and skips every ``sample_ref`` that is already
complete (:func:`completed_refs`). Aborted / errored rows are re-runnable.

A record may name fields that are left out of the file while they are empty
(``OMIT_WHEN_EMPTY`` on the record class, read by :func:`dump_row`). That is
how a field added later leaves the files of records that do not use it as
they were.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import IO, Any, TypeVar

from pydantic import BaseModel

from qr_llm_evals.cards.result_checks import COMPLETED_FINISH_REASONS, FINAL_JUDGE_STATUSES
from qr_llm_evals.records import stored_form

logger = logging.getLogger("qr_llm_evals.store")

T = TypeVar("T")

Row = dict[str, Any]
RowLike = BaseModel | Mapping[str, Any]


def dump_row(row: RowLike) -> Row:
    """The JSON form of a record as it is written to a file.

    A field the record class lists in ``OMIT_WHEN_EMPTY`` is dropped when it is
    ``None`` or an empty list or mapping, so the file of a record that does not
    use the field has no key for it. The rule also holds for a record nested in
    another (the provenance of a generation row, the readiness report of a run).
    It is :func:`qr_llm_evals.records.stored_form`; a mapping is written as it is.
    """
    return stored_form(row) if isinstance(row, BaseModel) else dict(row)


def encode_line(row: RowLike) -> str:
    """One JSONL line: UTF-8, NaN forbidden, trailing newline."""
    return json.dumps(dump_row(row), ensure_ascii=False, allow_nan=False) + "\n"


class JsonlWriter:
    """Append-only line writer; ``with JsonlWriter(path) as w: w.append(row)``."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh: IO[str] | None = None
        self.lines_written = 0

    def open(self) -> JsonlWriter:
        self._handle()
        return self

    def _handle(self) -> IO[str]:
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            cut = ends_mid_line(self.path)
            self._fh = open(self.path, "a", encoding="utf-8", newline="\n")  # noqa: SIM115
            if cut:
                # A crash cut the last line. End it, so the next row starts a line
                # of its own; the fragment stays in the file and is reported.
                self._fh.write("\n")
        return self._fh

    def append(self, row: RowLike) -> None:
        self.extend((row,))

    def extend(self, rows: Iterable[RowLike]) -> int:
        """Append ``rows`` in one write; returns how many were written.

        Every row is encoded before anything is written, so a row that cannot
        be written leaves none of them in the file.
        """
        lines = [encode_line(row) for row in rows]
        if not lines:
            return 0
        fh = self._handle()
        fh.write("".join(lines))
        fh.flush()
        self.lines_written += len(lines)
        return len(lines)

    def sync(self) -> None:
        if self._fh is not None:
            self._fh.flush()
            os.fsync(self._fh.fileno())

    def close(self) -> None:
        if self._fh is not None:
            self.sync()
            self._fh.close()
            self._fh = None

    def __enter__(self) -> JsonlWriter:
        return self.open()

    def __exit__(self, *exc: object) -> None:
        self.close()


def append_jsonl(path: Path, rows: RowLike | Iterable[RowLike]) -> int:
    """Append one row or many, fsync, close. Returns the number of lines written."""
    items: Iterable[RowLike] = [rows] if isinstance(rows, BaseModel | Mapping) else rows
    with JsonlWriter(path) as writer:
        return writer.extend(items)


def ends_mid_line(path: Path) -> bool:
    """True when the file has content and its last byte is not a line break."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                return False
            fh.seek(-1, os.SEEK_END)
            return fh.read(1) != b"\n"
    except OSError:
        return False


#: Damaged lines and frames this process has logged, so a file that is read many times is named once.
_LOGGED_DAMAGE: set[tuple[str, int]] = set()
_LOGGED_DAMAGE_LOCK = threading.Lock()


def note_damage(
    path: Path, position: int, unreadable: list[int] | None, *, frame: bool = False
) -> None:
    """Record a damaged line (its number) or a damaged frame (its byte offset) of ``path``.

    The position goes to ``unreadable`` when the caller gave a list, and the
    damage is logged once for each process, however often the file is read.
    """
    if unreadable is not None:
        unreadable.append(position)
    key = (str(path), position)
    with _LOGGED_DAMAGE_LOCK:
        if key in _LOGGED_DAMAGE:
            return
        _LOGGED_DAMAGE.add(key)
    if frame:
        logger.warning(
            "%s: the frame at byte %d cannot be read and was skipped; the rows it held are missing",
            path,
            position,
            extra={"event": "store.damaged_frame", "path": str(path), "offset": position},
        )
        return
    logger.warning(
        "%s:%d: a line that cannot be read was skipped; the row it held is missing",
        path,
        position,
        extra={"event": "store.damaged_line", "path": str(path), "line": position},
    )


def iter_jsonl(
    path: Path, *, strict: bool = False, unreadable: list[int] | None = None
) -> Iterator[Row]:
    """Yield the rows of a file; a line that cannot be read is skipped, and said so.

    A line holds a row when it is a JSON object. The last line of the file is
    forgiven when it is not: it is being written, or a crash cut it. Any other
    such line is a damaged row. It is logged once, and its line number is
    appended to ``unreadable`` when the caller gives a list (the list is
    complete once the file was read to its end). ``strict`` raises instead, on
    the first line that is not valid JSON, wherever it is.
    """
    if not path.is_file():
        return
    pending: int | None = None
    with open(path, encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            if pending is not None:
                # Another line follows: the one before was not the last.
                note_damage(path, pending, unreadable)
                pending = None
            try:
                row = json.loads(line)
            except json.JSONDecodeError as err:
                if strict:
                    raise ValueError(f"{path}:{lineno}: malformed JSONL line") from err
                pending = lineno
                continue
            if isinstance(row, dict):
                yield row
            else:
                pending = lineno


def read_jsonl(path: Path, *, strict: bool = False) -> list[Row]:
    return list(iter_jsonl(path, strict=strict))


def completed_refs(generations_jsonl: Path) -> set[str]:
    """``sample_ref``s whose generation finished (``stop`` / ``length``): the resume set."""
    refs: set[str] = set()
    for row in iter_jsonl(generations_jsonl):
        ref = row.get("sample_ref")
        if isinstance(ref, str) and row.get("finish_reason") in COMPLETED_FINISH_REASONS:
            refs.add(ref)
    return refs


def iter_card_dirs(run_dir: Path) -> Iterator[tuple[str, str, Path]]:
    """``(arm_id, card_id, folder)`` of every eval folder of a run, by arm and then by eval.

    The one walk over ``arms/<arm_id>/cards/<card_id>/``: whatever reads the
    generation rows of a whole run starts here, so every reader sees the same
    folders in the same order.
    """
    for arm_dir in sorted((run_dir / "arms").glob("*")):
        cards_dir = arm_dir / "cards"
        if not cards_dir.is_dir():
            continue
        for card_dir in sorted(cards_dir.glob("*")):
            if card_dir.is_dir():
                yield arm_dir.name, card_dir.name, card_dir


def iter_completed_generations(run_dir: Path) -> Iterator[tuple[str, str, Row]]:
    """``(arm_id, card_id, row)`` of every completed generation row of a run.

    The arm and the eval are the row's own, and the folder's for a row that
    names none (a fixture from before rows did).
    """
    for arm_id, card_id, card_dir in iter_card_dirs(run_dir):
        for row in iter_jsonl(card_dir / "generations.jsonl"):
            if row.get("finish_reason") in COMPLETED_FINISH_REASONS:
                yield str(row.get("arm_id") or arm_id), str(row.get("card_id") or card_id), row


def completed_judge_refs(judge_jsonl: Path) -> set[str]:
    """``sample_ref``s the judge is not asked about again.

    A row with a score, and a row whose ``status`` says a reply was received
    (also one no score could be read from, or whose value the rubric does not
    allow): a reply that was received is final. A row without a reply, and a
    row from before rows had a status that has no score, is asked again.
    """
    refs: set[str] = set()
    for row in iter_jsonl(judge_jsonl):
        ref = row.get("sample_ref")
        if not isinstance(ref, str):
            continue
        if row.get("score") is not None or row.get("status") in FINAL_JUDGE_STATUSES:
            refs.add(ref)
    return refs


def write_json(path: Path, data: RowLike, *, indent: int | None = 2) -> None:
    """Write a JSON *summary* file atomically (temp file + ``os.replace``).

    Summaries (``run.json``, ``readiness.json``, session files) are snapshots,
    not append logs, so they are rewritten in place; temp+replace means a
    crash mid-write leaves the previous snapshot intact.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        dump_row(data), ensure_ascii=False, allow_nan=False, indent=indent, sort_keys=True
    )
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(payload)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    _retry_windows_sharing(lambda: os.replace(tmp, path))


#: On Windows a reader holding ``run.json`` open makes ``os.replace`` (and a
#: read that races the replace) fail with ``PermissionError`` for a few
#: milliseconds. The API polls snapshots while worker threads rewrite them,
#: so both sides retry briefly; POSIX never takes this path.
_SHARING_RETRIES = 40
_SHARING_SLEEP_S = 0.005


def _retry_windows_sharing(op: Callable[[], T]) -> T:
    for attempt in range(_SHARING_RETRIES):
        try:
            return op()
        except PermissionError:
            if attempt == _SHARING_RETRIES - 1:
                raise
            time.sleep(_SHARING_SLEEP_S)
    raise AssertionError("unreachable")


def read_json(path: Path) -> Row:
    data = json.loads(_retry_windows_sharing(lambda: path.read_text(encoding="utf-8")))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def write_text(path: Path, text: str) -> None:
    """Write UTF-8 text with LF line endings (prereg hashes are over LF bytes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


__all__ = [
    "COMPLETED_FINISH_REASONS",
    "JsonlWriter",
    "Row",
    "RowLike",
    "append_jsonl",
    "completed_judge_refs",
    "completed_refs",
    "dump_row",
    "encode_line",
    "ends_mid_line",
    "iter_card_dirs",
    "iter_completed_generations",
    "iter_jsonl",
    "note_damage",
    "read_json",
    "read_jsonl",
    "write_json",
    "write_text",
]
