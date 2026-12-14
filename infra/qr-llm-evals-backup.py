#!/usr/bin/python3
"""Nightly backup of the qr-llm-evals state that cannot be rebuilt.

Installed as ``/usr/local/sbin/qr-llm-evals-backup`` and run by root from
``qr-llm-evals-backup.timer``. Standard library only and no import from the
harness: the backup works whatever release is current, and when none is.

The parts, each on its own, so that one that fails does not keep the others
from running:

``accounts``     ``accounts.sqlite`` (accounts, sessions, quotas, usage ledger),
                 taken with SQLite's online backup API so the running service
                 is not stopped, and checked with ``PRAGMA integrity_check``.
``accounts-pilot``  the same of the pilot instance, when it has one.
``qbert0g``      the entropy server's key database (``qbert0g.db``), the same way.
``etc``          ``/etc/qr-llm-evals``, ``/etc/qr-llm-api``, ``/etc/qr-server`` and
                 ``/etc/qbert0g`` (environment files, tunnel tokens, key digests,
                 the mail password, the engine's and the entropy server's settings).
``provenance``   the entropy server's provenance log (``/var/lib/qbert0g/provenance.jsonl``
                 and its rotated files), which says which device served each draw.
                 Copied like the run artifacts: appended, never cut.
``runs``         the run artifacts under ``studies/`` and ``_quarantine/`` of
                 the service's data root: samples, token records, judge rows.
``runs-pilot``   the same of the pilot instance's data root.
``assets-operator``  the files an operator placed by hand in the asset store.
                 Everything else there is fetched again from its pinned source.

The copy of the run artifacts is paid-for data and only ever grows:

* A file that is new is copied.
* A file of JSON lines is only ever appended to, and so is the file of token
  records, which holds its lines in zstd frames (``*.jsonl.zst``). When the
  copy is the start of the live file, the new bytes are appended to the copy.
  Nothing else is written, so a run of weeks costs its own size once.
* Any other file that changed, and an appended file whose copy is *not*
  the start of the live file (it was rewritten, cut short or damaged),
  replaces its copy, and the copy's previous version is first moved to
  ``changed-<stamp>/``. A damaged live file can therefore not silently
  replace a good copy.
* Nothing is deleted from the copy. A file that is gone from the live data
  stays, and so does every ``changed-<stamp>`` folder.
* A temporary file (``*.tmp``) is left out, and a file that disappears while
  it is read is skipped: both happen while a run is writing.
* No file is written that would leave less than ``MIN_FREE_BYTES`` free. The
  copy sits on the disk the runs write to, and must never be what fills it.

Output: ``/var/backups/qr-llm-evals`` (root only). Of the accounts and ``etc``
files the newest 60 are kept. This is a second copy on the same disk: it
guards against a mistake, not against losing the disk. Pull it off the box
with ``scripts/pull-backup.sh``.

Exit 0 when every part succeeded and 1 otherwise, after every part has run.
The box watchdog reports the failed unit.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import stat
import sys
import tarfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

DEST = Path("/var/backups/qr-llm-evals")
ACCOUNTS = Path("/var/lib/qr-llm-evals/accounts.sqlite")
#: SQLite databases taken with the online backup API, by the prefix of their copies.
#: One that is not there is skipped (the pilot instance exists only on a box that ran one).
DATABASES: dict[str, Path] = {
    "accounts-pilot": Path("/var/lib/qr-llm-evals-pilot/data/accounts.sqlite"),
    "qbert0g": Path("/var/lib/qbert0g/qbert0g.db"),
}
ETC_ROOT = Path("/etc")
ETC_DIRS: tuple[str, ...] = ("qr-llm-evals", "qr-llm-api", "qr-server", "qbert0g")
#: The entropy server's folder and the start of the names of its provenance log files.
QBERT0G_DATA = Path("/var/lib/qbert0g")
PROVENANCE_PREFIX = "provenance."
#: Folder of the copy under ``DEST`` -> the data root it copies. A root that is
#: not there is skipped: the pilot instance exists only on a box that ran one.
DATA_ROOTS: dict[str, Path] = {
    "runs": Path("/var/lib/qr-llm-evals"),
    "runs-pilot": Path("/var/lib/qr-llm-evals-pilot/data"),
}
#: What is copied of a data root. ``index.sqlite`` is rebuilt from these
#: (``python -m qr_llm_evals.store reindex``) and ``_cache/`` is built again on demand.
RUN_PARTS: tuple[str, ...] = ("studies", "_quarantine")
OPERATOR_ASSETS = Path("/var/lib/qr-llm-evals-assets/operator")
#: How many accounts and ``etc`` files are kept.
KEEP = 60
#: Free space the run copy always leaves on the disk it shares with the live data.
MIN_FREE_BYTES = 50 * 2**30
#: Files that are only ever appended to: JSON lines, and JSON lines in zstd frames
#: (the token records, nearly all the bytes of a run).
APPEND_ONLY: tuple[str, ...] = (".jsonl", ".jsonl.zst")
#: Files a writer renames into place when they are complete; never copied.
TEMPORARY: tuple[str, ...] = (".tmp",)
CHUNK = 4 * 2**20
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_BINARY = getattr(os, "O_BINARY", 0)


class NoSpace(Exception):
    """Writing the next file would leave less than the floor free."""


@dataclass
class Tally:
    """What one tree copy did."""

    seen: int = 0
    new: int = 0
    grown: int = 0
    replaced: int = 0
    vanished: int = 0
    written: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def line(self) -> str:
        return (
            f"{self.seen} files; {self.new} new, {self.grown} grown, {self.replaced} replaced "
            f"(old version kept), {self.vanished} gone while read; {self.written} bytes written"
        )


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def _open_source(path: Path) -> int:
    # The live trees belong to the service user and this runs as root: never follow a
    # link that was put where a file was.
    return os.open(path, os.O_RDONLY | _NOFOLLOW | _BINARY)


def _same_start(live: Path, copy: Path, length: int) -> bool:
    """Whether the first ``length`` bytes of ``live`` are the whole of ``copy``."""
    with os.fdopen(_open_source(live), "rb") as a, open(copy, "rb") as b:
        left = length
        while left > 0:
            size = min(CHUNK, left)
            block = a.read(size)
            if len(block) != size or block != b.read(size):
                return False
            left -= size
    return True


def _write_range(live: Path, out: Path, start: int, end: int, mode: str) -> int:
    """Write bytes ``start`` to ``end`` of ``live`` to ``out``; the bytes written.

    The end was read before the copy began, so a file that grows meanwhile is
    copied up to there and the rest follows the next night.
    """
    done = 0
    with os.fdopen(_open_source(live), "rb") as source, open(out, mode) as target:
        source.seek(start)
        while done < end - start:
            block = source.read(min(CHUNK, end - start - done))
            if not block:
                break  # the live file became shorter while it was read
            target.write(block)
            done += len(block)
        target.flush()
        os.fsync(target.fileno())
    return done


def copy_file(
    live: Path, copy: Path, kept: Path, tally: Tally, room: Callable[[int], None]
) -> None:
    """Bring ``copy`` up to ``live`` by the rules of the module; ``kept`` takes a replaced copy."""
    try:
        now = live.lstat()
    except FileNotFoundError:
        tally.vanished += 1
        return
    if not stat.S_ISREG(now.st_mode):
        return  # a link or a device is not run data
    tally.seen += 1
    try:
        had = copy.lstat()
    except FileNotFoundError:
        had = None
    if had is not None and (had.st_size, had.st_mtime_ns) == (now.st_size, now.st_mtime_ns):
        return
    times = (now.st_atime_ns, now.st_mtime_ns)
    if (
        had is not None
        and live.name.endswith(APPEND_ONLY)
        and now.st_size >= had.st_size
        and _same_start(live, copy, had.st_size)
    ):
        if now.st_size > had.st_size:
            room(now.st_size - had.st_size)
            tally.written += _write_range(live, copy, had.st_size, now.st_size, "ab")
            tally.grown += 1
        os.utime(copy, ns=times)
        return
    room(now.st_size)
    copy.parent.mkdir(parents=True, exist_ok=True)
    part = copy.with_name(f".{copy.name}.part")
    tally.written += _write_range(live, part, 0, now.st_size, "wb")
    os.utime(part, ns=times)
    if had is None:
        tally.new += 1
    else:
        # Only now, with the new version complete beside it, does the old one move away.
        kept.parent.mkdir(parents=True, exist_ok=True)
        os.replace(copy, kept)
        tally.replaced += 1
    os.replace(part, copy)


def copy_tree(
    live: Path, copy: Path, kept: Path, *, volume: Path, floor: int, prefix: str = ""
) -> Tally:
    """Copy every file under ``live`` into ``copy``. A file that fails is recorded and the
    rest still runs; only a full disk ends the tree, because every later file would fail too."""
    tally = Tally()

    def room(need: int) -> None:
        free = free_bytes(volume)
        if free - need < floor:
            raise NoSpace(
                f"{free} bytes are free on the disk of {volume} and the next file needs "
                f"{need}; the copy always leaves {floor} free"
            )

    def unreadable(err: OSError) -> None:
        if not isinstance(err, FileNotFoundError):
            tally.errors.append(f"{err.filename}: {type(err).__name__}")

    for folder, folders, names in os.walk(live, onerror=unreadable):
        folders.sort()
        inside = Path(folder).relative_to(live)
        for name in sorted(names):
            if name.endswith(TEMPORARY) or not name.startswith(prefix):
                continue
            source = Path(folder) / name
            try:
                copy_file(source, copy / inside / name, kept / inside / name, tally, room)
            except FileNotFoundError:
                if source.exists():
                    tally.errors.append(f"{inside / name}: FileNotFoundError")
                else:
                    tally.vanished += 1
            except OSError as err:
                tally.errors.append(f"{inside / name}: {type(err).__name__}: {err.strerror}")
    return tally


def backup_tree(live: Path, copy: Path, kept: Path, prefix: str = "") -> str:
    tally = copy_tree(live, copy, kept, volume=DEST, floor=MIN_FREE_BYTES, prefix=prefix)
    if tally.errors:
        shown = "; ".join(tally.errors[:20])
        raise RuntimeError(f"{len(tally.errors)} files could not be copied ({shown}); {tally.line}")
    return tally.line


def _point(link: Path, name: str) -> None:
    """Make ``link`` a symlink to ``name`` beside it, replacing the one that is there."""
    fresh = link.with_name(link.name + ".new")
    fresh.unlink(missing_ok=True)
    os.symlink(name, fresh)
    os.replace(fresh, link)


def backup_accounts(source: Path, dest: Path, stamp: str, kind: str = "accounts") -> str:
    if not source.is_file():
        return f"{source} is not there; nothing to copy"
    out = dest / f"{kind}-{stamp}.sqlite"
    live = sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True)
    copy = sqlite3.connect(out)
    try:
        with copy:
            live.backup(copy)
        verdict = str(copy.execute("PRAGMA integrity_check").fetchone()[0])
    finally:
        copy.close()
        live.close()
    if verdict != "ok":
        raise RuntimeError(f"integrity_check of {out.name} failed: {verdict}")
    _point(dest / f"{kind}-latest.sqlite", out.name)
    return out.name


def backup_etc(root: Path, names: tuple[str, ...], dest: Path, stamp: str) -> str:
    present = [name for name in names if (root / name).is_dir()]
    out = dest / f"etc-{stamp}.tgz"
    with tarfile.open(out, "w:gz") as archive:
        for name in present:
            archive.add(root / name, arcname=name)
    _point(dest / "etc-latest.tgz", out.name)
    missing = sorted(set(names) - set(present))
    if missing:
        raise RuntimeError(f"{out.name} was written without {', '.join(missing)}: not there")
    return out.name


def prune(dest: Path, keep: int) -> str:
    """Remove all but the newest ``keep`` accounts and ``etc`` files. Backups only: the
    live data and the copy of the run artifacts are never touched."""
    removed = 0
    kinds = ("accounts", *DATABASES)
    for pattern in (*(f"{kind}-2*.sqlite" for kind in kinds), "etc-2*.tgz"):
        # The stamp in the name sorts by time.
        for old in sorted(dest.glob(pattern), reverse=True)[keep:]:
            if old.is_file() and not old.is_symlink():
                old.unlink()
                removed += 1
    return f"{removed} old files removed, the newest {keep} of each kind kept"


def main() -> int:
    os.umask(0o077)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    DEST.mkdir(mode=0o700, parents=True, exist_ok=True)
    failed: list[str] = []

    def part(name: str, work: Callable[[], str]) -> None:
        try:
            print(f"{name}: {work()}", flush=True)
        except Exception as err:  # noqa: BLE001 - a part that fails must not keep the others from running
            failed.append(name)
            print(f"{name}: FAILED: {type(err).__name__}: {err}", file=sys.stderr, flush=True)

    part("accounts", lambda: backup_accounts(ACCOUNTS, DEST, stamp))
    for kind, source in DATABASES.items():
        part(kind, partial(backup_accounts, source, DEST, stamp, kind))
    part("etc", lambda: backup_etc(ETC_ROOT, ETC_DIRS, DEST, stamp))
    trees = [
        (
            f"{folder}/{sub}",
            root / sub,
            DEST / folder / sub,
            DEST / folder / f"changed-{stamp}" / sub,
        )
        for folder, root in DATA_ROOTS.items()
        for sub in RUN_PARTS
    ]
    trees.append(
        (
            "assets-operator",
            OPERATOR_ASSETS,
            DEST / "assets-operator",
            DEST / f"assets-operator-changed-{stamp}",
        )
    )
    for name, live, copy, kept in trees:
        if live.is_dir():
            part(name, partial(backup_tree, live, copy, kept))
    if QBERT0G_DATA.is_dir():
        part(
            "provenance",
            partial(
                backup_tree,
                QBERT0G_DATA,
                DEST / "provenance",
                DEST / f"provenance-changed-{stamp}",
                PROVENANCE_PREFIX,
            ),
        )
    part("prune", lambda: prune(DEST, KEEP))
    if failed:
        print(f"backup FAILED ({', '.join(failed)}): {stamp}", file=sys.stderr)
        return 1
    print(f"backup ok: {stamp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
