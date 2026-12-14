"""An advisory lock on one file, between processes; a root module (imports nothing of the harness).

Two uses. The lock between instances of the backend on one box
(``QR_EVALS_GENERATION_LOCK``, taken by ``api.registry.RunRegistry``): the
main service and a pilot are two processes on one engine, and one run
generates at a time. And the lock of a run's group phase (``groups.lock`` in
the run folder, taken by ``runner.group_phase.GroupPhase``): the analysis of
the service and the operator's groups command never write group rows at once.

The operating system releases the lock when the process ends, so a crash
never leaves it held. The file holds who holds it, so a refusal can say who
is in the way.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import IO

__all__ = ["FileLock"]


#: Windows locks a range of bytes, and a locked byte cannot be read through another
#: handle: the lock sits far past the text, so the holder's description stays readable.
_WINDOWS_LOCK_OFFSET = 1 << 30


def _try_lock(handle: IO[str]) -> bool:
    if sys.platform == "win32":
        import msvcrt

        handle.seek(_WINDOWS_LOCK_OFFSET)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(handle: IO[str]) -> None:
    if sys.platform == "win32":
        import msvcrt

        handle.seek(_WINDOWS_LOCK_OFFSET)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class FileLock:
    """A lock on one file, held by this process until :meth:`release`."""

    def __init__(self, path: str | Path, *, owner: str) -> None:
        self.path = Path(path)
        self.owner = owner
        self._handle: IO[str] | None = None
        self._mutex = threading.Lock()

    @property
    def held(self) -> bool:
        return self._handle is not None

    def holder(self) -> str:
        """What the file says about the process that holds it ("" when it says nothing)."""
        try:
            return self.path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def acquire(self, what: str) -> str | None:
        """Take the lock for ``what``; ``None`` when taken, else the holder's description."""
        with self._mutex:
            if self._handle is not None:
                self._write(what)
                return None
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle = open(self.path, "a+", encoding="utf-8")  # noqa: SIM115 - held until release
            handle.seek(0)
            if not _try_lock(handle):
                handle.close()
                return self.holder() or "another process"
            self._handle = handle
            self._write(what)
            return None

    def release(self) -> None:
        with self._mutex:
            handle, self._handle = self._handle, None
            if handle is None:
                return
            try:
                _unlock(handle)
            finally:
                handle.close()

    def _write(self, what: str) -> None:
        handle = self._handle
        if handle is None:  # pragma: no cover - callers hold the handle
            return
        handle.seek(0)
        handle.truncate()
        handle.write(f"{what} of {self.owner} (pid {os.getpid()})\n")
        handle.flush()
