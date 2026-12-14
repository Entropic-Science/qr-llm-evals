"""One generating run on the box, across instances of the backend.

:class:`~qr_llm_evals.api.registry.RunRegistry` keeps one run generating
within one process. The main service and a pilot instance are two processes
on one engine: without a lock between them, the acceptance canary on the
pilot and a study on the main service would both send their streams, and
neither run's throughput, fallback numbers or spare slots would be what it
registered.

The lock is an advisory lock on one file (``QR_EVALS_GENERATION_LOCK``) that
both units can write. The operating system releases it when the process
ends, so a crash never leaves it held. The file holds the name of the
instance and the run that holds it, so a refusal can say who is in the way.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import IO

__all__ = ["HostLock"]


def _try_lock(handle: IO[str]) -> bool:
    if sys.platform == "win32":
        import msvcrt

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

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class HostLock:
    """The file lock one instance holds while one of its runs generates."""

    def __init__(self, path: str | Path, *, instance: str) -> None:
        self.path = Path(path)
        self.instance = instance
        self._handle: IO[str] | None = None
        self._mutex = threading.Lock()

    @property
    def held(self) -> bool:
        return self._handle is not None

    def holder(self) -> str:
        """What the file says about the instance that holds it ("" when it says nothing)."""
        try:
            return self.path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def acquire(self, run_id: str) -> str | None:
        """Take the lock for ``run_id``; ``None`` when taken, else the holder's description."""
        with self._mutex:
            if self._handle is not None:
                self._write(run_id)
                return None
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle = open(self.path, "a+", encoding="utf-8")  # noqa: SIM115 - held until release
            handle.seek(0)
            if not _try_lock(handle):
                handle.close()
                return self.holder() or "another instance of the backend"
            self._handle = handle
            self._write(run_id)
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

    def _write(self, run_id: str) -> None:
        handle = self._handle
        if handle is None:  # pragma: no cover - callers hold the handle
            return
        # On Windows the locked byte cannot be written through another handle,
        # and this handle may write it; truncate and rewrite in place.
        handle.seek(0)
        handle.truncate()
        handle.write(f"run {run_id} of instance {self.instance} (pid {os.getpid()})\n")
        handle.flush()
