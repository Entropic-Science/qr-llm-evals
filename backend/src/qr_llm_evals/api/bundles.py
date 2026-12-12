"""Bundle downloads: one build for each state of a study, however many ask (audit S-05).

``GET /studies/{id}/bundle.tar.zst`` is open. Building a bundle compresses the
whole study, so forty downloads at once used to be forty compressions.

* :class:`BundleCache` keeps built bundles on disk, named by the state of the
  study (:func:`~qr_llm_evals.store.bundle.bundle_state`), and removes the
  ones a newer build replaced. It lives here and not in the store package,
  which never deletes anything (``test_store_package_never_deletes``).
* :class:`BundleDownloads` answers a request with the file the cache has for
  the study as it is now. Where there is none, the requests that are waiting
  share one build, and one bundle is built at a time in the whole process.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import secrets
import time
from collections.abc import Callable
from pathlib import Path

from qr_llm_evals.store.bundle import ZSTD_LEVEL, bundle_state, iter_bundle
from qr_llm_evals.store.paths import DataRoot

#: Bundles compressed at the same time, over all studies.
MAX_BUILDS = 1
#: A built bundle of a state the study no longer has is kept this long, so that
#: a download which is still reading it can finish.
CACHE_SUPERSEDED_S = 3600.0
#: A built bundle that nobody asked for in this long is removed.
CACHE_UNUSED_S = 7 * 24 * 3600.0


class BundleCache:
    """Built bundles under ``_cache/bundles/<study_id>/``, one for each state of a study.

    A bundle is the study compressed at level :data:`ZSTD_LEVEL`, which takes
    a core for as long as the study is large. Built once, it is a file that
    is served as it is. The files here are derived from the study and can be
    built again at any time, so removing one loses nothing (unlike a run
    artifact, AGENTS.md invariant 4).

    The methods block and are meant for a worker thread. Two threads may build
    the same bundle at once without harm (each writes its own temporary file);
    the API starts one build at a time.
    """

    def __init__(
        self,
        root: DataRoot,
        *,
        level: int = ZSTD_LEVEL,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.root = root
        self.level = level
        self._clock = clock

    def _path(self, study_id: str, slim: bool, state: str) -> Path:
        kind = "slim" if slim else "all"
        return (
            self.root.bundle_cache_dir
            / self.root.study(study_id).study_id
            / (f"{kind}.{state}.tar.zst")
        )

    def current(self, study_id: str, *, slim: bool = False) -> Path | None:
        """The built bundle of the study as it is now, or ``None`` when there is none."""
        path = self._path(study_id, slim, bundle_state(self.root.study(study_id), slim=slim))
        if not path.is_file():
            return None
        with contextlib.suppress(OSError):
            os.utime(path)  # the modification time records the last use
        return path

    def build(self, study_id: str, *, slim: bool = False) -> Path:
        """Build the bundle of the study as it is now and return the file.

        The state is read first, so the file never holds less than its name
        says; a run that is still writing can only add to it.
        """
        study_dir = self.root.study(study_id)
        if not study_dir.study_json.is_file():
            raise FileNotFoundError(f"study {study_id!r} is not frozen under {self.root.path}")
        target = self._path(study_id, slim, bundle_state(study_dir, slim=slim))
        if target.is_file():
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.{secrets.token_hex(4)}.tmp")
        try:
            with open(partial, "wb") as fh:
                for chunk in iter_bundle(self.root, study_id, level=self.level, slim=slim):
                    fh.write(chunk)
            os.replace(partial, target)
        finally:
            with contextlib.suppress(OSError):
                partial.unlink(missing_ok=True)
        self._prune(keep=target)
        return target

    def _prune(self, *, keep: Path) -> None:
        """Remove what a new build replaced, and what nobody has asked for in a long time."""
        now = self._clock()
        kind = keep.name.split(".", 1)[0]
        for path in self.root.bundle_cache_dir.glob("*/*"):
            if path == keep or not path.is_file():
                continue
            try:
                age = now - path.stat().st_mtime
            except OSError:
                continue  # removed by another build
            superseded = path.parent == keep.parent and path.name.split(".", 1)[0] == kind
            if age > CACHE_UNUSED_S or (superseded and age > CACHE_SUPERSEDED_S):
                # A file that a download still holds open stays readable on
                # Linux; where it cannot be removed it is tried again later.
                with contextlib.suppress(OSError):
                    path.unlink()


class BundleDownloads:
    def __init__(self, cache: BundleCache, *, max_builds: int = MAX_BUILDS) -> None:
        self.cache = cache
        self._max_builds = max_builds
        self._slots: asyncio.Semaphore | None = None
        self._builds: dict[tuple[str, bool], asyncio.Task[Path]] = {}
        #: Builds started, for the tests and the log.
        self.built = 0

    async def path(self, study_id: str, *, slim: bool = False) -> Path:
        """The bundle file of the study as it is now; built first when there is none.

        A request never gets a bundle of a state older than the one the study
        had when the request arrived. A build that was already under way may
        be of an older state, so the request waits for it and then looks
        again; a build that starts later is new enough and is shared.
        """
        key = (study_id, slim)
        earlier = self._builds.get(key)
        if earlier is not None:
            await asyncio.wait({earlier})
        hit = await asyncio.to_thread(self.cache.current, study_id, slim=slim)
        if hit is not None:
            return hit
        build = self._builds.get(key)
        if build is None:
            build = asyncio.create_task(self._build(study_id, slim), name=f"bundle-{study_id}")
            self._builds[key] = build
            build.add_done_callback(lambda _done: self._builds.pop(key, None))
        # Shielded: a client that goes away does not take the build from the others.
        return await asyncio.shield(build)

    async def _build(self, study_id: str, slim: bool) -> Path:
        if self._slots is None:
            self._slots = asyncio.Semaphore(self._max_builds)
        async with self._slots:
            self.built += 1
            return await asyncio.to_thread(self.cache.build, study_id, slim=slim)


__all__ = [
    "CACHE_SUPERSEDED_S",
    "CACHE_UNUSED_S",
    "MAX_BUILDS",
    "BundleCache",
    "BundleDownloads",
]
