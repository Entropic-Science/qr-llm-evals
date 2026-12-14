"""Download the catalogue's assets into the store. An operator step, never part of a run.

This is the only module of the package that fetches a dataset or a checkpoint.
Nothing imports it except the ``fetch`` and ``verify`` commands of
``python -m qr_llm_evals.assets``; ``backend/tests/test_assets.py`` holds that.

A dataset file is downloaded to ``<sha256>.part`` beside its place, continued
from where an earlier attempt stopped, tried again on a network error, and
moved into place only when its size and SHA-256 are the catalogue's. A
checkpoint is downloaded by ``huggingface_hub`` at its pinned revision and an
NLTK resource by ``nltk``; both libraries come with an optional extra and are
imported only here, when the command needs them.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from qr_llm_evals.assets import store
from qr_llm_evals.assets.catalogue import (
    Catalogue,
    DatasetAsset,
    ModelAsset,
    NltkAsset,
    OperatorAsset,
)

State = Literal["ok", "missing", "corrupt", "not placed"]
Kind = Literal["dataset", "model", "nltk", "operator"]

ATTEMPTS = 5
TIMEOUT_S = 120
CHUNK = 1 << 20
#: The first wait between two attempts, doubled each time.
BACKOFF_S = 2.0


@dataclass(frozen=True)
class Report:
    """The state of one asset in the store."""

    id: str
    kind: Kind
    cards: tuple[str, ...]
    state: State
    detail: str = ""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_manifest(root: Path) -> dict[str, Any]:
    path = store.manifest_path(root=root)
    if not path.is_file():
        return {"schema_version": 1, "assets": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    return (
        data
        if isinstance(data, dict) and isinstance(data.get("assets"), dict)
        else {
            "schema_version": 1,
            "assets": {},
        }
    )


def _record(root: Path, asset_id: str, entry: dict[str, Any]) -> None:
    manifest = _read_manifest(root)
    manifest["assets"][asset_id] = {
        **entry,
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    path = store.manifest_path(root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    os.replace(temporary, path)


def _download(url: str, part: Path, expected: int) -> None:
    """Append to ``part`` until it holds ``expected`` bytes, over HTTPS only."""
    if not url.startswith("https://"):
        raise ValueError(f"refusing a URL that is not https: {url}")
    have = part.stat().st_size if part.is_file() else 0
    if have > expected:
        part.unlink()
        have = 0
    if have == expected:
        return
    request = urllib.request.Request(url, headers={"User-Agent": "qr-llm-evals-assets"})  # noqa: S310
    if have:
        request.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:  # noqa: S310  # nosec B310 - https only, checked above
        # A server that ignores the range sends the whole file again.
        mode = "ab" if have and response.status == 206 else "wb"
        with part.open(mode) as handle:
            for block in iter(lambda: response.read(CHUNK), b""):
                handle.write(block)


def fetch_dataset(
    asset: DatasetAsset, root: Path, *, sleep: Callable[[float], None] = time.sleep
) -> str:
    """Store one dataset file; returns what was done."""
    path = root / "datasets" / asset.id / asset.sha256
    if path.is_file() and _sha256_file(path) == asset.sha256:
        return "already stored"
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    last: Exception | None = None
    for attempt in range(ATTEMPTS):
        try:
            _download(asset.url, part, asset.bytes)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            last = error
            if attempt + 1 < ATTEMPTS:
                sleep(BACKOFF_S * 2**attempt)
            continue
        digest = _sha256_file(part)
        if digest == asset.sha256:
            os.replace(part, path)
            _record(
                root,
                asset.id,
                {"kind": "dataset", "sha256": digest, "bytes": asset.bytes, "source": asset.url},
            )
            return "fetched"
        # Never keep bytes that are not the catalogue's: the next attempt starts again.
        size = part.stat().st_size
        part.unlink()
        last = ValueError(
            f"{asset.url} gave {size} bytes with sha256 {digest}, expected {asset.bytes} bytes "
            f"with sha256 {asset.sha256}"
        )
    raise RuntimeError(f"asset {asset.id} could not be fetched: {last}")


#: Files of a checkpoint repository that nothing in the harness loads. The checkpoints
#: run on PyTorch, through sentence-transformers and transformers; a repository also
#: publishes its weights for ONNX, OpenVINO, TensorFlow, Flax and Rust, several times
#: the size of the one format that is read (8.4 GB against 2.4 GB for the three
#: checkpoints of the catalogue).
UNUSED_WEIGHTS: tuple[str, ...] = (
    "onnx/*",
    "openvino/*",
    "coreml/*",
    "*.onnx",
    "*.h5",
    "*.msgpack",
    "*.ot",
    "*.tflite",
    "*.mlmodel",
)
#: The two PyTorch weight files. The loaders read the first where a repository has it.
SAFETENSORS_WEIGHTS = "model.safetensors"
PICKLE_WEIGHTS = "pytorch_model.bin"


def skipped_files(repo_files: Iterable[str]) -> list[str]:
    """Patterns of the files of a checkpoint repository that are not stored.

    ``repo_files`` are the paths of the repository at the pinned revision. The
    pickled weights are skipped only where the repository also has the
    safetensors file, which is then the one the loaders read.
    """
    patterns = list(UNUSED_WEIGHTS)
    if SAFETENSORS_WEIGHTS in set(repo_files):
        patterns.append(PICKLE_WEIGHTS)
    return patterns


def fetch_model(asset: ModelAsset, root: Path) -> str:
    """Store one checkpoint at its pinned revision, in the format the harness loads."""
    try:
        from huggingface_hub import (  # noqa: PLC0415 - optional dependency
            list_repo_files,
            snapshot_download,
        )
    except ImportError as error:
        raise RuntimeError(
            f"asset {asset.id} needs huggingface_hub, which comes with the [metrics] extra"
        ) from error
    path = store.model_dir(asset.repo, asset.revision, root=root)
    path.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=asset.repo,
        revision=asset.revision,
        local_dir=str(path),
        ignore_patterns=skipped_files(list_repo_files(asset.repo, revision=asset.revision)),
    )
    files = {
        file.relative_to(path).as_posix(): _sha256_file(file)
        for file in sorted(path.rglob("*"))
        if file.is_file() and ".cache" not in file.relative_to(path).parts
    }
    _record(
        root,
        asset.id,
        {"kind": "model", "repo": asset.repo, "revision": asset.revision, "files": files},
    )
    return "fetched"


def fetch_nltk(asset: NltkAsset, root: Path) -> str:
    """Store one NLTK resource."""
    if store.nltk_present(asset.id, root=root):
        return "already stored"
    try:
        import nltk  # noqa: PLC0415 - optional dependency
    except ImportError as error:
        raise RuntimeError(
            f"asset {asset.id} needs nltk, which comes with the [ifbench] extra"
        ) from error
    target = store.nltk_dir(root=root)
    target.mkdir(parents=True, exist_ok=True)
    if not nltk.download(asset.id, download_dir=str(target), quiet=True):
        raise RuntimeError(f"asset {asset.id} could not be fetched by nltk")
    _record(root, asset.id, {"kind": "nltk"})
    return "fetched"


def _dataset_state(asset: DatasetAsset, root: Path) -> tuple[State, str]:
    path = root / "datasets" / asset.id / asset.sha256
    if not path.is_file():
        return "missing", str(path)
    digest = _sha256_file(path)
    return ("ok", "") if digest == asset.sha256 else ("corrupt", f"{path} has sha256 {digest}")


def _model_state(asset: ModelAsset, root: Path) -> tuple[State, str]:
    path = store.model_dir(asset.repo, asset.revision, root=root)
    if not (path / "config.json").is_file():
        return "missing", str(path)
    entry = _read_manifest(root)["assets"].get(asset.id)
    files = entry.get("files") if isinstance(entry, dict) else None
    if not isinstance(files, dict) or entry.get("revision") != asset.revision:
        return "corrupt", f"{path} is not in manifest.json at revision {asset.revision}"
    for name, expected in sorted(files.items()):
        file = path / name
        if not file.is_file():
            return "corrupt", f"{file} is missing"
        if _sha256_file(file) != expected:
            return "corrupt", f"{file} differs from manifest.json"
    return "ok", ""


def _operator_state(asset: OperatorAsset, root: Path) -> tuple[State, str]:
    path = root / "operator" / Path(*asset.path.split("/"))
    if not path.is_file():
        return "not placed", str(path)
    if asset.sha256 is None:
        return "ok", "no SHA-256 pinned in config/assets.yaml"
    digest = _sha256_file(path)
    return ("ok", "") if digest == asset.sha256 else ("corrupt", f"{path} has sha256 {digest}")


def verify(catalogue: Catalogue, root: Path, ids: Iterable[str] | None = None) -> list[Report]:
    """The state of every asset (or of ``ids``), in catalogue order. Reads only."""
    wanted = None if ids is None else set(ids)
    reports: list[Report] = []

    def add(asset: Any, kind: Kind, state: tuple[State, str]) -> None:
        reports.append(Report(asset.id, kind, asset.cards, state[0], state[1]))

    for dataset in catalogue.datasets:
        if wanted is None or dataset.id in wanted:
            add(dataset, "dataset", _dataset_state(dataset, root))
    for model in catalogue.models:
        if wanted is None or model.id in wanted:
            add(model, "model", _model_state(model, root))
    for resource in catalogue.nltk:
        if wanted is None or resource.id in wanted:
            present = store.nltk_present(resource.id, root=root)
            add(
                resource,
                "nltk",
                ("ok", "") if present else ("missing", str(store.nltk_dir(root=root))),
            )
    for placed in catalogue.operator:
        if wanted is None or placed.id in wanted:
            add(placed, "operator", _operator_state(placed, root))
    return reports


def fetch(
    catalogue: Catalogue, root: Path, ids: Iterable[str] | None = None
) -> list[tuple[str, str]]:
    """Fetch every fetchable asset (or ``ids``); returns ``(id, what was done)`` per asset.

    An operator file is never fetched. Naming one is an error; without ``ids``
    it is passed over.
    """
    wanted = None if ids is None else list(ids)
    if wanted is not None:
        unknown = sorted(set(wanted) - set(catalogue.ids))
        if unknown:
            raise KeyError(f"not in the asset catalogue: {', '.join(unknown)}")
        placed = sorted(set(wanted) & {asset.id for asset in catalogue.operator})
        if placed:
            raise ValueError(
                f"{', '.join(placed)}: placed by the operator, not fetched (docs/SETUP_GUIDE.md)"
            )
    done: list[tuple[str, str]] = []
    for dataset in catalogue.datasets:
        if wanted is None or dataset.id in wanted:
            done.append((dataset.id, fetch_dataset(dataset, root)))
    for model in catalogue.models:
        if wanted is None or model.id in wanted:
            done.append((model.id, fetch_model(model, root)))
    for resource in catalogue.nltk:
        if wanted is None or resource.id in wanted:
            done.append((resource.id, fetch_nltk(resource, root)))
    return done


__all__ = [
    "UNUSED_WEIGHTS",
    "Report",
    "fetch",
    "fetch_dataset",
    "fetch_model",
    "fetch_nltk",
    "skipped_files",
    "verify",
]
