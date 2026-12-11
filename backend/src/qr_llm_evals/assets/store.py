"""Read datasets and checkpoints from the asset store on disk. Never from the network.

The store is a folder outside the data root (``QR_EVALS_ASSETS_DIR``)::

    datasets/<id>/<sha256>          one dataset file, named by its SHA-256
    models/<repo>/<revision>/       one model checkpoint, as its repository lays it out
    nltk_data/                      NLTK resources
    operator/<path>                 files the operator places by hand
    manifest.json                   what ``assets fetch`` stored, and when

A run reads from it and writes nothing. A file that is not there raises
:class:`AssetMissing`, which names the command that installs it; nothing in
this module opens a socket (``assets/fetch.py`` is the only module that does,
and only the ``fetch`` command calls it). A dataset file is hashed on every
read and one that differs from the catalogue raises :class:`AssetCorrupt`.

Layer 0: imports ``config`` and the catalogue only.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from qr_llm_evals.assets.catalogue import Catalogue, load_catalogue
from qr_llm_evals.config import load_settings


class AssetError(RuntimeError):
    """An asset cannot be read from the store."""


class AssetMissing(AssetError):
    """The asset is not in the store."""


class AssetCorrupt(AssetError):
    """The stored bytes are not the ones the catalogue names."""


def assets_dir() -> Path:
    """The root of the store (``QR_EVALS_ASSETS_DIR``)."""
    return Path(load_settings().assets_dir)


def _fetch_hint(asset_id: str) -> str:
    return f"run `python -m qr_llm_evals.assets fetch {asset_id}` on this machine"


def dataset_file(asset_id: str, *, root: Path | None = None) -> Path:
    """Where the dataset file ``asset_id`` is stored, whether or not it is there."""
    asset = load_catalogue().dataset(asset_id)
    return (root or assets_dir()) / "datasets" / asset.id / asset.sha256


def dataset_installed(
    asset_id: str, *, root: Path | None = None, catalogue: Catalogue | None = None
) -> bool:
    """True when the file is there with the catalogue's size; its bytes are not read."""
    asset = (catalogue or load_catalogue()).dataset(asset_id)
    path = (root or assets_dir()) / "datasets" / asset.id / asset.sha256
    try:
        return path.stat().st_size == asset.bytes
    except OSError:
        return False


def dataset_bytes(
    asset_id: str, *, root: Path | None = None, catalogue: Catalogue | None = None
) -> bytes:
    """The bytes of a dataset file, checked against the catalogue's SHA-256."""
    asset = (catalogue or load_catalogue()).dataset(asset_id)
    path = (root or assets_dir()) / "datasets" / asset.id / asset.sha256
    if not path.is_file():
        raise AssetMissing(
            f"asset {asset_id} is not installed ({path} is missing): {_fetch_hint(asset_id)}"
        )
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != asset.sha256:
        raise AssetCorrupt(
            f"asset {asset_id} at {path} has sha256 {digest}, expected {asset.sha256}: "
            f"remove the file and {_fetch_hint(asset_id)}"
        )
    return raw


def model_dir(repo: str, revision: str, *, root: Path | None = None) -> Path:
    """Where the checkpoint ``repo`` at ``revision`` is stored, whether or not it is there."""
    return (root or assets_dir()) / "models" / Path(*repo.split("/")) / revision


def model_path(
    repo: str, revision: str, *, root: Path | None = None, catalogue: Catalogue | None = None
) -> Path:
    """The folder of a stored checkpoint, for a library to load from."""
    asset = (catalogue or load_catalogue()).model(repo, revision)
    path = model_dir(repo, revision, root=root)
    if not (path / "config.json").is_file():
        raise AssetMissing(
            f"asset {asset.id} is not installed ({path} has no checkpoint): {_fetch_hint(asset.id)}"
        )
    return path


def operator_path(
    asset_id: str, *, root: Path | None = None, catalogue: Catalogue | None = None
) -> Path:
    """Where the operator's file ``asset_id`` belongs, whether or not it is there."""
    asset = (catalogue or load_catalogue()).operator_file(asset_id)
    return (root or assets_dir()) / "operator" / Path(*asset.path.split("/"))


def nltk_dir(*, root: Path | None = None) -> Path:
    return (root or assets_dir()) / "nltk_data"


def nltk_present(resource: str, *, root: Path | None = None) -> bool:
    """True when the NLTK resource is under ``nltk_data/``, unpacked or as its archive."""
    base = nltk_dir(root=root)
    return any(base.glob(f"*/{resource}")) or any(base.glob(f"*/{resource}.zip"))


def manifest_path(*, root: Path | None = None) -> Path:
    return (root or assets_dir()) / "manifest.json"


__all__ = [
    "AssetCorrupt",
    "AssetError",
    "AssetMissing",
    "assets_dir",
    "dataset_bytes",
    "dataset_file",
    "dataset_installed",
    "manifest_path",
    "model_dir",
    "model_path",
    "nltk_dir",
    "nltk_present",
    "operator_path",
]
