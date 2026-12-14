"""The catalogue of files the evals read from the asset store (``config/assets.yaml``).

One entry per dataset file, model checkpoint, NLTK resource and operator file:
where it comes from, the revision it is pinned to and, for a dataset file, its
SHA-256 and size. The task modules keep the SHA-256 they check a file against;
``backend/tests/test_assets.py`` fails when the two disagree.

Layer 0, pydantic and PyYAML only: no internal imports.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT: Path = Path(__file__).resolve().parents[4]
DEFAULT_CATALOGUE_FILE: Path = REPO_ROOT / "config" / "assets.yaml"

_ID = r"^[a-z0-9][a-z0-9_]*$"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetAsset(_Frozen):
    """One dataset file, stored as ``datasets/<id>/<sha256>``."""

    id: str = Field(pattern=_ID)
    cards: tuple[str, ...] = Field(min_length=1)
    url: str = Field(pattern=r"^https://")
    #: The commit or revision in the URL; ``None`` for a URL without a version.
    revision: str | None
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(gt=0)
    format: Literal["jsonl", "json", "csv", "parquet"]
    licence: str
    #: ``False`` where a canary string or the licence forbids copying the file on.
    redistribution: bool


class ModelAsset(_Frozen):
    """One model checkpoint, stored as ``models/<repo>/<revision>/``."""

    id: str = Field(pattern=_ID)
    cards: tuple[str, ...] = Field(min_length=1)
    repo: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    licence: str


class NltkAsset(_Frozen):
    """One NLTK resource, stored under ``nltk_data/``."""

    id: str = Field(pattern=_ID)
    cards: tuple[str, ...] = Field(min_length=1)


class OperatorAsset(_Frozen):
    """A file the operator places by hand under ``operator/``; never fetched."""

    id: str = Field(pattern=_ID)
    cards: tuple[str, ...] = Field(min_length=1)
    path: str = Field(pattern=r"^[a-z0-9_]+(/[a-z0-9_.]+)+$")
    source: str
    licence: str
    development_path: str | None = Field(
        default=None,
        description="Where a checkout may hold the file instead, relative to the repository.",
    )
    #: The SHA-256 of the placed file, once the operator has pinned it; a file with
    #: other bytes is then refused. ``None`` until the first file is placed.
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class Catalogue(_Frozen):
    datasets: tuple[DatasetAsset, ...]
    models: tuple[ModelAsset, ...]
    nltk: tuple[NltkAsset, ...]
    operator: tuple[OperatorAsset, ...]

    def dataset(self, asset_id: str) -> DatasetAsset:
        for asset in self.datasets:
            if asset.id == asset_id:
                return asset
        raise KeyError(f"no dataset {asset_id!r} in the asset catalogue")

    def model(self, repo: str, revision: str) -> ModelAsset:
        for asset in self.models:
            if (asset.repo, asset.revision) == (repo, revision):
                return asset
        raise KeyError(f"no model {repo}@{revision} in the asset catalogue")

    def operator_file(self, asset_id: str) -> OperatorAsset:
        for asset in self.operator:
            if asset.id == asset_id:
                return asset
        raise KeyError(f"no operator file {asset_id!r} in the asset catalogue")

    @property
    def ids(self) -> tuple[str, ...]:
        """Every id, in catalogue order. Ids are unique across the four kinds."""
        groups = (self.datasets, self.models, self.nltk, self.operator)
        return tuple(asset.id for group in groups for asset in group)


def read_catalogue(path: Path) -> Catalogue:
    catalogue = Catalogue.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    ids = catalogue.ids
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path.name}: asset ids are not unique")
    return catalogue


@lru_cache(maxsize=1)
def load_catalogue() -> Catalogue:
    """The catalogue that ships with the code."""
    return read_catalogue(DEFAULT_CATALOGUE_FILE)


__all__ = [
    "DEFAULT_CATALOGUE_FILE",
    "Catalogue",
    "DatasetAsset",
    "ModelAsset",
    "NltkAsset",
    "OperatorAsset",
    "load_catalogue",
    "read_catalogue",
]
