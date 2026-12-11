"""Does this machine have what the selected evals need? (``cards/prerequisites.py``)

``missing_prerequisites`` looks at the asset store, at what can be imported and
at the sandbox socket, and returns one record per missing piece. It reads file
names and sizes only: it opens no dataset, imports no optional package and
never touches the network, so it is cheap enough for ``GET /cards``. A dataset
file that is there with the catalogue's size counts as installed; its SHA-256
is checked when a run reads it (``assets.dataset_bytes``) and by
``python -m qr_llm_evals.assets verify``.

Layer 2: imports ``assets`` and ``cards`` (layer 0).
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Callable, Iterable
from pathlib import Path

from qr_llm_evals.assets.catalogue import Catalogue, load_catalogue
from qr_llm_evals.assets.store import (
    assets_dir,
    dataset_installed,
    model_dir,
    nltk_present,
    operator_path,
)
from qr_llm_evals.cards.loader import REPO_ROOT
from qr_llm_evals.cards.prerequisites import (
    ASSET_NEEDED_FOR,
    PACKAGES,
    SANDBOX_CARDS,
    SANDBOX_SOCKET,
    MissingPrerequisite,
)

Importable = Callable[[str], bool]
Exists = Callable[[str], bool]


def _importable(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _fetch(asset_id: str) -> str:
    return f"Run `python -m qr_llm_evals.assets fetch {asset_id}` on this machine."


def missing_prerequisites(
    card_ids: Iterable[str],
    *,
    root: Path | None = None,
    catalogue: Catalogue | None = None,
    importable: Importable = _importable,
    exists: Exists = os.path.exists,
) -> list[MissingPrerequisite]:
    """The missing pieces of ``card_ids``, in the order of the ids and then of the catalogue."""
    catalogue = catalogue or load_catalogue()
    root = root or assets_dir()
    found: list[MissingPrerequisite] = []
    for card in dict.fromkeys(card_ids):
        for dataset in catalogue.datasets:
            if card in dataset.cards and not dataset_installed(
                dataset.id, root=root, catalogue=catalogue
            ):
                found.append(
                    MissingPrerequisite(
                        card=card,
                        kind="dataset",
                        name=dataset.id,
                        needed_for=ASSET_NEEDED_FOR["dataset"],
                        fix=_fetch(dataset.id),
                    )
                )
        for placed in catalogue.operator:
            if card not in placed.cards:
                continue
            stored = operator_path(placed.id, root=root, catalogue=catalogue)
            checkout = placed.development_path and (REPO_ROOT / placed.development_path).is_file()
            if not stored.is_file() and not checkout:
                found.append(
                    MissingPrerequisite(
                        card=card,
                        kind="operator_file",
                        name=placed.id,
                        needed_for=ASSET_NEEDED_FOR["operator_file"],
                        fix=f'Place the file at {stored} (docs/SETUP_GUIDE.md, "The asset store").',
                    )
                )
        for resource in catalogue.nltk:
            if card in resource.cards and not nltk_present(resource.id, root=root):
                found.append(
                    MissingPrerequisite(
                        card=card,
                        kind="nltk_data",
                        name=resource.id,
                        needed_for=ASSET_NEEDED_FOR["nltk_data"],
                        fix=_fetch(resource.id),
                    )
                )
        for model in catalogue.models:
            checkpoint = model_dir(model.repo, model.revision, root=root) / "config.json"
            if card in model.cards and not checkpoint.is_file():
                found.append(
                    MissingPrerequisite(
                        card=card,
                        kind="checkpoint",
                        name=model.id,
                        needed_for=ASSET_NEEDED_FOR["checkpoint"],
                        fix=_fetch(model.id),
                    )
                )
        for package in PACKAGES.get(card, ()):
            if not importable(package.module):
                found.append(
                    MissingPrerequisite(
                        card=card,
                        kind="package",
                        name=package.module,
                        needed_for=package.needed_for,
                        fix=(
                            f"Install the [{package.extra}] extra: a deploy does it from "
                            f"requirements-{package.extra}.lock."
                        ),
                    )
                )
        if card in SANDBOX_CARDS and not exists(SANDBOX_SOCKET):
            found.append(
                MissingPrerequisite(
                    card=card,
                    kind="sandbox",
                    name=SANDBOX_SOCKET,
                    needed_for="scores",
                    fix="Install and start qr-llm-evals-sandbox.socket (docs/SETUP_GUIDE.md).",
                )
            )
    return found


def by_card(missing: Iterable[MissingPrerequisite]) -> dict[str, list[MissingPrerequisite]]:
    grouped: dict[str, list[MissingPrerequisite]] = {}
    for piece in missing:
        grouped.setdefault(piece.card, []).append(piece)
    return grouped


__all__ = ["by_card", "missing_prerequisites"]
