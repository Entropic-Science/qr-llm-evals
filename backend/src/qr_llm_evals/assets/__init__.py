"""Datasets and checkpoints the evals read from disk (``config/assets.yaml``).

``store`` reads; ``fetch`` downloads, and only the operator's command calls it:
``python -m qr_llm_evals.assets list | fetch [ids] | verify``.
"""

from qr_llm_evals.assets.catalogue import Catalogue, load_catalogue
from qr_llm_evals.assets.store import (
    AssetCorrupt,
    AssetError,
    AssetMissing,
    assets_dir,
    dataset_bytes,
    model_path,
    operator_path,
)

__all__ = [
    "AssetCorrupt",
    "AssetError",
    "AssetMissing",
    "Catalogue",
    "assets_dir",
    "dataset_bytes",
    "load_catalogue",
    "model_path",
    "operator_path",
]
