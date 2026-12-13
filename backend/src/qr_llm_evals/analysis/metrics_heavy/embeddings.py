"""Frozen sentence embeddings, loaded lazily and forced onto CPU.

The encoder reads a fixed number of word pieces (384 for the frozen
checkpoint) and drops the rest. A reply longer than that is therefore embedded
in parts: every window of the encoder's length is embedded, and the reply's
vector is the mean of its windows, weighted by their length and normalised.
The whole reply counts, not its first third. A reply that fits in one window
has exactly the vector the encoder gives it.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from qr_llm_evals.assets import model_path

from . import MetricsUnavailable

EMBEDDING_MODEL_ID = "sentence-transformers/all-mpnet-base-v2"
EMBEDDING_MODEL_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"


@lru_cache(maxsize=1)
def _model() -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise MetricsUnavailable(
            "sentence-transformers is unavailable; install qr-llm-evals[metrics]"
        ) from exc
    try:
        # The checkpoint is read from the asset store; nothing is downloaded here.
        return SentenceTransformer(
            str(model_path(EMBEDDING_MODEL_ID, EMBEDDING_MODEL_REVISION)),
            device="cpu",
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise MetricsUnavailable(f"cannot load frozen embedding checkpoint: {exc}") from exc


#: Word pieces the encoder adds to every input (its start and end markers).
SPECIAL_PIECES = 2


def windows(pieces: Sequence[int], size: int) -> list[Sequence[int]]:
    """``pieces`` in consecutive windows of at most ``size``; one window for a short text."""
    if size < 1:
        raise ValueError("a window holds at least one word piece")
    return [pieces[start : start + size] for start in range(0, len(pieces), size)] or [pieces]


def pool(
    vectors: NDArray[np.float64], owner: Sequence[int], weights: Sequence[int], count: int
) -> NDArray[np.float64]:
    """One L2-normalised vector per text from the vectors of its windows.

    ``owner[i]`` is the text window ``i`` belongs to and ``weights[i]`` its
    length. A text with a single window keeps that window's vector as it is.
    """
    pooled = np.zeros((count, vectors.shape[1]), dtype=np.float64)
    parts = np.zeros(count, dtype=np.int64)
    for vector, text, weight in zip(vectors, owner, weights, strict=True):
        pooled[text] += vector * weight
        parts[text] += 1
    for text in range(count):
        if parts[text] == 1:
            pooled[text] = vectors[list(owner).index(text)]
        else:
            norm = float(np.linalg.norm(pooled[text]))
            if norm > 0.0:
                pooled[text] /= norm
    return pooled


def embed_texts(texts: Sequence[str]) -> NDArray[np.float64]:
    """Return L2-normalised embeddings in input order, each of the whole text."""
    if not texts:
        return np.empty((0, 0), dtype=np.float64)
    model = _model()
    tokenizer = model.tokenizer
    size = int(model.max_seq_length) - SPECIAL_PIECES
    parts: list[str] = []
    owner: list[int] = []
    weights: list[int] = []
    for index, text in enumerate(texts):
        pieces = tokenizer(text, add_special_tokens=False)["input_ids"]
        split = windows(pieces, size)
        for window in split:
            # A text that fits is encoded as written, so its vector is the encoder's own.
            parts.append(text if len(split) == 1 else tokenizer.decode(window))
            owner.append(index)
            weights.append(max(1, len(window)))
    values = model.encode(
        parts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return pool(np.asarray(values, dtype=np.float64), owner, weights, len(texts))


__all__ = [
    "EMBEDDING_MODEL_ID",
    "EMBEDDING_MODEL_REVISION",
    "SPECIAL_PIECES",
    "embed_texts",
    "pool",
    "windows",
]
