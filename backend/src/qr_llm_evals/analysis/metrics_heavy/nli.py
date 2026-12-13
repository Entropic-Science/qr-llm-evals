"""Frozen DeBERTa-MNLI semantic equivalence clustering on CPU.

Two limits of the classifier are stated here because they shape the outcome.
It reads 512 word pieces of a pair, so two long replies are compared by their
beginnings. And clustering is greedy: a reply joins the first cluster whose
representative it entails and is entailed by. So that the clusters of a set of
replies do not depend on the order the replies were stored in, the replies are
taken in a fixed order of their own (by the hash of their text).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from qr_llm_evals.assets import model_path

from . import MetricsUnavailable

NLI_MODEL_ID = "microsoft/deberta-large-mnli"
NLI_MODEL_REVISION = "7296194b9009373def4f7c5dad292651e4b5cf4e"


@lru_cache(maxsize=1)
def _classifier() -> Any:
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise MetricsUnavailable(
            "transformers is unavailable; install qr-llm-evals[metrics]"
        ) from exc
    try:
        return pipeline(
            "text-classification",
            # The checkpoint is read from the asset store; nothing is downloaded here.
            model=str(model_path(NLI_MODEL_ID, NLI_MODEL_REVISION)),
            device=-1,
            top_k=None,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise MetricsUnavailable(f"cannot load frozen NLI checkpoint: {exc}") from exc


def _entailment_scores(pairs: Sequence[tuple[str, str]]) -> list[float]:
    if not pairs:
        return []
    payload = [{"text": premise, "text_pair": hypothesis} for premise, hypothesis in pairs]
    raw = _classifier()(payload, batch_size=16, truncation=True)
    scores: list[float] = []
    for labels in raw:
        by_label = {str(entry["label"]).lower(): float(entry["score"]) for entry in labels}
        scores.append(by_label.get("entailment", by_label.get("label_2", 0.0)))
    return scores


#: The label of a text without words: it states nothing and belongs to no cluster.
NO_CLUSTER = -1


def _canonical(text: str) -> tuple[str, str]:
    return hashlib.sha256(text.encode("utf-8")).hexdigest(), text


def semantic_clusters(texts: Sequence[str], *, threshold: float = 0.5) -> list[int]:
    """Cluster labels of ``texts``, in input order; the same for any order of the same texts.

    Two texts share a cluster when each entails the other. A text joins the
    first cluster whose representative it mutually entails, and the texts are
    taken in the order of their hashes, so the result is a property of the set
    of texts. Labels are numbered by first appearance in ``texts``. A text
    without words gets :data:`NO_CLUSTER`: it is not a meaning of its own, and
    the caller leaves it out.
    """
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between zero and one")
    cluster_of: dict[str, int] = {}
    representatives: list[str] = []
    for text in sorted({t for t in texts if t.strip()}, key=_canonical):
        pairs = [pair for rep in representatives for pair in ((text, rep), (rep, text))]
        scores = _entailment_scores(pairs)
        cluster = next(
            (
                index
                for index in range(len(representatives))
                if scores[2 * index] >= threshold and scores[2 * index + 1] >= threshold
            ),
            None,
        )
        if cluster is None:
            cluster = len(representatives)
            representatives.append(text)
        cluster_of[text] = cluster
    renumbered: dict[int, int] = {}
    labels: list[int] = []
    for text in texts:
        if not text.strip():
            labels.append(NO_CLUSTER)
            continue
        labels.append(renumbered.setdefault(cluster_of[text], len(renumbered)))
    return labels


__all__ = ["NLI_MODEL_ID", "NLI_MODEL_REVISION", "NO_CLUSTER", "semantic_clusters"]
