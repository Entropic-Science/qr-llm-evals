"""The group outcomes read the whole reply and do not depend on reply order (audit R-15).

The encoder and the classifier are frozen checkpoints of the ``[metrics]``
extra. These tests put a small stand-in in their place, so they run without it
and say exactly what the code around the checkpoints does.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from qr_llm_evals.analysis.metrics_heavy import embeddings, nli
from qr_llm_evals.cards.shelved import SHELVED, shelved_reason

# ── embeddings ───────────────────────────────────────────────────────────────


class _Tokenizer:
    """One word piece per word; a piece's id is the word's length."""

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        assert add_special_tokens is False
        self.words = text.split()
        return {"input_ids": list(range(len(self.words)))}

    def decode(self, pieces: Sequence[int]) -> str:
        return " ".join(self.words[index] for index in pieces)


class _Encoder:
    """Reads at most ``max_seq_length - 2`` words and drops the rest, like the real one."""

    max_seq_length = 6  # four words and the two markers

    def __init__(self) -> None:
        self.tokenizer = _Tokenizer()
        self.inputs: list[str] = []

    def encode(self, texts: list[str], **_: Any) -> np.ndarray:
        self.inputs.extend(texts)
        rows = []
        for text in texts:
            words = text.split()[: self.max_seq_length - 2]
            vector = np.array(
                [sum(w == "red" for w in words), sum(w == "blue" for w in words), 0.001]
            )
            rows.append(vector / np.linalg.norm(vector))
        return np.asarray(rows)


@pytest.fixture
def encoder(monkeypatch: pytest.MonkeyPatch) -> _Encoder:
    model = _Encoder()
    monkeypatch.setattr(embeddings, "_model", lambda: model)
    return model


def test_a_short_text_keeps_the_encoders_own_vector(encoder: _Encoder) -> None:
    out = embeddings.embed_texts(["red red blue"])
    assert encoder.inputs == ["red red blue"], "encoded as written, in one piece"
    expected = np.array([2.0, 1.0, 0.001])
    assert np.array_equal(out[0], expected / np.linalg.norm(expected))


def test_a_long_text_is_embedded_from_all_of_it(encoder: _Encoder) -> None:
    """Four red words, then four blue ones: the encoder alone would see only red."""
    text = "red red red red blue blue blue blue"
    out = embeddings.embed_texts([text, "red red red red"])
    assert encoder.inputs == ["red red red red", "blue blue blue blue", "red red red red"]
    whole, start = out[0], out[1]
    assert whole[1] > 0.5, "the second half counts"
    assert whole[0] == pytest.approx(whole[1])
    assert float(np.linalg.norm(whole)) == pytest.approx(1.0)
    # What the first window alone gives, which is what was stored before.
    assert start[1] == pytest.approx(0.0)


def test_windows_and_pooling() -> None:
    assert embeddings.windows([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    assert embeddings.windows([], 4) == [[]]
    with pytest.raises(ValueError, match="at least one"):
        embeddings.windows([1], 0)
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    # Text 0 has two windows, three pieces and one piece long; text 1 has one.
    pooled = embeddings.pool(vectors, owner=[0, 0, 1], weights=[3, 1, 2], count=2)
    assert pooled[0] == pytest.approx(np.array([3.0, 1.0]) / np.sqrt(10.0))
    assert np.array_equal(pooled[1], vectors[2])
    assert embeddings.embed_texts([]).shape == (0, 0)


# ── semantic clusters ────────────────────────────────────────────────────────


@pytest.fixture
def entails(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Two texts entail each other when their first words are equal."""
    asked: list[tuple[str, str]] = []

    def scores(pairs: Sequence[tuple[str, str]]) -> list[float]:
        asked.extend(pairs)
        return [1.0 if a.split()[0] == b.split()[0] else 0.0 for a, b in pairs]

    monkeypatch.setattr(nli, "_entailment_scores", scores)
    return asked


def _partition(texts: Sequence[str], labels: Sequence[int]) -> set[frozenset[str]]:
    groups: dict[int, set[str]] = {}
    for text, label in zip(texts, labels, strict=True):
        groups.setdefault(label, set()).add(text)
    return {frozenset(group) for group in groups.values()}


def test_the_clusters_of_a_set_of_replies_do_not_depend_on_their_order(
    entails: list[tuple[str, str]],
) -> None:
    texts = ["paris is it", "rome maybe", "paris again", "oslo", "rome for sure"]
    wanted = {
        frozenset({"paris is it", "paris again"}),
        frozenset({"rome maybe", "rome for sure"}),
        frozenset({"oslo"}),
    }
    for order in itertools.permutations(texts):
        labels = nli.semantic_clusters(order)
        assert _partition(order, labels) == wanted
        # Labels are numbered by first appearance in the order given.
        assert labels[0] == 0 and sorted(set(labels)) == [0, 1, 2]


def test_the_same_pairs_are_asked_whatever_the_order(entails: list[tuple[str, str]]) -> None:
    """A greedy clustering asks about representatives; a fixed order makes those the same."""
    texts = ["b one", "a one", "b two", "c one"]
    nli.semantic_clusters(texts)
    first = sorted(entails)
    entails.clear()
    nli.semantic_clusters(list(reversed(texts)))
    assert sorted(entails) == first


def test_a_reply_without_words_is_no_cluster(entails: list[tuple[str, str]]) -> None:
    labels = nli.semantic_clusters(["paris", "", "  \n", "paris"])
    # It used to open a cluster of its own, one per empty reply, and raise the entropy.
    assert labels == [0, nli.NO_CLUSTER, nli.NO_CLUSTER, 0]
    assert nli.semantic_clusters(["", " "]) == [nli.NO_CLUSTER, nli.NO_CLUSTER]
    assert not any("" in pair or "  \n" in pair for pair in entails)
    with pytest.raises(ValueError, match="threshold"):
        nli.semantic_clusters(["a"], threshold=1.0)


# ── a shelved eval ───────────────────────────────────────────────────────────


def test_target_hit_ranking_is_shelved_without_touching_its_card() -> None:
    """Audit D-12. The card file is hashed into the archived Study 1 and stays as it is."""
    from qr_llm_evals.cards import load_cards

    assert set(SHELVED) == {"target_hit_ranking"}
    assert shelved_reason("target_hit_ranking") and shelved_reason("gpqa_diamond") is None
    card = load_cards()["target_hit_ranking"]
    assert card.status == "implemented" and not card.generates, "the pinned bytes say so"
    for card_id in SHELVED:
        assert card_id in load_cards()
