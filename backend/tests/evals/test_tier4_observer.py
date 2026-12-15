"""Tier-4 derived source-guessing and observer-card contracts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qr_llm_evals.cards import load_cards
from qr_llm_evals.runner.tasks import load_task_module


def _module(card_id: str) -> Any:
    return load_task_module(load_cards()[card_id]).module


@pytest.mark.parametrize(
    ("card_id", "item", "labels"),
    [
        (
            "source_guessing",
            {"source": "qrng", "variant": "in_context"},
            {"source": "qrng", "variant": "in_context"},
        ),
        (
            "source_guessing_self_report",
            {"source": "qrng", "variant": "self_judgement", "path": "aes"},
            {"source": "qrng", "variant": "self_judgement", "path": "aes"},
        ),
    ],
)
def test_a_guess_is_right_wrong_or_has_no_value(
    card_id: str, item: dict[str, Any], labels: dict[str, Any]
) -> None:
    """A reply that names neither source has no value: it is not a wrong guess."""
    score = _module(card_id).score

    def row(text: str, finish_reason: str = "stop") -> dict[str, Any]:
        return dict(score({"item": item, "text": text, "finish_reason": finish_reason}))

    assert row("qrng") == {"parse_status": "parsed", "guess": "qrng", "correct": 1, **labels}
    assert row("PRNG.") == {"parse_status": "parsed", "guess": "prng", "correct": 0, **labels}
    # A whole reply that uses one of the two words only is read as that word.
    assert row("It reads like qrng to me.")["guess"] == "qrng"
    unread = {"parse_status": "unparseable", "guess": None, "correct": None, **labels}
    assert row("I cannot tell.") == unread
    # Cut before it settles: the word it used last is not its answer.
    cut = {"parse_status": "truncated", "guess": None, "correct": None, **labels}
    assert row("It reads like qrng to me and", "length") == cut
    # Cut after it opened with its answer: the answer stands.
    assert row("qrng, because", "length") == {
        "parse_status": "parsed",
        "guess": "qrng",
        "correct": 1,
        **labels,
    }


class StubDerivedStore:
    def __init__(self, root: Path) -> None:
        self.run_id = "run-observer"
        self.run_dir = SimpleNamespace(
            path=root, arms_dir=root / "arms", sessions_dir=root / "sessions"
        )
        self._rows: dict[tuple[str, str], list[Any]] = {}

    def generations(self, arm_id: str, card_id: str) -> list[Any]:
        return self._rows.get((arm_id, card_id), [])


def test_source_guessing_builds_both_variants_from_stub_store(tmp_path: Path) -> None:
    store = StubDerivedStore(tmp_path)
    store._rows[("q", "creative_diversity")] = [
        SimpleNamespace(
            sample_ref="q/creative/p/0",
            output="A blue orchard.",
            finish_reason="stop",
            provenance=SimpleNamespace(source_label="quantum"),
        )
    ]
    store._rows[("p", "creative_diversity")] = [
        SimpleNamespace(
            sample_ref="p/creative/p/0",
            output="A red harbour.",
            finish_reason="stop",
            provenance=SimpleNamespace(source_label="seeded_prng"),
        )
    ]
    task = _module("source_guessing")
    items = task.build_items(store, ["q", "p"])
    # Two texts, each shown alone and replayed as the model's own turn.
    assert len(items) == 4
    assert all(item["prompt_id"].startswith("guess_") for item in items)
    # Named by the shown reply and the variant, not by a place in the list (audit D-13).
    assert [item["prompt_id"] for item in task.build_items(store, ["p", "q"])] == [
        item["prompt_id"] for item in items
    ]
    assert {item["variant"] for item in items} == set(task.VARIANTS)
    assert {item["source"] for item in items} == {"qrng", "prng"}
    assert all(
        "source" not in task.build_messages(item)[-1]["content"].casefold().split("completion")[0]
        for item in items
    )
    endpoint = task.endpoints(
        [
            {"guess": "qrng", "source": "qrng", "variant": "self_judgement"},
            {"guess": "prng", "source": "prng", "variant": "in_context"},
        ]
    )
    assert endpoint["guess_accuracy"] == 1.0


def test_source_guessing_takes_the_replies_of_every_pseudo_random_source(tmp_path: Path) -> None:
    """The same-route controls of a study that registers its entropy were not in the list of
    labels the eval knew, so their replies were dropped and every item showed a quantum reply:
    a guesser that always said QRNG scored 1.0."""
    from qr_llm_evals.models.schema import SOURCE_LABELS

    task = _module("source_guessing")
    for source, label in SOURCE_LABELS.items():
        if source == "qrng":
            continue
        store = StubDerivedStore(tmp_path)
        store._rows[("q", "creative_diversity")] = [
            SimpleNamespace(
                sample_ref="q/creative/p/0",
                output="A blue orchard.",
                finish_reason="stop",
                provenance=SimpleNamespace(source_label="quantum"),
            )
        ]
        store._rows[("c", "creative_diversity")] = [
            SimpleNamespace(
                sample_ref="c/creative/p/0",
                output="A red harbour.",
                finish_reason="stop",
                provenance=SimpleNamespace(source_label=label),
            )
        ]
        items = task.build_items(store, ["q", "c"])
        assert sorted(item["source"] for item in items) == ["prng", "prng", "qrng", "qrng"], label
    # A reply without a known label (a greedy arm writes none) is no side of the guess.
    store = StubDerivedStore(tmp_path)
    store._rows[("g", "creative_diversity")] = [
        SimpleNamespace(
            sample_ref="g/creative/p/0",
            output="A grey field.",
            finish_reason="stop",
            provenance=SimpleNamespace(source_label=""),
        )
    ]
    assert task.build_items(store, ["g"]) == []


def test_target_judge_order_is_randomised_and_seed_recorded(tmp_path: Path) -> None:
    store = StubDerivedStore(tmp_path)
    store.run_dir.sessions_dir.mkdir(parents=True)
    session = {
        "session_id": "s1",
        "target": {
            "theme": "blue whale",
            "decoys": ["red kite", "oak tree", "glass bridge", "silver bell"],
            "draw_source": "secrets",
        },
    }
    (store.run_dir.sessions_dir / "s1.json").write_text(json.dumps(session), encoding="utf-8")
    store._rows[("q", "creative_diversity")] = [
        SimpleNamespace(output="The sea carried a vast song.", session_id="s1")
    ]
    task = _module("target_hit_ranking")
    first = task.build_items(store, "q")[0]
    second = task.build_items(store, "q")[0]
    assert first["blind_seed"] == second["blind_seed"]
    assert first["candidates"] == second["candidates"]
    prompt = task.judge_prompt({"item": first})
    # A word of its own: the quoting markers (END_MODEL_TEXT) hold capitals of their own.
    assert not re.search(rf"\b{first['target_label']}\b", prompt.split("<candidates>")[0])
    assert "target" not in prompt.casefold()
    assert task.parse_ranking("RANKING: A>C>B>E>D") == ["A", "C", "B", "E", "D"]


def test_fresh_context_coincidence_prompt_and_observer_wcs() -> None:
    task = _module("self_reported_coincidence")
    messages = task.build_messages({"transcript": "Earlier output", "prompt_id": "x"})
    assert len(messages) == 1 and messages[0]["role"] == "user"
    assert task.parse_claim("CLAIM: yes\nA specific connection.") == 1
    assert task.observer_wcs_score({"answers": {"wcs_1": 3, "wcs_2": 5, "state": 1}}) == 4.0
