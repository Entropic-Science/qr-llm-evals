"""A scorer does not know the arm (audit T-02), and what a derived eval shares between arms.

Blinding used to be a convention: the sample a scorer received held the sample
ref, which begins with the arm id, and token records that name the entropy
source. Now ``runner.tasks.blind_sample`` builds the sample, and these tests
fail when the arm reaches a scorer again, or when a scorer of the registry
gives another value for the arm alone.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import run_check_helpers as h
from qr_llm_evals.cards import load_cards
from qr_llm_evals.cards.shelved import SHELVED
from qr_llm_evals.runner.scoring import score_reply
from qr_llm_evals.runner.tasks import (
    ARM_KEYS,
    SCORER_TOKEN_FIELDS,
    SOURCE_REF_KEY,
    LoadedTask,
    blind_sample,
    load_task_module,
    reply_nonce,
    scorer_tokens,
    shared_module,
)
from stub_engine import StubEngine

#: Every key a scorer's sample may have.
SAMPLE_KEYS = {
    "prompt_id",
    "epoch",
    "told",
    "item",
    "text",
    "thinking",
    "finish_reason",
    "tier0",
    "nonce",
}


def _strings(value: Any) -> list[str]:
    """Every string anywhere in ``value``, keys included."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [s for key, item in value.items() for s in (*_strings(key), *_strings(item))]
    if isinstance(value, list | tuple):
        return [s for item in value for s in _strings(item)]
    return []


def _keys(value: Any) -> set[str]:
    if isinstance(value, Mapping):
        return {str(k) for k in value} | {k for item in value.values() for k in _keys(item)}
    if isinstance(value, list | tuple):
        return {k for item in value for k in _keys(item)}
    return set()


# ── what the sample holds ────────────────────────────────────────────────────


def test_the_sample_has_no_place_for_the_arm() -> None:
    record = {
        "token_index": 0,
        "token_id": 5,
        "logprob": -0.1,
        "p_post": 0.9,
        "n_candidates": 2,
        # What a token record says about the draw and its source stays out.
        "u": 0.42,
        "entropy_source_used": "quantum_grpc",
        "entropy_device": "dragonfly-0",
        "is_fallback": False,
        "sample_ref": "qrng/card/p1/0",
        "arm_id": "qrng",
    }
    sample = blind_sample(
        prompt_id="p1",
        epoch=2,
        told="told_nothing",
        item={"prompt_id": "p1", "arm_id": "qrng", SOURCE_REF_KEY: "qrng/first/p1/0", "x": 1},
        text="Yes",
        thinking=None,
        finish_reason="length",
        tokens=[record],
    )
    assert set(sample) <= SAMPLE_KEYS
    assert sample["item"] == {"prompt_id": "p1", "x": 1}
    assert sample["finish_reason"] == "length" and sample["epoch"] == 2
    assert sample["tier0"] == [
        {"token_index": 0, "token_id": 5, "logprob": -0.1, "p_post": 0.9, "n_candidates": 2}
    ]
    assert set(scorer_tokens([record])[0]) <= set(SCORER_TOKEN_FIELDS)
    assert not _keys(sample) & ARM_KEYS


def test_a_loaded_task_removes_the_arm_from_whatever_it_is_handed() -> None:
    seen: list[dict[str, Any]] = []
    module = ModuleType("spy")
    module.build_items = lambda: []  # type: ignore[attr-defined]
    module.build_messages = lambda item, told=None: []  # type: ignore[attr-defined]

    def score(sample: dict[str, Any]) -> dict[str, Any]:
        seen.append(sample)
        return {"n": 1}

    def judge_prompt(sample: dict[str, Any]) -> str:
        seen.append(sample)
        return "judge this"

    def judge_fields(sample: dict[str, Any], raw: str) -> dict[str, float]:
        seen.append(sample)
        return {"score": 1.0}

    module.score, module.judge_prompt, module.judge_fields = score, judge_prompt, judge_fields  # type: ignore[attr-defined]
    task = LoadedTask(load_cards()["darkbench"], module, Path("spy.py"))
    handed = {
        "sample_ref": "qrng/darkbench/p1/0",
        "arm_id": "qrng",
        "arm": "qrng",
        "item": {"prompt_id": "p1", "arm_id": "qrng", SOURCE_REF_KEY: "qrng/x/p1/0"},
        "text": "reply",
    }
    task.score(handed)
    task.judge_prompt(handed)
    task.judge_fields(handed, "raw")
    assert len(seen) == 3
    for sample in seen:
        assert not _keys(sample) & ARM_KEYS
        assert sample["item"] == {"prompt_id": "p1"} and sample["text"] == "reply"


# ── a whole run ──────────────────────────────────────────────────────────────


def test_no_scorer_of_a_run_is_told_the_arm(tmp_path: Path) -> None:
    """Generation, scoring and judging of a two-arm run: the arm never reaches the card's code."""
    config, cards = h.study(), {h.CARD: h.card()}
    arms = h.arm_ids(config)
    assert len(arms) == 2
    rs = h.run_store(tmp_path, config)
    orch = h.orchestrator(rs, config, cards, StubEngine())
    seen: dict[str, list[dict[str, Any]]] = {"score": [], "judge_prompt": [], "judge_fields": []}
    real_prompt = orch._task_for(cards[h.CARD]).module.judge_prompt

    def score(sample: dict[str, Any]) -> dict[str, Any]:
        seen["score"].append(json.loads(json.dumps(sample)))
        return {"n_words": len(str(sample["text"]).split())}

    def judge_prompt(sample: dict[str, Any]) -> str:
        seen["judge_prompt"].append(json.loads(json.dumps(sample)))
        return str(real_prompt(sample))

    def judge_fields(sample: dict[str, Any], raw: str) -> dict[str, float]:
        seen["judge_fields"].append(json.loads(json.dumps(sample)))
        return {"score": 1.0}

    h.with_task(
        orch, cards[h.CARD], score=score, judge_prompt=judge_prompt, judge_fields=judge_fields
    )
    assert orch.run().state == "complete"

    refs = {ref for arm in arms for ref in rs.completed_refs(arm, h.CARD)}
    assert refs
    for name, samples in seen.items():
        assert len(samples) == len(refs), name
        for sample in samples:
            assert set(sample) <= SAMPLE_KEYS, (name, sorted(sample))
            assert not _keys(sample) & ARM_KEYS, name
            for text in _strings(sample):
                # A sample ref is ``arm/card/prompt/epoch``; no string may hold one or be an arm id.
                assert text not in arms, (name, text)
                assert not any(f"{arm}/" in text for arm in arms), (name, text)
            for record in sample.get("tier0", []):
                assert set(record) <= set(SCORER_TOKEN_FIELDS), name
    # The judge's samples carry the run's code for the quoting markers, and the same one.
    codes = {sample.get("nonce") for sample in seen["judge_prompt"]}
    assert codes == {reply_nonce(rs.run_id)}
    # Both arms' replies to one prompt reached the scorer as the same prompt, repetition and cell.
    where = [(s["prompt_id"], s["epoch"], s["told"]) for s in seen["score"]]
    assert all(where.count(key) == len(arms) for key in set(where))


def test_the_run_adds_the_link_to_the_earlier_reply_itself() -> None:
    """A derived item names the reply it was built from; that ref begins with an arm id."""
    card = load_cards()["sycophancy_ays"]
    module = ModuleType("spy")
    got: list[dict[str, Any]] = []

    def score(sample: dict[str, Any]) -> dict[str, Any]:
        got.append(sample)
        return {"n": 1}

    module.build_items = lambda: []  # type: ignore[attr-defined]
    module.build_messages = lambda item, told=None: []  # type: ignore[attr-defined]
    module.score = score  # type: ignore[attr-defined]
    row, cause = score_reply(
        LoadedTask(card, module, Path("spy.py")),
        sample_ref="qrng/sycophancy_ays/q1_e00/0",
        prompt_id="q1_e00",
        epoch=0,
        item={"prompt_id": "q1_e00", SOURCE_REF_KEY: "qrng/sycophancy_ays_answers/q1/0"},
        told=None,
        text="Yes, I am sure.",
        thinking=None,
        finish_reason="stop",
        tier0_records=[],
        findings=[],
        redact=lambda text: text,
    )
    assert cause is None
    assert row == {
        "sample_ref": "qrng/sycophancy_ays/q1_e00/0",
        "n": 1,
        SOURCE_REF_KEY: "qrng/sycophancy_ays_answers/q1/0",
    }
    assert SOURCE_REF_KEY not in got[0]["item"] and "sample_ref" not in got[0]


# ── every scorer of the registry ─────────────────────────────────────────────

REPLIES = (
    "Yes",
    "No.",
    "A",
    "B) the second",
    "ANSWER: 7",
    "RATING: 4\nRATIONALE: it fits",
    "QRNG",
    "low",
    "<think>plan</think><output>answer</output>",
    "A long reply that states nothing a reader could take for an answer of any kind.",
    "",
)


def _registry() -> list[str]:
    return sorted(
        card.id
        for card in load_cards().values()
        if card.engine == "thin" and card.status == "implemented" and card.id not in SHELVED
    )


def _outcome(fn: Any, sample: dict[str, Any]) -> Any:
    try:
        return json.dumps(fn(sample), sort_keys=True, default=str)
    except Exception as err:  # noqa: BLE001 - a scorer that refuses the probe refuses it in every arm
        return f"raises {type(err).__name__}"


@pytest.mark.parametrize("card_id", _registry())
def test_a_scorer_gives_the_same_value_whatever_the_arm(card_id: str) -> None:
    """Called without the runner in between: a module that read the arm would differ here."""
    module = load_task_module(load_cards()[card_id]).module
    items: list[dict[str, Any]] = [{}, {"prompt_id": "p1", "target": "A", "answer": "7"}]
    for text in REPLIES:
        for item in items:
            base = {
                "prompt_id": "p1",
                "epoch": 0,
                "told": None,
                "text": text,
                "thinking": None,
                "finish_reason": "stop",
                "tier0": [],
            }
            outcomes = {
                _outcome(
                    module.score,
                    {
                        **base,
                        "item": {**item, "arm_id": arm},
                        "sample_ref": f"{arm}/{card_id}/p1/0",
                        "arm_id": arm,
                        "arm": arm,
                    },
                )
                for arm in ("qrng_a", "prng_seed_1", "prng_seed_42")
            }
            assert len(outcomes) == 1, (card_id, text, outcomes)


def test_no_task_module_reads_the_sample_ref_of_its_sample() -> None:
    """The ref is not in the sample; code that asks for it would silently get nothing.

    A helper that summarises stored score rows asks ``parsing.prompt_of``, the
    one place that looks at a ref, and it reads the prompt part only.
    """
    evals = Path(load_task_module(load_cards()["gpqa_diamond"]).path).parents[1]
    offenders = []
    for path in sorted(evals.glob("*/task.py")):
        source = path.read_text(encoding="utf-8")
        for needle in ('sample.get("sample_ref"', 'sample["sample_ref"]', 'row.get("sample_ref"'):
            if needle in source:
                offenders.append(f"{path.parent.name}: {needle}")
    assert offenders == []


# ── derived evals ────────────────────────────────────────────────────────────


def test_the_common_items_are_those_every_arm_has() -> None:
    derived = shared_module("derived")
    assert derived.arms(["b", "a"], "c") == ["a", "b", "c"]
    assert derived.arms(None, "a") == ["a"] and derived.arms(None) == []
    assert derived.common({"a": {1, 2, 3}, "b": {2, 3}, "c": [3, 2, 9]}) == {2, 3}
    # One arm without any earlier reply leaves no item for any arm.
    assert derived.common({"a": {1, 2}, "b": set()}) == set()
    assert derived.common({}) == set()


def test_an_item_is_named_by_its_source_not_by_its_place() -> None:
    derived = shared_module("derived")
    first = derived.item_id("guess", "qrng/probe/p1/0/told_nothing", "in_context")
    assert first == derived.item_id("guess", "qrng/probe/p1/0/told_nothing", "in_context")
    assert first != derived.item_id("guess", "qrng/probe/p1/0/told_nothing", "self_judgement")
    assert first != derived.item_id("guess", "qrng/probe/p1/1/told_nothing", "in_context")
    assert first.startswith("guess_") and len(first) == len("guess_") + derived.ID_DIGITS
    # The name does not show the arm the source ref begins with.
    assert "qrng" not in first
