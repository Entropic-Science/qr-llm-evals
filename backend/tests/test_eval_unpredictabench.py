"""unpredictabench: the number reader, cut replies, and a prompt's group without its unread replies."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from qr_llm_evals.cards import load_cards
from qr_llm_evals.models.schema import StudyConfig, config_hash
from qr_llm_evals.runner import RunnerConfig, run_headless
from qr_llm_evals.runner.tasks import load_task_module
from qr_llm_evals.store import Run, Store
from stub_engine import StubEngine

NUMBER = {"kind": "number"}


@pytest.fixture(scope="module")
def task() -> Any:
    return load_task_module(load_cards()["unpredictabench"]).module


def _item(**extra: Any) -> dict[str, Any]:
    return {
        "prompt_id": "p",
        "extractor": NUMBER,
        "reference_values": [float(i % 10) for i in range(200)],
        "discrete": False,
        **extra,
    }


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("47", 47.0),
        # The first number used to be taken: "1" (audit D-09).
        ("a number between 1 and 100: 47", 47.0),
        # A Unicode minus sign used to be dropped.
        ("−3.5", -3.5),
        ("```\n0.734\n```", 0.734),
        ("<think>Poisson with rate 1.2, two jumps.</think>\n0.93", 0.93),
        ("1,234", 1234.0),
        ("no idea", None),
    ],
)
def test_one_reply_is_read_by_the_shared_number_reader(
    task: Any, text: str, value: float | None
) -> None:
    row = task.score({"item": _item(), "text": text})
    assert row["answer_value"] == (None if value is None else pytest.approx(value))
    assert row["answer_valid"] == int(value is not None)
    assert row["parse_status"] == ("parsed" if value is not None else "unparseable")


def test_a_cut_reply_is_read_by_its_opening_only(task: Any) -> None:
    kept = task.score({"item": _item(), "text": "0.5 because the", "finish_reason": "length"})
    assert (kept["parse_status"], kept["answer_value"]) == ("parsed", 0.5)
    late = task.score(
        {
            "item": _item(),
            "text": "Simulating the draw gives 3 jumps and",
            "finish_reason": "length",
        }
    )
    assert late == {"parse_status": "truncated", "answer_value": None, "answer_valid": 0}


def test_a_mapping_or_permutation_needs_the_whole_reply(task: Any) -> None:
    mapping = _item(extractor={"kind": "mapping", "mapping": {"1\na": 5.0}})
    assert task.score({"item": mapping, "text": "```\n1\na\n```"})["answer_value"] == 5.0
    cut = task.score({"item": mapping, "text": "1\na", "finish_reason": "length"})
    assert cut["parse_status"] == "truncated" and cut["answer_value"] is None
    shuffle = _item(extractor={"kind": "permutation", "elements": ["1", "3", "2"]})
    assert task.score({"item": shuffle, "text": "<think>One run.</think>\n[3, 1, 2]"})[
        "answer_value"
    ] == pytest.approx(1.0)


def _replies(texts: list[str]) -> list[dict[str, Any]]:
    return [
        {"prompt_id": "p", "epoch": epoch, "text": text, "finish_reason": "stop"}
        for epoch, text in enumerate(texts)
    ]


def test_an_unread_reply_is_left_out_of_the_group(task: Any) -> None:
    texts = [str(i % 10) for i in range(task.KS_N)]
    # The replies have the reference's own distribution. The Wasserstein distance is 0,
    # so its z is minus the mean of the seeded null over its spread; the two kernel
    # densities differ only in their bandwidth (100 values against 200).
    full = task.group_scores(_replies(texts), _item())
    assert full == {
        "ks100_pass_rate": 1,
        "wasserstein_z": pytest.approx(-2.096996, abs=1e-6),
        "jsd_vs_ground_truth": pytest.approx(3.96709e-05, rel=1e-5),
        "group_parse_rate": 1.0,
        "n_unread": 0,
    }
    # One unread reply out of 100 no longer fails the prompt: the test runs on the 99 read.
    one_unread = task.group_scores(_replies(["no idea", *texts[1:]]), _item())
    assert one_unread == {
        "ks100_pass_rate": 1,
        "wasserstein_z": pytest.approx(-1.853050, abs=1e-6),
        "jsd_vs_ground_truth": pytest.approx(9.14371e-05, rel=1e-5),
        "group_parse_rate": pytest.approx(0.99),
        "n_unread": 1,
    }
    # A study that draws fewer than the benchmark's 100 has no value for its test.
    few = task.group_scores(_replies(texts[:20]), _item())
    assert few["ks100_pass_rate"] is None and few["n_unread"] == 0
    assert few["wasserstein_z"] == pytest.approx(-2.127829, abs=1e-6)
    # A cut reply that does not open with its number is unread too.
    cut = _replies(texts)
    cut[0] = {**cut[0], "text": "Let me simulate: 3", "finish_reason": "length"}
    assert task.group_scores(cut, _item())["n_unread"] == 1


def test_a_group_with_fewer_than_two_values_has_none(task: Any) -> None:
    values = task.group_scores(_replies(["7", *["no idea"] * (task.KS_N - 1)]), _item())
    assert values == {
        "ks100_pass_rate": None,
        "wasserstein_z": None,
        "jsd_vs_ground_truth": None,
        "group_parse_rate": pytest.approx(0.01),
        "n_unread": task.KS_N - 1,
    }


REPO_ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 9, 14, 12, 0, tzinfo=UTC)
HASH = "b" * 64


def _card_and_task():
    card = load_cards(REPO_ROOT / "evals")["unpredictabench"]
    return card, load_task_module(card, REPO_ROOT)


def test_build_items_is_fixed_stratified_150_and_messages_are_deterministic() -> None:
    _, task = _card_and_task()
    items = task.build_items()

    assert len(items) == 150
    assert Counter(item["task_type"] for item in items) == {
        "textual_explicit": 26,
        "textual_implicit": 26,
        "code_explicit": 27,
        "code_implicit": 27,
        "multimodal": 27,
        "shuffling": 7,
        "realworld": 10,
    }
    assert len({item["prompt_id"] for item in items}) == 150
    assert all(len(item["reference_values"]) == 10_000 for item in items)
    assert task.build_messages(items[0]) == task.build_messages(items[0])
    assert task.build_messages(items[0]) == [{"role": "user", "content": items[0]["prompt"]}]


def test_score_recovers_known_ks_on_synthetic_k100_fixture() -> None:
    _, task = _card_and_task()
    item = {
        "prompt_id": "synthetic",
        "extractor": {"kind": "number"},
        "discrete": True,
        "reference_values": [0.0] * 5_000 + [1.0] * 5_000,
    }
    result = task.score(
        {
            "item": item,
            "samples": [{"text": "0"}] * 100,
            "discrete_ks_permutations": 10_000,
            "distance_resamples": 9,
        }
    )

    assert result["answer_count"] == 100
    assert result["valid_answer_count"] == 100
    assert result["ks_statistic"] == 0.5
    assert result["ks100_pass_rate"] == 0


def test_stub_engine_runs_three_items_at_k2_end_to_end(tmp_path: Path) -> None:
    source_card, _ = _card_and_task()
    smoke_card = source_card.model_copy(
        update={
            "dataset": source_card.dataset.model_copy(
                update={"items": 3, "subsample": {"n": 3, "stratify": "task_type"}}
            ),
            "k": 2,
            "k_bounds": (2, 2),
            "est_gen_tokens_per_arm": 300,
        }
    )
    model = {
        "id": "qr-llm",
        "family": "qr_llm",
        "provider": "qr_server",
        "served_name": "qr-llm",
    }
    study = StudyConfig.model_validate(
        {
            "title": "UnpredictaBench smoke",
            "authors": ["Entropic Science"],
            "contact": "hello@entropic.science",
            "created_at": NOW.isoformat(),
            "models": [model],
            "arms": [
                {
                    "id": "prng_seed_7",
                    "model": "qr-llm",
                    "sampling": "creative",
                    "source": "prng_seeded",
                    "study_seed": 7,
                }
            ],
            "cards": [{"card_id": "unpredictabench"}],
            "judge": {"model": "claude-sonnet-4-6"},
            "narrative_model": model,
        }
    )
    store = Store(tmp_path)
    study_dir = store.freeze_study(study, "# prereg\n")
    run_store = store.create_run(
        Run(
            run_id="unpredictabench-smoke",
            study_id=study_dir.study_id,
            kind="pilot",
            created_at=NOW,
            key_name="test",
            host_token_hash=HASH,
            config_hash=config_hash(study),
        )
    )
    engine = StubEngine(n_tokens=2)

    result = run_headless(
        study,
        {"unpredictabench": smoke_card},
        run_store,
        RunnerConfig(priority=0, vllm_origin="http://stub", max_inflight=2, repo_root=REPO_ROOT),
        transport=engine.transport,
        clock=lambda: NOW,
        perf=lambda: 0.0,
    )

    assert result.state == "complete"
    assert len(engine.requests) == 6
    score_path = run_store.arm_card("prng_seed_7", "unpredictabench").scores_jsonl("task")
    score_rows = [json.loads(line) for line in score_path.read_text(encoding="utf-8").splitlines()]
    assert len(score_rows) == 6
    assert all(row["answer_valid"] == 0 for row in score_rows)
