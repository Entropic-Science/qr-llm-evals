"""unpredictabench: the number reader, cut replies, and a prompt's group without its unread replies."""

from __future__ import annotations

from typing import Any

import pytest

from qr_llm_evals.cards import load_cards
from qr_llm_evals.runner.tasks import load_task_module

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
