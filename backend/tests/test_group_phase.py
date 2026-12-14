"""The group phase: values over the replies of a prompt, a cluster of prompts or an arm.

Driven against the stub engine and stub judge in a ``tmp_path`` data root. The
task module of the stub eval gets its group functions in memory, so the phase
computes in the test's own process; one test sends a real eval's group to a
worker process.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import pytest

from qr_llm_evals.analysis.endpoints import AnalysisData, _per_arm_block, load_data
from qr_llm_evals.cards import load_cards
from qr_llm_evals.cards.loader import REPO_ROOT
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.file_lock import FileLock
from qr_llm_evals.models.schema import CardSelection, StudyConfig
from qr_llm_evals.runner import group_phase
from qr_llm_evals.runner.group_phase import (
    BOOTSTRAP_RESAMPLES,
    ERROR_FIELD,
    GROUP_CHECKPOINTS_FILE,
    GROUP_SCORER,
    GROUP_SUMMARY_FILE,
    INCOMPLETE_FIELD,
    CardPlan,
    GroupPhase,
    compute_group,
)
from qr_llm_evals.runner.orchestrator import Orchestrator
from qr_llm_evals.runner.tasks import load_task_module
from qr_llm_evals.store.schema import Taint
from runner_helpers import ARMS, NOW, _orchestrator, _run_store
from stub_engine import StubEngine

CARD = "stub_free"
TOLDS = 3
EPOCHS = 2
PROMPTS = 2


@pytest.fixture(autouse=True)
def _stub_module_without_group_functions() -> Any:
    """A task module is loaded once per process; take off what a test put on it."""
    yield
    for name, module in list(sys.modules.items()):
        if name.endswith(CARD):
            for function in ("group_scores", "group_key", "arm_scores", "ARM_BOOTSTRAP"):
                if hasattr(module, function):
                    delattr(module, function)


def _words(replies: Sequence[Mapping[str, Any]], item: Mapping[str, Any]) -> dict[str, Any]:
    """A group value that needs every reply: the spread of the word counts."""
    counts = [reply["n_words"] for reply in replies]
    return {"word_spread": max(counts) - min(counts), "group_size": len(replies)}


def _run(tmp_path: Path, **functions: Any) -> Orchestrator:
    orch = _orchestrator(_run_store(tmp_path), StubEngine())
    module = orch._task_for(orch.cards[CARD]).module
    for name in ("group_scores", "group_key", "arm_scores", "ARM_BOOTSTRAP"):
        if hasattr(module, name):
            delattr(module, name)
    for name, value in functions.items():
        setattr(module, name, value)
    orch.run_generation()
    return orch


def _group_rows(orch: Orchestrator, arm: str) -> list[dict[str, Any]]:
    return orch.store.score_rows(arm, CARD, GROUP_SCORER)


def _data(orch: Orchestrator) -> AnalysisData:
    return load_data(orch.store.run_dir.path)


def test_a_group_value_is_stored_once_and_reaches_the_analysis(tmp_path: Path) -> None:
    orch = _run(tmp_path, group_scores=_words)
    totals = orch.run_groups()
    groups = len(ARMS) * PROMPTS * TOLDS
    assert totals == {
        "computed": groups,
        "skipped": 0,
        "incomplete": 0,
        "failed": 0,
        "summaries": 0,
    }
    for arm in ARMS:
        rows = _group_rows(orch, arm)
        assert len(rows) == PROMPTS * TOLDS
        # The row rides on the first repetition of its prompt, and holds the k replies' value.
        assert all(row["sample_ref"].split("/")[3] == "0" for row in rows)
        assert all(row["group_size"] == EPOCHS for row in rows)
    # The analysis joins it to that reply's own values: one value per group, pairable by ref.
    data = _data(orch)
    for arm in ARMS:
        merged = data.scores[CARD][arm]
        with_value = [row for row in merged if row.get("word_spread") is not None]
        assert len(merged) == PROMPTS * EPOCHS * TOLDS and len(with_value) == PROMPTS * TOLDS
        assert all("n_words" in row for row in with_value)

    # A second pass computes nothing and writes nothing.
    before = {arm: _group_rows(orch, arm) for arm in ARMS}
    again = orch.run_groups()
    assert again["computed"] == 0 and again["skipped"] == groups
    assert {arm: _group_rows(orch, arm) for arm in ARMS} == before


def test_a_run_computes_its_groups_before_it_completes(tmp_path: Path) -> None:
    orch = _orchestrator(_run_store(tmp_path), StubEngine())
    orch._task_for(orch.cards[CARD]).module.group_scores = _words
    try:
        assert orch.run().state == "complete"
        assert len(_group_rows(orch, ARMS[0])) == PROMPTS * TOLDS
    finally:
        del orch._task_for(orch.cards[CARD]).module.group_scores


def test_a_group_that_misses_a_reply_has_no_value_until_the_reply_exists(tmp_path: Path) -> None:
    orch = _run(tmp_path, group_scores=_words)
    arm = ARMS[0]
    left_out = f"{arm}/{CARD}/p1/1/told_qrng"
    orch.store.append_taint(Taint(sample_ref=left_out, kind="engine_fallback", at=NOW))
    totals = orch.run_groups()
    assert totals["incomplete"] == 1 and totals["computed"] == len(ARMS) * PROMPTS * TOLDS - 1
    carrier = f"{arm}/{CARD}/p1/0/told_qrng"
    row = next(row for row in _group_rows(orch, arm) if row["sample_ref"] == carrier)
    assert row == {"sample_ref": carrier, INCOMPLETE_FIELD: "1 of 2 replies"}
    merged = next(r for r in _data(orch).scores[CARD][arm] if r["sample_ref"] == carrier)
    assert "word_spread" not in merged
    # The same pass again does not repeat the row.
    orch.run_groups()
    assert sum(r["sample_ref"] == carrier for r in _group_rows(orch, arm)) == 1


def test_an_incomplete_group_is_computed_when_a_later_pass_finds_it_complete(
    tmp_path: Path,
) -> None:
    orch = _run(tmp_path, group_scores=_words)
    card = orch.cards[CARD]
    task = orch._task_for(card)
    items = task.build_items()[:PROMPTS]
    phase = GroupPhase(orch.store)
    # A plan that expects a third repetition finds two of three replies.
    wide = CardPlan(ARMS[0], card, task, items, EPOCHS + 1, ("told_qrng",))
    assert phase.group_card(wide)["incomplete"] == PROMPTS
    exact = CardPlan(ARMS[0], card, task, items, EPOCHS, ("told_qrng",))
    assert phase.group_card(exact)["computed"] == PROMPTS
    merged = [r for r in _data(orch).scores[CARD][ARMS[0]] if r.get("word_spread") is not None]
    assert len(merged) == PROMPTS and all(r.get(INCOMPLETE_FIELD) is None for r in merged)
    # Computed groups are final.
    assert phase.group_card(exact) == {
        "computed": 0,
        "skipped": PROMPTS,
        "incomplete": 0,
        "failed": 0,
    }


def test_a_failing_group_function_leaves_a_row_and_is_not_tried_again(tmp_path: Path) -> None:
    def broken(replies: Sequence[Mapping[str, Any]], item: Mapping[str, Any]) -> dict[str, Any]:
        if item["prompt_id"] == "p1":
            raise ValueError("sk-ant-test must not be stored")
        return {"word_spread": float("inf") if replies[0]["told"] == "told_prng" else 1.0}

    orch = _run(tmp_path, group_scores=broken)
    totals = orch.run_groups()
    # p1 raises in every told cell; p2 gives an infinity in one of the three.
    assert totals["failed"] == len(ARMS) * (TOLDS + 1)
    rows = _group_rows(orch, ARMS[0])
    errors = sorted(row[ERROR_FIELD] for row in rows if ERROR_FIELD in row)
    assert errors[0] == "NonFiniteScore: word_spread"
    assert all("sk-ant-test" not in text for text in errors)
    assert all(text.startswith("ValueError: ") for text in errors[1:])
    # The replies and their own values are untouched, and the failure is final.
    merged = _data(orch).scores[CARD][ARMS[0]]
    assert all("n_words" in row and "error" not in row for row in merged)
    orch._task_for(orch.cards[CARD]).module.group_scores = _words
    assert orch.run_groups()["computed"] == 0


def test_group_key_puts_several_prompts_into_one_group(tmp_path: Path) -> None:
    orch = _run(tmp_path, group_scores=_words, group_key=lambda item: "all")
    totals = orch.run_groups()
    assert totals["computed"] == len(ARMS) * TOLDS
    rows = _group_rows(orch, ARMS[0])
    assert {row["group_size"] for row in rows} == {PROMPTS * EPOCHS}
    assert {row["sample_ref"].split("/")[2] for row in rows} == {"p1"}


def _mean_words(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {"mean_words": sum(row["n_words"] for row in rows) / len(rows), "label": "x"}


def test_a_per_arm_value_is_stored_with_its_interval_and_reaches_the_table(tmp_path: Path) -> None:
    orch = _run(tmp_path, arm_scores=_mean_words, ARM_BOOTSTRAP=True)
    assert orch.run_groups()["summaries"] == len(ARMS)
    path = orch.store.arm_card(ARMS[0], CARD).path / GROUP_SUMMARY_FILE
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert summary["n_replies"] == PROMPTS * EPOCHS * TOLDS and summary["n_prompts"] == PROMPTS
    assert set(summary["values"]) == {"mean_words"}  # a label is not a value
    low, high = summary["intervals"]["mean_words"]
    assert low <= summary["values"]["mean_words"] <= high
    assert summary["interval"]["resamples"] == BOOTSTRAP_RESAMPLES

    # Written once: the same replies give no second file.
    stamp = path.stat().st_mtime_ns
    assert orch.run_groups()["summaries"] == 0 and path.stat().st_mtime_ns == stamp
    # A reply left out later is a different set of replies, and the file follows it.
    orch.store.append_taint(
        Taint(sample_ref=f"{ARMS[0]}/{CARD}/p1/0/told_qrng", kind="engine_fallback", at=NOW)
    )
    assert orch.run_groups()["summaries"] == 1
    assert json.loads(path.read_text(encoding="utf-8"))["n_replies"] == summary["n_replies"] - 1

    # The analysis reports it per arm, without a test between arms.
    raw = json.loads((REPO_ROOT / "packages/contracts/fixtures/study1.json").read_text("utf-8"))
    plan = StatisticalPlan.from_config(StudyConfig.model_validate(raw), load_cards())
    data = _data(orch)
    endpoint = plan.endpoints[0].model_copy(update={"card_id": CARD, "endpoint": "mean_words"})
    contrast = plan.contrasts[0].model_copy(update={"a": [ARMS[0]], "b": [ARMS[1]]})
    block = _per_arm_block(data, endpoint, plan.model_copy(update={"contrasts": [contrast]}))
    assert block is not None and block["kind"] == "per_arm" and set(block["arms"]) == set(ARMS)
    assert block["arms"][ARMS[1]]["ci_lower"] is not None
    # No stored value, no block: a table without a group phase is as it was.
    other = endpoint.model_copy(update={"endpoint": "n_words"})
    assert _per_arm_block(data, other, plan.model_copy(update={"contrasts": [contrast]})) is None


def test_an_arm_without_a_reply_gets_no_summary_file(tmp_path: Path) -> None:
    """The canary run was paused before two evals had started, and each of their arms got a
    ``group_summary.json`` that said zero replies and no values."""
    orch = _orchestrator(_run_store(tmp_path), StubEngine())
    module = orch._task_for(orch.cards[CARD]).module
    module.arm_scores = _mean_words
    try:
        assert orch.run_groups()["summaries"] == 0
        assert not list(orch.store.run_dir.path.rglob(GROUP_SUMMARY_FILE))
        # Once the replies exist the file is written, as before.
        orch.run_generation()
        assert orch.run_groups()["summaries"] == len(ARMS)
        assert len(list(orch.store.run_dir.path.rglob(GROUP_SUMMARY_FILE))) == len(ARMS)
    finally:
        del module.arm_scores


def test_without_the_flag_a_per_arm_value_has_no_interval(tmp_path: Path) -> None:
    orch = _run(tmp_path, arm_scores=_mean_words)
    orch.run_groups()
    path = orch.store.arm_card(ARMS[0], CARD).path / GROUP_SUMMARY_FILE
    assert "intervals" not in json.loads(path.read_text(encoding="utf-8"))


def test_a_real_eval_computes_its_group_in_a_worker_process() -> None:
    card = load_cards()["introspection_scales"]
    task = load_task_module(card)
    item = task.build_items()[0]
    replies = [
        {"sample_ref": f"a/{card.id}/{item['prompt_id']}/{e}", "rating": r}
        for e, r in enumerate((2, 4, 9))
    ]
    here = compute_group(card.id, str(task.path), None, replies, item)
    assert here == {"values": {"item_mean": 5.0, "item_variance": pytest.approx(13.0)}}
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        there = pool.submit(compute_group, card.id, str(task.path), None, replies, item).result()
    assert there == here
    # An exception in the worker comes back as a named error, not as a dead pool.
    bad = compute_group(card.id, str(task.path), None, [{"rating": "x"}], item)
    assert bad == {"values": {"item_mean": None, "item_variance": None}}
    assert compute_group("no_such_card", "x", None, [], {})["error"] == "KeyError"


def test_a_group_whose_model_is_missing_stays_open_and_is_computed_later(tmp_path: Path) -> None:
    class MetricsUnavailable(RuntimeError):
        pass

    def no_model(replies: Sequence[Mapping[str, Any]], item: Mapping[str, Any]) -> dict[str, Any]:
        raise MetricsUnavailable("install qr-llm-evals[metrics]")

    orch = _run(tmp_path, group_scores=no_model)
    groups = len(ARMS) * PROMPTS * TOLDS
    totals = orch.run_groups()
    assert totals["incomplete"] == groups and totals["computed"] == 0 and totals["failed"] == 0
    rows = _group_rows(orch, ARMS[0])
    assert {row[INCOMPLETE_FIELD] for row in rows} == {"unavailable: MetricsUnavailable"}
    assert not (orch.store.run_dir.path / GROUP_CHECKPOINTS_FILE).exists()
    # The same state again writes nothing; with the model there, the groups are computed.
    orch.run_groups()
    assert len(_group_rows(orch, ARMS[0])) == len(rows)
    orch._task_for(orch.cards[CARD]).module.group_scores = _words
    assert orch.run_groups()["computed"] == groups


def test_the_run_names_the_checkpoints_its_group_values_came_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qr_llm_evals.assets.catalogue import load_catalogue
    from qr_llm_evals.runner import group_phase

    real = load_catalogue()
    model = real.models[0].model_copy(update={"cards": (CARD,)})
    monkeypatch.setattr(
        group_phase, "load_catalogue", lambda: real.model_copy(update={"models": (model,)})
    )
    orch = _run(tmp_path, group_scores=_words)
    orch.run_groups()
    stored = json.loads((orch.store.run_dir.path / GROUP_CHECKPOINTS_FILE).read_text("utf-8"))
    assert stored == {CARD: [{"id": model.id, "repo": model.repo, "revision": model.revision}]}


def test_the_operator_command_computes_the_open_groups_of_a_complete_run(tmp_path: Path) -> None:
    from qr_llm_evals.runner import groups
    from qr_llm_evals.store import Store

    orch = _orchestrator(_run_store(tmp_path), StubEngine())
    store = Store(tmp_path)
    run_id = orch.store.run_id
    # A run that is still to start or still going is refused, and so is one that does not exist.
    code, line = groups.run_groups(store, run_id)
    assert code == groups.EXIT_REFUSED
    assert line.endswith(
        "is created; only a run at rest is taken (complete, paused, needs_keys, aborted)"
    )
    for going in ("running", "analysing"):
        orch.store.write_run(orch.store.read_run().model_copy(update={"state": going}))
        assert groups.run_groups(store, run_id)[0] == groups.EXIT_REFUSED
    # A paused or aborted run is taken: a partial analysis reads the groups that are complete.
    for at_rest in ("paused", "needs_keys", "aborted"):
        orch.store.write_run(orch.store.read_run().model_copy(update={"state": at_rest}))
        assert groups.run_groups(store, run_id)[0] == groups.EXIT_OK
    orch.store.write_run(orch.store.read_run().model_copy(update={"state": "created"}))
    assert groups.run_groups(store, "nope")[0] == groups.EXIT_REFUSED
    assert groups.main([]) == groups.EXIT_REFUSED

    assert orch.run().state == "complete"
    # The stub eval of the test registry has no group function: nothing to do, and it says so.
    cards = orch.cards
    task = orch._task_for(cards[CARD])
    plans = group_phase.card_plans(orch.store, orch.study, cards, task_for=lambda card: task)
    assert plans == []
    task.module.group_scores = _words
    plans = group_phase.card_plans(orch.store, orch.study, cards, task_for=lambda card: task)
    assert [(plan.arm_id, plan.k, len(plan.items), len(plan.tolds)) for plan in plans] == [
        (arm, EPOCHS, PROMPTS, TOLDS) for arm in ARMS
    ]
    # The service's analysis holds the run's group lock: the command is refused, writes nothing.
    held = FileLock(orch.store.run_dir.path / group_phase.GROUPS_LOCK, owner="the service")
    assert held.acquire("the group phase") is None
    try:
        with pytest.raises(group_phase.GroupsBusy, match="being computed by the group phase of"):
            GroupPhase(orch.store).run(plans)
        assert not any(orch.store.run_dir.path.rglob("group.jsonl"))
    finally:
        held.release()
    assert GroupPhase(orch.store).run(plans)["computed"] == len(ARMS) * PROMPTS * TOLDS


def test_an_eval_whose_items_cannot_be_built_does_not_cost_the_others_their_groups(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """One eval's dataset file is missing on this machine: the other evals are still planned."""
    orch = _orchestrator(_run_store(tmp_path), StubEngine())
    assert orch.run().state == "complete"
    base = orch.cards[CARD]
    broken = base.model_copy(update={"id": "stub_broken"})
    cards = {CARD: base, broken.id: broken}
    study = orch.study.model_copy(
        update={"cards": [CardSelection(card_id=broken.id), CardSelection(card_id=CARD)]}
    )
    task = orch._task_for(base)
    task.module.group_scores = _words

    def task_for(card: Any) -> Any:
        if card.id == broken.id:
            raise FileNotFoundError("/srv/assets/stub_broken/prompts.jsonl")
        return task

    with caplog.at_level("WARNING", logger=group_phase.__name__):
        plans = group_phase.card_plans(orch.store, study, cards, task_for=task_for)
    assert {plan.card.id for plan in plans} == {CARD} and len(plans) == len(ARMS)
    (record,) = [r for r in caplog.records if getattr(r, "event", "") == "group.plan_failed"]
    assert record.card_id == broken.id
    # The log names the class of the fault and never a path of the machine.
    assert "FileNotFoundError" in record.getMessage() and "/srv/" not in record.getMessage()


def test_the_groups_that_miss_a_reply_are_noted_in_one_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial analysis of a large study finds thousands of open groups: a file sync for
    each of them took minutes, and nothing was computed in that time."""
    orch = _orchestrator(_run_store(tmp_path), StubEngine())
    cards = orch.cards
    task = orch._task_for(cards[CARD])
    task.module.group_scores = _words
    # Nothing was generated: every group of every arm misses all its replies.
    plans = group_phase.card_plans(orch.store, orch.study, cards, task_for=lambda card: task)
    writes: list[int] = []
    real = group_phase.append_jsonl

    def counting(path: Path, rows: Any) -> int:
        writes.append(len(rows) if isinstance(rows, list) else 1)
        return real(path, rows)

    monkeypatch.setattr(group_phase, "append_jsonl", counting)
    counts = GroupPhase(orch.store).run(plans)
    per_arm = PROMPTS * TOLDS
    assert counts["incomplete"] == len(ARMS) * per_arm and counts["computed"] == 0
    assert writes == [per_arm] * len(ARMS), "one write for each arm's eval"
    rows = [row for arm in ARMS for row in _group_rows(orch, arm)]
    assert len(rows) == len(ARMS) * per_arm
    assert {row[group_phase.INCOMPLETE_FIELD] for row in rows} == {f"0 of {EPOCHS} replies"}
    # A second pass finds the same reasons stored and writes nothing.
    writes.clear()
    assert GroupPhase(orch.store).run(plans)["incomplete"] == len(ARMS) * per_arm
    assert writes == []
