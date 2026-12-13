"""The interleaved schedule of matched sets (spec 9.4, R59-R64, acceptance 16).

The rule (``cards/schedule.py``) against vectors recomputed from two hashes
alone; the set runner against the stub engine (order, overlap, a pause
before a set, a resumed half-done set, a derived eval in its own phase, a run
started before the schedule); and the time report.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import run_check_helpers as h
from qr_llm_evals.analysis import schedule_report
from qr_llm_evals.cards import schedule
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.models.schema import CardSelection, StudyConfig, config_hash
from qr_llm_evals.runner import RunControl
from qr_llm_evals.store import Run, RunStore, Store
from stub_engine import Reply, StubEngine

A, B = "a" * 64, "b" * 64
#: sha256("qr-evals-schedule/1:" + "a"*64 + ":" + "b"*64)
KEY_AB = "c3216391f1f6a64cee380ea414a58e85ad74de97402049b9124e029201f9e5c6"
#: A plan hash the frozen pre-registration states; the runner must read this one.
REGISTERED_PLAN_HASH = "d" * 64


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now() -> datetime:
    return datetime.now(UTC)


# ── the rule ────────────────────────────────────────────────────────────────


def test_the_schedule_key_and_orders_are_fixed_vectors() -> None:
    key = schedule.schedule_key(A, B)
    assert key == KEY_AB == _sha("qr-evals-schedule/1:" + A + ":" + B)
    sets = ["p1/0", "p1/1", "p2/0", "p2/1", "p3/0/told_qrng"]
    assert schedule.order_sets(key, "stub_free", sets) == [
        "p2/1",
        "p1/0",
        "p2/0",
        "p1/1",
        "p3/0/told_qrng",
    ]
    arms = ["qrng", "prng_uniform_1", "prng_uniform_7", "prng_uniform_42"]
    assert schedule.order_arms(key, "stub_free", "p1/0", arms) == [
        "prng_uniform_7",
        "prng_uniform_1",
        "prng_uniform_42",
        "qrng",
    ]


def test_the_orders_are_recomputed_from_the_two_hashes_alone() -> None:
    """Anyone with the registered hashes and hashlib gets the same order."""
    key = _sha(f"qr-evals-schedule/1:{A}:{B}")
    sets = [
        schedule.set_id(f"p{i}", e, t)
        for i in range(4)
        for e in range(3)
        for t in (None, "told_prng")
    ]
    expected = sorted(sets, key=lambda s: _sha(f"{key}:card_x:{s}"))
    assert schedule.order_sets(schedule.schedule_key(A, B), "card_x", sets) == expected
    arms = [f"arm_{i}" for i in range(6)]
    for sid in sets[:5]:
        assert schedule.order_arms(key, "card_x", sid, arms) == sorted(
            arms, key=lambda a: _sha(f"{key}:card_x:{sid}:{a}")
        )
    # The key moves with either hash, and the eval is part of every position.
    assert schedule.schedule_key(B, A) != key
    assert schedule.order_sets(key, "card_y", sets) != expected


def test_set_ids_and_bad_hashes() -> None:
    assert schedule.set_id("p1", 0) == "p1/0"
    assert schedule.set_id("p1", 2, "told_qrng") == "p1/2/told_qrng"
    with pytest.raises(ValueError, match="config_hash"):
        schedule.schedule_key("A" * 64, B)
    with pytest.raises(ValueError, match="plan_hash"):
        schedule.schedule_key(A, "b" * 63)
    assert schedule.registered_plan_hash(f"x\n- **plan_hash:** {B}\n") == B
    assert schedule.registered_plan_hash("no hash here") is None


# ── the runner ──────────────────────────────────────────────────────────────


def _store(root: Path, config: StudyConfig) -> RunStore:
    """A run whose frozen pre-registration states ``REGISTERED_PLAN_HASH``."""
    store = Store(root)
    study_dir = store.freeze_study(config, f"# prereg\n\n- **plan_hash:** {REGISTERED_PLAN_HASH}\n")
    return store.create_run(
        Run(
            run_id="run1",
            study_id=study_dir.study_id,
            kind="pilot",
            created_at=h.NOW,
            key_name="test",
            host_token_hash=h.H,
            config_hash=config_hash(config),
        )
    )


def _set_of(ref: str) -> str:
    """``arm/card/prompt/epoch[/told]`` → ``card|prompt/epoch[/told]``."""
    _, card, rest = ref.split("/", 2)
    return f"{card}|{rest}"


def _expected_sets(
    rs: RunStore, config: StudyConfig, card_ids: list[str], refs: list[str]
) -> list[str]:
    """The set order of ``refs``, recomputed from the registered files."""
    run = rs.read_run()
    plan_hash = schedule.registered_plan_hash(rs.study_dir.prereg_md.read_text(encoding="utf-8"))
    assert plan_hash == REGISTERED_PLAN_HASH
    key = schedule.schedule_key(run.config_hash, plan_hash)
    out: list[str] = []
    for card_id in card_ids:
        ids = {_set_of(r).split("|", 1)[1] for r in refs if _set_of(r).startswith(card_id + "|")}
        out += [f"{card_id}|{sid}" for sid in schedule.order_sets(key, card_id, ids)]
    return out


def _collapse(refs: list[str]) -> list[str]:
    out: list[str] = []
    for ref in refs:
        if not out or out[-1] != _set_of(ref):
            out.append(_set_of(ref))
    return out


def test_sets_run_in_the_registered_order_and_their_arms_overlap(tmp_path: Path) -> None:
    config, cards = h.study(seeded=2), {h.CARD: h.card(judged=False)}
    rs = _store(tmp_path, config)
    engine = StubEngine(chunk_delay_s=0.02)
    # As many requests in flight as arms: one set at a time, all its arms together.
    orch = h.orchestrator(rs, config, cards, engine, max_inflight=3, clock=_now)
    run = orch.run()
    assert run.state == "complete"
    assert run.schedule_version == 1 and len(run.sittings) == 1
    refs = engine.request_ids
    assert len(refs) == 36 and len(set(refs)) == 36

    # Each set's three requests went out together, and the sets in the schedule's order.
    for start in range(0, 36, 3):
        assert len({_set_of(r) for r in refs[start : start + 3]}) == 1
    assert _collapse(refs) == _expected_sets(rs, config, [h.CARD], refs)
    # The runner plans the arms of a set in the schedule's arm order.
    key = orch.schedule_key()
    assert orch.schedule_order() == [], "nothing is pending after a complete run"
    fresh = h.orchestrator(_store(tmp_path / "fresh", config), config, cards, StubEngine())
    for jobs in [fresh.schedule_order()[i : i + 3] for i in range(0, 36, 3)]:
        sid = schedule.set_id(jobs[0].ctx.prompt_id, jobs[0].epoch, jobs[0].told)
        assert [j.arm.id for j in jobs] == schedule.order_arms(
            key, h.CARD, sid, [a.id for a in config.arms]
        )

    report = schedule_report.build(rs.run_dir.path)
    assert report is not None and report["available"] is True
    assert report["overlap"] == {"n_sets": 12, "overlapped": 12, "share": 1.0}
    assert report["split_sets"] == [] and report["sittings"] == 1
    assert {(row["arm_id"], row["n_samples"]) for row in report["by_arm"]} == {
        ("qrng", 12),
        ("prng_seed_7", 12),
        ("prng_seed_8", 12),
    }
    assert [(p["arm_a"], p["arm_b"], p["n_sets"]) for p in report["pairs"]] == [
        ("prng_seed_7", "prng_seed_8", 12),
        ("prng_seed_7", "qrng", 12),
        ("prng_seed_8", "qrng", 12),
    ]
    for pair in report["pairs"]:
        # Started together: far less apart than one sample takes (6 tokens x 20 ms).
        assert 0 <= pair["mean_start_difference_s"] <= pair["largest_start_difference_s"] < 0.1


def test_the_plan_hash_comes_from_the_frozen_pre_registration(tmp_path: Path) -> None:
    config, cards = h.study(), {h.CARD: h.card(judged=False)}
    registered = h.orchestrator(_store(tmp_path / "a", config), config, cards, StubEngine())
    assert registered.schedule_key() == schedule.schedule_key(
        config_hash(config), REGISTERED_PLAN_HASH
    )
    # A document that states no plan hash (a test's stand-in renderer): planned from the config.
    planned = h.orchestrator(h.run_store(tmp_path / "b", config), config, cards, StubEngine())
    assert planned.schedule_key() == schedule.schedule_key(
        config_hash(config), StatisticalPlan.from_config(config, cards).plan_hash
    )


def test_a_pause_is_tested_before_a_set_and_a_started_set_finishes(tmp_path: Path) -> None:
    config, cards = h.study(seeded=2), {h.CARD: h.card(judged=False)}
    rs = _store(tmp_path, config)
    control = RunControl()
    engine = StubEngine(chunk_delay_s=0.01)

    def pause_on_the_first(body: dict[str, Any]) -> None:
        if len(engine.requests) == 1:
            control.pause()

    engine.on_request = pause_on_the_first
    orch = h.orchestrator(rs, config, cards, engine, control=control, max_inflight=3)
    result: list[Run] = []
    thread = threading.Thread(target=lambda: result.append(orch.run()), daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while rs.read_run().state != "paused":
        assert time.monotonic() < deadline, "the run never announced the pause"
        time.sleep(0.01)
    time.sleep(0.3)
    first = engine.request_ids
    assert len(first) == 3, "the set in flight finished; no new set was started"
    assert len({_set_of(r) for r in first}) == 1
    assert all(r in rs.completed_refs(r.split("/")[0], h.CARD) for r in first)
    control.resume()
    thread.join(timeout=30)
    assert result and result[0].state == "complete"
    assert len(engine.request_ids) == 36
    # A return from the pause begins a new sitting.
    assert len(rs.read_run().sittings) == 2


def test_a_resumed_run_dispatches_the_missing_arms_of_a_half_done_set(tmp_path: Path) -> None:
    config, cards = h.study(seeded=2), {h.CARD: h.card(judged=False)}
    rs = _store(tmp_path, config)
    planner = h.orchestrator(rs, config, cards, StubEngine(), started=False)
    order = planner.schedule_order()
    # The second arm of the third set ends without a finish reason: no completed row.
    broken = order[7].sample_ref
    first = h.orchestrator(
        rs,
        config,
        cards,
        StubEngine(
            script=lambda body: Reply(finish=None) if body["request_id"] == broken else None
        ),
        max_inflight=3,
        clock=_now,
    )
    first.run()
    assert broken not in rs.completed_refs(broken.split("/")[0], h.CARD)

    engine = StubEngine()
    again = h.orchestrator(h.reopen(rs), config, cards, engine, max_inflight=3, clock=_now)
    assert [job.sample_ref for job in again.schedule_order()] == [broken]
    resumed = again.run()
    assert engine.request_ids == [broken]
    assert resumed.schedule_version == 1 and len(resumed.sittings) == 2
    report = schedule_report.build(rs.run_dir.path)
    assert report is not None
    assert report["split_sets"] == [
        {"card_id": h.CARD, "set_id": _set_of(broken).split("|", 1)[1], "sittings": [1, 2]}
    ]


def test_a_run_started_before_the_schedule_keeps_the_per_arm_loops(tmp_path: Path) -> None:
    config, cards = h.study(seeded=1), {h.CARD: h.card(judged=False)}
    rs = h.per_arm_order(_store(tmp_path, config))
    engine = StubEngine()
    orch = h.orchestrator(rs, config, cards, engine, max_inflight=1)
    plans = {arm.id: [job.sample_ref for job in orch.plan_arm(arm)] for arm in config.arms}
    run = orch.run()
    assert run.state == "complete"
    assert run.schedule_version is None and run.sittings == []
    for arm in config.arms:
        assert [r for r in engine.request_ids if r.startswith(arm.id + "/")] == plans[arm.id]
    on_disk = rs.run_dir.run_json.read_text(encoding="utf-8")
    assert "schedule_version" not in on_disk and "sittings" not in on_disk
    assert schedule_report.build(rs.run_dir.path) is None


def test_a_derived_eval_is_interleaved_in_its_own_phase(tmp_path: Path) -> None:
    base = h.card(judged=False)
    derived = base.model_copy(
        update={
            "id": "stub_derived",
            "dataset": base.dataset.model_copy(update={"source": "derived:stub_free replies"}),
        }
    )
    assert derived.dataset.scheme == "derived"
    config = h.study(seeded=2)
    config = config.model_copy(
        update={"cards": [CardSelection(card_id=h.CARD), CardSelection(card_id=derived.id)]}
    )
    cards = {h.CARD: base, derived.id: derived}
    rs = _store(tmp_path, config)
    engine = StubEngine()
    orch = h.orchestrator(rs, config, cards, engine, max_inflight=3)

    def build_items(arm_id: str, run_store: RunStore, **_: Any) -> list[dict[str, Any]]:
        # Built from the stored replies of the base eval: they must exist already.
        assert run_store.completed_refs(arm_id, h.CARD)
        prompts = ["d1", "d2"] if arm_id == "qrng" else ["d1"]
        return [{"prompt_id": p, "prompt": f"Which arm wrote {p}?"} for p in prompts]

    h.with_task(orch, derived, build_items=build_items)
    assert orch.run().state == "complete"
    refs = engine.request_ids
    split = max(i for i, r in enumerate(refs) if r.split("/")[1] == h.CARD) + 1
    assert all(r.split("/")[1] == h.CARD for r in refs[:split])
    later = refs[split:]
    assert later and all(r.split("/")[1] == derived.id for r in later)
    assert _collapse(later) == _expected_sets(rs, config, [derived.id], later)
    # A set of the derived eval holds the arms that have its item.
    by_set: dict[str, set[str]] = {}
    for r in later:
        by_set.setdefault(_set_of(r), set()).add(r.split("/")[0])
    assert [len(a) for s, a in by_set.items() if "|d2/" in s] == [1] * 6
    assert all(len(a) == 3 for s, a in by_set.items() if "|d1/" in s)


def test_matched_sets_never_span_two_observer_modes(tmp_path: Path) -> None:
    config = h.study(seeded=1)
    supervised = config.arms[0].model_copy(
        update={"id": "qrng_supervised", "observer_mode": "supervised"}
    )
    config = config.model_copy(update={"arms": [*config.arms, supervised]})
    lanes = h.orchestrator(
        _store(tmp_path, config),
        config,
        {h.CARD: h.card(judged=False)},
        StubEngine(),
        started=False,
    ).lanes(config.arms)
    assert [[a.id for a in lane] for lane in lanes] == [
        ["qrng", "prng_seed_7"],
        ["qrng_supervised"],
    ]


def test_the_designed_pre_registration_states_the_key_of_its_own_hashes() -> None:
    golden = (Path(__file__).parent / "fixtures" / "prereg" / "golden_designed.md").read_text(
        encoding="utf-8"
    )
    config = re.search(r"^- \*\*config_hash:\*\* ([0-9a-f]{64})$", golden, re.MULTILINE)
    plan = schedule.registered_plan_hash(golden)
    assert config is not None and plan is not None
    key = schedule.schedule_key(config.group(1), plan)
    assert f"for this study it is `{key}`" in golden
    assert "Evals that run through Inspect are dispatched by Inspect" in golden
    assert "are not interleaved" in golden


# ── the waves of a matched set (decision: a late start is balanced over the sources) ──


def test_three_and_three_are_sent_as_two_and_two_then_one_and_one() -> None:
    order = ["c1", "q1", "c2", "q2", "q3", "c3"]
    quantum = {"q1", "q2", "q3"}
    assert schedule.waves(order, quantum) == [["c1", "q1", "c2", "q2"], ["q3", "c3"]]
    assert schedule.late_arms(order, quantum) == {"q3", "c3"}


def test_a_set_the_cards_serve_at_once_is_one_wave() -> None:
    assert schedule.waves(["q1", "c1", "q2"], {"q1", "q2"}) == [["q1", "c1", "q2"]]
    assert schedule.waves(["c1", "c2"], set()) == [["c1", "c2"]]
    assert schedule.waves([], set()) == []
    assert schedule.late_arms(["q1", "c1"], {"q1"}) == frozenset()


def test_no_wave_holds_more_quantum_arms_than_there_are_cards() -> None:
    for q in range(1, 8):
        for c in range(0, 8):
            order = [f"q{i}" for i in range(q)] + [f"c{i}" for i in range(c)]
            quantum = {a for a in order if a.startswith("q")}
            split = schedule.waves(order, quantum)
            assert sorted(a for wave in split for a in wave) == sorted(order)
            assert all(
                sum(a in quantum for a in wave) <= schedule.CARD_STREAMS for wave in split
            )
            # The share of the other arms sent after each wave follows the quantum arms'.
            sent_q = sent_c = 0
            for wave in split:
                sent_q += sum(a in quantum for a in wave)
                sent_c += sum(a not in quantum for a in wave)
                assert abs(sent_c - c * sent_q / q) <= 0.5


def test_the_late_wave_follows_the_registered_order_and_is_balanced_over_sets() -> None:
    key = schedule.schedule_key("a" * 64, "b" * 64)
    arms = ["q1", "q2", "q3", "c1", "c7", "c42"]
    quantum = {"q1", "q2", "q3"}
    late = {arm: 0 for arm in arms}
    n_sets = 3000
    for index in range(n_sets):
        order = schedule.order_arms(key, "eval", f"p{index}/0", arms)
        found = schedule.late_arms(order, quantum)
        assert len(found & quantum) == 1 and len(found - quantum) == 1
        for arm in found:
            late[arm] += 1
    # One arm in three of each source is late in a set: about a third of the sets each.
    assert all(abs(count / n_sets - 1 / 3) < 0.04 for count in late.values())


def test_too_few_other_arms_are_split_as_evenly_as_whole_arms_allow() -> None:
    assert schedule.waves(["q1", "c1", "q2", "q3"], {"q1", "q2", "q3"}) == [
        ["q1", "c1", "q2"],
        ["q3"],
    ]
    assert schedule.waves(["q1", "c1", "q2", "c2", "q3"], {"q1", "q2", "q3"}) == [
        ["q1", "c1", "q2"],
        ["c2", "q3"],
    ]
