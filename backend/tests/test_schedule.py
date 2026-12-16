"""The registered order of a run's samples and its time report (spec 9.4, R59-R64, acceptance 16).

The rule (``cards/schedule.py``) against vectors recomputed from two hashes
alone; the runner against the stub engine (every arm walks the registered
order, a sample left without a reply is taken again, a derived eval in its
own phase, a supervised arm that waits for its session, a run started before
the schedule); and the time report. The two lines and their streams are in
``test_lines.py``.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import run_check_helpers as h
from qr_llm_evals.analysis import schedule_report
from qr_llm_evals.cards import schedule
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.models.schema import CardSelection, StudyConfig, config_hash
from qr_llm_evals.store import Run, RunStore, Store
from stub_engine import Reply, StubEngine, ref_of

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
            tier0_source="engine_log",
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


def test_every_arm_walks_the_registered_order_of_sets(tmp_path: Path) -> None:
    config, cards = h.study(seeded=2), {h.CARD: h.card(judged=False)}
    rs = _store(tmp_path, config)
    engine = StubEngine()
    # One stream for each line: the quantum arm in one, the two seeded arms in the other.
    orch = h.orchestrator(rs, config, cards, engine, max_inflight=2, clock=_now)
    assert orch.line_streams() == {"quantum": 1, "pseudo_random": 1}
    run = orch.run()
    assert run.state == "complete"
    assert run.schedule_version == 2 and len(run.sittings) == 1
    refs = engine.request_ids
    assert len(refs) == 36 and len(set(refs)) == 36

    # Each arm sent its samples in the schedule's order of sets, the same for all three.
    expected = _expected_sets(rs, config, [h.CARD], refs)
    assert len(expected) == 12
    for arm in config.arms:
        assert [_set_of(r) for r in refs if r.startswith(arm.id + "/")] == expected
    assert [job.sample_ref for arm in config.arms for job in orch.plan_arm(arm)] == []

    report = schedule_report.build(rs.run_dir.path)
    assert report is not None and report["available"] is True
    assert report["schema_version"] == 2
    assert report["schedule_version"] == 2 and "resumed_under" not in report
    assert report["n_split_sets"] == 0 and report["split_sets"] == []
    assert report["sittings"] == 1
    assert {(row["arm_id"], row["n_samples"]) for row in report["by_arm"]} == {
        ("qrng", 12),
        ("prng_seed_7", 12),
        ("prng_seed_8", 12),
    }
    assert all(row["last_end"] >= row["last_start"] for row in report["by_arm"])
    assert [
        (row["line"], row["arms"], row["n_samples"], row["max_in_flight"])
        for row in report["lines"]
    ] == [
        ("quantum", ["qrng"], 12, 1),
        ("pseudo_random", ["prng_seed_7", "prng_seed_8"], 24, 1),
    ]
    assert all(row["first_start"] <= row["last_end"] for row in report["lines"])
    assert [(p["arm_a"], p["arm_b"], p["n_sets"]) for p in report["pairs"]] == [
        ("prng_seed_7", "prng_seed_8", 12),
        ("prng_seed_7", "qrng", 12),
        ("prng_seed_8", "qrng", 12),
    ]
    spread = report["spread"]
    assert spread["arms"]["n_sets"] == 12
    assert 0 <= spread["arms"]["median_s"] <= spread["arms"]["p90_s"] <= spread["arms"]["max_s"]
    # The two seeded arms take each set one after the other in their line.
    assert spread["within_line"]["pseudo_random"]["n_sets"] == 12
    assert spread["within_line"]["pseudo_random"]["max_s"] <= spread["arms"]["max_s"]
    assert spread["within_line"]["quantum"] == {
        "n_sets": 0,
        "median_s": None,
        "p90_s": None,
        "max_s": None,
    }
    sources = spread["sources"]
    assert sources["available"] is True and sources["n_sets"] == 12
    assert [row["card_id"] for row in sources["by_card"]] == [h.CARD]
    assert abs(sources["mean_quantum_later_s"]) <= sources["max_s"]
    # Nothing here is a test: the table carries no p-value and no verdict.
    text = json.dumps(report)
    assert "p_value" not in text and "verdict" not in text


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


def test_a_sample_left_without_a_reply_is_taken_again_and_its_set_is_listed(
    tmp_path: Path,
) -> None:
    config, cards = h.study(seeded=2), {h.CARD: h.card(judged=False)}
    rs = _store(tmp_path, config)
    planner = h.orchestrator(rs, config, cards, StubEngine(), started=False)
    # The third sample of the second arm ends without a finish reason: no completed row.
    broken = planner.plan_arm(config.arms[1])[2].sample_ref
    first = h.orchestrator(
        rs,
        config,
        cards,
        StubEngine(script=lambda body: Reply(finish=None) if ref_of(body) == broken else None),
        max_inflight=3,
        clock=_now,
    )
    first.run()
    assert broken not in rs.completed_refs(broken.split("/")[0], h.CARD)

    engine = StubEngine()
    again = h.orchestrator(h.reopen(rs), config, cards, engine, max_inflight=3, clock=_now)
    assert [job.sample_ref for arm in config.arms for job in again.plan_arm(arm)] == [broken]
    resumed = again.run()
    assert engine.request_ids == [broken]
    assert resumed.schedule_version == 2 and len(resumed.sittings) == 2
    report = schedule_report.build(rs.run_dir.path)
    assert report is not None
    assert report["n_split_sets"] == 1
    assert report["split_sets"] == [
        {"card_id": h.CARD, "set_id": _set_of(broken).split("|", 1)[1], "sittings": [1, 2]}
    ]
    # A set whose replies are apart because the run was stopped is not in the differences.
    assert report["spread"]["arms"]["n_sets"] == 11
    assert all(pair["n_sets"] == 11 for pair in report["pairs"])


def test_a_run_started_before_the_schedule_keeps_the_order_of_its_plan(tmp_path: Path) -> None:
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


def test_a_derived_eval_begins_when_every_arm_is_through_the_evals_it_reads(
    tmp_path: Path,
) -> None:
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
    # Each arm walks the registered order of the sets it has an item for.
    for arm in config.arms:
        mine = [r for r in later if r.startswith(arm.id + "/")]
        assert [_set_of(r) for r in mine] == _expected_sets(rs, config, [derived.id], mine)
    assert len([r for r in later if r.startswith("qrng/")]) == 12
    assert len([r for r in later if r.startswith("prng_seed_7/")]) == 6


class _SessionLater:
    """Dispatch hooks that hold a supervised arm back until ``session`` is set."""

    def __init__(self) -> None:
        self.session = threading.Event()
        self.asked = 0

    def admit(self, job: Any) -> tuple[str, str | None] | None:
        if job.arm.observer_mode != "supervised":
            return "unsupervised", None
        self.asked += 1
        return ("supervised", "session1") if self.session.is_set() else None

    def finished(self, job: Any, outcome: Any) -> None:
        return None

    def stopped(self) -> None:
        return None


def test_a_supervised_arm_waits_for_its_session_and_holds_back_no_other_arm(
    tmp_path: Path,
) -> None:
    config = h.study(seeded=1)
    supervised = config.arms[0].model_copy(
        update={"id": "qrng_supervised", "observer_mode": "supervised"}
    )
    config = config.model_copy(update={"arms": [*config.arms, supervised]})
    rs = _store(tmp_path, config)
    engine = StubEngine()
    hooks = _SessionLater()
    orch = h.orchestrator(
        rs,
        config,
        {h.CARD: h.card(judged=False)},
        engine,
        max_inflight=3,
        clock=_now,
        dispatch_hooks=hooks,
    )
    result: list[Run] = []
    thread = threading.Thread(target=lambda: result.append(orch.run()), daemon=True)
    thread.start()
    deadline = time.monotonic() + 60
    # The two unsupervised arms go through their lines while the third waits.
    while len(engine.requests) < 24 or hooks.asked == 0:
        assert time.monotonic() < deadline, "the unsupervised arms did not go on"
        time.sleep(0.01)
    # The supervised arm was asked and refused: its admission is what holds it back.
    assert len(engine.requests) == 24
    assert not [r for r in engine.request_ids if r.startswith("qrng_supervised/")]
    assert thread.is_alive(), "the run waits for the session, it is not over"
    hooks.session.set()
    thread.join(timeout=60)
    assert result and result[0].state == "complete"
    mine = [r for r in engine.request_ids if r.startswith("qrng_supervised/")]
    assert len(mine) == 12
    assert [_set_of(r) for r in mine] == _expected_sets(rs, config, [h.CARD], mine)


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
    assert (
        "The arms of this study are not interleaved in time. A run has two lines of samples."
        in golden
    )
    for gone in ("wave", "card of its own", "started together"):
        assert gone not in golden, gone


# ── the time report on times that are known ─────────────────────────────────

T0 = datetime(2026, 12, 13, 9, 0, tzinfo=UTC)


def _retimed(tmp_path: Path, sittings: list[datetime]) -> Path:
    """A complete run of one quantum arm and two controls whose stored times are rewritten.

    In the order of the set ids, set ``i`` starts at ``10 i`` seconds on the
    quantum arm, two seconds later on the first control and four seconds
    later on the second, and every reply lasts five seconds.
    """
    config = h.study(seeded=2)
    rs = _store(tmp_path, config)
    orch = h.orchestrator(rs, config, {h.CARD: h.card(judged=False)}, StubEngine(), max_inflight=3)
    assert orch.run().state == "complete"
    offsets = {"qrng": 0, "prng_seed_7": 2, "prng_seed_8": 4}
    for arm_id, offset in offsets.items():
        path = rs.arm_card(arm_id, h.CARD).generations_jsonl
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        ids = sorted(schedule.set_id(r["prompt_id"], r["epoch"], r["told_condition"]) for r in rows)
        for row in rows:
            index = ids.index(
                schedule.set_id(row["prompt_id"], row["epoch"], row["told_condition"])
            )
            start = T0 + timedelta(seconds=10 * index + offset)
            row["timing"]["started"] = start.isoformat()
            row["timing"]["finished"] = (start + timedelta(seconds=5)).isoformat()
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n"
        )
    rs.write_run(rs.read_run().model_copy(update={"sittings": sittings}))
    return rs.run_dir.path


def test_the_time_report_gives_the_spread_over_the_arms_and_between_the_sources(
    tmp_path: Path,
) -> None:
    report = schedule_report.build(_retimed(tmp_path, [T0 - timedelta(seconds=1)]))
    assert report is not None and report["sittings"] == 1
    assert report["by_arm"][0] == {
        "arm_id": "prng_seed_7",
        "card_id": h.CARD,
        "n_samples": 12,
        "first_start": (T0 + timedelta(seconds=2)).isoformat(),
        "median_start": (T0 + timedelta(seconds=57)).isoformat(),
        "last_start": (T0 + timedelta(seconds=112)).isoformat(),
        "last_end": (T0 + timedelta(seconds=117)).isoformat(),
    }
    # The quantum arm's replies follow one another; those of the two controls overlap.
    assert report["lines"] == [
        {
            "line": "quantum",
            "arms": ["qrng"],
            "n_samples": 12,
            "first_start": T0.isoformat(),
            "last_end": (T0 + timedelta(seconds=115)).isoformat(),
            "max_in_flight": 1,
        },
        {
            "line": "pseudo_random",
            "arms": ["prng_seed_7", "prng_seed_8"],
            "n_samples": 24,
            "first_start": (T0 + timedelta(seconds=2)).isoformat(),
            "last_end": (T0 + timedelta(seconds=119)).isoformat(),
            "max_in_flight": 2,
        },
    ]
    assert [
        (p["arm_a"], p["arm_b"], p["mean_start_difference_s"], p["largest_start_difference_s"])
        for p in report["pairs"]
    ] == [
        ("prng_seed_7", "prng_seed_8", 2.0, 2.0),
        ("prng_seed_7", "qrng", 2.0, 2.0),
        ("prng_seed_8", "qrng", 4.0, 4.0),
    ]
    assert report["spread"]["arms"] == {"n_sets": 12, "median_s": 4.0, "p90_s": 4.0, "max_s": 4.0}
    # The two controls of a set start two seconds apart; a line of one arm has no spread.
    assert report["spread"]["within_line"] == {
        "available": True,
        "quantum": {"n_sets": 0, "median_s": None, "p90_s": None, "max_s": None},
        "pseudo_random": {"n_sets": 12, "median_s": 2.0, "p90_s": 2.0, "max_s": 2.0},
    }
    # The quantum arm starts three seconds before the mean of the two controls.
    row = {
        "n_sets": 12,
        "median_s": 3.0,
        "p90_s": 3.0,
        "max_s": 3.0,
        "mean_quantum_later_s": -3.0,
    }
    assert report["spread"]["sources"] == {
        "available": True,
        **row,
        "by_card": [{"card_id": h.CARD, **row}],
    }
    # The last start of a set (4 s) is before the first end (5 s): all three were in flight.
    assert report["overlap"] == {
        "n_sets": 12,
        "all_arms": 12,
        "share_all_arms": 1.0,
        "any_two": 12,
        "share_any_two": 1.0,
    }
    assert report["n_split_sets"] == 0


def test_the_time_report_counts_the_sets_generated_in_two_sittings_and_leaves_them_out(
    tmp_path: Path,
) -> None:
    # The second sitting begins between the quantum reply of set 5 and its two controls.
    second = T0 + timedelta(seconds=51)
    report = schedule_report.build(_retimed(tmp_path, [T0 - timedelta(seconds=1), second]))
    assert report is not None and report["sittings"] == 2
    assert report["n_split_sets"] == 1 and len(report["split_sets"]) == 1
    assert report["split_sets"][0]["sittings"] == [1, 2]
    assert report["spread"]["arms"]["n_sets"] == 11
    assert report["spread"]["sources"]["n_sets"] == 11
    assert all(pair["n_sets"] == 11 for pair in report["pairs"])
    # Whether replies overlapped is a fact of every set, split or not.
    assert report["overlap"]["n_sets"] == 12


def test_replies_that_do_not_overlap_are_counted_as_such(tmp_path: Path) -> None:
    run_dir = _retimed(tmp_path, [T0 - timedelta(seconds=1)])
    # The second control falls a minute behind: no set has all three in flight any more,
    path = run_dir / "arms" / "prng_seed_8" / "cards" / h.CARD / "generations.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        for field in ("started", "finished"):
            moved = datetime.fromisoformat(row["timing"][field]) + timedelta(seconds=60)
            row["timing"][field] = moved.isoformat()
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
    report = schedule_report.build(run_dir)
    assert report is not None
    # but the quantum arm and the first control still overlap in every set.
    assert report["overlap"]["all_arms"] == 0 and report["overlap"]["any_two"] == 12
    assert report["spread"]["arms"]["max_s"] == 64.0
    # The controls' mean start is now 33 s after the quantum arm's.
    assert report["spread"]["sources"]["mean_quantum_later_s"] == -33.0


def test_a_run_without_a_frozen_study_reports_no_source_spread(tmp_path: Path) -> None:
    run_dir = _retimed(tmp_path, [T0 - timedelta(seconds=1)])
    (run_dir.parent.parent / "study.json").unlink()
    report = schedule_report.build(run_dir)
    assert report is not None
    assert report["spread"]["sources"] == {
        "available": False,
        "reason": "the frozen study could not be read",
    }
    assert report["spread"]["arms"]["n_sets"] == 12
