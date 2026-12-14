"""The fallback rule: a reply with more than 1% fallback tokens is set aside and generated again.

The rule itself (``cards/result_checks.fallback_verdict``), the runner against
the stub engine (whose ``fallback_tokens`` marks chosen tokens of a chosen
reply), what the store keeps of a reply that was set aside, and what the stop
rule ``entropy_degraded`` counts.
"""

from __future__ import annotations

import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import run_check_helpers as h
from qr_llm_evals.analysis import fallback_report
from qr_llm_evals.analysis.endpoints import execute, load_data
from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.runner import RunnerConfig
from qr_llm_evals.store import RunStore
from qr_llm_evals.store.exclusion import excluded_refs
from qr_llm_evals.store.frames import iter_token_rows
from qr_llm_evals.store.health import summarise
from qr_llm_evals.store.paths import SET_ASIDE_DIR
from runner_helpers import designed_study
from stub_engine import StubEngine

QUANTUM_ARM = "qrng_a"
CONTROL_ARM = "prng_uniform_1"


def _now() -> datetime:
    return datetime.now(UTC)


def _study() -> StudyConfig:
    """The smoke's shape: one quantum arm and one same-route control on seed 1."""
    return designed_study(quantum=1, seeds=(1,))


def _orchestrator(rs: RunStore, config: StudyConfig, engine: StubEngine, **kwargs: Any) -> Any:
    assert engine.token_log_dir is not None
    the_card = kwargs.pop("card", None) or h.card(judged=False, items=1, k=1)
    return h.orchestrator(
        rs,
        config,
        {h.CARD: the_card},
        engine,
        runner_config=RunnerConfig(
            vllm_origin="http://stub",
            max_inflight=4,
            repo_root=h.FIXTURES,
            token_log_dir=str(engine.token_log_dir),
            token_log_wait_s=0.0,
        ),
        tier0_source="engine_log",
        clock=_now,
        perf=time.perf_counter,
        **kwargs,
    )


def _refs(tmp_path: Path, arm_id: str) -> list[str]:
    """The sample refs the study plans for ``arm_id``, from a run of its own."""
    config = _study()
    scratch = Path(tempfile.mkdtemp(prefix="plan-", dir=tmp_path))
    rs = h.run_store(scratch / "data", config)
    orch = _orchestrator(rs, config, StubEngine(token_log_dir=scratch / "logs"))
    return sorted(job.sample_ref for job in h.planned(orch, arm_id))


def _set_aside(rs: RunStore, arm_id: str) -> list[dict[str, Any]]:
    return list(rs.iter_set_aside_rows(arm_id, h.CARD))


def _sent(engine: StubEngine) -> list[str]:
    return [str(body["request_id"]) for body in engine.requests]


# ── the rule ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("tokens", "off", "attempt", "verdict"),
    [
        (100, 0, 1, "clean"),
        (100, 1, 1, "kept"),  # exactly 1% is not more than 1%
        (700, 7, 1, "kept"),  # a share that floating point puts a hair above 0.01
        (99, 1, 1, "set_aside"),
        (100, 2, 2, "set_aside"),
        (100, 2, 3, "excluded"),
        (100, 1, 3, "kept"),
        (6, 6, 3, "excluded"),
    ],
)
def test_the_verdict_reads_the_share_and_the_number_of_the_reply(
    tokens: int, off: int, attempt: int, verdict: str
) -> None:
    tally = rc.EntropyTally(tokens=tokens, fallback=off, off_card=0)
    assert rc.fallback_verdict(tally, attempt) == verdict


def test_a_token_of_a_quantum_arm_that_names_no_card_counts_like_a_fallback() -> None:
    tally = rc.entropy_tally(
        [(False, "prng_uniform", None)] * 2 + [(False, "dragonfly-0", None)] * 98, quantum=True
    )
    assert tally is not None and tally.off_source == 2 and tally.over_share
    assert rc.fallback_verdict(tally, 1) == "set_aside"


def test_the_rule_is_one_constant_for_every_arm_and_study() -> None:
    assert rc.FALLBACK_SHARE_PERCENT == 1 and rc.FALLBACK_SHARE_MAX == 0.01
    assert rc.REPLY_ATTEMPTS == 3
    # The rule came with version 5 of the checks and holds from there on.
    assert rc.FALLBACK_RULE_FROM_VERSION == 5 <= rc.CHECKS_VERSION
    assert rc.fallback_rule_applies(5) and not rc.fallback_rule_applies(4)
    assert not rc.fallback_rule_applies(None)


# ── the runner ───────────────────────────────────────────────────────────────


def test_a_reply_over_the_share_is_set_aside_and_generated_again_on_its_arm_alone(
    tmp_path: Path,
) -> None:
    ref = _refs(tmp_path, QUANTUM_ARM)[0]
    config = _study()
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(token_log_dir=tmp_path / "logs", fallback_tokens={ref: [0]})
    run = _orchestrator(rs, config, engine).run()
    assert run.state == "complete" and run.checks_version == rc.CHECKS_VERSION

    # One request more than the plan: the second reply of the one sample. Its
    # matched set was not generated again.
    sent = _sent(engine)
    assert len(sent) == 7 and sent.count(ref) == 1 and sent.count(f"{ref}@2") == 1
    assert all(sent.count(other) == 1 for other in _refs(tmp_path, CONTROL_ARM))

    # The reply that was set aside is kept, with its token records, in files of its own.
    (aside,) = _set_aside(rs, QUANTUM_ARM)
    assert aside["sample_ref"] == ref and aside["set_aside"] is True and aside["attempt"] == 1
    assert aside["finish_reason"] in ("stop", "length") and aside["output"]
    assert aside["provenance"]["fallback_share"] == pytest.approx(1 / 6)
    assert aside["provenance"]["quantum"] is False
    files = rs.arm_card(QUANTUM_ARM, h.CARD)
    assert files.set_aside_tier0_frames.is_file()
    aside_tokens = list(iter_token_rows(files.set_aside_dir))
    assert len(aside_tokens) == 6 and aside_tokens[0]["is_fallback"] is True

    # Every reader of the sample's own files finds exactly one reply, the new one.
    rows = [row for row in rs.generations(QUANTUM_ARM, h.CARD) if row.sample_ref == ref]
    (row,) = rows
    assert row.attempt == 2 and row.set_aside is None and row.request_id == f"{ref}@2"
    assert row.provenance.quantum is True and row.provenance.fallback_share is None
    tokens = [t for t in rs.iter_tier0_rows(QUANTUM_ARM, h.CARD) if t["sample_ref"] == ref]
    assert len(tokens) == 6 and not any(t["is_fallback"] for t in tokens)
    scores = [s for s in rs.score_rows(QUANTUM_ARM, h.CARD, "task") if s["sample_ref"] == ref]
    assert len(scores) == 1
    assert ref in rs.completed_refs(QUANTUM_ARM, h.CARD)

    # Nothing was written against the sample: no taint, no flag, no exclusion.
    assert h.taint_kinds(rs) == {}
    assert not [flag for flag in h.flags(rs) if flag["sample_ref"] == ref]
    assert excluded_refs(rs.run_dir.path, rs.completed_refs(QUANTUM_ARM, h.CARD)) == set()
    # The other samples of the arm were first replies and say nothing of attempts.
    others = [r for r in rs.generations(QUANTUM_ARM, h.CARD) if r.sample_ref != ref]
    assert len(others) == 2 and all(r.attempt is None for r in others)


def test_a_reply_at_or_below_the_share_stays_and_is_never_labelled_quantum(
    tmp_path: Path,
) -> None:
    ref = _refs(tmp_path, QUANTUM_ARM)[0]
    config = _study()
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(n_tokens=100, token_log_dir=tmp_path / "logs", fallback_tokens={ref: [3]})
    orch = _orchestrator(rs, config, engine)
    # The stub card's own limit is far below a hundred tokens.
    orch.cards[h.CARD] = orch.cards[h.CARD].model_copy(update={"max_tokens": 100})
    assert orch.run().state == "complete"

    assert len(engine.requests) == 6, "nothing was generated again"
    assert _set_aside(rs, QUANTUM_ARM) == []
    (row,) = [r for r in rs.generations(QUANTUM_ARM, h.CARD) if r.sample_ref == ref]
    assert row.usage.completion_tokens == 100
    assert row.provenance.fallback_share == pytest.approx(0.01)
    assert row.provenance.engine_fallback_delta == 1
    assert row.provenance.quantum is False, "quantum means not one fallback token"
    assert row.attempt is None
    # Kept: no taint, so the primary analysis reads it.
    assert h.taint_kinds(rs) == {}
    assert excluded_refs(rs.run_dir.path, rs.completed_refs(QUANTUM_ARM, h.CARD)) == set()


def test_the_third_reply_is_the_sample_s_whatever_its_share_and_is_tainted_when_over(
    tmp_path: Path,
) -> None:
    ref = _refs(tmp_path, QUANTUM_ARM)[0]
    config = _study()
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(
        token_log_dir=tmp_path / "logs",
        fallback_tokens={ref: [0], f"{ref}@2": [1, 2], f"{ref}@3": [5]},
    )
    assert _orchestrator(rs, config, engine).run().state == "complete"

    sent = _sent(engine)
    assert [sent.count(i) for i in (ref, f"{ref}@2", f"{ref}@3")] == [1, 1, 1]
    assert f"{ref}@4" not in sent and len(sent) == 8
    assert [(a["attempt"], a["set_aside"]) for a in _set_aside(rs, QUANTUM_ARM)] == [
        (1, True),
        (2, True),
    ]
    (row,) = [r for r in rs.generations(QUANTUM_ARM, h.CARD) if r.sample_ref == ref]
    assert row.attempt == 3 and row.set_aside is None
    assert row.provenance.quantum is False
    assert row.provenance.fallback_share == pytest.approx(1 / 6)
    assert h.taint_kinds(rs, ref) == {"engine_fallback": 1}
    assert excluded_refs(rs.run_dir.path, rs.completed_refs(QUANTUM_ARM, h.CARD)) == {ref}


def test_a_control_reply_is_generated_again_with_its_registered_seed(tmp_path: Path) -> None:
    ref = _refs(tmp_path, CONTROL_ARM)[0]
    config = _study()
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(token_log_dir=tmp_path / "logs", fallback_tokens={ref: [0, 1]})
    assert _orchestrator(rs, config, engine).run().state == "complete"

    first, second = (
        next(body for body in engine.requests if body["request_id"] == request_id)
        for request_id in (ref, f"{ref}@2")
    )
    seed = first["vllm_xargs"]["qr_seed"]
    assert isinstance(seed, int) and second["vllm_xargs"]["qr_seed"] == seed
    # Nothing of the request differs but its id.
    drop = {"qr_request_id"}
    assert {k: v for k, v in first["vllm_xargs"].items() if k not in drop} == {
        k: v for k, v in second["vllm_xargs"].items() if k not in drop
    }
    (aside,) = _set_aside(rs, CONTROL_ARM)
    (row,) = [r for r in rs.generations(CONTROL_ARM, h.CARD) if r.sample_ref == ref]
    assert aside["qr_seed"] == row.qr_seed == seed
    assert row.attempt == 2 and row.provenance.envelope_hash == aside["provenance"]["envelope_hash"]
    # The stub's reply is a function of the seed: the same seed, the same reply.
    assert row.output == aside["output"]


def test_a_resume_counts_on_from_the_replies_that_were_set_aside(tmp_path: Path) -> None:
    ref = _refs(tmp_path, QUANTUM_ARM)[0]
    config = _study()
    rs = h.run_store(tmp_path / "data", config)
    # The first reply is set aside and the request for the second fails.
    engine = StubEngine(
        token_log_dir=tmp_path / "logs", fallback_tokens={ref: [0]}, fail_refs=[f"{ref}@2"]
    )
    _orchestrator(rs, config, engine).run()
    assert ref not in rs.completed_refs(QUANTUM_ARM, h.CARD)
    assert len(_set_aside(rs, QUANTUM_ARM)) == 1

    # A new orchestrator, as after a resume: the sample's next reply is its second.
    again = StubEngine(token_log_dir=tmp_path / "logs", fallback_tokens={f"{ref}@2": [0]})
    assert _orchestrator(h.reopen(rs), config, again).run().state == "complete"
    assert _sent(again) == [f"{ref}@2", f"{ref}@3"]
    assert [a["attempt"] for a in _set_aside(rs, QUANTUM_ARM)] == [1, 2]
    (row,) = [
        r
        for r in rs.generations(QUANTUM_ARM, h.CARD)
        if r.sample_ref == ref and r.finish_reason in ("stop", "length")
    ]
    assert row.attempt == 3 and row.provenance.quantum is True
    # The failed request left its taint, and the completed reply lifts it.
    assert h.taint_kinds(rs, ref) == {"stream_error": 1}
    assert excluded_refs(rs.run_dir.path, rs.completed_refs(QUANTUM_ARM, h.CARD)) == set()


def test_a_run_from_before_the_rule_keeps_the_rule_it_was_registered_with(tmp_path: Path) -> None:
    ref = _refs(tmp_path, QUANTUM_ARM)[0]
    config = _study()
    rs = h.run_store(tmp_path / "data", config)
    # Started under checks version 4 and resumed now: it has a sitting, so this is no first
    # start. Its schedule version is the current one: a run of schedule version 1 is refused
    # (test_lines.py), and the schedule is not what this test is about.
    rs.update_run(
        lambda run: run.model_copy(
            update={"state": "paused", "checks_version": 4, "schedule_version": 2}
        )
    )
    engine = StubEngine(token_log_dir=tmp_path / "logs", fallback_tokens={ref: [0]})
    orch = _orchestrator(rs, config, engine)
    assert not orch.fallback_rule
    run = orch.run()
    assert run.state == "complete" and run.checks_version == 4

    assert len(engine.requests) == 6 and _set_aside(rs, QUANTUM_ARM) == []
    (row,) = [r for r in rs.generations(QUANTUM_ARM, h.CARD) if r.sample_ref == ref]
    assert row.attempt is None and row.provenance.fallback_share is None
    assert row.provenance.engine_fallback_delta == 1
    assert h.taint_kinds(rs, ref) == {"engine_fallback": 1}


def test_a_reply_that_was_set_aside_is_stored_apart_and_only_there(tmp_path: Path) -> None:
    ref = _refs(tmp_path, QUANTUM_ARM)[0]
    config = _study()
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(token_log_dir=tmp_path / "logs", fallback_tokens={ref: [0]})
    _orchestrator(rs, config, engine).run()
    files = rs.arm_card(QUANTUM_ARM, h.CARD)
    assert files.set_aside_generations_jsonl.parent.name == "set_aside"
    assert rs.set_aside_counts(QUANTUM_ARM, h.CARD) == {ref: 1}
    assert rs.set_aside_counts(CONTROL_ARM, h.CARD) == {}

    (aside,) = _set_aside(rs, QUANTUM_ARM)
    from qr_llm_evals.store.schema import GenerationRow

    stored = GenerationRow.model_validate(aside)
    with pytest.raises(ValueError, match="append_set_aside"):
        rs.append_generation(stored)
    kept = next(r for r in rs.generations(QUANTUM_ARM, h.CARD) if r.sample_ref == ref)
    with pytest.raises(ValueError, match="only a reply that was set aside"):
        rs.append_set_aside(kept, [])


def test_a_first_reply_that_was_kept_writes_the_bytes_it_always_did(tmp_path: Path) -> None:
    config = _study()
    rs = h.run_store(tmp_path / "data", config)
    _orchestrator(rs, config, StubEngine(token_log_dir=tmp_path / "logs")).run()
    for arm in config.arms:
        for row in rs.iter_generation_rows(arm.id, h.CARD):
            assert "attempt" not in row and "set_aside" not in row
            assert "fallback_share" not in row["provenance"]
        assert not rs.arm_card(arm.id, h.CARD).set_aside_dir.exists()


# ── the stop rule counts what fell back, not what stayed ────────────────────


def _outcome(index: int, **over: Any) -> rc.GenerationOutcome:
    return rc.GenerationOutcome(
        arm_id="qrng",
        card_id="creative",
        prompt_id=f"p{index}",
        sample_ref=f"qrng/creative/p{index}/0",
        finish_reason="stop",
        **over,
    )


def test_replies_that_were_set_aside_count_for_the_share_of_the_entropy_rule() -> None:
    breaker = rc.Breaker(server_arms=["qrng"], judged_cards=[], halts=[])
    trip = None
    # 36 clean replies and 4 that were set aside, spread out: 10% of the last 40.
    for index in range(rc.SHARE_WINDOW):
        trip = breaker.feed_generation(_outcome(index, set_aside=index % 10 == 9))
        if index < rc.SHARE_WINDOW - 1:
            assert trip is None
    assert trip is not None and trip.rule == "entropy_degraded" and trip.scope_id == "qrng"
    assert trip.counts == {"tainted": 4, "of_last": 40}
    assert trip.causes == {rc.CAUSE_SET_ASIDE: 4}
    assert "set aside for their fallback tokens" in trip.sentence


def test_replies_set_aside_in_a_row_stop_the_run_like_tainted_ones() -> None:
    breaker = rc.Breaker(server_arms=["qrng"], judged_cards=[], halts=[])
    trip = None
    for index in range(rc.ENTROPY_DEGRADED_STREAK):
        trip = breaker.feed_generation(_outcome(index, set_aside=True))
    assert trip is not None and trip.rule == "entropy_degraded"
    assert trip.counts == {"in_a_row": rc.ENTROPY_DEGRADED_STREAK}


def test_a_reply_that_was_set_aside_feeds_no_other_rule() -> None:
    breaker = rc.Breaker(server_arms=[], judged_cards=[], halts=[])
    # Empty, unscored and on an arm that draws from no server: nothing to count.
    for index in range(60):
        assert (
            breaker.feed_generation(
                _outcome(index, set_aside=True, flags=frozenset({"empty_output", "score_error"}))
            )
            is None
        )


def test_the_runner_tells_the_breaker_of_every_reply_it_set_aside(tmp_path: Path) -> None:
    refs = _refs(tmp_path, QUANTUM_ARM)
    config = _study()
    rs = h.run_store(tmp_path / "data", config)
    # Every reply of the quantum arm falls back, whichever attempt it is.
    marks = {f"{ref}{suffix}": [0] for ref in refs for suffix in ("", "@2", "@3")}
    engine = StubEngine(token_log_dir=tmp_path / "logs", fallback_tokens=marks)
    orch = _orchestrator(rs, config, engine)
    fed: list[rc.GenerationOutcome] = []
    feed = orch._breaker.feed_generation

    def record(outcome: rc.GenerationOutcome) -> rc.Trip | None:
        fed.append(outcome)
        return feed(outcome)

    orch._breaker.feed_generation = record  # type: ignore[method-assign]
    assert orch.run().state == "complete"
    quantum = [o for o in fed if o.arm_id == QUANTUM_ARM]
    assert len(quantum) == 9 and sum(o.set_aside for o in quantum) == 6
    assert sum("engine_fallback" in o.taints for o in quantum) == 3


# ── a study that does not register the rule keeps the one it has ─────────────


def test_a_study_without_a_design_and_a_conditioning_block_does_not_go_by_the_rule(
    tmp_path: Path,
) -> None:
    """Its pre-registration says that any engine fallback taints the sample, and so it is."""
    config = h.study()
    assert config.design is None and config.conditioning is None
    plan_rs = h.run_store(tmp_path / "plan", config)
    plan = _orchestrator(plan_rs, config, StubEngine(token_log_dir=tmp_path / "plan-logs"))
    ref = sorted(job.sample_ref for job in h.planned(plan, "qrng"))[0]

    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(token_log_dir=tmp_path / "logs", fallback_tokens={ref: [0]})
    orch = _orchestrator(rs, config, engine)
    assert not orch.fallback_rule
    run = orch.run()
    assert run.state == "complete" and run.checks_version == rc.CHECKS_VERSION
    assert f"{ref}@2" not in _sent(engine) and _set_aside(rs, "qrng") == []
    (row,) = [r for r in rs.generations("qrng", h.CARD) if r.sample_ref == ref]
    assert row.attempt is None and row.provenance.fallback_share is None
    assert h.taint_kinds(rs, ref) == {"engine_fallback": 1}
    assert not rc.fallback_rule_applies(rc.CHECKS_VERSION, registered=False)


# ── what the analysis and the health summary report ─────────────────────────


def _reported_run(tmp_path: Path) -> tuple[RunStore, StudyConfig, dict[str, str]]:
    """A run in which the rule did each thing once, on replies of a hundred tokens.

    Quantum arm: one reply set aside and then clean, one sample excluded after
    three replies over the share, one reply kept at exactly 1%. Control arm:
    one reply set aside and then clean.
    """
    config = _study()
    the_card = h.card(judged=False, k=1).model_copy(update={"max_tokens": 100})
    plan_rs = h.run_store(tmp_path / "plan", config)
    plan = _orchestrator(
        plan_rs, config, StubEngine(token_log_dir=tmp_path / "plan-logs"), card=the_card
    )
    jobs = h.planned(plan)
    quantum = sorted(job.sample_ref for job in jobs if job.arm.id == QUANTUM_ARM)
    control = sorted(job.sample_ref for job in jobs if job.arm.id == CONTROL_ARM)
    assert len(quantum) == len(control) == 6
    named = {"again": quantum[0], "excluded": quantum[1], "kept": quantum[2], "control": control[0]}
    over = [0, 1]  # 2% of a hundred tokens
    marks = {
        named["again"]: over,
        named["excluded"]: over,
        f"{named['excluded']}@2": over,
        f"{named['excluded']}@3": over,
        named["kept"]: [3],
        named["control"]: over,
    }
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(n_tokens=100, token_log_dir=tmp_path / "logs", fallback_tokens=marks)
    assert _orchestrator(rs, config, engine, card=the_card).run().state == "complete"
    return rs, config, named


def test_the_analysis_counts_what_the_rule_did_for_each_arm_and_reply_length(
    tmp_path: Path,
) -> None:
    rs, config, named = _reported_run(tmp_path)
    table = fallback_report.build(rs.run_dir.path)
    assert table["endpoint"] == fallback_report.FALLBACK_TABLE == rc.FALLBACK_TABLE
    assert table["available"] is True
    by_arm = {row["arm_id"]: row for row in table["by_arm"]}
    assert list(by_arm) == [QUANTUM_ARM, CONTROL_ARM], "in the study's arm order"
    quantum, control = by_arm[QUANTUM_ARM], by_arm[CONTROL_ARM]
    # Six samples; one more reply for the sample generated again, two for the excluded one.
    assert {name: quantum[name] for name in fallback_report.COUNTS} == {
        "replies": 9,
        "set_aside": 3,
        "generated_again": 2,
        "excluded": 1,
        "kept_with_fallback": 1,
    }
    assert quantum["samples"] == 6 and quantum["share_set_aside"] == pytest.approx(3 / 9, abs=1e-6)
    assert quantum["largest_kept_share"] == 0.01
    assert {name: control[name] for name in fallback_report.COUNTS} == {
        "replies": 7,
        "set_aside": 1,
        "generated_again": 1,
        "excluded": 0,
        "kept_with_fallback": 0,
    }
    assert control["largest_kept_share"] is None
    assert table["n_set_aside"] == 4 and table["n_excluded"] == 1 and table["n_replies"] == 16

    # By length: every reply of this run has a hundred tokens, so one bin holds them all.
    assert table["length_bins"] == ["0-100", "101-300", "301-1000", "1001-3000", "3001+"]
    (q_bin,) = [r for r in table["by_arm_and_length"] if r["arm_id"] == QUANTUM_ARM]
    assert q_bin["length_bin"] == "0-100" and q_bin["set_aside"] == 3 and q_bin["replies"] == 9

    # The two rates, quantum arm against its control: an estimate and an interval, no p-value.
    rates = {row["rate"]: row for row in table["rates"]}
    assert set(rates) == {"set_aside", "excluded"}
    aside = rates["set_aside"]
    assert aside["quantum_arm"] == QUANTUM_ARM and aside["control_arms"] == [CONTROL_ARM]
    assert aside["unit"] == "reply" and aside["available"] is True and aside["n_prompts"] == 2
    assert aside["quantum"] == {"events": 3, "n": 9, "rate": pytest.approx(1 / 3, abs=1e-6)}
    assert aside["controls"] == {"events": 1, "n": 7, "rate": pytest.approx(1 / 7, abs=1e-6)}
    assert aside["ci_lower"] <= aside["mean_difference"] <= aside["ci_upper"]
    assert aside["ci_level"] == 0.95
    left_out = rates["excluded"]
    assert left_out["unit"] == "sample"
    assert left_out["quantum"]["events"] == 1 and left_out["quantum"]["n"] == 6
    assert left_out["controls"]["events"] == 0 and left_out["controls"]["n"] == 6
    assert not any("p_value" in row for row in table["rates"])

    # The sensitivity result leaves out the reply that was kept with a fallback
    # token. The excluded sample is out of every analysis already.
    assert fallback_report.kept_refs(rs.run_dir.path) == {named["kept"]}


def test_reply_lengths_fall_into_fixed_bins() -> None:
    assert [fallback_report.length_bin(n) for n in (0, 1, 100, 101, 300, 301, 1000, 3000)] == [
        "0-100",
        "0-100",
        "0-100",
        "101-300",
        "101-300",
        "301-1000",
        "301-1000",
        "1001-3000",
    ]
    assert fallback_report.length_bin(3001) == fallback_report.length_bin(16000) == "3001+"


def test_an_analysis_has_both_tables_only_for_a_study_that_registers_the_rule(
    tmp_path: Path,
) -> None:
    rs, config, named = _reported_run(tmp_path)
    cards = {h.CARD: h.card(judged=False, k=1)}
    plan = StatisticalPlan.from_config(config, cards)
    tables = execute(load_data(rs.run_dir.path), plan)
    assert tables[rc.FALLBACK_TABLE]["n_set_aside"] == 4
    sensitivity = tables[rc.FALLBACK_SENSITIVITY_TABLE]
    assert sensitivity["endpoint"] == fallback_report.FALLBACK_SENSITIVITY_TABLE
    assert sensitivity["n_set_aside"] == 1 and sensitivity["corrected"] is False
    # The reply that was set aside is in no table: the analysis reads one reply for a sample.
    data = load_data(rs.run_dir.path)
    refs = [row["sample_ref"] for row in data.scores[h.CARD][QUANTUM_ARM]]
    assert len(refs) == len(set(refs)) == 5 and named["excluded"] not in refs
    tokens = {record.sample_ref for record in data.tier0[h.CARD][QUANTUM_ARM]}
    assert tokens == set(refs)
    assert not any(
        r.is_fallback for r in data.tier0[h.CARD][QUANTUM_ARM] if r.sample_ref == named["again"]
    )

    # A study without a design and a conditioning block: the tables it always had.
    legacy = h.study()
    legacy_rs = h.run_store(tmp_path / "legacy", legacy)
    engine = StubEngine(token_log_dir=tmp_path / "legacy-logs")
    assert _orchestrator(legacy_rs, legacy, engine).run().state == "complete"
    legacy_tables = execute(
        load_data(legacy_rs.run_dir.path), StatisticalPlan.from_config(legacy, cards)
    )
    assert rc.FALLBACK_TABLE not in legacy_tables
    assert rc.FALLBACK_SENSITIVITY_TABLE not in legacy_tables


def test_the_health_summary_counts_replies_set_aside_and_kept(tmp_path: Path) -> None:
    rs, _, _ = _reported_run(tmp_path)
    cells = {cell.arm_id: cell for cell in summarise(rs).cells}
    quantum, control = cells[QUANTUM_ARM], cells[CONTROL_ARM]
    assert (quantum.completed, quantum.errored) == (6, 0), "one reply for a sample"
    assert (quantum.set_aside, quantum.generated_again, quantum.fallback_kept) == (3, 2, 1)
    assert quantum.max_fallback_share == pytest.approx(0.01)
    assert quantum.taints == {"engine_fallback": 1}
    assert (control.set_aside, control.generated_again, control.fallback_kept) == (1, 1, 0)
    assert control.max_fallback_share is None and control.taints == {}


def test_the_documents_name_the_tables_and_the_folder_the_code_uses() -> None:
    text = " ".join(rc.FALLBACK_RULE_TEXT)
    assert f"`{fallback_report.FALLBACK_TABLE}`" in text
    assert f"`{fallback_report.FALLBACK_SENSITIVITY_TABLE}`" in text
    assert f"`{SET_ASIDE_DIR}/`" in text and rc.FALLBACK_SET_ASIDE_DIR == SET_ASIDE_DIR
    assert f"more than {rc.FALLBACK_SHARE_PERCENT}%" in text
    assert f"at most {rc.REPLY_ATTEMPTS} completed replies" in text
