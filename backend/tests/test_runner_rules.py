"""What the runner refuses, taints and repairs.

* A sample's fallback taint comes from its own token records, not from the
  engine's count of fallbacks, which is one number for the whole engine.
* A quantum arm's token records must each name a card of the entropy server.
* A run is not started against a stored readiness report that found an arm
  unavailable, or, for a study that registers its entropy, without the
  engine's token log.
* A completed reply that a crash left without its score is finished when the
  run is resumed.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import run_check_helpers as h
from qr_llm_evals.api.registry import LiveRun
from qr_llm_evals.api.usage import UsageRecorder
from qr_llm_evals.cards import arm_roles
from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.keys.secrets import SecretBag
from qr_llm_evals.runner import EntropyStatus, RunControlError, RunnerConfig, StartRefused
from qr_llm_evals.runner.repair import LOST_RECORDS, PARTIAL_RECORDS
from qr_llm_evals.runner.scoring import TASK_SCORER
from qr_llm_evals.store import RunStore
from qr_llm_evals.store.frames import append_frame
from qr_llm_evals.store.schema import ArmReadiness, EntropyHealth, ReadinessReport
from runner_helpers import designed_study
from stub_engine import Reply, StubEngine

QRNG, SEEDED = "qrng", "prng_seed_7"


class RisingCount:
    """The engine's entropy check on an engine whose count of fallbacks rises all the time.

    Somebody else's replies fall back: another arm's, or those of a person who
    chats. The count is one number for the whole engine, so it rises between
    the two looks around every sample, whoever the sample belongs to.
    """

    def __init__(self) -> None:
        self.looks = 0

    def probe(self) -> EntropyStatus:
        self.looks += 1
        return EntropyStatus(
            rpc_ok=True,
            currently_degraded=False,
            fallback_count=self.looks,
            source_type="quantum_grpc",
        )


def _generations(rs: RunStore, arm_id: str) -> dict[str, Any]:
    return {row.sample_ref: row for row in rs.generations(arm_id, h.CARD)}


# ── the fallback taint: the sample's own tokens ──────────────────────────────


def test_a_fallback_of_somebody_else_does_not_taint_a_sample_that_has_its_token_records(
    tmp_path: Path,
) -> None:
    engine, log_dir = StubEngine(), tmp_path / "token-log"
    h.engine_writes_logs(engine, log_dir)  # every token of every sample: no fallback
    config, cards = h.study(), {h.CARD: h.card(judged=False)}
    rs = h.run_store(tmp_path / "data", config)
    count = RisingCount()
    orch = h.orchestrator(
        rs,
        config,
        cards,
        engine,
        runner_config=h.log_config(log_dir),
        tier0_source="engine_log",
        entropy_probe=count,
    )
    run = orch.run()

    assert count.looks == 48, "the count rose around every one of the 24 samples"
    # Before, each of them was tainted for it and the run stopped after ten.
    assert run.state == "complete" and run.halts == []
    assert rs.taints() == []
    quantum = _generations(rs, QRNG)
    assert len(quantum) == 12
    assert all(row.provenance.quantum for row in quantum.values())
    assert all(row.provenance.engine_fallback_delta == 0 for row in quantum.values())
    assert all(
        row.provenance.engine_fallback_delta == 0 for row in _generations(rs, SEEDED).values()
    )


def test_without_token_records_the_engines_count_still_taints(tmp_path: Path) -> None:
    """Records from the API's log-probabilities say nothing about the source of a token."""
    config, cards = h.study(), {h.CARD: h.card(judged=False)}
    rs = h.run_store(tmp_path, config)
    run = h.orchestrator(rs, config, cards, StubEngine(), entropy_probe=RisingCount()).run()

    taints = rs.taints()
    assert taints and {taint.kind for taint in taints} == {"engine_fallback"}
    assert all("fallback_count rose by 1" in taint.detail for taint in taints)
    assert all(not row.provenance.quantum for row in _generations(rs, QRNG).values())
    # Ten tainted samples in a row on the quantum arm stop the run, as before.
    (halt,) = run.halts
    assert run.state == "paused"
    assert (halt.rule, halt.scope_id) == ("entropy_degraded", QRNG)


# ── a quantum arm's tokens name a card ───────────────────────────────────────


def test_the_names_the_catalogue_holds_for_no_card_are_the_servers_controls() -> None:
    assert rc.NOT_A_CARD == arm_roles.SAME_ROUTE_CONTROLS
    assert rc.served_by_card("dragonfly-1", None)
    assert not rc.served_by_card("prng_uniform", None)
    assert not rc.served_by_card("dragonfly-0", "seed")
    assert not rc.served_by_card(None, None)


def test_the_tally_counts_a_samples_tokens_by_where_they_came_from() -> None:
    card, control = ("dragonfly-0", None), ("prng_uniform", "seed")
    rows = [(False, *card), (True, None, None), (False, *control), (False, None, None)]
    tally = rc.entropy_tally(rows, quantum=True)
    assert tally == rc.EntropyTally(tokens=4, fallback=1, off_card=2)
    assert tally.off_source == 3
    assert "1 of 4 token records say the engine drew from its fallback source" in tally.detail
    assert "2 of 4 token records of this quantum arm name no card" in tally.detail
    # A control arm is not asked for a card.
    assert rc.entropy_tally(rows, quantum=False) == rc.EntropyTally(4, 1, 0)
    assert rc.entropy_tally([(False, *card)] * 3, quantum=True) == rc.EntropyTally(3, 0, 0)
    assert rc.entropy_tally([(False, *card)] * 3, quantum=True).detail == ""
    # No row carries the engine's mark: the records say nothing about the source.
    assert rc.entropy_tally([(None, None, None)] * 3, quantum=True) is None
    assert rc.entropy_tally([], quantum=True) is None


@pytest.mark.parametrize(
    ("device", "keying"),
    [
        ("prng_uniform", "seed"),  # the quantum lane's key is bound to a pseudo-random source
        ("dragonfly-0", "seed"),  # a card is named, and the bytes were keyed
        (None, None),  # the engine does not say what served the draw
    ],
)
def test_a_quantum_sample_whose_tokens_name_no_card_is_tainted_and_never_labelled_quantum(
    tmp_path: Path, device: str | None, keying: str | None
) -> None:
    engine, log_dir = StubEngine(), tmp_path / "token-log"

    def rows_for(ref: str) -> list[dict[str, Any]]:
        if not ref.startswith(QRNG + "/"):
            return [h.log_row(i, entropy_device=None) for i in range(engine.n_tokens)]
        return [h.log_row(i, entropy_device=device, keying=keying) for i in range(engine.n_tokens)]

    h.engine_writes_logs(engine, log_dir, rows_for)
    config, cards = h.study(), {h.CARD: h.card(judged=False)}
    rs = h.run_store(tmp_path / "data", config)
    orch = h.orchestrator(
        rs, config, cards, engine, runner_config=h.log_config(log_dir), tier0_source="engine_log"
    )
    run = orch.run()

    # The engine never reported a fallback: before this, every one of these was labelled quantum.
    assert engine.fallback_count == 0
    quantum = _generations(rs, QRNG)
    assert quantum and all(not row.provenance.quantum for row in quantum.values())
    assert all(row.provenance.engine_fallback_delta == 6 for row in quantum.values())
    taints = rs.taints()
    assert {taint.kind for taint in taints} == {"engine_fallback"}
    assert {taint.sample_ref for taint in taints} == set(quantum)
    assert all("6 of 6 token records of this quantum arm name no card" in t.detail for t in taints)
    # The seeded arm draws inside the engine and is asked for no card.
    assert h.taint_kinds(rs, None) == {"engine_fallback": len(quantum)}
    # A lane that is bound wrongly stops the run after ten replies; it is not found at the end.
    (halt,) = run.halts
    assert run.state == "paused" and len(quantum) == rc.ENTROPY_DEGRADED_STREAK
    assert (halt.rule, halt.scope_id) == ("entropy_degraded", QRNG)
    assert halt.causes == {"engine_fallback": rc.ENTROPY_DEGRADED_STREAK}


# ── what the runner refuses to start ─────────────────────────────────────────


def _report(**arms: ArmReadiness) -> ReadinessReport:
    return ReadinessReport(
        at=h.NOW,
        entropy=EntropyHealth(rpc_ok=True, currently_degraded=False, fallback_count=0),
        arms=arms,
        equivalence_ok=True,
        determinism_tier="none",
        tier0_source="engine_log",
        epsilon_supported=False,
    )


def test_a_run_is_not_started_when_its_readiness_report_found_an_arm_unavailable(
    tmp_path: Path,
) -> None:
    config, cards = h.study(), {h.CARD: h.card(judged=False)}
    rs = h.run_store(tmp_path, config)
    report = _report(
        qrng=ArmReadiness(available=False, reason="quantum_card: the arm's bytes are not a card's"),
        prng_seed_7=ArmReadiness(available=True),
    )
    rs.write_run(rs.read_run().model_copy(update={"readiness": report}))
    engine = StubEngine()
    orch = h.orchestrator(rs, config, cards, engine)
    (reason,) = orch.start_refusals()
    assert reason == (
        "The readiness check of this run found arm qrng unavailable: "
        "quantum_card: the arm's bytes are not a card's."
    )
    with pytest.raises(StartRefused, match="found arm qrng unavailable"):
        orch.run()
    assert rs.read_run().state == "created" and engine.requests == []

    # An arm the frozen study itself marks unavailable is not run, so nothing is refused for it.
    frozen = config.model_copy(
        update={
            "arms": [
                arm.model_copy(update={"availability": "unavailable"}) if arm.id == QRNG else arm
                for arm in config.arms
            ]
        }
    )
    assert h.orchestrator(h.reopen(rs), frozen, cards, engine).start_refusals() == []


def test_a_study_that_registers_its_entropy_is_not_started_without_the_engines_token_log(
    tmp_path: Path,
) -> None:
    config, cards = designed_study(quantum=1, seeds=(1,)), {h.CARD: h.card(judged=False)}
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(token_log_dir=tmp_path / "logs")
    runner = h.log_config(tmp_path / "logs", max_inflight=2)
    orch = h.orchestrator(rs, config, cards, engine, runner_config=runner)
    (reason,) = orch.start_refusals()
    assert "qrng_a, prng_uniform_1 draw from the entropy server" in reason
    assert "tier0_source is not engine_log" in reason
    with pytest.raises(StartRefused):
        orch.run()
    assert engine.requests == []

    # The runner reads it from the run's record, where the launch stores the report.
    rs.write_run(rs.read_run().model_copy(update={"tier0_source": "engine_log"}))
    again = h.orchestrator(h.reopen(rs), config, cards, engine, runner_config=runner)
    assert again.start_refusals() == []
    assert again.run().state == "complete"

    # A study without the block is started as it always was.
    legacy = h.study()
    assert (
        h.orchestrator(
            h.run_store(tmp_path / "legacy", legacy), legacy, cards, engine
        ).start_refusals()
        == []
    )


# ── a completed reply a crash left half stored ───────────────────────────────


def _crashed_run(tmp_path: Path) -> tuple[Any, Any, RunStore, Path, str]:
    """A complete run with token logs whose every reply was cut at the limit (one flag each)."""
    engine, log_dir = StubEngine(script=lambda body: Reply(finish="length")), tmp_path / "token-log"
    h.engine_writes_logs(engine, log_dir)
    config, cards = h.study(), {h.CARD: h.card(judged=False)}
    rs = h.run_store(tmp_path / "data", config)
    orch = h.orchestrator(
        rs, config, cards, engine, runner_config=h.log_config(log_dir), tier0_source="engine_log"
    )
    assert orch.run().state == "complete"
    assert h.flag_kinds(rs) == {"truncated": 24}
    # The sample that was stored last on the quantum arm is the one the crash cut.
    last = json.loads(_score_lines(rs)[-1])["sample_ref"]
    return config, cards, rs, log_dir, last


def _score_lines(rs: RunStore) -> list[str]:
    path = rs.arm_card(QRNG, h.CARD).scores_jsonl(TASK_SCORER)
    return path.read_text(encoding="utf-8").splitlines(keepends=True)


def _drop_score(rs: RunStore, ref: str) -> str:
    path = rs.arm_card(QRNG, h.CARD).scores_jsonl(TASK_SCORER)
    lines = _score_lines(rs)
    assert json.loads(lines[-1])["sample_ref"] == ref
    path.write_text("".join(lines[:-1]), encoding="utf-8", newline="\n")
    return lines[-1]


def _drop_flags(rs: RunStore, ref: str) -> None:
    path = rs.run_dir.flags_jsonl
    kept = [
        line
        for line in path.read_text(encoding="utf-8").splitlines(keepends=True)
        if json.loads(line)["sample_ref"] != ref
    ]
    path.write_text("".join(kept), encoding="utf-8", newline="\n")


def _resume(tmp_path: Path, config: Any, cards: Any, rs: RunStore, log_dir: Path) -> StubEngine:
    rs.write_run(rs.read_run().model_copy(update={"state": "paused"}))
    engine = StubEngine()
    h.engine_writes_logs(engine, log_dir)
    orch = h.orchestrator(
        h.reopen(rs),
        config,
        cards,
        engine,
        runner_config=h.log_config(log_dir),
        tier0_source="engine_log",
    )
    assert orch.run().state == "complete"
    return engine


@pytest.mark.parametrize("flags_stored", [True, False])
def test_a_completed_reply_without_its_score_is_scored_when_the_run_is_resumed(
    tmp_path: Path, flags_stored: bool
) -> None:
    config, cards, rs, log_dir, last = _crashed_run(tmp_path)
    lost = _drop_score(rs, last)
    if not flags_stored:
        _drop_flags(rs, last)  # the process died before the flags, not between them and the score
    assert last in rs.completed_refs(QRNG, h.CARD)

    engine = _resume(tmp_path, config, cards, rs, log_dir)

    # Nothing was generated again: the reply is the stored one.
    assert engine.requests == []
    assert _score_lines(rs)[-1] == lost
    assert len(_score_lines(rs)) == 12
    # The checks looked at it once: its flag is there, and is there once.
    assert [f["kind"] for f in h.flags(rs) if f["sample_ref"] == last] == ["truncated"]
    assert h.flag_kinds(rs) == {"truncated": 24}
    assert rs.taints() == []

    # A second resume finds nothing to finish.
    _resume(tmp_path, config, cards, rs, log_dir)
    assert len(_score_lines(rs)) == 12 and h.flag_kinds(rs) == {"truncated": 24}


def _token_rows(rs: RunStore) -> dict[str, list[dict[str, Any]]]:
    """The stored token rows of the quantum arm, by sample, in stored order."""
    by_sample: dict[str, list[dict[str, Any]]] = {}
    for row in rs.iter_tier0_rows(QRNG, h.CARD):
        by_sample.setdefault(row["sample_ref"], []).append(row)
    return by_sample


@pytest.mark.parametrize("lost", ["never_written", "write_cut"])
def test_a_reply_whose_token_records_were_not_stored_is_flagged_not_rebuilt(
    tmp_path: Path, lost: str
) -> None:
    """The records of a reply are one frame, so a crash leaves all of them or none.

    A frame that was never written and a frame whose write was cut are the
    same to the repair: the reply has no token records. It is flagged and
    stays in the analysis, and no other reply loses a record.
    """
    config, cards, rs, log_dir, last = _crashed_run(tmp_path)
    _drop_score(rs, last)
    _drop_flags(rs, last)
    frames = rs.arm_card(QRNG, h.CARD).tier0_frames
    before = _token_rows(rs)
    assert list(before)[-1] == last and len(before[last]) == 6
    if lost == "write_cut":
        whole = frames.read_bytes()
        frames.write_bytes(whole[: len(whole) - 40])
    else:
        frames.unlink()
        for ref, rows in before.items():
            if ref != last:
                append_frame(frames, rows)

    engine = _resume(tmp_path, config, cards, rs, log_dir)

    assert engine.requests == []
    assert json.loads(_score_lines(rs)[-1])["sample_ref"] == last
    found = {f["kind"]: f["detail"] for f in h.flags(rs) if f["sample_ref"] == last}
    assert found == {"truncated": found["truncated"], "tier0_missing": LOST_RECORDS}
    # The engine's log holds no raw log-probability, so nothing was made up for the sample,
    # and the records of every other reply are read as they were.
    after = _token_rows(rs)
    assert last not in after and after == {ref: rows for ref, rows in before.items() if ref != last}
    assert rs.taints() == []


def test_a_reply_whose_plain_token_records_were_cut_is_tainted_and_scored(tmp_path: Path) -> None:
    """A run made before the frames: a plain file can end in the middle of a reply's rows."""
    config, cards, rs, log_dir, last = _crashed_run(tmp_path)
    _drop_score(rs, last)
    _drop_flags(rs, last)
    files = rs.arm_card(QRNG, h.CARD)
    plain = "".join(json.dumps(row) + "\n" for rows in _token_rows(rs).values() for row in rows)
    files.tier0_frames.unlink()
    # The write of the last record was cut.
    files.tier0_jsonl.write_text(plain[: len(plain) - 40], encoding="utf-8", newline="\n")

    engine = _resume(tmp_path, config, cards, rs, log_dir)

    assert engine.requests == []
    assert json.loads(_score_lines(rs)[-1])["sample_ref"] == last
    (taint,) = rs.taints()
    assert (taint.sample_ref, taint.kind, taint.detail) == (last, "stateless_row", PARTIAL_RECORDS)
    # A resume after that does not taint it a second time.
    _resume(tmp_path, config, cards, rs, log_dir)
    assert len(rs.taints()) == 1


# ── the registry asks the runner before it starts a thread ───────────────────


def test_the_registry_answers_the_runners_refusal_and_starts_no_thread(tmp_path: Path) -> None:
    """A limit that leaves the quantum line no stream is answered to the host, before a thread."""
    config, cards = designed_study(), {h.CARD: h.card(judged=False)}
    rs = h.run_store(tmp_path / "data", config)
    engine = StubEngine(token_log_dir=tmp_path / "logs")
    live = LiveRun(rs, SecretBag({"anthropic": h.JUDGE_KEY}), queue_size=2000)

    def factory(store: RunStore, secrets: Any, control: Any, sink: Any, limit: int = 1) -> Any:
        return h.orchestrator(
            store,
            config,
            cards,
            engine,
            control=control,
            sink=sink,
            started=False,
            runner_config=RunnerConfig(
                priority=0,
                vllm_origin="http://stub",
                max_inflight=limit,
                repo_root=h.FIXTURES,
                token_log_dir=str(tmp_path / "logs"),
                token_log_wait_s=0.0,
            ),
            tier0_source="engine_log",
        )

    with pytest.raises(RunControlError, match="the run was not started: .*no stream for them"):
        live._launch(factory)
    assert not live.thread_alive and not live.control.started
    assert rs.read_run().state == "created" and engine.requests == []

    # With one stream for each line, the same call starts the run.
    live._launch(lambda *args: factory(*args, limit=2))
    live.join(120)
    assert rs.read_run().state == "complete"


def test_a_run_is_not_at_rest_while_a_reply_is_on_its_way(tmp_path: Path) -> None:
    """The readiness check before a resume draws from the cards: it waits for a reply being built."""
    config = h.study()
    live = LiveRun(h.run_store(tmp_path, config), SecretBag(), queue_size=10)
    assert live.at_rest
    release = threading.Event()
    live._thread = threading.Thread(target=release.wait, daemon=True)
    live._thread.start()
    try:
        assert live.at_rest, "a thread that has nothing under way is at rest"
        with live.control.starting():
            # No stream is open, and a reply is on its way all the same.
            assert live.control.in_flight_count == 0 and not live.at_rest
            with pytest.raises(RunControlError, match="still being generated"):
                live.check_at_rest()
        assert live.at_rest
    finally:
        release.set()
        live._thread.join(10)


def test_a_pause_after_generation_is_refused_and_the_quota_does_not_pause(tmp_path: Path) -> None:
    """The judge and group phases send nothing to the engine, so a pause would do nothing."""
    live = LiveRun(h.run_store(tmp_path, h.study()), SecretBag(), queue_size=10)
    live.set_state("running")
    live.control.end_generation()
    with pytest.raises(RunControlError, match="has finished generating and is judging"):
        live.pause()
    # The quota's pause spends no engine tokens to save either: it leaves the run alone.
    registry = type("Registry", (), {"get": staticmethod(lambda run_id: live)})()
    recorder = UsageRecorder(None, None, None, registry, lambda: datetime.now(UTC))  # type: ignore[arg-type]
    assert recorder._pause("any") is False
    assert live.control.paused is False
