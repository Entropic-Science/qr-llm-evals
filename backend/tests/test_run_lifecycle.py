"""The run lifecycle below the HTTP routes (audit D-01, S-04, S-06, R-01, R-02).

What decides whether a readiness report lets a study start, the reports the
server keeps for a launch, what a request may hand over as a key, the one way
into ``run.json``, and what a backend that stops does to a run. The routes
themselves are tested in ``test_api.py``.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, get_args

import pytest

import run_check_helpers as h
from qr_llm_evals.api.deps import host_token_matches
from qr_llm_evals.api.registry import NEEDS_KEYS_FIRST, LiveRun, RunRegistry, orphaned
from qr_llm_evals.api.reports import IssuedReports, UnknownReport
from qr_llm_evals.api.schema import ProviderSlot
from qr_llm_evals.keys.secrets import (
    KNOWN_PROVIDERS,
    MAX_SECRET_LENGTH,
    SecretBag,
    clean_provider_keys,
)
from qr_llm_evals.logging_utils import REDACTED, _clear_registry_for_tests
from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.readiness import gate
from qr_llm_evals.runner import RunControl
from qr_llm_evals.runner.control import RunControlError
from qr_llm_evals.runner.events import EventSink
from qr_llm_evals.store import Run, RunStore, Store
from qr_llm_evals.store.bundle import STRIPPED_KEYS, strip_provider_metadata
from qr_llm_evals.store.schema import (
    SERVER_ONLY_RUN_FIELDS,
    ArmReadiness,
    EntropyHealth,
    PublicRun,
)
from qr_llm_evals.supervised.targets import EngineTier0UniformDrawer
from readiness_helpers import passing_report
from stub_engine import StubEngine

NOW = h.NOW


def _wait(done: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, "the condition was never met"
        time.sleep(0.005)


# ── the gate: does a report let a study start (D-01) ──────────────────────────


def _study(**arm_updates: dict[str, Any]) -> StudyConfig:
    """One quantum arm and one seeded arm; ``arm_updates`` changes arms by id."""
    data = h.study().model_dump(mode="json")
    for arm in data["arms"]:
        arm.update(arm_updates.get(arm["id"], {}))
    return StudyConfig.model_validate(data)


def test_a_report_in_order_lets_the_study_start() -> None:
    study = _study()
    assert gate.blocking(passing_report(study, at=NOW), study) == []


def test_each_rule_of_the_gate_refuses_with_a_sentence_of_its_own() -> None:
    study = _study()
    arms = {arm.id: ArmReadiness(available=True) for arm in study.arms}
    cases: dict[str, dict[str, Any]] = {
        "do not share one sampling pipeline": {"equivalence_ok": False},
        "arm 'qrng' is not available: no card answered": {
            "arms": {**arms, "qrng": ArmReadiness(available=False, reason="no card answered")}
        },
        "arm 'prng_seed_7' was not checked": {"arms": {"qrng": arms["qrng"]}},
        "token log is not available": {"tier0_source": "api_logprobs"},
        "entropy source is not healthy": {
            "entropy": EntropyHealth(rpc_ok=False, currently_degraded=False, fallback_count=0)
        },
    }
    for says, fields in cases.items():
        reasons = gate.blocking(passing_report(study, at=NOW, **fields), study)
        assert len(reasons) == 1 and says in reasons[0], (says, reasons)
    # Every finding is named when several hold.
    everything = {key: value for fields in cases.values() for key, value in fields.items()}
    assert len(gate.blocking(passing_report(study, at=NOW, **everything), study)) == 4


def test_the_gate_asks_only_about_the_arms_the_study_runs() -> None:
    """An arm the study switches off is not run, so the report need not make it available;
    and only an arm that draws from the entropy server needs the engine's token log."""
    off = {"availability": "unavailable", "unavailable_reason": "pilot: control arms only"}
    controls_only = _study(qrng=off)
    report = passing_report(
        controls_only,
        at=NOW,
        arms={
            "qrng": ArmReadiness(available=False, reason="the card is being serviced"),
            "prng_seed_7": ArmReadiness(available=True),
        },
        # No token log and a degraded quantum source: neither concerns a seeded arm.
        tier0_source="api_logprobs",
        entropy=EntropyHealth(rpc_ok=False, currently_degraded=True, fallback_count=9),
    )
    assert gate.blocking(report, controls_only) == []
    assert len(gate.blocking(report, _study())) == 3


def test_a_report_is_too_old_one_moment_after_thirty_minutes() -> None:
    report = passing_report(_study(), at=NOW)
    assert timedelta(minutes=30) == gate.READINESS_MAX_AGE
    assert not gate.expired(report, NOW + gate.READINESS_MAX_AGE)
    assert gate.expired(report, NOW + gate.READINESS_MAX_AGE + timedelta(microseconds=1))


# ── the reports a launch may name (D-01) ──────────────────────────────────────


def test_issued_reports_open_for_their_study_and_launcher_while_young() -> None:
    reports = IssuedReports()
    report = passing_report(_study(), at=NOW)
    alice, bob = ("account", "usr_alice"), ("account", "usr_bob")
    issued = reports.issue(report, config_hash="a" * 64, launcher=alice)
    assert issued.report_id.startswith("rdy_") and issued.expires_at == NOW + gate.READINESS_MAX_AGE

    def get(**over: Any) -> Any:
        args = {"config_hash": "a" * 64, "launcher": alice, "now": NOW, **over}
        return reports.get(over.pop("report_id", issued.report_id), **args)

    assert get() is report and get() is report  # a pilot and then the full run
    refusals = set()
    for over in ({"config_hash": "b" * 64}, {"launcher": bob}, {"launcher": ("key", "usr_alice")}):
        with pytest.raises(UnknownReport) as refused:
            get(**over)
        refusals.add(str(refused.value))
    with pytest.raises(UnknownReport) as refused:
        reports.get("rdy_" + "0" * 32, config_hash="a" * 64, launcher=alice, now=NOW)
    refusals.add(str(refused.value))
    assert len(refusals) == 1, "one message, whatever the cause"

    assert get(now=NOW + gate.READINESS_MAX_AGE) is report
    with pytest.raises(UnknownReport):
        get(now=NOW + gate.READINESS_MAX_AGE + timedelta(seconds=1))
    assert len(reports) == 0, "a report that is too old is dropped"


def test_issued_reports_are_bounded_in_number() -> None:
    reports = IssuedReports(capacity=3)
    report = passing_report(_study(), at=NOW)
    who = ("account", "usr_alice")
    ids = [reports.issue(report, config_hash="a" * 64, launcher=who).report_id for _ in range(5)]
    assert len(reports) == 3 and len(set(ids)) == 5
    with pytest.raises(UnknownReport):
        reports.get(ids[0], config_hash="a" * 64, launcher=who, now=NOW)
    assert reports.get(ids[-1], config_hash="a" * 64, launcher=who, now=NOW) is report


# ── keys a request may hand over (S-04) ───────────────────────────────────────


def test_the_key_slots_of_the_api_are_the_secret_bags() -> None:
    assert get_args(ProviderSlot) == KNOWN_PROVIDERS


def test_provider_keys_are_known_slots_of_bounded_length() -> None:
    good = "sk-ant-" + "k" * 40
    assert clean_provider_keys({"anthropic": f"  {good}\n", "openai": None, "custom": "  "}) == {
        "anthropic": good
    }
    assert clean_provider_keys({"custom": "k" * 8}) == {"custom": "k" * 8}
    assert clean_provider_keys({"custom": "k" * MAX_SECRET_LENGTH}) == {
        "custom": "k" * MAX_SECRET_LENGTH
    }
    for refused in (
        {"judge": good},
        {"Anthropic": good},
        {"anthropic": "k" * 7},
        {"anthropic": "k" * (MAX_SECRET_LENGTH + 1)},
    ):
        with pytest.raises(ValueError) as error:
            clean_provider_keys(refused)
        for value in refused.values():
            assert value not in str(error.value), "the refusal quotes no key"


def test_a_runs_redaction_takes_out_its_own_keys_and_nothing_another_run_registered() -> None:
    """A launch can hand over any string as its 'key'. It must not blank out that string in
    what another run stores (a halt, a taint detail, an error text)."""
    _clear_registry_for_tests()
    try:
        ours = SecretBag({"custom": "our-own-endpoint-key-123"})
        theirs = SecretBag({"custom": "prng_seed_7"})  # an arm id of ours, registered as a key
        text = "arm prng_seed_7 failed with 401 for our-own-endpoint-key-123 and sk-ant-" + "x" * 20
        cleaned = ours.redact(text)
        assert cleaned == f"arm prng_seed_7 failed with 401 for {REDACTED} and {REDACTED}"
        assert theirs.redact(text).startswith(f"arm {REDACTED} failed")
    finally:
        _clear_registry_for_tests()


# ── the open half of a run record (S-06) ──────────────────────────────────────


def _record(**over: Any) -> Run:
    return Run(
        run_id="run1",
        study_id="s_1",
        kind="full",
        created_at=NOW,
        key_name="alice",
        owner_id="usr_alice",
        host_token_hash="a" * 64,
        config_hash="b" * 64,
        keys_present={"anthropic": True},
        **over,
    )


def test_the_public_run_is_the_record_without_its_server_only_fields() -> None:
    run = _record()
    public = run.public()
    assert type(public) is PublicRun
    assert set(Run.model_fields) - set(PublicRun.model_fields) == SERVER_ONLY_RUN_FIELDS
    assert public.model_dump() == run.model_dump(exclude=set(SERVER_ONLY_RUN_FIELDS))


def test_a_bundle_carries_no_server_only_field_and_its_record_still_reads() -> None:
    assert SERVER_ONLY_RUN_FIELDS <= STRIPPED_KEYS
    exported = strip_provider_metadata(_record().model_dump(mode="json"))
    assert not SERVER_ONLY_RUN_FIELDS & set(exported)
    # The analysis of a downloaded bundle reads the record as a Run: nobody launched or hosts it.
    read = Run.model_validate(exported)
    assert (read.key_name, read.owner_id, read.host_token_hash, read.keys_present) == (
        "",
        None,
        None,
        {},
    )
    assert read.public() == _record().public()
    assert not host_token_matches("host_anything", read.host_token_hash)


# ── run.json has one way in (R-02) ────────────────────────────────────────────


def test_two_writers_of_one_run_lose_nothing(tmp_path: Path) -> None:
    """Each changes a field of its own, many times, through two ``RunStore`` objects."""
    rs = h.run_store(tmp_path, h.study())
    other = Store(tmp_path).run(rs.study_id, rs.run_id)  # another store on the same folder
    rounds = 150

    def toggle_state() -> None:
        for i in range(rounds):
            state = "running" if i % 2 else "paused"
            rs.update_run(lambda run, state=state: run.model_copy(update={"state": state}))

    def count_keys() -> None:
        for i in range(1, rounds + 1):
            other.update_run(
                lambda run, i=i: run.model_copy(
                    update={"keys_present": {**run.keys_present, f"slot{i}": True}}
                )
            )

    threads = [threading.Thread(target=toggle_state), threading.Thread(target=count_keys)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    final = rs.read_run()
    assert len(final.keys_present) == rounds and final.state == "running"
    assert Store(tmp_path).list_runs()[0] == final, "the index follows the file"


def test_the_orchestrator_keeps_what_others_wrote_since_it_read_the_record(
    tmp_path: Path,
) -> None:
    config, cards = h.study(), {h.CARD: h.card()}
    rs = h.run_store(tmp_path, config)
    orch = h.orchestrator(rs, config, cards, StubEngine())
    # After the orchestrator read the record: a withdrawal and a key, from outside.
    h.reopen(rs).withdraw("the wrong prompt file was mounted")
    h.reopen(rs).update_run(
        lambda run: run.model_copy(update={"keys_present": {"anthropic": True}})
    )
    done = orch.run()
    assert done.state == "complete"
    for record in (done, rs.read_run()):
        assert record.withdrawn is True and record.keys_present == {"anthropic": True}
    assert record.schedule_version is not None, "the orchestrator's own fields are there too"


def test_a_withdrawal_without_a_store_still_writes_the_flag(tmp_path: Path) -> None:
    from qr_llm_evals.store.quarantine import withdraw

    rs = h.run_store(tmp_path, h.study())
    assert withdraw(rs.run_dir, "asked to").withdrawn is True
    assert rs.read_run().withdrawn is True and rs.run_dir.withdrawn_md.is_file()


# ── a backend that stops (R-01) ───────────────────────────────────────────────


def test_a_shutdown_is_an_abort_to_the_workers_and_a_pause_in_the_record() -> None:
    control = RunControl()
    control.start()
    control.pause()
    with control.in_flight() as token:
        control.shutdown()
        assert control.aborted and control.interrupted
        assert token.cancelled and control.abort_reason == "backend shutdown"
        assert control.wait_while_paused() is False, "a paused wait wakes"
    # An abort the host gave first stays an abort.
    aborted = RunControl()
    aborted.abort("aborted by host")
    aborted.shutdown()
    assert aborted.aborted and not aborted.interrupted
    assert aborted.abort_reason == "aborted by host"


@pytest.mark.parametrize(("end", "state"), [("shutdown", "paused"), ("abort", "aborted")])
def test_the_orchestrator_stores_a_shutdown_as_paused_and_an_abort_as_aborted(
    tmp_path: Path, end: str, state: str
) -> None:
    config, cards = h.study(), {h.CARD: h.card()}
    rs = h.run_store(tmp_path, config)
    control = RunControl()
    engine = StubEngine()
    # The work is ended from outside while the second reply is being generated.
    engine.on_request = lambda body: getattr(control, end)() if len(engine.requests) == 2 else None
    done = h.orchestrator(rs, config, cards, engine, control=control).run()
    assert done.state == state == rs.read_run().state
    assert h.finishes(rs, config)["abort"] >= 1, "the reply in flight was cut"
    if state == "paused":
        # Nothing is lost: a new orchestrator finishes the run.
        assert h.orchestrator(h.reopen(rs), config, cards, StubEngine()).run().state == "complete"


@pytest.mark.parametrize(("end", "state"), [("shutdown", "paused"), ("abort", "aborted")])
def test_an_error_the_shutdown_caused_is_stored_as_a_pause_and_one_an_abort_caused_ends_it(
    tmp_path: Path, end: str, state: str
) -> None:
    """An Inspect eval answers an abort with an exception, which used to be stored as
    ``aborted`` whatever had ended the work. An error nothing caused is a stop: see
    ``test_run_stops.py::test_an_error_while_generating_pauses_the_run_and_a_resume_finishes_it``."""
    inspect_card = h.card(judged=False).model_copy(update={"engine": "inspect"})
    config, cards = h.study(), {h.CARD: inspect_card}
    rs = h.run_store(tmp_path, config)
    control = RunControl()

    def executor(orch: Any, arm: Any, card: Any) -> None:
        getattr(control, end)()
        raise RunControlError("Inspect run aborted")

    orch = h.orchestrator(
        rs, config, cards, StubEngine(), control=control, inspect_executor=executor
    )
    with pytest.raises(RunControlError, match="Inspect run aborted"):
        orch.run()
    assert rs.read_run().state == state


class _Work:
    """A runnable that behaves like an orchestrator at a set boundary.

    It holds one reply in flight. When the run is paused it lets that reply
    finish after ``finish_after`` seconds, then waits; an abort ends it. It
    stores what an orchestrator would: ``paused`` for a shutdown.
    """

    def __init__(self, run_store: RunStore, control: RunControl, finish_after: float) -> None:
        self.run_store = run_store
        self.control = control
        self.finish_after = finish_after
        self.cut = False
        self.started = threading.Event()

    def run(self) -> Run:
        self.run_store.update_run(lambda run: run.model_copy(update={"state": "running"}))
        with self.control.in_flight() as token:
            self.started.set()
            while not self.control.paused and not token.cancelled:
                time.sleep(0.002)
            finished = time.monotonic() + self.finish_after
            while not token.cancelled and time.monotonic() < finished:
                time.sleep(0.002)
            self.cut = token.cancelled
        while not self.control.aborted:
            time.sleep(0.002)
        state = "paused" if self.control.interrupted else "aborted"
        return self.run_store.update_run(lambda run: run.model_copy(update={"state": state}))


def _live(
    tmp_path: Path, registry: RunRegistry, run_id: str, *, finish_after: float, keys: bool = False
) -> tuple[LiveRun, _Work]:
    rs = h.run_store(tmp_path / run_id, h.study(), run_id)
    secrets = SecretBag({"anthropic": h.JUDGE_KEY} if keys else {})
    if keys:
        rs.update_run(lambda run: run.model_copy(update={"keys_present": secrets.keys_present()}))
    live = registry.register(rs, secrets)
    built: list[_Work] = []

    def factory(run_store: RunStore, bag: SecretBag, control: RunControl, sink: EventSink) -> _Work:
        built.append(_Work(run_store, control, finish_after))
        return built[-1]

    live.start(factory)
    assert built[0].started.wait(5)
    return live, built[0]


def test_a_shutdown_lets_the_set_in_flight_finish_within_the_drain_time(tmp_path: Path) -> None:
    registry = RunRegistry()
    live, work = _live(tmp_path, registry, "run1", finish_after=0.15, keys=True)
    other, other_work = _live(tmp_path, registry, "run2", finish_after=0.05)
    began = time.monotonic()
    registry.close_all(drain_s=10.0)
    assert time.monotonic() - began < 5.0, "the wait ends when the replies have, not at its limit"
    assert not work.cut and not other_work.cut, "no reply was cut"
    assert not live.thread_alive and not other.thread_alive
    # Stored as resumable, never as aborted; the run that held a key asks for it again.
    assert (live.read().state, live.read().needs_keys) == ("needs_keys", True)
    assert (other.read().state, other.read().needs_keys) == ("paused", False)
    assert live.read().interrupted_at is not None and other.read().interrupted_at is not None
    assert len(live.secrets) == 0, "the keys are gone with the process"
    with pytest.raises(RunControlError, match="shutting down"):
        live.check("resume")


def test_a_shutdown_without_drain_time_cuts_the_reply_and_still_pauses(tmp_path: Path) -> None:
    registry = RunRegistry()
    live, work = _live(tmp_path, registry, "run1", finish_after=30.0)
    registry.close_all(drain_s=0.0)
    assert work.cut and not live.thread_alive
    assert live.read().state == "paused"


def test_a_host_abort_is_not_turned_into_a_pause_by_the_shutdown(tmp_path: Path) -> None:
    registry = RunRegistry()
    live, work = _live(tmp_path, registry, "run1", finish_after=30.0, keys=True)
    live.abort()
    live.join(5)
    registry.close_all(drain_s=0.0)
    record = live.read()
    assert record.state == "aborted" and not any(record.keys_present.values())
    assert record.interrupted_at is None, "the host ended it; no restart interrupted it"


def test_a_run_that_will_not_stop_does_not_keep_the_others_open(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A judge call or a group computation can outlast the shutdown. The registry used to
    raise for it, before it had stored anything, and the runs after it were never closed."""
    registry = RunRegistry()
    stuck_store = h.run_store(tmp_path / "stuck", h.study(), "stuck")
    stuck = registry.register(stuck_store, SecretBag())
    release = threading.Event()

    class Deaf:
        def run(self) -> Run:
            stuck_store.update_run(lambda run: run.model_copy(update={"state": "running"}))
            release.wait(30)
            return stuck_store.read_run()

    stuck.start(lambda *args: Deaf())
    broken_store = h.run_store(tmp_path / "broken", h.study(), "broken")
    broken = registry.register(broken_store, SecretBag())

    def explode() -> None:
        raise OSError("the disk went away")

    broken.begin_close = explode  # type: ignore[method-assign]
    last, last_work = _live(tmp_path, registry, "last", finish_after=30.0)

    patient = stuck.close
    stuck.close = lambda: patient(join_s=0.05)  # type: ignore[method-assign]
    try:
        with caplog.at_level(logging.ERROR, logger="qr_llm_evals.api.registry"):
            registry.close_all(drain_s=0.0)
        events = {getattr(record, "event", None) for record in caplog.records}
        assert {"run.shutdown_slow", "run.shutdown_failed"} <= events
        # The run after the two was closed like any other.
        assert not last.thread_alive and last.read().state == "paused"
        # The stuck run is left as it is on disk, marked as interrupted; the next boot
        # makes it resumable.
        assert stuck.thread_alive and stuck.read().state == "running"
        assert stuck.read().interrupted_at is not None
        assert orphaned(stuck.read()).state == "paused"
    finally:
        release.set()
        stuck.join(5)


# ── the way into running ──────────────────────────────────────────────────────


def test_only_one_start_or_resume_of_a_run_is_under_way_at_a_time(tmp_path: Path) -> None:
    live = RunRegistry().register(h.run_store(tmp_path, h.study()), SecretBag())
    with (
        live.entering(),
        pytest.raises(RunControlError, match="already being started or resumed"),
        live.entering(),
    ):
        pass
    with live.entering():
        pass  # free again


def test_no_readiness_check_while_a_reply_of_the_run_is_in_flight(tmp_path: Path) -> None:
    registry = RunRegistry()
    live, work = _live(tmp_path, registry, "run1", finish_after=0.0)
    try:
        # Running and not paused: there is nothing to resume.
        with pytest.raises(RunControlError, match="nothing to resume"):
            live.check("resume")
        with pytest.raises(
            RunControlError, match=r"replies of this run are still being generated.*\(1 in flight\)"
        ):
            live.check_at_rest()
        live.control.pause()
        _wait(lambda: live.at_rest)
        live.check("resume")
        live.check_at_rest()
    finally:
        registry.close_all()


def test_a_run_that_goes_on_is_no_longer_marked_as_interrupted(tmp_path: Path) -> None:
    rs = h.run_store(tmp_path, h.study())
    rs.update_run(lambda run: run.model_copy(update={"state": "paused", "interrupted_at": NOW}))
    live = RunRegistry().adopt(rs)
    seen: list[Run] = []

    class Resumed:
        def run(self) -> Run:
            seen.append(rs.read_run())
            return rs.update_run(lambda run: run.model_copy(update={"state": "complete"}))

    live.resume(lambda *args: Resumed())
    live.join(10)
    assert seen[0].interrupted_at is None and rs.read_run().interrupted_at is None


def test_a_run_that_waits_for_its_key_cannot_be_started(tmp_path: Path) -> None:
    rs = h.run_store(tmp_path, h.study())
    rs.update_run(
        lambda run: orphaned(run.model_copy(update={"keys_present": {"anthropic": True}}))
    )
    live = RunRegistry().adopt(rs)
    assert (live.read().state, live.read().needs_keys) == ("created", True)
    for action in ("start", "resume"):
        with pytest.raises(RunControlError, match=re.escape(NEEDS_KEYS_FIRST)):
            live.check(action)  # type: ignore[arg-type]
    supplied = live.supply_keys({"anthropic": h.JUDGE_KEY})
    assert (supplied.state, supplied.needs_keys) == ("created", False)
    assert live.check("start").state == "created"
    live.secrets.clear()


def test_a_readiness_check_that_refused_is_logged_and_changes_nothing(tmp_path: Path) -> None:
    study = h.study()
    rs = h.run_store(tmp_path, study)
    live = RunRegistry().register(rs, SecretBag())
    first = passing_report(study, at=NOW)
    live.note_readiness(first, purpose="launch", blocking=[])
    assert rs.read_run().tier0_source == "engine_log" and rs.read_readiness() == first
    later = passing_report(study, at=NOW + timedelta(hours=3), tier0_source="api_logprobs")
    live.note_readiness(later, purpose="resume", blocking=gate.blocking(later, study))
    record = rs.read_run()
    assert record.readiness == first and record.tier0_source == "engine_log"
    assert rs.read_readiness() == first
    log = list(h.iter_jsonl(rs.run_dir.readiness_log_jsonl))
    assert [(entry["purpose"], entry["passed"]) for entry in log] == [
        ("launch", True),
        ("resume", False),
    ]
    assert "token log" in log[1]["blocking"][0]
    assert log[1]["at"] == log[1]["report"]["at"]
    assert datetime.fromisoformat(log[1]["at"].replace("Z", "+00:00")) == later.at


# ── the target of a supervised sitting, drawn from the engine's token log ─────


def test_a_supervised_target_is_drawn_from_the_token_log_of_a_quantum_request(
    tmp_path: Path,
) -> None:
    """A run with a quantum arm always goes by the engine's token log now, so a sitting's
    target is always drawn this way. The draw has to ask for its token log, and the engine
    names the quantum source by its own name."""
    data = h.study().model_dump(mode="json")
    data["arms"][0].update(id="qrng_supervised", observer_mode="supervised")
    data["supervised"] = {"display": "single"}
    study = StudyConfig.model_validate(data)
    rs = h.run_store(tmp_path / "data", study)
    log_dir = tmp_path / "token-log"
    engine = StubEngine(token_log_dir=log_dir)
    drawer = EngineTier0UniformDrawer(rs.store, "http://stub", log_dir, transport=engine.transport)
    uniform = drawer(rs.run_id, "sess_1")
    assert 0.0 <= uniform < 1.0
    assert engine.request_ids[0].startswith("qrng_supervised/target_draws/")
    rows = list(rs.iter_tier0_rows("qrng_supervised", "target_draws"))
    assert len(rows) == 1 and rows[0]["u"] == uniform and rows[0]["is_fallback"] is False
