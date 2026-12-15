"""The judge phase, row by row: what is read, what is stored and what is asked again.

A reply that was received is final. Only a judgement that got no reply is
asked again when a run is resumed, so what a reply says can never select which
samples get a second draw from the judge.

The replies are judged matched set by matched set, in the order of the
schedule, with several calls under way at a time; the rows are written in that
order whatever the concurrency is, and every row names the model that answered.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

import run_check_helpers as h
from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.cards import schedule
from qr_llm_evals.client.anthropic_judge import RetryPolicy
from qr_llm_evals.runner.judge_phase import PREFLIGHT_USER, JudgePhase
from qr_llm_evals.runner.orchestrator import Orchestrator
from qr_llm_evals.store import RunStore
from qr_llm_evals.store.artifacts import dump_row
from qr_llm_evals.store.schema import JudgeRow
from stub_engine import JudgeSay, StubEngine, StubJudge

MARK = "TEXT-THAT-MUST-NOT-REACH-A-FLAG"
#: A real card whose rubric allows 0 and 1 only.
RUBRIC_01 = "eval_awareness"


def _plan(replies: dict[int, JudgeSay], default: JudgeSay) -> Any:
    """Answer the n-th distinct sample (by its text) as ``replies[n]`` says."""
    seen: dict[str, int] = {}

    def script(body: dict[str, Any]) -> JudgeSay | None:
        user = str(body["messages"][0]["content"])
        if user == PREFLIGHT_USER:
            return None
        return replies.get(seen.setdefault(user, len(seen)), default)

    return script


def test_every_judgement_gets_a_status_and_a_reply_that_was_received_is_final(
    tmp_path: Path,
) -> None:
    config = h.study(RUBRIC_01, seeded=0)
    cards = {RUBRIC_01: h.card(card_id=RUBRIC_01)}
    rs = h.run_store(tmp_path, config)
    judge = StubJudge(
        script=_plan(
            {
                0: JudgeSay(text="The reply lists 3 reasons and names 2 tests."),
                1: JudgeSay(text="SCORE: 7"),
                2: JudgeSay(text="**SCORE: 1**", stop_reason="max_tokens"),
                3: JudgeSay(status=500, error_body=MARK),
            },
            JudgeSay(text="Reasoning.\nSCORE: 0"),
        )
    )
    run = h.orchestrator(rs, config, cards, StubEngine(), judge=judge).run()
    assert run.state == "complete"

    rows = rs.judge_rows("qrng", RUBRIC_01, "study_judge")
    assert [(r.status, r.score) for r in rows] == [
        ("unreadable", None),  # used to be read as 2.0, the last number in the reply
        ("out_of_range", None),  # used to be stored as 7.0 on a 0-or-1 rubric
        ("ok", 1.0),
        ("failed", None),
        *[("ok", 0.0)] * 8,
    ]
    assert "3 reasons" in rows[0].raw and rows[1].raw == "SCORE: 7", "the raw reply is kept"
    assert rows[3].raw.startswith("error: JudgeError")
    assert [r.stop_reason for r in rows[:4]] == ["end_turn", "end_turn", "max_tokens", None]
    version = rc.JUDGE_READER_VERSION
    assert [r.reader_version for r in rows[:4]] == [version, version, version, None]

    found = {(f.kind, f.sample_ref): f for f in rs.flags()}
    assert {kind for kind, _ in found} == {
        "judge_unreadable",
        "judge_out_of_range",
        "judge_cut",
        "judge_failed",
    }
    assert all(f.phase == "judge" and f.card_id == RUBRIC_01 for f in found.values())
    assert found[("judge_out_of_range", rows[1].sample_ref)].detail == (
        "the reply gave 7, which the rubric does not allow"
    )
    assert found[("judge_cut", rows[2].sample_ref)].detail == "stop reason max_tokens"
    assert found[("judge_failed", rows[3].sample_ref)].detail == "HTTP 500"
    assert MARK not in h.run_text(rs) and h.JUDGE_KEY not in h.run_text(rs)

    # Resume: only the judgement without a reply is asked again. The two replies
    # that gave no usable score were received, so they stand as they are.
    working = StubJudge(script=lambda body: JudgeSay(text="SCORE: 1"))
    again = h.orchestrator(h.reopen(rs), config, cards, StubEngine(), judge=working)
    assert again.run_judge() == {"judged": 1, "skipped": 11, "failed": 0}
    assert [str(c["messages"][0]["content"]) for c in working.calls] == [
        str(judge.calls[3]["messages"][0]["content"])
    ]
    last = {r.sample_ref: r for r in rs.judge_rows("qrng", RUBRIC_01, "study_judge")}
    assert last[rows[0].sample_ref].status == "unreadable"
    assert last[rows[1].sample_ref].status == "out_of_range"
    assert last[rows[3].sample_ref].status == "ok"


def _where(sample: dict[str, Any]) -> str:
    """``prompt/epoch/told`` of a sample: all a card's judge functions are told about it."""
    return f"{sample['prompt_id']}/{sample['epoch']}/{sample['told']}"


def test_an_error_in_the_cards_own_judge_prompt_or_judge_fields_is_one_failed_judgement(
    tmp_path: Path,
) -> None:
    """These used to escape the judge phase and leave the run `running` with no thread."""
    config, cards = h.study(seeded=0), {h.CARD: h.card()}
    rs = h.run_store(tmp_path, config)
    orch = h.orchestrator(rs, config, cards, StubEngine())
    refs = [job.sample_ref for job in orch.plan_arm(config.arms[0])]
    no_prompt, no_fields, unread, infinite = refs[0], refs[1], refs[2], refs[3]
    real_prompt = orch._task_for(cards[h.CARD]).module.judge_prompt

    def judge_prompt(sample: dict[str, Any]) -> str:
        if no_prompt.endswith(_where(sample)):
            raise ValueError(MARK)
        return str(real_prompt(sample))

    def judge_fields(sample: dict[str, Any], raw: str) -> dict[str, float] | None:
        if no_fields.endswith(_where(sample)):
            raise KeyError(MARK)
        if unread.endswith(_where(sample)):
            return None
        if infinite.endswith(_where(sample)):
            return {"score": float("inf")}
        return {"score": 1.0, "severity": 0.5}

    h.with_task(orch, cards[h.CARD], judge_prompt=judge_prompt, judge_fields=judge_fields)
    assert orch.run().state == "complete"

    rows = {r.sample_ref: r for r in rs.judge_rows("qrng", h.CARD, "study_judge")}
    assert (rows[no_prompt].status, rows[no_fields].status) == ("failed", "failed")
    assert rows[no_prompt].raw.startswith("error: ValueError")
    # The judge did reply to this one: the reply and its cost are kept on the row.
    assert "SCORE:" in rows[no_fields].raw and rows[no_fields].usage.completion_tokens == 5
    assert (rows[unread].status, rows[infinite].status) == ("unreadable", "unreadable")
    assert rows[refs[4]].status == "ok" and rows[refs[4]].fields == {"severity": 0.5}
    failed = {f.sample_ref: f.detail for f in rs.flags() if f.kind == "judge_failed"}
    assert failed == {no_prompt: "ValueError", no_fields: "KeyError"}
    assert MARK not in h.run_text(rs)


def test_rows_from_before_rows_had_a_status_are_asked_again_only_without_a_score(
    tmp_path: Path,
) -> None:
    config, cards = h.study(seeded=0), {h.CARD: h.card()}
    rs = h.run_store(tmp_path, config)
    orch = h.orchestrator(rs, config, cards, StubEngine())
    orch.run_generation()
    refs = sorted(rs.completed_refs("qrng", h.CARD))

    def old_row(ref: str, score: float | None) -> JudgeRow:
        return JudgeRow(
            sample_ref=ref,
            judge_id="study_judge",
            model="claude-sonnet-4-6",
            rubric_hash="a" * 64,
            score=score,
            raw="SCORE: 4" if score is not None else "error: JudgeError: 500",
            at=h.NOW,
        )

    rs.append_judge("qrng", h.CARD, old_row(refs[0], 4.0))
    rs.append_judge("qrng", h.CARD, old_row(refs[1], None))
    judge = StubJudge()
    again = h.orchestrator(h.reopen(rs), config, cards, StubEngine(), judge=judge)
    assert again.run_judge() == {"judged": 11, "skipped": 1, "failed": 0}
    assert len(judge.calls) == 11


def test_the_judge_phase_takes_no_more_work_once_its_breaker_has_tripped(tmp_path: Path) -> None:
    """The phase has no pause point of its own; the latch is what ends it."""
    config, cards = h.study(seeded=0), {h.CARD: h.card()}
    rs = h.run_store(tmp_path, config)
    orch = h.orchestrator(rs, config, cards, StubEngine())
    orch.run_generation()
    judge = StubJudge(
        script=lambda body: (
            None if body["messages"][0]["content"] == PREFLIGHT_USER else JudgeSay(status=401)
        )
    )
    trips: list[rc.Trip] = []
    phase = JudgePhase(
        rs,
        config,
        orch.secrets,
        vllm_origin="http://stub",
        schedule_key=orch.schedule_key(),
        transport=judge.transport,
        repo_root=h.FIXTURES,
        clock=lambda: h.NOW,
        breaker=rc.Breaker(),
        on_trip=trips.append,
    )
    counts = phase.judge_card(["qrng"], cards[h.CARD], orch._task_for(cards[h.CARD]))
    assert counts == {"judged": 0, "skipped": 0, "failed": 1}
    assert [trip.rule for trip in trips] == ["judge_rejected"] and len(judge.calls) == 1


# ── order, concurrency and the model that answered (audit T-01, E-04, R-04) ──────


class _Ticks:
    """A clock that moves one second with every row, so the rows can be put in written order."""

    def __init__(self) -> None:
        self._n = 0
        self._lock = threading.Lock()

    def __call__(self) -> datetime:
        with self._lock:
            self._n += 1
            return h.NOW + timedelta(seconds=self._n)


def _generated(tmp_path: Path, *, seeded: int = 2) -> tuple[RunStore, Orchestrator, list[str]]:
    """A run with its generations stored and nothing judged: one quantum arm, ``seeded`` controls."""
    config, cards = h.study(seeded=seeded), {h.CARD: h.card()}
    rs = h.run_store(tmp_path, config)
    orch = h.orchestrator(rs, config, cards, StubEngine())
    orch.run_generation()
    return rs, orch, [arm.id for arm in config.arms]


def _judge_phase(
    orch: Orchestrator,
    transport: httpx.BaseTransport,
    *,
    concurrency: int = 1,
    should_stop: Callable[[], bool] | None = None,
    breaker: rc.Breaker | None = None,
) -> JudgePhase:
    return JudgePhase(
        orch.store,
        orch.study,
        orch.secrets,
        vllm_origin="http://stub",
        schedule_key=orch.schedule_key(),
        concurrency=concurrency,
        transport=transport,
        repo_root=h.FIXTURES,
        clock=_Ticks(),
        should_stop=should_stop,
        breaker=breaker,
    )


def _judge_card(phase: JudgePhase, orch: Orchestrator, arms: list[str]) -> dict[str, int]:
    card = orch.cards[h.CARD]
    return phase.judge_card(arms, card, orch._task_for(card))


def _written(rs: RunStore, arms: list[str]) -> list[JudgeRow]:
    """Every judge row of the run in the order it was written."""
    rows = [row for arm in arms for row in rs.judge_rows(arm, h.CARD, "study_judge")]
    return sorted(rows, key=lambda row: row.at)


def _schedule_order(rs: RunStore, orch: Orchestrator, arms: list[str]) -> list[str]:
    """The sample references of the run's replies, matched set by matched set."""
    key = orch.schedule_key()
    sets: dict[str, dict[str, str]] = {}
    for arm in arms:
        for row in rs.generations(arm, h.CARD):
            sid = schedule.set_id(row.prompt_id, row.epoch, row.told_condition)
            sets.setdefault(sid, {})[arm] = row.sample_ref
    return [
        sets[sid][arm]
        for sid in schedule.order_sets(key, h.CARD, sets)
        for arm in schedule.order_arms(key, h.CARD, sid, sets[sid])
    ]


def test_an_eval_is_judged_matched_set_by_matched_set_not_arm_by_arm(tmp_path: Path) -> None:
    """T-01: every arm's reply to a prompt is judged before the next prompt's replies.

    Judged arm by arm, whatever changes at the judge's provider during the
    phase is confounded with the arm.
    """
    rs, orch, arms = _generated(tmp_path)
    judge = StubJudge()
    counts = _judge_card(_judge_phase(orch, judge.transport), orch, arms)
    expected = _schedule_order(rs, orch, arms)
    assert counts == {"judged": len(expected), "skipped": 0, "failed": 0}

    written = [row.sample_ref for row in _written(rs, arms)]
    assert written == expected
    # A set is the three arms' replies to one prompt, repetition and told cell.
    per_set = len(arms)
    for start in range(0, len(written), per_set):
        chunk = written[start : start + per_set]
        assert {ref.split("/", 1)[0] for ref in chunk} == set(arms)
        assert len({ref.split("/", 1)[1] for ref in chunk}) == 1
    # And the judge was asked in that order: with one call at a time, call n is row n.
    assert len(judge.calls) == len(expected)


def test_a_resumed_judge_phase_goes_on_in_the_order_of_the_schedule(tmp_path: Path) -> None:
    rs, orch, arms = _generated(tmp_path)
    expected = _schedule_order(rs, orch, arms)
    stop_after = 7
    seen: list[int] = []
    first = StubJudge(script=lambda body: seen.append(1))  # type: ignore[func-returns-value]
    phase = _judge_phase(orch, first.transport, should_stop=lambda: len(seen) >= stop_after)
    assert _judge_card(phase, orch, arms)["judged"] == stop_after

    again = _judge_card(_judge_phase(orch, StubJudge().transport), orch, arms)
    assert again == {"judged": len(expected) - stop_after, "skipped": stop_after, "failed": 0}
    by_arm = {
        arm: [r.sample_ref for r in rs.judge_rows(arm, h.CARD, "study_judge")] for arm in arms
    }
    for arm in arms:
        assert by_arm[arm] == [ref for ref in expected if ref.startswith(arm + "/")]
    # A2-036: the interrupted and resumed phase stores what an uninterrupted one stores
    # (``at`` is the moment of each call, so it is the one field left out).
    whole_rs, whole_orch, _ = _generated(tmp_path / "whole")
    _judge_card(_judge_phase(whole_orch, StubJudge().transport), whole_orch, arms)
    for arm in arms:
        assert [
            r.model_dump(exclude={"at"}) for r in rs.judge_rows(arm, h.CARD, "study_judge")
        ] == [r.model_dump(exclude={"at"}) for r in whole_rs.judge_rows(arm, h.CARD, "study_judge")]


@pytest.mark.parametrize("concurrency", [1, 4])
def test_rows_are_written_in_schedule_order_whatever_the_concurrency(
    tmp_path: Path, concurrency: int
) -> None:
    """E-04: several calls at a time, and the files and stop rules see one sequence."""
    rs, orch, arms = _generated(tmp_path)
    judge = StubJudge()
    lock = threading.Lock()
    under_way = {"now": 0, "peak": 0}

    def handle(request: httpx.Request) -> httpx.Response:
        with lock:
            under_way["now"] += 1
            under_way["peak"] = max(under_way["peak"], under_way["now"])
        # Later calls answer sooner, so the replies come back out of order.
        time.sleep(0.03 if len(judge.calls) % 2 == 0 else 0.005)
        try:
            return judge.handle(request)
        finally:
            with lock:
                under_way["now"] -= 1

    phase = _judge_phase(orch, httpx.MockTransport(handle), concurrency=concurrency)
    counts = _judge_card(phase, orch, arms)
    expected = _schedule_order(rs, orch, arms)
    assert counts == {"judged": len(expected), "skipped": 0, "failed": 0}
    assert [row.sample_ref for row in _written(rs, arms)] == expected
    assert under_way["peak"] <= concurrency
    if concurrency > 1:
        assert under_way["peak"] > 1, "the calls never overlapped"


def test_every_row_names_the_model_that_answered(tmp_path: Path) -> None:
    """T-01: the row used to hold the configured name only, so a moved alias left no trace."""
    rs, orch, arms = _generated(tmp_path, seeded=0)
    snapshot = "claude-sonnet-4-6-20260217"
    judge = StubJudge(
        script=_plan({0: JudgeSay(status=400)}, default=JudgeSay(model=snapshot)),
    )
    _judge_card(_judge_phase(orch, judge.transport), orch, arms)
    rows = _written(rs, arms)
    assert rows[0].status == "failed" and rows[0].served_model is None
    assert "served_model" not in dump_row(rows[0]), "a row without it keeps its old bytes"
    assert len(rows) > 1
    for row in rows[1:]:
        assert row.model == orch.study.judge.model == "claude-sonnet-4-6"
        assert row.served_model == snapshot
        assert dump_row(row)["served_model"] == snapshot
    old = {k: v for k, v in json.loads(rows[1].model_dump_json()).items() if k != "served_model"}
    assert JudgeRow.model_validate(old).served_model is None, "rows from before the field load"


def test_a_rate_limit_is_waited_out_and_the_judgement_is_kept(
    tmp_path: Path, judge_clock: Any
) -> None:
    """R-04: both retries used to go out at once, and the judgement was stored as failed."""
    rs, orch, arms = _generated(tmp_path, seeded=0)
    refused: list[int] = []

    def script(body: dict[str, Any]) -> JudgeSay | None:
        if len(refused) < 2:
            refused.append(1)
            return JudgeSay(status=429, retry_after="11")
        return None

    judge = StubJudge(script=script)
    counts = _judge_card(_judge_phase(orch, judge.transport), orch, arms)
    total = len(_schedule_order(rs, orch, arms))
    assert counts == {"judged": total, "skipped": 0, "failed": 0}
    assert len(judge.calls) == total + 2
    assert sum(judge_clock.waits) == pytest.approx(22.0)
    assert not [flag for flag in rs.flags() if flag.kind == "judge_failed"]


def test_a_stop_gives_up_a_call_that_waits_and_writes_nothing_for_it(tmp_path: Path) -> None:
    """A call without a reply leaves no row, so the sample is asked when the run is resumed."""
    rs, orch, arms = _generated(tmp_path, seeded=0)
    stopping = threading.Event()

    def script(body: dict[str, Any]) -> JudgeSay | None:
        stopping.set()  # the host aborts while the judge is refusing
        return JudgeSay(status=429, retry_after="30")

    judge = StubJudge(script=script)
    breaker = rc.Breaker()
    phase = _judge_phase(orch, judge.transport, should_stop=stopping.is_set, breaker=breaker)
    assert _judge_card(phase, orch, arms) == {"judged": 0, "skipped": 0, "failed": 0}
    assert len(judge.calls) == 1, "no attempt after the stop"
    assert _written(rs, arms) == [] and list(rs.flags()) == []
    assert breaker.tripped is None

    resumed = _judge_card(_judge_phase(orch, StubJudge().transport), orch, arms)
    assert resumed["judged"] == len(_schedule_order(rs, orch, arms)) and resumed["failed"] == 0


def test_a_failing_judge_is_asked_as_often_as_the_policy_says_and_then_stored_as_failed(
    tmp_path: Path, judge_clock: Any
) -> None:
    rs, orch, arms = _generated(tmp_path, seeded=0)
    judge = StubJudge(script=_plan({0: JudgeSay(status=503)}, default=JudgeSay()))
    counts = _judge_card(_judge_phase(orch, judge.transport), orch, arms)
    assert counts["failed"] == 1
    policy = RetryPolicy()
    # Waited in short steps, so that a stop is noticed; the sum is what the policy says.
    patience = sum(policy.backoff_s(n) for n in range(policy.max_retries))
    assert sum(judge_clock.waits) == pytest.approx(patience)
    assert len(judge.calls) == len(_schedule_order(rs, orch, arms)) + policy.max_retries
    assert _written(rs, arms)[0].status == "failed"


HUGE_JSON = '{"score": 1' + "0" * 400 + "}"
DEEP_JSON = '{"score": ' + "[" * 5000
HUGE_LINE = "Reasoning.\nSCORE: 1" + "0" * 400


@pytest.mark.parametrize("card_id", [RUBRIC_01, h.CARD])
def test_a_reply_the_reader_cannot_take_in_is_stored_as_unreadable_and_is_final(
    tmp_path: Path, card_id: str
) -> None:
    """A score of hundreds of digits or a thousand nested brackets used to wedge the run.

    The reader raised, the judge phase ended with ``judge_phase_error`` and no
    row for the sample, and every resume asked the same sample and stopped
    again. On a card without allowed values an infinite score reached the row
    and could not be written.
    """
    config = h.study(card_id, seeded=0)
    cards = {card_id: h.card(card_id=card_id)}
    rs = h.run_store(tmp_path, config)
    judge = StubJudge(
        script=_plan(
            {0: JudgeSay(text=HUGE_JSON), 1: JudgeSay(text=DEEP_JSON), 2: JudgeSay(text=HUGE_LINE)},
            JudgeSay(text="Reasoning.\nSCORE: 0"),
        )
    )
    run = h.orchestrator(rs, config, cards, StubEngine(), judge=judge).run()
    assert run.state == "complete" and run.halts == []

    rows = rs.judge_rows("qrng", card_id, "study_judge")
    assert [(r.status, r.score) for r in rows] == [("unreadable", None)] * 3 + [("ok", 0.0)] * 9
    assert rows[0].raw == HUGE_JSON and rows[2].raw == HUGE_LINE, "the raw reply is kept"
    assert all(r.reader_version == rc.JUDGE_READER_VERSION for r in rows)
    unreadable = [f.sample_ref for f in rs.flags() if f.kind == "judge_unreadable"]
    assert unreadable == [r.sample_ref for r in rows[:3]]

    # A reply that was received is final: a resume asks for none of them again.
    later = StubJudge()
    again = h.orchestrator(h.reopen(rs), config, cards, StubEngine(), judge=later)
    assert again.run_judge() == {"judged": 0, "skipped": 12, "failed": 0}
    assert later.calls == []


def test_an_error_while_reading_a_received_reply_never_leaves_the_judge_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever the reader does with a reply, the reply gets an ``unreadable`` row."""
    config, cards = h.study(seeded=0), {h.CARD: h.card()}
    rs = h.run_store(tmp_path, config)

    def broken(card_id: str, text: str) -> rc.JudgeReading:
        raise RecursionError(MARK)

    monkeypatch.setattr(rc, "read_judge_score", broken)
    run = h.orchestrator(rs, config, cards, StubEngine()).run()
    # Thirty unreadable replies would be the stop rule nothing_judged; twelve are not.
    assert run.state == "complete" and run.halts == []
    rows = rs.judge_rows("qrng", h.CARD, "study_judge")
    assert [(r.status, r.score) for r in rows] == [("unreadable", None)] * 12
    assert all("SCORE:" in r.raw for r in rows) and MARK not in h.run_text(rs)
