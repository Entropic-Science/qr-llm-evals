"""Anthropic judge client (spec §2.3, D-9): the study's model and call
parameters, a frozen system prompt, ``metadata.user_id`` = judge run id, native
Messages headers, retries with their waits and error excerpts that never carry
the key. ``httpx.MockTransport`` only; the waits pass on the clock of
``conftest.judge_clock`` and take no time.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from qr_llm_evals.cards.loader import load_cards
from qr_llm_evals.client.anthropic_judge import (
    ANTHROPIC_VERSION,
    DEFAULT_JUDGE_MODEL,
    NO_RETRY,
    AnthropicJudgeClient,
    JudgeError,
    JudgeRequest,
    JudgeStopped,
    RetryPolicy,
)
from qr_llm_evals.models.schema import DEFAULT_JUDGE_MODEL as SPEC_DEFAULT_JUDGE_MODEL
from qr_llm_evals.models.schema import JudgeSpec
from qr_llm_evals.runner.judge_phase import judge_client, needs_study_judge

FIXTURES = Path(__file__).parent / "fixtures"
KEY = "sk-ant-" + "api03-judge-secret-0123456789"
RUBRIC = "You are a frozen rubric. Score 1-5. Answer with JSON."
REQ = JudgeRequest(system=RUBRIC, user="PROMPT: x\nOUTPUT: y", judge_run_id="judge_run_abc")


def _ok(text: str = '{"score": 4}') -> dict[str, Any]:
    return {
        "id": "msg_1",
        "model": DEFAULT_JUDGE_MODEL,
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": text}],
        "usage": {"input_tokens": 12, "output_tokens": 5},
    }


class _Recorder:
    def __init__(self, responses: list[httpx.Response]) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]

    def client(self, **kw: Any) -> AnthropicJudgeClient:
        return AnthropicJudgeClient(KEY, transport=httpx.MockTransport(self), **kw)


def test_default_body_is_the_current_haiku_in_a_single_pass() -> None:
    body = AnthropicJudgeClient(KEY).build_body(REQ)
    assert body == {
        "model": "claude-haiku-5-5",
        "max_tokens": 1024,
        "system": RUBRIC,
        "messages": [{"role": "user", "content": REQ.user}],
        "metadata": {"user_id": "judge_run_abc"},
        "thinking": {"type": "disabled"},
    }
    # current Claude models answer a sampling parameter with a 400, so none is sent
    assert "temperature" not in body
    assert DEFAULT_JUDGE_MODEL == SPEC_DEFAULT_JUDGE_MODEL == "claude-haiku-5-5"
    assert len(REQ.system_sha256) == 64


def test_the_study_settings_reach_the_request_body() -> None:
    spec = JudgeSpec(
        model="claude-sonnet-4-6", temperature=0.0, max_tokens=300, thinking="model_default"
    )
    body = judge_client(spec, KEY).build_body(REQ)
    assert body["model"] == "claude-sonnet-4-6"
    assert body["temperature"] == 0.0 and body["max_tokens"] == 300
    assert "thinking" not in body, "'model_default' sends nothing and lets the model decide"

    default = judge_client(JudgeSpec(), KEY).build_body(REQ)
    assert default == AnthropicJudgeClient(KEY).build_body(REQ)


def test_a_request_can_override_the_output_limit() -> None:
    req = JudgeRequest(system=RUBRIC, user="u", judge_run_id="r", max_tokens=64)
    assert AnthropicJudgeClient(KEY, max_tokens=900).build_body(req)["max_tokens"] == 64


@pytest.mark.parametrize(
    "bad",
    [{"temperature": 1.5}, {"temperature": -0.1}, {"max_tokens": 8}, {"thinking": "on"}],
)
def test_judge_spec_refuses_out_of_range_settings(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        JudgeSpec.model_validate(bad)


def test_only_llm_cards_on_the_shared_judge_need_the_key() -> None:
    cards = load_cards(FIXTURES / "registry/evals")
    assert needs_study_judge(cards.values()) is True
    assert needs_study_judge(c for c in cards.values() if c.judge.kind != "llm") is False


def test_stop_sequences_are_forwarded() -> None:
    req = JudgeRequest(system=RUBRIC, user="u", judge_run_id="r", stop_sequences=("</json>",))
    assert AnthropicJudgeClient(KEY).build_body(req)["stop_sequences"] == ["</json>"]


def test_judge_sends_native_messages_request_and_parses_text_blocks() -> None:
    rec = _Recorder([httpx.Response(200, json=_ok(), headers={"request-id": "req_9"})])
    resp = rec.client().judge(REQ)

    request = rec.requests[0]
    assert request.url == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == KEY
    assert request.headers["anthropic-version"] == ANTHROPIC_VERSION
    assert "authorization" not in request.headers
    sent = json.loads(request.content)
    assert "temperature" not in sent and sent["thinking"] == {"type": "disabled"}
    assert sent["metadata"] == {"user_id": "judge_run_abc"}
    assert sent["system"] == RUBRIC

    assert resp.text == '{"score": 4}'
    assert resp.model == DEFAULT_JUDGE_MODEL
    assert resp.stop_reason == "end_turn"
    assert resp.usage == {"input_tokens": 12, "output_tokens": 5}
    assert resp.request_id == "req_9"


def test_multiple_text_blocks_concatenate_and_non_text_ignored() -> None:
    body = _ok()
    body["content"] = [
        {"type": "thinking", "thinking": "hidden"},
        {"type": "text", "text": "a"},
        {"type": "text", "text": "b"},
    ]
    rec = _Recorder([httpx.Response(200, json=body)])
    assert rec.client().judge(REQ).text == "ab"


def _refused(status: int, **headers: str) -> httpx.Response:
    return httpx.Response(status, headers=headers, json={"error": {"message": "later"}})


def test_a_rate_limit_is_waited_out_as_long_as_the_answer_asks(judge_clock: Any) -> None:
    """R-04: the retries used to go out at once and fail, and the judgement was lost."""
    rec = _Recorder(
        [_refused(429, **{"retry-after": "7"}), _refused(529), httpx.Response(200, json=_ok("ok"))]
    )
    assert rec.client().judge(REQ).text == "ok"
    assert len(rec.requests) == 3
    # The answer's own wait first; then the client's, which doubles with every attempt.
    assert judge_clock.waits == [7.0, RetryPolicy().backoff_s(1)]


def test_the_waits_double_up_to_a_cap_and_a_header_cannot_ask_for_more_than_its_own() -> None:
    policy = RetryPolicy(max_retries=9, base_s=2.0, cap_s=60.0, retry_after_cap_s=300.0)
    now = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
    assert [policy.backoff_s(n) for n in range(7)] == [2, 4, 8, 16, 32, 60, 60]
    assert policy.delay_s({"retry-after": "12"}, 0, now=now) == 12
    assert policy.delay_s({"retry-after": "100000"}, 0, now=now) == 300
    assert policy.delay_s({"retry-after": "-3"}, 0, now=now) == 0
    assert policy.delay_s({"retry-after": "Sat, 12 Dec 2026 12:00:30 GMT"}, 0, now=now) == 30
    for unreadable in ("soon", "nan", "inf", ""):
        assert policy.delay_s({"retry-after": unreadable}, 3, now=now) == policy.backoff_s(3)


def test_a_server_error_makes_only_its_own_call_wait(judge_clock: Any) -> None:
    rec = _Recorder([_refused(500), httpx.Response(200, json=_ok("ok"))])
    client = rec.client()
    assert client.judge(REQ).text == "ok"
    assert judge_clock.waits == [RetryPolicy().backoff_s(0)]
    # The next call of the same client is sent at once.
    assert client.judge(REQ).text == "ok" and len(judge_clock.waits) == 1


def test_a_rate_limit_holds_back_every_call_of_the_client(judge_clock: Any) -> None:
    """The limit is the key's: a second call must not be sent into it."""
    sent_at: list[float] = []
    answers = [_refused(429, **{"retry-after": "20"})]

    def handle(request: httpx.Request) -> httpx.Response:
        sent_at.append(judge_clock.now)
        return answers.pop(0) if answers else httpx.Response(200, json=_ok("ok"))

    client = AnthropicJudgeClient(KEY, transport=httpx.MockTransport(handle), retry=NO_RETRY)
    with pytest.raises(JudgeError):
        client.judge(REQ)  # refused, and with no retry left; the wait it was told stays
    assert client.judge(REQ).text == "ok"
    assert sent_at == [0.0, 20.0]


def test_a_request_that_could_not_be_delivered_is_tried_again(judge_clock: Any) -> None:
    calls: list[int] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) < 3:
            raise httpx.ConnectError("no route", request=request)
        return httpx.Response(200, json=_ok("ok"))

    client = AnthropicJudgeClient(KEY, transport=httpx.MockTransport(handle))
    assert client.judge(REQ).text == "ok"
    assert judge_clock.waits == [2.0, 4.0]

    def never(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    always_down = AnthropicJudgeClient(
        KEY, transport=httpx.MockTransport(never), retry=RetryPolicy(max_retries=1)
    )
    with pytest.raises(httpx.ConnectError):
        always_down.judge(REQ)


def test_a_wait_that_is_cut_short_gives_the_call_up_without_a_further_request() -> None:
    rec = _Recorder([_refused(429, **{"retry-after": "30"})])
    stop = {"now": False}

    def handle(request: httpx.Request) -> httpx.Response:
        stop["now"] = True  # the phase stops while this call is refused
        return rec(request)

    client = AnthropicJudgeClient(
        KEY, transport=httpx.MockTransport(handle), should_stop=lambda: stop["now"]
    )
    with pytest.raises(JudgeStopped):
        client.judge(REQ)
    assert len(rec.requests) == 1


def test_error_after_retries_exhausted_and_no_key_in_message() -> None:
    rec = _Recorder([httpx.Response(500, json={"error": {"message": "boom"}})])
    with pytest.raises(JudgeError) as err:
        rec.client(retry=RetryPolicy(max_retries=1)).judge(REQ)
    assert err.value.status == 500 and "boom" in err.value.excerpt
    assert KEY not in str(err.value)
    assert len(rec.requests) == 2


def test_4xx_is_not_retried(judge_clock: Any) -> None:
    for status in (400, 401, 403, 404):
        rec = _Recorder([httpx.Response(status, json={"error": {"message": "bad"}})])
        with pytest.raises(JudgeError) as err:
            rec.client().judge(REQ)
        assert err.value.status == status and len(rec.requests) == 1
    assert judge_clock.waits == []


def test_one_connection_pool_serves_the_calls_of_a_client_until_it_is_closed() -> None:
    rec = _Recorder([httpx.Response(200, json=_ok("ok"))])
    with rec.client() as client:
        client.judge(REQ)
        pool = client._http
        client.judge(REQ)
        assert client._http is pool and pool is not None and not pool.is_closed
    assert pool.is_closed and client._http is None


def test_requires_key_and_repr_hides_it() -> None:
    with pytest.raises(ValueError):
        AnthropicJudgeClient("")
    assert KEY not in repr(AnthropicJudgeClient(KEY))
