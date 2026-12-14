"""Anthropic Messages API judge client (spec §2.3, D-9).

The judge is a native Messages-API call over ``httpx`` (``POST /v1/messages``),
never an experimental sampler and never an SDK (D-9: "thin httpx keeps body
control"). What pins a judge, all frozen in the pre-registration:

* the exact model string (:data:`DEFAULT_JUDGE_MODEL`, the current Claude
  Haiku, unless the study names another);
* a **frozen system prompt** (the rubric; :attr:`JudgeRequest.system_sha256`
  goes into the prereg) — the "seed-equivalent", since Messages has no seed;
* ``metadata.user_id = judge_run_id`` so every judge call of one run is
  attributable upstream;
* the call parameters the study chose: ``max_tokens``, ``thinking`` and
  ``temperature``.

``temperature`` is sent only when the study sets one. Current Claude models
(Haiku 5.5, Sonnet 5 and later, Opus 4.7 and later) answer a non-default
sampling parameter with a 400, so the default sends none and the API, not the
harness, fixes the sampling. ``thinking`` is ``{"type": "disabled"}`` by
default, which keeps the judge a single pass; models that refuse that value
need ``thinking=None``, which sends nothing.

The reply names the model that answered (:attr:`JudgeResponse.model`). The
judge phase stores it on every row, so a model string that the provider
resolves to something else is visible in the data.

**Waiting.** A ``429``, a ``5xx`` and a request that could not be delivered
are tried again, at most :attr:`RetryPolicy.max_retries` times. Before each
new attempt the client waits: as long as the answer's ``retry-after`` asks,
else twice as long as before, starting at :attr:`RetryPolicy.base_s`. A rate
limit (``429``) and an overloaded provider (``529``) concern every call on the
key, so the wait they ask for is shared: every call of this client holds back
until it is over, not only the one that was refused. The waits use no random
number, and one client is safe to use from several threads.

Errors surface as :class:`JudgeError` with the status and a body excerpt
(server text only; the ``x-api-key`` header never enters any message).
:class:`JudgeStopped` means the caller's ``should_stop`` cut a wait short: no
reply came and nothing may be recorded for the call.
"""

from __future__ import annotations

import hashlib
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from qr_llm_evals.config import DEFAULT_JUDGE_MODEL

DEFAULT_BASE_URL = "https://api.anthropic.com"
MESSAGES_PATH = "/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MAX_TOKENS = 1024
THINKING_DISABLED = "disabled"
DEFAULT_TIMEOUT_S = 120.0
ERROR_EXCERPT_CHARS = 500
RETRY_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504, 529})
#: The statuses that are about the key or the provider as a whole, not about one request.
SHARED_WAIT_STATUSES: frozenset[int] = frozenset({429, 529})

#: How often a wait asks its caller whether to go on.
WAIT_STEP_S = 0.5

# All time of this module passes through these two names, so a test can replace them.
_sleep = time.sleep
_monotonic = time.monotonic


def pause(seconds: float, should_stop: Callable[[], bool] | None = None) -> bool:
    """Wait ``seconds``. False, and at once, when ``should_stop`` says to give up."""
    deadline = _monotonic() + seconds
    while True:
        if should_stop is not None and should_stop():
            return False
        left = deadline - _monotonic()
        if left <= 0:
            return True
        _sleep(left if should_stop is None else min(left, WAIT_STEP_S))


class JudgeError(Exception):
    """The Messages API answered with a non-2xx status (after retries)."""

    def __init__(self, status: int, excerpt: str) -> None:
        super().__init__(f"anthropic judge {status}: {excerpt}")
        self.status = status
        self.excerpt = excerpt


class JudgeStopped(Exception):
    """A wait before an attempt was cut short by the caller; the call has no reply."""


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """How often a judge call is tried again and how long it waits in between."""

    #: Further attempts after the first. Six with the defaults below is about two minutes.
    max_retries: int = 6
    #: The wait before the first new attempt when the answer names none; doubled each time.
    base_s: float = 2.0
    #: The longest wait the client chooses by itself.
    cap_s: float = 60.0
    #: The longest wait a ``retry-after`` header can ask for.
    retry_after_cap_s: float = 300.0

    def backoff_s(self, attempt: int) -> float:
        """The wait before attempt ``attempt + 1`` when the answer asks for none."""
        return float(min(self.cap_s, self.base_s * 2 ** max(0, attempt)))

    def delay_s(self, headers: Mapping[str, str], attempt: int, *, now: datetime) -> float:
        """The wait a refused attempt asks for: its ``retry-after``, else the backoff."""
        asked = _retry_after_s(headers.get("retry-after"), now)
        if asked is None:
            return self.backoff_s(attempt)
        return min(self.retry_after_cap_s, asked)


#: One attempt and no wait: for a connection check, where the first answer is the result.
NO_RETRY = RetryPolicy(max_retries=0)


def _retry_after_s(hint: str | None, now: datetime) -> float | None:
    """A ``retry-after`` header in seconds: a number, or an HTTP date (RFC 9110)."""
    if not hint:
        return None
    try:
        seconds = float(hint)
    except ValueError:
        try:
            when = parsedate_to_datetime(hint)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = (when - now).total_seconds()
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


@dataclass(frozen=True, slots=True)
class JudgeRequest:
    """One judge call: frozen ``system`` (rubric) + the ``user`` turn to score."""

    system: str
    user: str
    judge_run_id: str
    #: Per-call override of the client's ``max_tokens``; ``None`` uses the client's.
    max_tokens: int | None = None
    stop_sequences: tuple[str, ...] = ()

    @property
    def system_sha256(self) -> str:
        """Hash of the frozen system prompt (UTF-8 bytes) — recorded in the prereg."""
        return hashlib.sha256(self.system.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class JudgeResponse:
    """Text blocks concatenated, plus the metadata the analysis keeps."""

    text: str
    #: The model id the API named in its reply; empty when it named none.
    model: str
    stop_reason: str | None
    usage: dict[str, Any] = field(default_factory=dict)
    request_id: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


def _concat_text_blocks(data: dict[str, Any]) -> str:
    parts: list[str] = []
    for block in data.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text") or ""))
    return "".join(parts)


class AnthropicJudgeClient:
    """Judge calls against the Messages API with a BYO key; safe to share between threads.

    The client keeps one connection pool for its lifetime: use it as a context
    manager, or call :meth:`close` when the work is done.
    """

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_JUDGE_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_S,
        retry: RetryPolicy | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float | None = None,
        thinking: str | None = THINKING_DISABLED,
        transport: httpx.BaseTransport | None = None,
        should_stop: Callable[[], bool] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("anthropic judge needs an API key (from the run's SecretBag)")
        self._api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retry = retry if retry is not None else RetryPolicy()
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.thinking = thinking
        self._transport = transport
        #: Asked during every wait; True gives the waiting call up (:class:`JudgeStopped`).
        self._should_stop = should_stop
        self._clock = clock or (lambda: datetime.now(UTC))
        self._lock = threading.Lock()
        self._http: httpx.Client | None = None
        #: The moment (``monotonic``) before which no call of this client is sent.
        self._not_before = 0.0

    def __repr__(self) -> str:
        return f"AnthropicJudgeClient(model={self.model!r}, key=set)"

    def __enter__(self) -> AnthropicJudgeClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the connection pool. A later call opens a new one."""
        with self._lock:
            http, self._http = self._http, None
        if http is not None:
            http.close()

    @property
    def url(self) -> str:
        return self.base_url + MESSAGES_PATH

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self._api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
            "accept": "application/json",
        }

    def build_body(self, req: JudgeRequest) -> dict[str, Any]:
        """The exact request body (pure; tests and the prereg pin it)."""
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": req.max_tokens or self.max_tokens,
            "system": req.system,
            "messages": [{"role": "user", "content": req.user}],
            "metadata": {"user_id": req.judge_run_id},
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.thinking is not None:
            body["thinking"] = {"type": self.thinking}
        if req.stop_sequences:
            body["stop_sequences"] = list(req.stop_sequences)
        return body

    @staticmethod
    def _parse(resp: httpx.Response) -> JudgeResponse:
        data: dict[str, Any] = resp.json()
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return JudgeResponse(
            text=_concat_text_blocks(data),
            model=str(data.get("model") or ""),
            stop_reason=data.get("stop_reason"),
            usage=dict(usage or {}),
            request_id=resp.headers.get("request-id"),
            raw=data,
        )

    def _client(self) -> httpx.Client:
        with self._lock:
            if self._http is None:
                self._http = httpx.Client(timeout=self.timeout, transport=self._transport)
            return self._http

    def _pause(self, seconds: float) -> None:
        """Wait ``seconds``; :class:`JudgeStopped` when the caller says to give up."""
        if seconds > 0 and not pause(seconds, self._should_stop):
            raise JudgeStopped("the wait before a judge call was cut short")

    def _hold_back(self) -> None:
        """Wait out the shared wait that a call of this client was told to keep."""
        with self._lock:
            left = self._not_before - _monotonic()
        self._pause(left)

    def _share_wait(self, seconds: float) -> None:
        with self._lock:
            self._not_before = max(self._not_before, _monotonic() + seconds)

    def judge(self, req: JudgeRequest) -> JudgeResponse:
        """One judge call. Tried again after a 429, a 5xx and an undelivered request."""
        body = self.build_body(req)
        http = self._client()
        attempt = 0
        while True:
            self._hold_back()
            try:
                resp = http.post(self.url, headers=self._headers(), json=body)
            except httpx.TransportError:
                if attempt >= self.retry.max_retries:
                    raise
                self._pause(self.retry.backoff_s(attempt))
                attempt += 1
                continue
            if resp.status_code < 400:
                return self._parse(resp)
            status = resp.status_code
            delay = 0.0
            if status in RETRY_STATUSES:
                delay = self.retry.delay_s(resp.headers, attempt, now=self._clock())
            if status in SHARED_WAIT_STATUSES:
                # Kept by every call of this client (``_hold_back``): the next attempt of
                # this one, and the other calls also when this one has no attempt left.
                self._share_wait(delay)
            if status not in RETRY_STATUSES or attempt >= self.retry.max_retries:
                raise JudgeError(status, resp.text[:ERROR_EXCERPT_CHARS])
            if status not in SHARED_WAIT_STATUSES:
                self._pause(delay)
            attempt += 1


__all__ = [
    "ANTHROPIC_VERSION",
    "DEFAULT_JUDGE_MODEL",
    "DEFAULT_MAX_TOKENS",
    "NO_RETRY",
    "RETRY_STATUSES",
    "SHARED_WAIT_STATUSES",
    "THINKING_DISABLED",
    "AnthropicJudgeClient",
    "JudgeError",
    "JudgeRequest",
    "JudgeResponse",
    "JudgeStopped",
    "RetryPolicy",
    "pause",
]
