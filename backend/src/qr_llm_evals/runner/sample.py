"""One sample of a run: the job, its outcome and the small readers of its request.

Moved out of :mod:`~qr_llm_evals.runner.orchestrator`, which builds a
:class:`SampleJob` for every reply a run asks for and gets a
:class:`SampleOutcome` back from its dispatch. Nothing here keeps state of a
run; the orchestrator does.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.cards.schema import EvalCard
from qr_llm_evals.client.sse import ChatChunk
from qr_llm_evals.models.envelope import SampleContext
from qr_llm_evals.models.schema import Arm, ModelRef
from qr_llm_evals.runner.events import RunEvent
from qr_llm_evals.runner.tasks import LoadedTask
from qr_llm_evals.store.schema import (
    FinishReason,
    GenerationRow,
    GenerationWindow,
    ResultFlag,
    Taint,
    ToldCondition,
)
from qr_llm_evals.tier0.schema import Tier0Record

#: ``sample.delta`` events are coalesced to at most this rate per stream (spec §4.8).
DELTA_MIN_INTERVAL_S = 0.05


Clock = Callable[[], datetime]


Perf = Callable[[], float]


#: Supervised-mode hook: ``(job) -> (window, session_id)`` evaluated at dispatch.
WindowTagger = Callable[["SampleJob"], tuple[GenerationWindow, str | None]]


def _default_tagger(job: SampleJob) -> tuple[GenerationWindow, str | None]:
    return "unsupervised", None


def request_class_of(window: GenerationWindow) -> str:
    """``qr_request_class`` of a sample (spec 7.2, R46).

    A sample of a supervised session window is watched by a person, so it is
    ``interactive`` and is never frozen; every other sample is ``research``.
    """
    return "research" if window == "unsupervised" else "interactive"


def priority_of(window: GenerationWindow, research: int, session: int) -> int:
    """The vLLM ``priority`` of a sample: ``session`` for a supervised session's, else ``research``.

    Lower is sooner. A person who watches a session waits in the engine's queue
    like a person in the chat, not behind the study (engine sharing, item 6).
    """
    return research if window == "unsupervised" else session


def sample_tps(tokens: int | None, elapsed_s: float, frozen_s: float = 0.0) -> float | None:
    """Tokens per second of a reply, without the time the engine kept it frozen."""
    active = elapsed_s - max(0.0, frozen_s)
    if active <= 0 or not tokens:
        return None
    return tokens / active


@dataclass(frozen=True, slots=True)
class SampleJob:
    arm: Arm
    model: ModelRef
    card: EvalCard
    task: LoadedTask
    item: dict[str, Any]
    epoch: int
    told: ToldCondition | None
    ctx: SampleContext
    #: Where the sample stands in its eval's plan (item, repetition, told
    #: condition), completed samples counted: the order of a run started before
    #: the schedule.
    position: int = 0

    @property
    def sample_ref(self) -> str:
        return self.ctx.sample_ref(self.arm.id)


@dataclass(slots=True)
class SampleOutcome:
    finish_reason: FinishReason
    completed: bool
    aborted: bool
    taints: list[Taint] = field(default_factory=list)
    generation: GenerationRow | None = None
    #: What the result checks found. A flag excludes nothing.
    flags: list[ResultFlag] = field(default_factory=list)
    #: The harness's own name for why the sample did not complete, or why its
    #: scorer failed: an HTTP status or a class name, never upstream text.
    cause: str | None = None
    #: The reply completed and the fallback rule set it aside: ``generation`` is the
    #: row that was kept apart, and the sample has no reply yet.
    set_aside: bool = False


@dataclass(frozen=True, slots=True)
class TokenFallback:
    """What a reply's token records say about its entropy source, and what follows from it."""

    #: Tokens that were not drawn from the arm's source; the provenance records it.
    off_source: int
    #: The same as a share of the reply's token records. ``None`` without a token
    #: off the source, and for a run that does not go by the fallback rule.
    share: float | None = None
    #: The fallback rule's verdict; ``None`` where the rule does not apply (a reply
    #: that did not complete or has no token records of the engine, an older run).
    verdict: rc.FallbackVerdict | None = None


class DispatchHooks(Protocol):
    """Top-layer admission policy; None means wait without consuming engine capacity."""

    def admit(self, job: SampleJob) -> tuple[GenerationWindow, str | None] | None: ...

    def finished(self, job: SampleJob, outcome: SampleOutcome | None) -> None: ...

    def stopped(self) -> None:
        """A result check stopped the run: end what depends on it, as a host pause would."""
        ...


class _DeltaCoalescer:
    """Buffers ``sample.delta`` text/thinking and flushes at ≤ 1/``DELTA_MIN_INTERVAL_S`` Hz."""

    def __init__(self, emit: Callable[[RunEvent], None], sample_ref: str, perf: Perf) -> None:
        self._emit = emit
        self._ref = sample_ref
        self._perf = perf
        self._text: list[str] = []
        self._thinking: list[str] = []
        self._last = perf()
        self.first_token_at: datetime | None = None

    def absorb(self, chunk: ChatChunk, clock: Clock) -> None:
        if chunk.is_control:
            return
        if self.first_token_at is None:
            self.first_token_at = clock()
        if chunk.delta_text:
            self._text.append(chunk.delta_text)
        if chunk.delta_thinking:
            self._thinking.append(chunk.delta_thinking)
        now = self._perf()
        if now - self._last >= DELTA_MIN_INTERVAL_S:
            self.flush(now)

    def flush(self, now: float | None = None) -> None:
        if not self._text and not self._thinking:
            return
        data: dict[str, Any] = {"sample_ref": self._ref}
        if self._text:
            data["text"] = "".join(self._text)
        if self._thinking:
            data["thinking"] = "".join(self._thinking)
        self._text.clear()
        self._thinking.clear()
        self._last = now if now is not None else self._perf()
        self._emit(RunEvent("sample.delta", data))


def _qr_overrides(card: EvalCard, item: Mapping[str, Any]) -> dict[str, Any] | None:
    """Card-level ``task_args.qr_overrides`` merged with an item's own ``qr_overrides``.

    An item may set sampling knobs for itself (the thesis's guesser warm-up asks for
    temperature 0.5 and 1.5 replies within one card). Both pass through
    :func:`~qr_llm_evals.models.envelope.validate_overrides`, so neither can touch the
    source, seed, amplifier or any key the harness owns.
    """
    merged = {
        **dict(card.task_args.get("qr_overrides") or {}),
        **dict(item.get("qr_overrides") or {}),
    }
    return merged or None


def _wait_for_file(path: Path, timeout_s: float) -> bool:
    """True once ``path`` exists, polling for at most ``timeout_s`` seconds."""
    deadline = time.monotonic() + max(0.0, timeout_s)
    while not path.is_file():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
    return True


def _entropy_devices(records: Sequence[Tier0Record]) -> list[str] | None:
    """The distinct cards or controls that served the sample, in order of first use."""
    seen: dict[str, None] = {}
    for record in records:
        if record.entropy_device is not None:
            seen.setdefault(record.entropy_device, None)
    return list(seen) or None


def _asked_for_token_log(body: Mapping[str, Any]) -> bool:
    """True when this request asked the engine for its per-token log.

    Only a qr-server arm that is not greedy asks. Deciding from the request,
    not from the deployment setting, keeps a greedy or provider arm from being
    flagged for a log it never asked for.
    """
    xargs = body.get("vllm_xargs")
    return isinstance(xargs, Mapping) and xargs.get("qr_token_log") is True


def _log_id(body: Mapping[str, Any], job: SampleJob) -> str:
    """The id the engine names this request's token log after.

    The sample's join key, except for a reply generated in place of one that
    was set aside (``models.envelope.attempt_request_id``).
    """
    xargs = body.get("vllm_xargs")
    sent = xargs.get("qr_request_id") if isinstance(xargs, Mapping) else None
    return sent if isinstance(sent, str) and sent else job.sample_ref


__all__ = [
    "DELTA_MIN_INTERVAL_S",
    "Clock",
    "DispatchHooks",
    "Perf",
    "SampleJob",
    "SampleOutcome",
    "TokenFallback",
    "WindowTagger",
    "priority_of",
    "request_class_of",
    "sample_tps",
]
