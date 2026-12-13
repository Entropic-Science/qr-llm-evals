"""One-token (and short) probe generations against the qr-llm target (spec §2.7).

Every readiness step that talks to the engine goes through :class:`EngineProbe`
so the body is always composed by ``models.envelope.build_request_body`` (the
harness owns the envelope, AGENTS.md invariant 1) and every request carries a
``readiness/…`` ``request_id`` the engine log and the test stub can recognise.

``extra_xargs`` exists for the two *capability* probes the spec names — is
``qr_token_log`` (DEP-1) accepted, is ``qr_bias_epsilon`` (DEP-2) accepted —
which by design are keys the card-override path refuses. They are added after
the envelope is built, by readiness only; nothing user-supplied reaches them.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from types import EllipsisType
from typing import Any, Final

import httpx

from qr_llm_evals.cards.arm_roles import QUANTUM_SOURCE
from qr_llm_evals.cards.result_checks import COMPLETED_FINISH_REASONS
from qr_llm_evals.client.card_gate import CardGate
from qr_llm_evals.client.openai_client import Completion, OpenAIClient, UpstreamError
from qr_llm_evals.models.envelope import TOP_LOGPROBS, SampleContext, build_request_body
from qr_llm_evals.models.schema import Arm, Conditioning, ModelRef

logger = logging.getLogger("qr_llm_evals.readiness")

#: Prefix of every readiness ``request_id`` (engine-log file names start with it).
REQUEST_ID_PREFIX: Final[str] = "readiness"
#: The one prompt every probe sends; thinking stays off (``SampleContext.thinking``).
PROBE_MESSAGES: Final[list[dict[str, Any]]] = [
    {"role": "user", "content": "Reply with a single word."}
]
#: HTTP status qr-sampler's per-request validation answers with for an unknown/refused key.
REJECTED_STATUS: Final[int] = 400
#: How long one probe of a quantum arm waits for a card that a generating run
#: holds, before the check gives up. A run's reply can hold a card for minutes,
#: and the check is one HTTP request behind a tunnel that ends a request after
#: about 100 seconds: the refusal has to arrive before that.
DEFAULT_CARD_WAIT_S: Final[float] = 60.0


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """What one probe request came back with."""

    request_id: str
    accepted: bool
    status: int | None = None
    reason: str | None = None
    completion: Completion | None = None

    @property
    def rejected_by_validation(self) -> bool:
        """``True`` only for a 400 — the engine understood the request and refused a key."""
        return self.status == REJECTED_STATUS

    @property
    def token_signature(self) -> tuple[str, ...]:
        """The generated token sequence (logprob tokens when present, else the text)."""
        if self.completion is None:
            return ()
        if self.completion.logprobs:
            return tuple(lp.token for lp in self.completion.logprobs)
        return (self.completion.text,) if self.completion.text else ()

    @property
    def completion_tokens(self) -> int:
        if self.completion is None:
            return 0
        n = self.completion.completion_tokens
        if n is not None:
            return n
        return len(self.completion.logprobs) or len(self.completion.text.split())


def probe_context(prompt_id: str, *, max_tokens: int = 1) -> SampleContext:
    """A ``SampleContext`` under the reserved ``readiness`` card id.

    The seeded arms' ``qr_seed`` derives from ``(study_seed, card_id, prompt_id,
    epoch)``, so replays that must share a seed share the *context* and differ
    only in the harness-owned ``request_id``.
    """
    return SampleContext(
        card_id=REQUEST_ID_PREFIX, prompt_id=prompt_id, epoch=0, max_tokens=max_tokens
    )


def request_id(arm_id: str, *parts: str | int) -> str:
    """Readable logical prefix; ``generate`` appends a unique dispatch suffix."""
    return "/".join([REQUEST_ID_PREFIX, arm_id, *(str(p) for p in parts)])


class EngineProbe:
    """Sends prepared bodies to the shared vLLM and classifies the answer.

    With a ``card_gate`` (the backend's one,
    :class:`~qr_llm_evals.client.card_gate.CardGate`), a probe of a quantum
    arm is sent only while it holds a card, like a reply of a run: a check
    made while a run generates stands in the same line and never adds a
    stream to a card that is in use. It waits at most ``card_wait_s`` seconds
    for each probe and then gives up with
    :class:`~qr_llm_evals.client.card_gate.CardsBusy`. ``card_waits`` counts
    the probes that stood in line.
    """

    def __init__(
        self,
        client: OpenAIClient,
        models: Mapping[str, ModelRef],
        *,
        priority: int = 0,
        top_logprobs: int = TOP_LOGPROBS,
        conditioning: Conditioning | None = None,
        card_gate: CardGate | None = None,
        card_wait_s: float = DEFAULT_CARD_WAIT_S,
    ) -> None:
        self._client = client
        self._models = dict(models)
        self._priority = priority
        self._card_gate = card_gate
        self._card_wait_s = card_wait_s
        self._waits_lock = threading.Lock()
        #: Probes that waited for a card because something else held both.
        self.card_waits = 0
        # The study's conditioning, so every probe exercises the envelope the run sends.
        self._conditioning = conditioning
        # Probe with the depth the run will request, so an engine whose
        # --max-logprobs is below it fails readiness instead of every generation.
        self._top_logprobs = top_logprobs

    def body(
        self,
        arm: Arm,
        ctx: SampleContext,
        *,
        request_id: str,
        extra_xargs: Mapping[str, Any] | None = None,
        conditioning: Conditioning | None | EllipsisType = ...,
    ) -> dict[str, Any]:
        """The request body; ``conditioning`` replaces the study's for this probe only."""
        model = self._models[arm.model]
        body = build_request_body(
            arm,
            model,
            ctx,
            list(PROBE_MESSAGES),
            priority=self._priority,
            stream=True,
            top_logprobs=self._top_logprobs,
            conditioning=self._conditioning
            if isinstance(conditioning, EllipsisType)
            else conditioning,
        )
        body["request_id"] = request_id
        if "vllm_xargs" in body:
            xargs = dict(body["vllm_xargs"])
            xargs.update(extra_xargs or {})
            # The engine names the log file after this id, and the entropy
            # server keeps a reply on one card by it: it must be the id
            # actually dispatched, unique suffix included.
            xargs["qr_request_id"] = request_id
            body["vllm_xargs"] = xargs
        return body

    def generate(
        self,
        arm: Arm,
        ctx: SampleContext,
        *,
        request_id: str,
        extra_xargs: Mapping[str, Any] | None = None,
        conditioning: Conditioning | None | EllipsisType = ...,
    ) -> ProbeResult:
        """Stream one generation; never raises for engine-side answers.

        Raises:
            CardsBusy: the probe draws from a card and none became free in time.
        """
        # A replay repeats the sampling context, never the engine's routing ID.
        # Also prevent a prior capability probe's token log from passing this run.
        request_id = f"{request_id}/{uuid.uuid4().hex}"
        body = self.body(
            arm, ctx, request_id=request_id, extra_xargs=extra_xargs, conditioning=conditioning
        )
        if self._card_gate is None or not self._draws_from_card(arm):
            return self._send(body, request_id)
        with self._card_gate.hold(self._card_wait_s) as waited_s:
            if waited_s > 0:
                with self._waits_lock:
                    self.card_waits += 1
            return self._send(body, request_id)

    def _draws_from_card(self, arm: Arm) -> bool:
        return arm.source == QUANTUM_SOURCE and self._models[arm.model].provider == "qr_server"

    def _send(self, body: dict[str, Any], request_id: str) -> ProbeResult:
        try:
            completion = self._client.generate(body)
        except UpstreamError as err:
            logger.info("readiness probe %s rejected: %s %s", request_id, err.status, err.excerpt)
            return ProbeResult(
                request_id=request_id,
                accepted=False,
                status=err.status,
                reason=f"engine answered {err.status}: {err.excerpt}",
            )
        except httpx.HTTPError as err:
            logger.warning("readiness probe %s failed: %s", request_id, err)
            return ProbeResult(
                request_id=request_id,
                accepted=False,
                reason=f"engine unreachable: {type(err).__name__}: {err}",
            )
        if completion.cancelled or completion.finish_reason not in COMPLETED_FINISH_REASONS:
            return ProbeResult(
                request_id=request_id,
                accepted=False,
                reason="stream did not finish successfully",
                completion=completion,
            )
        return ProbeResult(request_id=request_id, accepted=True, status=200, completion=completion)


__all__ = [
    "DEFAULT_CARD_WAIT_S",
    "PROBE_MESSAGES",
    "REJECTED_STATUS",
    "REQUEST_ID_PREFIX",
    "EngineProbe",
    "ProbeResult",
    "probe_context",
    "request_id",
]
