"""Deterministic fake vLLM + qr-sampler for runner tests (spec §5.2, §5.1 "stub engine").

``StubEngine.transport`` is an ``httpx.MockTransport`` serving:

* ``POST /v1/chat/completions`` — validates the body like qr-sampler would
  (``400`` for unknown ``qr_*`` keys in ``vllm_xargs``), then streams SSE
  chunks with ``logprobs`` / ``top_logprobs``, optional ``reasoning_content``
  (when ``chat_template_kwargs.enable_thinking``), a ``finish_reason`` chunk,
  a usage frame and ``[DONE]``. Output is a pure function of ``qr_seed`` when
  present, else of the ``request_id`` — so two runs of the same study produce
  identical bytes and the same seed yields the same text (D-6 replayability).
* ``GET /health/entropy`` — ``rpc_ok``, ``currently_degraded``,
  ``fallback_count``, ``source_type``; ``fallback_refs`` bump the counter while
  serving those requests, ``degrade_refs`` raise the degraded flag until the
  next health read after the request finished, so a taint lands on exactly
  the affected sample.

Knobs: ``hold`` keeps replies in flight until the test lets them go: every
request it names (``True`` for all, or a predicate on the request body) stops
before its first frame on an ``Event`` of its own; ``wait_held(n)`` waits, with
a bound, until ``n`` are held, and ``release(ref)``, ``release_all()``,
``stop_holding()`` and ``release_when(condition)`` let them go. No test keeps a
reply in flight by the clock. ``together=n`` makes the first ``n`` requests
(those ``together_if`` picks) wait for each other and then go at once, so a
test shows that ``n`` replies were in flight together. ``fail_refs``
(``500``), ``on_request`` (hook to drive ``RunControl`` from inside the
engine), and ``closed_early`` records streams the client closed before
completion (abort ⇒ engine-side sequence abort). ``open_now`` counts the
requests whose stream is open, by ``qr_entropy_source_type``, and ``peak_open``
keeps the largest number seen of each, so a test can say how many replies of a
source were ever in flight together.

``script`` makes one request misbehave the way a real engine or proxy can: it
is called with the request body and answers with a :class:`Reply` (an HTTP
status, a fixed text, another finish reason or none, a frame that is not JSON,
tokens without a log-probability, reasoning text), or ``None`` for the normal
deterministic reply.

``fallback_tokens`` makes chosen tokens of a request fall back: it maps a
``qr_request_id`` to the token positions whose log row carries
``entropy_is_fallback: true``, as qr-sampler marks a token it drew from its
fallback source. The id of a sample's first reply is its join key and that of
a reply generated in its place ends in ``@2`` or ``@3``
(``models.envelope.attempt_request_id``), so a test says which reply of a
sample falls back and how much. The engine-wide ``fallback_count`` rises by
the same number.

With ``token_log_dir`` set, a request that asks for its token log
(``qr_token_log``) gets one written under its ``qr_request_id``, as qr-sampler
writes it, with the fields the entropy server reports (spec 5.6): the serving
card or control (``entropy_device``), the control's ``keying``, the applied
``conditioning``, the draw's ``sample_mean`` and the reference fields. A seeded
draw is the keyed generator of spec 2.6, so the in-engine ``seeded_prng`` and
the server's ``qbert_prng_uniform`` give the same ``sample_mean`` and ``u_value``
for one seed and position, as the real route does. Knobs make the server
misbehave: ``devices`` (another serving source), ``keying``, ``conditioning``
(another applied string), ``fingerprints`` / ``window_draws`` (what a raw read
reports), ``cold_start`` (sliding asked, frozen applied) and ``route_broken``
(the server's control draws other bytes than the engine). Every token row
carries ``choice_entropy`` (ln 2 for the two equal candidates), as qr-sampler
writes it; ``choice_entropy=None`` writes rows without it, as older logs are.

Freezes (spec 7.5): ``freezes`` maps a request id to ``(k, seconds)``. The
stream of that request holds back before token ``k`` for that long, while the
health route reports ``interactive_active: true`` and ``research_frozen`` (the
number of requests held back); its token log gets the freeze row
``{"event": "freeze", "token_index": k, "frozen_ms": ...}`` before token
``k``'s row, as qr-sampler writes it. ``stalls`` does the same silence without
a freeze (the health route reports none), and ``health_down`` makes the
health route answer ``503``.

Engine sharing: the health route carries the block ``engine`` (``engine``;
``None`` for an engine whose qr-sampler is older than the block), and
``GET /metrics`` answers Prometheus text with ``vllm:cache_config_info``
(``kv_blocks`` x ``block_size``), ``vllm:num_requests_waiting``,
``vllm:num_requests_running``, ``vllm:num_preemptions_total``
(``preemptions``, which a test may raise) and ``vllm:kv_cache_usage_perc``;
``metrics_down`` makes it answer ``503``. ``queue_waits`` maps a request id to
seconds that request holds back before its first token while the engine
reports one request waiting more, as a request does that waits in vLLM's
queue for a slot. ``resumes`` maps a request id to the token positions before
which its token log gets a resume row ``{"event": "resume", "token_index": k}``,
as qr-sampler writes it for a reply the engine preempted and added again.

``StubJudge`` is the Anthropic Messages API twin: ``SCORE: <n>`` derived from
the user text, with ``fail_first`` calls answering ``500``. Its ``script``
answers one call with a :class:`JudgeSay` (a status, a text, a stop reason).
The request the harness makes before the first generation is recognised by
its user text and kept in ``preflights``, apart from the judgements in
``calls``.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

#: Per-request ``qr_*`` keys the real plugin accepts (mirror of qr-sampler's allowlist).
ALLOWED_QR_KEYS: frozenset[str] = frozenset(
    {
        "qr_entropy_source_type",
        "qr_preset",
        "qr_seed",
        "qr_bypass",
        "qr_bias_epsilon",
        "qr_population_mean",
        "qr_population_std",
        "qr_signal_amplifier_type",
        "qr_zscore_calibration_samples",
        "qr_entropy_prefetch",
        "qr_sample_count",
        "qr_conditioning_mode",
        "qr_conditioning_key",
        "qr_conditioning_discard_bits",
        "qr_reference",
        "qr_entropy_card",
        "qr_top_p",
        "qr_min_p_base",
        "qr_fixed_temperature",
        "qr_temperature_strategy",
        "qr_token_log",
        "qr_request_id",
        "qr_request_class",
    }
)

WORDS = (
    "quantum", "entropy", "branch", "observer", "stream", "token", "sample", "field",
    "signal", "noise", "measure", "choice", "path", "collapse", "coherent", "random",
)  # fmt: skip


#: ``Reply.finish`` value that keeps the finish reason the stub would give.
DEFAULT_FINISH = "default"
#: User text of the request the harness makes before the first generation
#: (``runner.judge_phase.PREFLIGHT_USER``; a test pins that they are equal).
PREFLIGHT_USER = "Reply with the single word OK."


@dataclass(frozen=True)
class Reply:
    """How the engine answers one request when a test scripts it."""

    #: Not 200: the request is answered with this status and ``error_body``.
    status: int = 200
    error_body: str = "stub engine failure"
    #: The visible reply, split into tokens at spaces. ``None`` keeps the seeded words.
    text: str | None = None
    #: ``None`` ends the stream without a finish reason.
    finish: str | None = DEFAULT_FINISH
    #: Reasoning text, sent before the reply as ``reasoning_content``.
    thinking: str | None = None
    #: Put a ``data:`` line that is not JSON after the first token.
    malformed: bool = False
    #: Send the tokens without a ``logprob`` key.
    drop_logprob: bool = False


def _seed_for(body: dict[str, Any]) -> int:
    xargs = body.get("vllm_xargs") or {}
    if isinstance(xargs.get("qr_seed"), int):
        return int(xargs["qr_seed"])
    key = str(body.get("request_id") or json.dumps(body.get("messages"), sort_keys=True))
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


def _sse(obj: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n"


#: The longest a held stream waits for its release: a bound for a failing test, never reached by a passing one.
HOLD_TIMEOUT_S = 60.0


def _wait_or_fail(event: threading.Event, what: str) -> None:
    if not event.wait(HOLD_TIMEOUT_S):
        raise AssertionError(f"the stub engine waited {HOLD_TIMEOUT_S} s for {what}")


#: A silence before one frame: ``(seconds, on_start, on_end)``.
Pause = tuple[float, Callable[[], None], Callable[[], None]]


class _FrameStream(httpx.SyncByteStream):
    """Yields SSE frames, held or paused where a test asks; records early close."""

    def __init__(
        self,
        frames: list[bytes],
        on_close_early: Callable[[], None],
        pauses: Mapping[int, Pause] | None = None,
        gate: Callable[[], None] | None = None,
    ) -> None:
        self._frames = frames
        self._on_close_early = on_close_early
        self._pauses = dict(pauses or {})
        self._gate = gate
        self._done = False

    def __iter__(self) -> Iterator[bytes]:
        if self._gate is not None:
            self._gate()
        for index, frame in enumerate(self._frames):
            pause = self._pauses.get(index)
            if pause is not None:
                seconds, on_start, on_end = pause
                on_start()
                try:
                    time.sleep(seconds)
                finally:
                    on_end()
            yield frame
        self._done = True

    def close(self) -> None:
        if not self._done:
            self._on_close_early()


#: The serving source each wire source type reports, as Qbert0G names it.
SERVER_DEVICES: dict[str, str] = {
    "quantum_grpc": "dragonfly-0",
    "qbert_prng_uniform": "prng_uniform",
    "qbert_prng_resample": "prng_resample",
    "qbert_prng_markov": "prng_markov",
}
#: Standard deviation of one uniform byte (the ideal reference).
BYTE_STD = math.sqrt((256**2 - 1) / 12)
#: Draw size when the request names none (qr-sampler's default).
DEFAULT_SAMPLE_COUNT = 4800
#: qr-sampler's ``TOKEN_LOG_VERSION`` and what a healthy engine says of its entropy server.
TOKEN_LOG_VERSION = 2
DEFAULT_ENTROPY_SERVER: Mapping[str, Any] = {"api_level": 2, "version": "1.1.0"}
#: What a qr-sampler with the block reports of the engine: the box's 16 slots, priority queue, no freeze.
DEFAULT_ENGINE: dict[str, Any] = {
    "max_num_seqs": 16,
    "scheduling_policy": "priority",
    "freeze": False,
}
#: KV cache blocks of one token each: the box's capacity as its engine logged it on 13 December 2026.
DEFAULT_KV_BLOCKS = 246_813


def keyed_block(seed: int, position: int, n: int) -> bytes:
    """The keyed generator of spec 2.6: ``n`` bytes for ``(seed, position)``."""
    gen = np.random.Generator(np.random.Philox(key=seed, counter=[0, 0, 0, position]))
    return gen.bytes(n)


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def ref_of(body: Mapping[str, Any]) -> str:
    """The sample ref (with its ``@attempt``) a request body was sent for, without the run id."""
    return _without_run(str(body.get("request_id")))


def _without_run(request_id: str) -> str:
    """The sample ref (with its ``@attempt``) of a request id: the ``<run_id>:`` the harness
    puts first is cut, so a test names a request by its sample ref and two runs of one
    study draw the same stub replies."""
    return request_id.split(":", 1)[1] if ":" in request_id else request_id


class StubEngine:
    def __init__(
        self,
        *,
        n_tokens: int = 6,
        hold: bool | Callable[[dict[str, Any]], bool] = False,
        together: int = 0,
        together_if: Callable[[dict[str, Any]], bool] | None = None,
        fail_refs: Iterable[str] = (),
        fallback_refs: Iterable[str] = (),
        degrade_refs: Iterable[str] = (),
        on_request: Callable[[dict[str, Any]], None] | None = None,
        allowed_qr_keys: frozenset[str] = ALLOWED_QR_KEYS,
        source_type: str = "quantum_grpc",
        script: Callable[[dict[str, Any]], Reply | None] | None = None,
        token_log_dir: Path | None = None,
        devices: Mapping[str, str] | None = None,
        keying: str | None = None,
        conditioning: str | None = None,
        fingerprints: Mapping[str, str] | None = None,
        window_draws: int = 4096,
        cold_start: bool = False,
        route_broken: bool = False,
        freezes: Mapping[str, tuple[int, float]] | None = None,
        stalls: Mapping[str, tuple[int, float]] | None = None,
        health_down: bool = False,
        choice_entropy: float | None = math.log(2),
        log_version: int | None = TOKEN_LOG_VERSION,
        sampler_version: str | None = "0.9.0+stub",
        entropy_server: Mapping[str, Any] | None = DEFAULT_ENTROPY_SERVER,
        routed_source: str | None = None,
        fallback_tokens: Mapping[str, Iterable[int]] | None = None,
        engine: Mapping[str, Any] | None = DEFAULT_ENGINE,
        kv_blocks: int | None = DEFAULT_KV_BLOCKS,
        block_size: int = 1,
        preemptions: int = 0,
        max_model_len: int | None = None,
        metrics_down: bool = False,
        queue_waits: Mapping[str, float] | None = None,
        resumes: Mapping[str, Iterable[int]] | None = None,
    ) -> None:
        self.n_tokens = n_tokens
        self.hold = hold
        self.together = together
        self.together_if = together_if
        #: ``qr_request_id`` (or the body's seed) -> the ``Event`` its stream waits on.
        self._holds: dict[str, threading.Event] = {}
        self._held_now: set[str] = set()
        self._together_seen = 0
        self._together_go = threading.Event()
        self._held_changed = threading.Condition()
        self.fail_refs = set(fail_refs)
        self.fallback_refs = set(fallback_refs)
        self.degrade_refs = set(degrade_refs)
        self.on_request = on_request
        self.allowed_qr_keys = allowed_qr_keys
        self.source_type = source_type
        self.script = script
        self.token_log_dir = token_log_dir
        self.devices = {**SERVER_DEVICES, **(devices or {})}
        self.keying = keying
        self.conditioning = conditioning
        self.fingerprints = dict(fingerprints or {})
        self.window_draws = window_draws
        self.cold_start = cold_start
        self.route_broken = route_broken
        self.freezes = dict(freezes or {})
        self.stalls = dict(stalls or {})
        self.health_down = health_down
        #: The engine's ``/health`` answers 503: the process is there and the engine is not.
        self.engine_down = False
        self.choice_entropy = choice_entropy
        # What the engine says of itself (GET /health/entropy) and writes at the
        # head of a token log. ``log_version=None`` is a qr-sampler from before
        # the header: no header row, no versions on the health route.
        self.log_version = log_version
        self.sampler_version = sampler_version
        self.entropy_server = dict(entropy_server) if entropy_server is not None else None
        #: A lane the engine routes every request to, whatever it asked for.
        self.routed_source = routed_source
        #: ``qr_request_id`` -> token positions the engine drew from its fallback source.
        self.fallback_tokens = {
            ref: frozenset(positions) for ref, positions in (fallback_tokens or {}).items()
        }
        self.engine = dict(engine) if engine is not None else None
        self.kv_blocks = kv_blocks
        #: The context length ``GET /v1/models`` names; ``None``: the route answers 404.
        self.max_model_len = max_model_len
        self.block_size = block_size
        #: The engine's ``vllm:num_preemptions_total``; a test raises it to stand for preemptions.
        self.preemptions = preemptions
        self.metrics_down = metrics_down
        self.queue_waits = dict(queue_waits or {})
        self.resumes = {ref: sorted(set(ks)) for ref, ks in (resumes or {}).items()}
        self.waiting_now = 0
        self.metrics_reads = 0
        self.frozen_now = 0
        self.requests: list[dict[str, Any]] = []
        self.closed_early: set[str] = set()
        self.health_reads = 0
        self.fallback_count = 0
        self._degraded_pending: set[str] = set()
        self._in_flight: set[str] = set()
        #: Requests whose stream is open, and the most there ever were, by wire source.
        self.open_now: Counter[str] = Counter()
        self.peak_open: Counter[str] = Counter()
        self._open_source: dict[str, str] = {}
        self._lock = threading.Lock()

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    @property
    def request_ids(self) -> list[str]:
        """The sample ref (with its ``@attempt``) of every request, without the run id."""
        return [ref_of(b) for b in self.requests]

    # ── routing ───────────────────────────────────────────────────────────

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health/entropy" and request.method == "GET":
            return self._health()
        if request.url.path == "/metrics" and request.method == "GET":
            return self._metrics()
        if request.url.path == "/health" and request.method == "GET":
            # The engine's own liveness route, which the run's watchdog asks.
            return httpx.Response(503 if self.engine_down else 200)
        if request.url.path == "/v1/chat/completions" and request.method == "POST":
            return self._chat(request)
        if request.url.path == "/v1/models" and self.max_model_len is not None:
            return httpx.Response(
                200, json={"data": [{"id": "qr-llm", "max_model_len": self.max_model_len}]}
            )
        return httpx.Response(404, json={"error": {"message": "not found"}})

    def _health(self) -> httpx.Response:
        if self.health_down:
            with self._lock:
                self.health_reads += 1
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        with self._lock:
            self.health_reads += 1
            degraded = bool(self._degraded_pending)
            # clear flags whose request already finished (they were observed once)
            self._degraded_pending = {r for r in self._degraded_pending if r in self._in_flight}
            body = {
                "rpc_ok": True,
                "currently_degraded": degraded,
                "fallback_count": self.fallback_count,
                "source_type": self.source_type,
                "interactive_active": self.frozen_now > 0,
                "research_frozen": self.frozen_now,
            }
            if self.log_version is not None:
                body["sampler_version"] = self.sampler_version
                body["token_log_version"] = self.log_version
                body["entropy_server"] = self.entropy_server
                body["engine"] = self.engine
        return httpx.Response(200, json=body)

    def _metrics(self) -> httpx.Response:
        """``GET /metrics``: the five numbers of vLLM the harness reads, as Prometheus text."""
        with self._lock:
            self.metrics_reads += 1
            if self.metrics_down:
                return httpx.Response(503, text="unavailable")
            labels = 'engine="0",model_name="qr-llm"'
            lines = ["# HELP vllm:num_requests_running Requests running.", "# TYPE x gauge"]
            if self.kv_blocks is not None:
                lines.append(
                    f'vllm:cache_config_info{{block_size="{self.block_size}",'
                    f'num_gpu_blocks="{self.kv_blocks}",{labels}}} 1.0'
                )
            lines += [
                f"vllm:num_requests_running{{{labels}}} {float(len(self._in_flight))}",
                f"vllm:num_requests_waiting{{{labels}}} {float(self.waiting_now)}",
                f"vllm:num_preemptions_total{{{labels}}} {float(self.preemptions)}",
                f"vllm:kv_cache_usage_perc{{{labels}}} 0.0",
            ]
        return httpx.Response(200, text="\n".join(lines) + "\n")

    def _chat(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        ref = _without_run(str(body.get("request_id") or _seed_for(body)))
        with self._lock:
            self.requests.append(body)
        problems = self._validate(body)
        if problems:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "; ".join(problems),
                        "type": "invalid_request_error",
                        "code": 400,
                    }
                },
            )
        if self.on_request is not None:
            self.on_request(body)
        if ref in self.fail_refs:
            return httpx.Response(500, json={"error": {"message": "stub engine failure"}})
        reply = self.script(body) if self.script is not None else None
        if reply is not None and reply.status != 200:
            return httpx.Response(reply.status, json={"error": {"message": reply.error_body}})
        with self._lock:
            self._in_flight.add(ref)
            source = str((body.get("vllm_xargs") or {}).get("qr_entropy_source_type"))
            self._open_source[ref] = source
            self.open_now[source] += 1
            self.peak_open[source] = max(self.peak_open[source], self.open_now[source])
            if ref in self.fallback_refs:
                self.fallback_count += 1
            if ref in self.degrade_refs:
                self._degraded_pending.add(ref)
        # Subclasses in other tests override ``_frames(body)``; only a scripted
        # request needs the second argument.
        frames = self._frames(body) if reply is None else self._frames(body, reply)
        self._write_token_log(body, reply)

        def on_close_early() -> None:
            with self._lock:
                self.closed_early.add(ref)
                self._closed(ref)

        stream = _FrameStreamFinishing(
            frames,
            on_close_early,
            lambda: self._finish(ref),
            pauses=self._pauses(body, reply, ref),
            gate=self._hold_gate(body, ref),
        )
        return httpx.Response(200, stream=stream, headers={"content-type": "text/event-stream"})

    # ── holding replies in flight ─────────────────────────────────────────

    def _hold_gate(self, body: dict[str, Any], ref: str) -> Callable[[], None] | None:
        """What the stream of ``ref`` waits on before its first frame, if anything."""
        if self.together and (self.together_if is None or self.together_if(body)):
            with self._lock:
                self._together_seen += 1
                last = self._together_seen == self.together
                mine = self._together_seen <= self.together
            if last:
                self._together_go.set()
            if mine:
                return lambda: _wait_or_fail(
                    self._together_go, f"{self.together} requests together"
                )
        held = self.hold(body) if callable(self.hold) else self.hold
        if not held:
            return None
        event = threading.Event()
        with self._held_changed:
            self._holds[ref] = event
            self._held_now.add(ref)
            self._held_changed.notify_all()

        def wait() -> None:
            try:
                _wait_or_fail(event, f"the release of {ref}")
            finally:
                with self._held_changed:
                    self._held_now.discard(ref)
                    self._held_changed.notify_all()

        return wait

    @property
    def held(self) -> list[str]:
        """The requests whose stream waits for its release now, in no order."""
        with self._held_changed:
            return sorted(self._held_now)

    def wait_held(self, n: int, timeout: float = HOLD_TIMEOUT_S) -> list[str]:
        """Wait until ``n`` requests are held at once; their refs. Fails after ``timeout``."""
        with self._held_changed:
            if not self._held_changed.wait_for(lambda: len(self._held_now) >= n, timeout):
                raise AssertionError(
                    f"{len(self._held_now)} requests held after {timeout} s, expected {n}"
                )
            return sorted(self._held_now)

    def release(self, ref: str) -> None:
        with self._held_changed:
            self._holds[ref].set()

    def release_all(self) -> None:
        """Let every held stream go; requests that come later are still held."""
        with self._held_changed:
            for event in self._holds.values():
                event.set()

    def stop_holding(self) -> None:
        """Let every held stream go and hold no later request."""
        self.hold = False
        self.release_all()

    def release_when(self, condition: Callable[[], bool]) -> None:
        """Stop holding, from a thread of its own, once ``condition`` holds (a backend shutdown
        that has cancelled the run's streams, say); fails the held streams after the bound."""

        def watch() -> None:
            deadline = time.monotonic() + HOLD_TIMEOUT_S
            while not condition() and time.monotonic() < deadline:
                time.sleep(0.005)
            self.stop_holding()

        threading.Thread(target=watch, daemon=True).start()

    def _pauses(self, body: dict[str, Any], reply: Reply | None, ref: str) -> dict[int, Pause]:
        """The silences of this request's stream, by the frame they come before."""
        thinking = bool((body.get("chat_template_kwargs") or {}).get("enable_thinking"))
        first_token = (2 if thinking else 0) + (1 if reply is not None and reply.thinking else 0)
        malformed = reply is not None and reply.malformed
        pauses: dict[int, Pause] = {}

        def frozen(delta: int) -> Callable[[], None]:
            def change() -> None:
                with self._lock:
                    self.frozen_now += delta

            return change

        def nothing() -> None:
            return None

        wait = self.queue_waits.get(ref)
        if wait is not None:

            def queued(delta: int) -> Callable[[], None]:
                def change() -> None:
                    with self._lock:
                        self.waiting_now += delta

                return change

            pauses[first_token] = (wait, queued(1), queued(-1))
        freeze = self.freezes.get(ref)
        if freeze is not None:
            k, seconds = freeze
            index = first_token + k + (1 if malformed and k > 0 else 0)
            pauses[index] = (seconds, frozen(1), frozen(-1))
        stall = self.stalls.get(ref)
        if stall is not None:
            k, seconds = stall
            index = first_token + k + (1 if malformed and k > 0 else 0)
            pauses[index] = (seconds, nothing, nothing)
        return pauses

    def _finish(self, ref: str) -> None:
        with self._lock:
            self._closed(ref)

    def _closed(self, ref: str) -> None:
        """The stream of ``ref`` has ended; the lock is held."""
        self._in_flight.discard(ref)
        source = self._open_source.pop(ref, None)
        if source is not None:
            self.open_now[source] -= 1

    def _validate(self, body: dict[str, Any]) -> list[str]:
        problems: list[str] = []
        if not isinstance(body.get("messages"), list) or not body["messages"]:
            problems.append("messages required")
        xargs = body.get("vllm_xargs")
        if xargs is not None:
            if not isinstance(xargs, dict):
                problems.append("vllm_xargs must be an object")
            else:
                unknown = sorted(k for k in xargs if k not in self.allowed_qr_keys)
                if unknown:
                    problems.append(f"unknown qr_* keys: {unknown}")
                if xargs.get("qr_bypass") and "qr_seed" in xargs:
                    problems.append("qr_seed is not allowed with qr_bypass")
        return problems

    # ── token log (spec 5.6) ──────────────────────────────────────────────

    def fingerprint_of(self, device: str) -> str:
        """The fingerprint hash the server reports for ``device``."""
        return self.fingerprints.get(device) or hashlib.sha256(device.encode()).hexdigest()

    def _write_token_log(self, body: dict[str, Any], reply: Reply | None) -> None:
        xargs = body.get("vllm_xargs") or {}
        if self.token_log_dir is None or not xargs.get("qr_token_log"):
            return
        n = self._token_count(body, reply)
        rows = [self.token_row(xargs, i) for i in range(n)]
        fell_back = self.fallback_tokens.get(
            _without_run(str(xargs.get("qr_request_id"))), frozenset()
        )
        for row in rows:
            if row["token_index"] in fell_back:
                row["entropy_is_fallback"] = True
        if fell_back:
            with self._lock:
                self.fallback_count += sum(1 for row in rows if row["entropy_is_fallback"])
        freeze = self.freezes.get(ref_of(body))
        if freeze is not None:
            k, seconds = freeze
            event = {"event": "freeze", "token_index": k, "frozen_ms": int(seconds * 1000)}
            rows.insert(min(k, len(rows)), event)
        for k in reversed(self.resumes.get(ref_of(body), [])):
            at = next((i for i, row in enumerate(rows) if row.get("token_index") == k), len(rows))
            rows.insert(at, {"event": "resume", "token_index": k})
        if self.log_version is not None:
            rows.insert(0, self.header_row(xargs))
        name = str(xargs.get("qr_request_id") or body.get("request_id")).replace("/", "__")
        self.token_log_dir.mkdir(parents=True, exist_ok=True)
        lines = "".join(json.dumps(row) + "\n" for row in rows)
        (self.token_log_dir / f"{name}.jsonl").write_text(lines, encoding="utf-8", newline="\n")

    def _token_count(self, body: dict[str, Any], reply: Reply | None) -> int:
        if reply is not None and reply.text is not None:
            return len(reply.text.split(" ")) if reply.text else 0
        max_tokens = int(body.get("max_tokens") or self.n_tokens)
        return min(self.n_tokens, max_tokens) if max_tokens > 0 else self.n_tokens

    def header_row(self, xargs: Mapping[str, Any]) -> dict[str, Any]:
        """The first line of a token log, as qr-sampler writes it for this request."""
        return {
            "event": "header",
            "log_version": self.log_version,
            "sampler_version": self.sampler_version,
            "entropy_source": self.routed_source
            or str(xargs.get("qr_entropy_source_type", "quantum_grpc")),
        }

    def token_row(self, xargs: Mapping[str, Any], index: int) -> dict[str, Any]:
        """One token's row as qr-sampler writes it for this request."""
        source = str(xargs.get("qr_entropy_source_type", "quantum_grpc"))
        count = int(xargs.get("qr_sample_count") or DEFAULT_SAMPLE_COUNT)
        seed = xargs.get("qr_seed")
        server = source in SERVER_DEVICES
        device = (
            str(xargs.get("qr_entropy_card") or self.devices[source])
            if source == "quantum_grpc"
            else self.devices.get(source)
        )
        if isinstance(seed, int) and source in ("seeded_prng", "qbert_prng_uniform"):
            block = keyed_block(seed, index, count)
            if server and self.route_broken:
                block = keyed_block(seed + 1, index, count)
        else:
            digest = hashlib.sha256(
                f"{_without_run(str(xargs.get('qr_request_id')))}/{index}".encode()
            ).digest()
            block = np.random.default_rng(int.from_bytes(digest[:8], "big")).bytes(count)
        mean = float(np.frombuffer(block, dtype=np.uint8).mean())
        reference = str(xargs.get("qr_reference") or "ideal")
        raw = xargs.get("qr_conditioning_mode", "raw") == "raw"
        ref_mean = float(xargs.get("qr_population_mean", 127.5))
        # The engine's default is one uniform byte's; a study with a
        # conditioning block pins the same value.
        ref_se = float(xargs.get("qr_population_std", BYTE_STD)) / math.sqrt(count)
        applied = reference
        tracked = server and raw and device is not None
        z = (mean - 127.5) / ref_se
        if reference in ("frozen", "sliding") and tracked:
            applied = "frozen" if (reference == "sliding" and self.cold_start) else reference
            ref_mean = 127.5
        u = min(max(_phi((mean - ref_mean) / ref_se), 1e-12), 1 - 1e-12)
        row: dict[str, Any] = {
            "token_index": index,
            "token_id": 100 + index,
            "timestamp_ns": 1_000 + index,
            "u_value": u,
            "cdf_lo": 0.0,
            "cdf_hi": 1.0,
            "token_rank": 0,
            "token_prob": 0.5,
            "temperature_used": 1.0,
            "min_p_used": 0.0,
            "num_candidates": 2,
            "entropy_is_fallback": False,
            "sample_mean": mean,
            "sample_count": count,
            "entropy_device": device,
            "keying": (
                (self.keying or ("seed" if isinstance(seed, int) else "reply"))
                if server and source != "quantum_grpc"
                else None
            ),
            "ref_kind": reference,
            "ref_applied": applied,
            "ref_mean": ref_mean,
            "ref_se": ref_se,
            "z_frozen": z if tracked else None,
            "z_sliding": z if tracked else None,
            "ref_fingerprint": self.fingerprint_of(device) if tracked and device else None,
            "ref_window": self.window_draws if tracked else None,
            "ref_fill": (self.window_draws // 2 if self.cold_start else self.window_draws)
            if tracked
            else None,
        }
        if self.choice_entropy is not None:
            # Two equal candidates: ln 2 nats. ``None`` writes a log as
            # qr-sampler did before it reported the field.
            row["choice_entropy"] = self.choice_entropy
        if not raw and server:
            row["conditioning"] = self.conditioning or (
                f"aes128;{str(xargs.get('qr_conditioning_key')).lower()};"
                f"{xargs.get('qr_conditioning_discard_bits')}"
            )
        return row

    # ── content ───────────────────────────────────────────────────────────

    def _frames(self, body: dict[str, Any], reply: Reply | None = None) -> list[bytes]:
        rng = random.Random(_seed_for(body))  # noqa: S311 - deterministic fixture, not crypto
        max_tokens = int(body.get("max_tokens") or self.n_tokens)
        n = min(self.n_tokens, max_tokens) if max_tokens > 0 else self.n_tokens
        thinking = bool((body.get("chat_template_kwargs") or {}).get("enable_thinking"))
        want_logprobs = bool(body.get("logprobs"))
        cid = f"chatcmpl-{rng.getrandbits(32):08x}"
        frames: list[bytes] = []
        if thinking:
            for piece in ("considering the prompt", "answering"):
                frames.append(_chunk(cid, body, {"reasoning_content": piece + " "}))
        if reply is not None and reply.thinking:
            frames.append(_chunk(cid, body, {"reasoning_content": reply.thinking}))
        scripted: list[str] | None = None
        if reply is not None and reply.text is not None:
            pieces = reply.text.split(" ") if reply.text else []
            scripted = [piece if i == 0 else " " + piece for i, piece in enumerate(pieces)]
            n = len(scripted)
        for i in range(n):
            word = rng.choice(WORDS)
            text = word if i == 0 else " " + word
            if scripted is not None:
                text = scripted[i]
            delta = {"content": text}
            logprobs = None
            if want_logprobs:
                lp = -rng.random() * 3
                alts = [[rng.choice(WORDS), lp - rng.random()] for _ in range(3)]
                entry: dict[str, Any] = {
                    "token": text,
                    "logprob": lp,
                    "top_logprobs": [{"token": text, "logprob": lp}]
                    + [{"token": t, "logprob": lp_alt} for t, lp_alt in alts],
                }
                if reply is not None and reply.drop_logprob:
                    del entry["logprob"]
                logprobs = {"content": [entry]}
            frames.append(_chunk(cid, body, delta, logprobs=logprobs))
            if i == 0 and reply is not None and reply.malformed:
                frames.append(b'data: {"id": "chatcmpl-cut", "choices": [{"delta": {"cont\n\n')
        finish: str | None = "length" if n >= max_tokens > 0 else "stop"
        if reply is not None and reply.finish != DEFAULT_FINISH:
            finish = reply.finish
        if finish is not None:
            frames.append(_chunk(cid, body, {}, finish_reason=finish))
        prompt_tokens = sum(len(str(m.get("content", ""))) // 4 for m in body["messages"])
        frames.append(
            _sse(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "model": body.get("model"),
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": n + (2 if thinking else 0),
                        "total_tokens": prompt_tokens + n,
                    },
                }
            )
        )
        frames.append(b"data: [DONE]\n\n")
        return frames


class _FrameStreamFinishing(_FrameStream):
    def __init__(
        self,
        frames: list[bytes],
        on_close_early: Callable[[], None],
        on_finish: Callable[[], None],
        pauses: Mapping[int, Pause] | None = None,
        gate: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(frames, on_close_early, pauses, gate)
        self._on_finish = on_finish

    def __iter__(self) -> Iterator[bytes]:
        yield from super().__iter__()
        self._on_finish()


def _chunk(
    cid: str,
    body: dict[str, Any],
    delta: dict[str, Any],
    *,
    logprobs: dict[str, Any] | None = None,
    finish_reason: str | None = None,
) -> bytes:
    choice: dict[str, Any] = {"index": 0, "delta": delta, "finish_reason": finish_reason}
    if logprobs is not None:
        choice["logprobs"] = logprobs
    return _sse(
        {
            "id": cid,
            "object": "chat.completion.chunk",
            "model": body.get("model"),
            "choices": [choice],
        }
    )


@dataclass(frozen=True)
class JudgeSay:
    """How the judge answers one call when a test scripts it."""

    #: Not 200: the call is answered with this status and ``error_body``.
    status: int = 200
    error_body: str = "stub judge failure"
    #: The reply text. ``None`` keeps the deterministic ``SCORE: <n>``.
    text: str | None = None
    stop_reason: str = "end_turn"
    #: The model id the reply names. ``None`` names the one that was asked for.
    model: str | None = None
    #: The ``retry-after`` header of an answer that is not 200.
    retry_after: str | None = None


class StubJudge:
    """Anthropic Messages API stub: deterministic ``SCORE: <n>`` per user text.

    ``fail_first`` makes the first N *distinct* samples (by user text) answer
    ``500`` on every attempt, so the client's retries cannot mask the failure.
    ``script`` is called with the request body of every call, the one before
    the first generation included, and answers with a :class:`JudgeSay` or
    ``None`` for the normal reply.
    """

    def __init__(
        self,
        *,
        fail_first: int = 0,
        script: Callable[[dict[str, Any]], JudgeSay | None] | None = None,
    ) -> None:
        self.fail_first = fail_first
        self.script = script
        self.calls: list[dict[str, Any]] = []
        #: Requests made before the first generation; not judgements of a sample.
        self.preflights: list[dict[str, Any]] = []
        #: The ``x-api-key`` of every request, in order.
        self.keys: list[str] = []
        self._failing: dict[str, None] = {}
        self._lock = threading.Lock()

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user = str(body["messages"][0]["content"])
        preflight = user == PREFLIGHT_USER
        with self._lock:
            self.keys.append(request.headers.get("x-api-key", ""))
            if preflight:
                self.preflights.append(body)
            else:
                self.calls.append(body)
                if user not in self._failing and len(self._failing) < self.fail_first:
                    self._failing[user] = None
            failing = user in self._failing
        if "x-api-key" not in request.headers:
            return httpx.Response(401, json={"error": {"message": "missing key"}})
        say = self.script(body) if self.script is not None else None
        if say is not None and say.status != 200:
            return httpx.Response(
                say.status,
                headers={"retry-after": say.retry_after} if say.retry_after else None,
                json={"error": {"type": "api_error", "message": say.error_body}},
            )
        if failing:
            return httpx.Response(500, json={"error": {"type": "api_error", "message": "boom"}})
        score = int(hashlib.sha256(user.encode("utf-8")).digest()[0]) % 10 + 1
        text = "OK" if preflight else f"Reasoning.\nSCORE: {score}"
        if say is not None and say.text is not None:
            text = say.text
        return httpx.Response(
            200,
            json={
                "id": "msg_stub",
                "type": "message",
                "role": "assistant",
                "model": (say.model if say is not None else None) or body.get("model"),
                "content": [{"type": "text", "text": text}],
                "stop_reason": say.stop_reason if say is not None else "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )


__all__ = [
    "ALLOWED_QR_KEYS",
    "SERVER_DEVICES",
    "JudgeSay",
    "Reply",
    "StubEngine",
    "StubJudge",
    "keyed_block",
]
