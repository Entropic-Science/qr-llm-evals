"""The process-level settings of the runner (not ``qr_llm_evals.config``, which reads the environment)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from qr_llm_evals.client.openai_client import DEFAULT_TIMEOUT_S
from qr_llm_evals.models.envelope import TOP_LOGPROBS


@dataclass(frozen=True, slots=True)
class RunnerConfig:
    """The process-level knobs the runner needs (from ``Settings`` + readiness)."""

    vllm_origin: str
    #: The streams of a run and the vLLM priority of its requests. No defaults: the
    #: service passes ``Settings.max_inflight`` and ``Settings.priority`` (12 and 100
    #: unless the env says otherwise), so no value of this class decides a run.
    max_inflight: int
    priority: int
    #: The priority of a supervised session's samples (``QR_EVALS_SESSION_PRIORITY``).
    session_priority: int = 0
    token_log_dir: str | None = None
    #: How long to wait for a sample's engine token log before using API logprobs.
    token_log_wait_s: float = 0.5
    determinism_tier: str = "none"
    repo_root: Path | None = None
    #: Per-token ``top_logprobs`` depth (``Settings.top_logprobs``); not a hard 20.
    top_logprobs: int = TOP_LOGPROBS
    #: Worker processes of the group phase (``Settings.group_workers``). 0 computes the
    #: group values in the run's own thread.
    group_workers: int = 0
    #: Judge calls under way at a time (``Settings.judge_concurrency``). The order in
    #: which replies are judged and stored is the schedule's whatever this is.
    judge_concurrency: int = 1
    #: How long an engine stream may stay silent before the engine is asked
    #: whether it froze the reply (spec 7.6); the client's read timeout.
    stream_idle_s: float = DEFAULT_TIMEOUT_S
    #: The longest freeze waited out (``QR_EVALS_FREEZE_MAX_S``); 0 = no limit.
    freeze_max_s: float = 0.0
    #: Start a run with a quantum arm although ``max_inflight`` is below 2 and
    #: leaves the quantum line no stream. The samples of all arms then stand in
    #: one line (prompt 1 of every arm, then prompt 2) and share the limit. For a
    #: test that wants one request at a time, and for nothing else: such a run
    #: does not have the two lines its pre-registration describes. The service
    #: never sets it and no environment variable reaches it.
    allow_shared_streams: bool = False


__all__ = ["RunnerConfig"]
