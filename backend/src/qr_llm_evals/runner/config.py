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
    max_inflight: int = 3
    priority: int = 0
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
    #: Start a run that is generated in matched sets although ``max_inflight`` is
    #: below what one set needs, so that its arms go out one after another. For a
    #: test that wants one request at a time, and for nothing else: the arms of
    #: such a run do not start together, which is what a pre-registration says
    #: they do. The service never sets it and no environment variable reaches it.
    allow_split_sets: bool = False


__all__ = ["RunnerConfig"]
