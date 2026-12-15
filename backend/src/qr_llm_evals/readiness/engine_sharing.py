"""How a study shares the engine with people, checked at readiness (engine sharing, items 1-3).

The engine runs the study's streams and four slots more for people. Beyond
four, a person's request waits in vLLM's priority queue and takes the next slot
that frees, ahead of research, because research sends a higher ``priority``
number (lower is sooner). No running reply is touched. Whether that holds
depends on settings in three places (the harness's env, the engine's env, the
engine's flags), so readiness reads what the engine reports of itself and says
in one sentence each what does not agree:

* ``QR_EVALS_PRIORITY`` at 0 or below: research is not behind people;
* the engine's slots (``engine.max_num_seqs`` of ``GET /health/entropy``) below
  the study's streams + :data:`SPARE_SLOTS`;
* a queue that is not ``priority``;
* a freeze that is on (archived, off on the box);
* an engine that does not report the block at all;
* the KV budget (``vllm:cache_config_info`` of ``/metrics``): the worst case of
  the study alone above the capacity, or less than :data:`PEOPLE_TOKENS` left
  for people.

These are cautions: they go into the report's warnings and never make an arm
unavailable. The one refusal is in :func:`~qr_llm_evals.readiness.gate.blocking`:
a limit on requests in flight above the engine's slots, because the surplus
requests would only queue inside the engine and the half-and-half rule of the
two lines would no longer describe what runs. What was read is stored with the
report (``ReadinessReport.engine``, ``kv_budget``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from qr_llm_evals.cards.schema import EvalCard
from qr_llm_evals.cards.token_limits import effective_max_tokens
from qr_llm_evals.client.metrics import EngineMetrics
from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.store.schema import EngineSettings, KvBudget

#: Slots the engine keeps for people beyond the study's streams (SHARED_MAX_NUM_SEQS = streams + 4).
SPARE_SLOTS: Final[int] = 4
#: The queue policy under which people go first.
PRIORITY_POLICY: Final[str] = "priority"
#: Tokens allowed for a prompt in the worst case. An assumption, not a measured length.
PROMPT_ALLOWANCE: Final[int] = 500
#: What is left for people below which the budget is cautioned: four chats of 8,000 tokens.
PEOPLE_TOKENS: Final[int] = SPARE_SLOTS * 8_000


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 1 else None


def read_engine(health: Any, *, max_inflight: int | None, priority: int) -> EngineSettings:
    """The block ``engine`` of a ``GET /health/entropy`` body, beside this backend's numbers."""
    body = health if isinstance(health, Mapping) else {}
    block = body.get("engine")
    if not isinstance(block, Mapping):
        return EngineSettings(reported=False, max_inflight=max_inflight, priority=priority)
    policy = block.get("scheduling_policy")
    freeze = block.get("freeze")
    return EngineSettings(
        reported=True,
        max_num_seqs=_int(block.get("max_num_seqs")),
        scheduling_policy=policy if isinstance(policy, str) and policy else None,
        freeze=freeze if isinstance(freeze, bool) else None,
        max_inflight=max_inflight,
        priority=priority,
    )


def largest_token_limit(study: StudyConfig, cards: Mapping[str, EvalCard]) -> int | None:
    """The largest token limit a reply of the study may reach; ``None`` when no eval generates."""
    limits = [
        effective_max_tokens(
            cards[selection.card_id],
            selection.overrides.max_tokens if selection.overrides is not None else None,
        )
        for selection in study.cards
        if selection.card_id in cards and cards[selection.card_id].generates
    ]
    return max(limits, default=None)


def kv_budget(
    metrics: EngineMetrics | None, streams: int | None, token_limit: int | None
) -> KvBudget | None:
    """The engine's KV capacity against ``streams`` x (``token_limit`` + a prompt)."""
    capacity = metrics.kv_capacity_tokens() if metrics is not None else None
    if capacity is None or not streams or not token_limit:
        return None
    worst = streams * (token_limit + PROMPT_ALLOWANCE)
    return KvBudget(
        capacity_tokens=capacity,
        streams=streams,
        largest_token_limit=token_limit,
        prompt_allowance=PROMPT_ALLOWANCE,
        worst_case_tokens=worst,
        left_tokens=capacity - worst,
    )


def cautions(engine: EngineSettings, budget: KvBudget | None, *, metrics_read: bool) -> list[str]:
    """One sentence for each setting that does not agree, in a fixed order."""
    out: list[str] = []
    if engine.priority is not None and engine.priority <= 0:
        out.append(
            f"QR_EVALS_PRIORITY is {engine.priority}: research is not behind people in the "
            "engine's queue (lower is sooner; the chat sends -100, the API keys -50 to 0). Set "
            "it above every interactive client, 100 on the box"
        )
    if not engine.reported:
        out.append(
            "the engine does not report its slots, queue policy or freeze (its qr-sampler is "
            "older than the block engine of GET /health/entropy), so they could not be "
            "checked against this backend's limit on requests in flight"
        )
    else:
        slots, streams = engine.max_num_seqs, engine.max_inflight
        if slots is not None and streams is not None and slots < streams + SPARE_SLOTS:
            out.append(
                f"the engine runs {slots} replies at once and this backend sends up to "
                f"{streams}: fewer than {SPARE_SLOTS} slots are left for people, so people will "
                "wait for the study's replies, or the study for theirs. Set the engine's "
                f"SHARED_MAX_NUM_SEQS to {streams + SPARE_SLOTS}"
            )
        if engine.scheduling_policy != PRIORITY_POLICY:
            out.append(
                "the engine orders the requests that wait by "
                f"{engine.scheduling_policy or 'a policy it does not report'}, not by priority: "
                "a person's request waits behind research in the order of arrival"
            )
        if engine.freeze:
            out.append(
                "the engine freezes research replies while a person's reply runs (the archived "
                "YieldingScheduler): the freezes of this run's replies are the ones to read"
            )
    if budget is not None:
        if budget.left_tokens < 0:
            out.append(
                f"a run of this study can need {budget.worst_case_tokens:,} tokens of the "
                f"engine's KV cache ({budget.streams} streams x ({budget.largest_token_limit:,} "
                f"+ {budget.prompt_allowance} for a prompt)) and the engine has "
                f"{budget.capacity_tokens:,}: replies will be preempted when they all run "
                "long. Lower QR_EVALS_MAX_INFLIGHT or the study's largest token limit"
            )
        elif budget.left_tokens < PEOPLE_TOKENS:
            out.append(
                f"with every stream of the study at its largest token limit, "
                f"{budget.left_tokens:,} tokens of the engine's KV cache are left for people, "
                f"fewer than {SPARE_SLOTS} chats of 8,000 tokens: a person's long chat can make "
                "the engine preempt a reply of the study"
            )
    elif not metrics_read:
        out.append(
            "the engine's metrics (GET /metrics, vllm:cache_config_info) could not be read, "
            "so the study's worst case was not checked against its KV cache"
        )
    return out


def context_too_short(engine: EngineSettings | None) -> str | None:
    """The refusal: a request of the study longer than the engine's context; else ``None``.

    The longest request is the largest token limit of the study's evals plus
    :data:`PROMPT_ALLOWANCE`. An engine with a shorter context answers 400 to
    every request of that eval, and the run stops hours in (AUDIT-2 A2-011).
    """
    if engine is None or engine.max_model_len is None or engine.largest_request_tokens is None:
        return None
    if engine.largest_request_tokens <= engine.max_model_len:
        return None
    return (
        f"the study's longest request ({engine.largest_request_tokens} tokens: its largest token "
        f"limit and a prompt of {PROMPT_ALLOWANCE}) is longer than the engine's context "
        f"(max_model_len {engine.max_model_len}), so the engine would refuse it. Raise the "
        "engine's --max-model-len or lower the eval's token limit"
    )


def inflight_above_slots(engine: EngineSettings | None) -> str | None:
    """The refusal: a limit on requests in flight above the engine's slots; else ``None``."""
    if engine is None or engine.max_num_seqs is None or engine.max_inflight is None:
        return None
    if engine.max_inflight <= engine.max_num_seqs:
        return None
    return (
        f"this backend's limit on requests in flight (QR_EVALS_MAX_INFLIGHT, "
        f"{engine.max_inflight}) is above what the engine runs at once ({engine.max_num_seqs}): "
        "the surplus requests would only wait inside the engine, and the two lines would not "
        "have the half of the streams each that the pre-registration states. Lower the limit "
        "or raise the engine's SHARED_MAX_NUM_SEQS"
    )


__all__ = [
    "PEOPLE_TOKENS",
    "PRIORITY_POLICY",
    "PROMPT_ALLOWANCE",
    "SPARE_SLOTS",
    "cautions",
    "context_too_short",
    "inflight_above_slots",
    "kv_budget",
    "largest_token_limit",
    "read_engine",
]
