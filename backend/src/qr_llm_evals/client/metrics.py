"""The engine's ``GET /metrics``: the few numbers of vLLM the harness reads (engine sharing).

vLLM publishes its state as Prometheus text. The harness reads five names and
nothing else:

* ``vllm:cache_config_info``: an info metric whose labels carry the KV cache's
  ``num_gpu_blocks`` and ``block_size``; their product is the capacity in
  tokens (readiness, the KV budget);
* ``vllm:num_requests_waiting``: requests in the engine's queue without a slot
  (the idle rule: a silent stream keeps waiting while it is above 0);
* ``vllm:num_requests_running``: requests that hold a slot;
* ``vllm:num_preemptions_total``: replies the engine took out of its batch
  because the KV cache ran out (counted at the start and the end of a run's
  generation; a caution, never a rule);
* ``vllm:kv_cache_usage_perc``: how full the KV cache is.

A gauge with labels (vLLM names the model and the engine) is summed over its
label sets. A name the engine does not publish is absent from the answer, and
an engine that cannot be reached gives ``None``: a reader decides what an
unknown value means. Layer 0: ``httpx`` and the standard library only.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

import httpx

#: The engine's metrics route.
METRICS_PATH: Final[str] = "/metrics"
#: vLLM's list of the models it serves, each with its ``max_model_len``.
MODELS_PATH: Final[str] = "/v1/models"
CACHE_CONFIG_INFO: Final[str] = "vllm:cache_config_info"
REQUESTS_WAITING: Final[str] = "vllm:num_requests_waiting"
REQUESTS_RUNNING: Final[str] = "vllm:num_requests_running"
PREEMPTIONS_TOTAL: Final[str] = "vllm:num_preemptions_total"
KV_CACHE_USAGE: Final[str] = "vllm:kv_cache_usage_perc"
#: The names :func:`parse_metrics` keeps; every other line of the text is skipped.
NAMES: Final[frozenset[str]] = frozenset(
    {CACHE_CONFIG_INFO, REQUESTS_WAITING, REQUESTS_RUNNING, PREEMPTIONS_TOTAL, KV_CACHE_USAGE}
)

#: ``name{labels} value`` or ``name value``; a timestamp after the value is ignored.
_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+(\S+)")
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')


@dataclass(frozen=True, slots=True)
class EngineMetrics:
    """What the engine's ``/metrics`` said: a value per name, and the labels of the cache info."""

    values: Mapping[str, float] = field(default_factory=dict)
    cache_config: Mapping[str, str] = field(default_factory=dict)

    def count(self, name: str) -> int | None:
        """The value of ``name`` as a whole number; ``None`` when it was not published."""
        value = self.values.get(name)
        return None if value is None else max(0, int(value))

    def kv_capacity_tokens(self) -> int | None:
        """``num_gpu_blocks`` x ``block_size`` of the cache info; ``None`` when either is absent."""
        try:
            blocks = int(float(self.cache_config["num_gpu_blocks"]))
            size = int(float(self.cache_config["block_size"]))
        except (KeyError, ValueError):
            return None
        return blocks * size if blocks > 0 and size > 0 else None


def parse_metrics(text: str) -> EngineMetrics:
    """The numbers of :data:`NAMES` in a Prometheus text."""
    values: dict[str, float] = {}
    cache_config: dict[str, str] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        found = _LINE.match(line)
        if found is None or found.group(1) not in NAMES:
            continue
        name, labels, raw = found.groups()
        try:
            value = float(raw)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        if name == CACHE_CONFIG_INFO:
            cache_config.update(_LABEL.findall(labels or ""))
            continue
        values[name] = values.get(name, 0.0) + value
    return EngineMetrics(values=values, cache_config=cache_config)


def fetch_metrics(
    origin: str, *, transport: httpx.BaseTransport | None = None, timeout: float = 2.0
) -> EngineMetrics | None:
    """``GET /metrics`` of the engine; ``None`` when it cannot be read."""
    url = origin.rstrip("/") + METRICS_PATH
    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            resp = client.get(url)
        if resp.status_code >= 400:
            return None
        return parse_metrics(resp.text)
    except httpx.HTTPError:
        return None


def max_model_len(body: object) -> int | None:
    """The smallest ``max_model_len`` of a ``GET /v1/models`` body; ``None`` when none is named."""
    data = body.get("data") if isinstance(body, Mapping) else None
    lengths = [
        item["max_model_len"]
        for item in (data if isinstance(data, list) else [])
        if isinstance(item, Mapping)
        and isinstance(item.get("max_model_len"), int)
        and not isinstance(item.get("max_model_len"), bool)
        and item["max_model_len"] >= 1
    ]
    return min(lengths, default=None)


def fetch_max_model_len(
    origin: str, *, transport: httpx.BaseTransport | None = None, timeout: float = 2.0
) -> int | None:
    """The engine's context length (:func:`max_model_len` of ``GET /v1/models``); ``None`` when
    it cannot be read."""
    url = origin.rstrip("/") + MODELS_PATH
    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            resp = client.get(url)
        if resp.status_code >= 400:
            return None
        return max_model_len(resp.json())
    except (httpx.HTTPError, ValueError):
        return None


class EngineQueueProbe:
    """``vllm:num_requests_waiting`` of the engine, or ``None`` when it cannot be read."""

    def __init__(
        self, origin: str, *, transport: httpx.BaseTransport | None = None, timeout: float = 2.0
    ) -> None:
        self._origin = origin
        self._transport = transport
        self._timeout = timeout

    def __call__(self) -> int | None:
        found = fetch_metrics(self._origin, transport=self._transport, timeout=self._timeout)
        return None if found is None else found.count(REQUESTS_WAITING)


__all__ = [
    "CACHE_CONFIG_INFO",
    "KV_CACHE_USAGE",
    "METRICS_PATH",
    "MODELS_PATH",
    "NAMES",
    "PREEMPTIONS_TOTAL",
    "REQUESTS_RUNNING",
    "REQUESTS_WAITING",
    "EngineMetrics",
    "EngineQueueProbe",
    "fetch_max_model_len",
    "fetch_metrics",
    "max_model_len",
    "parse_metrics",
]
