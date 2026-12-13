"""The engine's own report of its entropy source (``GET /health/entropy``).

The orchestrator asks before and after a quantum sample that has no token
records of its own, and a run reads the report once more at its end.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

ENTROPY_HEALTH_PATH = "/health/entropy"


@dataclass(frozen=True, slots=True)
class EntropyStatus:
    rpc_ok: bool
    currently_degraded: bool
    fallback_count: int
    source_type: str | None = None


class EntropyProbe:
    """``GET /health/entropy`` on the shared engine; ``None`` when unreachable."""

    def __init__(
        self, origin: str, *, transport: httpx.BaseTransport | None = None, timeout: float = 2.0
    ) -> None:
        self.url = origin.rstrip("/") + ENTROPY_HEALTH_PATH
        self._transport = transport
        self._timeout = timeout

    def probe(self) -> EntropyStatus | None:
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                resp = client.get(self.url)
            if resp.status_code >= 400:
                return None
            data = resp.json()
        except (httpx.HTTPError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        sampler = data.get("sampler")
        sampler = sampler if isinstance(sampler, dict) else {}
        # Deployed qr-sampler uses last_source_used and nested sampler health.
        source = data.get("last_source_used") or data.get("source_type")
        return EntropyStatus(
            rpc_ok=bool(data.get("rpc_ok", True)),
            currently_degraded=bool(
                data.get("currently_degraded", False) or sampler.get("currently_degraded", False)
            ),
            fallback_count=int(data.get("fallback_count", 0) or 0),
            source_type=None if source is None else str(source),
        )


def _probe_bad(status: EntropyStatus | None) -> bool:
    return status is None or status.currently_degraded or not status.rpc_ok


__all__ = ["ENTROPY_HEALTH_PATH", "EntropyProbe", "EntropyStatus"]
