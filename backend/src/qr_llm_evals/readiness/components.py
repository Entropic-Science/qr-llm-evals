"""Which sampler and which entropy server a study is about to run against (audit R-09).

The harness is one of three programs that have to agree: qr-sampler inside the
engine writes the token logs the harness reads, and Qbert0G serves the bytes
qr-sampler draws. Each of them changes on its own schedule. This module reads
what the engine says of itself and of its entropy server, decides whether this
harness can run a study against them, and says when they have changed under a
run.

The engine's ``GET /health/entropy`` carries the three facts:

* ``sampler_version``: the installed qr-sampler;
* ``token_log_version``: the layout of the token logs it writes, which the
  reader in :mod:`qr_llm_evals.tier0.acquire` requires
  (:data:`~qr_llm_evals.tier0.acquire.SUPPORTED_LOG_VERSIONS`);
* ``entropy_server``: ``{"api_level", "version"}`` as the server named itself
  in its latest answer to the engine's default lane, ``null`` before the first.

So the versions are read **after** the readiness probes have drawn from the
server, never before. A qr-sampler older than these keys reports none of them,
and every field of :class:`~qr_llm_evals.store.schema.Components` is then
``None``.

What is checked is what the harness depends on, not a version number: a
version says which release it was, a level says what it can do. Versions are
recorded; levels are required.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import httpx

from qr_llm_evals.cards.arm_roles import server_drawn
from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.store.schema import ArmReadiness, Components, ReadinessReport
from qr_llm_evals.tier0.acquire import SUPPORTED_LOG_VERSIONS

#: The path of the engine's health route (also ``readiness.check.ENTROPY_HEALTH_PATH``).
HEALTH_PATH: Final[str] = "/health/entropy"
#: SOURCE: Qbert0G ``server.py`` ``API_LEVEL``: the contract level of the draw
#: context (a reply's identity, its seed, its card, ``end_of_reply``). Every arm
#: that draws from the entropy server needs it: without it a control is not
#: keyed by its seed and a reply does not stay on one card.
REQUIRED_API_LEVEL: Final[int] = 2


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _number(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def read_components(health: Any) -> Components:
    """The components a ``GET /health/entropy`` body names; ``None`` for what it does not."""
    body = health if isinstance(health, Mapping) else {}
    server = body.get("entropy_server")
    server = server if isinstance(server, Mapping) else {}
    version = _number(body.get("token_log_version"))
    return Components(
        sampler_version=_text(body.get("sampler_version")),
        token_log_version=version if version else None,
        entropy_server_version=_text(server.get("version")),
        entropy_api_level=_number(server.get("api_level")),
    )


def fetch_health(
    origin: str, *, transport: httpx.BaseTransport | None = None, timeout: float = 5.0
) -> Any:
    """The body of the engine's ``GET /health/entropy``; ``None`` when it does not answer."""
    url = origin.rstrip("/") + HEALTH_PATH
    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            resp = client.get(url)
        if resp.status_code >= 400:
            return None
        return resp.json()
    except (httpx.HTTPError, ValueError):
        return None


def fetch_components(
    origin: str, *, transport: httpx.BaseTransport | None = None, timeout: float = 5.0
) -> Components:
    """Ask the engine what it is. An engine that does not answer names nothing."""
    return read_components(fetch_health(origin, transport=transport, timeout=timeout))


def _log_layout_problem(components: Components) -> str | None:
    readable = ", ".join(str(v) for v in sorted(SUPPORTED_LOG_VERSIONS))
    if components.token_log_version is None:
        return (
            "the engine does not say which token-log layout its qr-sampler writes: it is "
            f"older than the layout this harness reads ({readable}). Update qr-sampler in the "
            "engine"
        )
    if components.token_log_version not in SUPPORTED_LOG_VERSIONS:
        return (
            f"the engine's qr-sampler ({components.sampler_version or 'version not reported'}) "
            f"writes token logs of layout {components.token_log_version}; this harness reads "
            f"{readable}. Update the one that is behind"
        )
    return None


def _server_problem(components: Components) -> str | None:
    level = components.entropy_api_level
    if level is None:
        return (
            "the engine has not reported its entropy server: no answer from it has reached "
            "the engine's quantum lane since the engine started, or its qr-sampler is too "
            "old to report it"
        )
    if level < REQUIRED_API_LEVEL:
        return (
            f"the entropy server reports contract level {level}; an arm that draws from it "
            f"needs level {REQUIRED_API_LEVEL} (a reply's identity, seed and card)"
        )
    return None


def unmet(components: Components, study: StudyConfig) -> dict[str, str]:
    """The arms of ``study`` this engine cannot serve, each with the reason.

    * Every arm that samples through qr-sampler (a qr-server model, not greedy)
      needs a token-log layout this harness reads: its token records are built
      from that log, and a log of another layout would be refused sample by
      sample.
    * Every arm that draws from the entropy server also needs the server at
      :data:`REQUIRED_API_LEVEL`.

    A provider arm and a greedy arm pass through neither and are never named.
    """
    providers = {model.id: model.provider for model in study.models}
    layout = _log_layout_problem(components)
    server = _server_problem(components)
    out: dict[str, str] = {}
    for arm in study.arms:
        if providers.get(arm.model) != "qr_server" or arm.sampling == "greedy":
            continue
        if layout is not None:
            out[arm.id] = layout
        elif server is not None and server_drawn({"source": arm.source}):
            out[arm.id] = server
    return out


def apply(
    arms: Mapping[str, ArmReadiness], components: Components, study: StudyConfig
) -> dict[str, ArmReadiness]:
    """``arms`` with every arm of :func:`unmet` made unavailable, for its reason.

    An arm that is already unavailable keeps the reason it has.
    """
    out = dict(arms)
    for arm_id, reason in unmet(components, study).items():
        current = out.get(arm_id)
        if current is not None and current.available:
            out[arm_id] = current.model_copy(update={"available": False, "reason": reason})
    return out


#: The fields of :class:`Components` with the words a person reads for them.
_NAMES: Final[tuple[tuple[str, str], ...]] = (
    ("sampler_version", "qr-sampler"),
    ("token_log_version", "the token-log layout"),
    ("entropy_server_version", "the entropy server"),
    ("entropy_api_level", "the entropy server's contract level"),
)


def drift(before: Components | None, after: Components | None) -> str | None:
    """One sentence on what changed between two checks of one run, or ``None``.

    A run should be sampled by one sampler and one entropy server from its
    first token to its last. When a check finds others than the check before
    it, the run may still go on (the levels are checked apart), but the change
    belongs in the record: this sentence goes into the report's warnings.
    A side that was not recorded (a report from before the harness read the
    components) is not a change.
    """
    if before is None or after is None:
        return None
    changed = [
        f"{label} {getattr(before, name)!s} → {getattr(after, name)!s}"
        for name, label in _NAMES
        if getattr(before, name) is not None and getattr(before, name) != getattr(after, name)
    ]
    if not changed:
        return None
    return (
        "the engine's components changed since this run was last checked ("
        + "; ".join(changed)
        + "): the replies before and after were not sampled by the same software"
    )


def note_change(report: ReadinessReport, earlier: ReadinessReport | None) -> ReadinessReport:
    """``report`` with the sentence of :func:`drift` among its warnings, when there is one.

    ``earlier`` is the report the run went by until now. Whoever keeps a check
    that was made for a run calls this first, so the change is in the report
    the run goes on with and in the log of its checks. The sentence is added
    once: a report that already has it is returned as it is.
    """
    changed = drift(earlier.components if earlier is not None else None, report.components)
    if changed is None or changed in report.warnings:
        return report
    return report.model_copy(update={"warnings": [*report.warnings, changed]})


__all__ = [
    "HEALTH_PATH",
    "REQUIRED_API_LEVEL",
    "apply",
    "drift",
    "fetch_components",
    "fetch_health",
    "note_change",
    "read_components",
    "unmet",
]
