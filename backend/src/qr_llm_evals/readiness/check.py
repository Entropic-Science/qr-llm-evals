"""The readiness check (spec §2.7, PRD §7.4 step 1): ``run_readiness`` → ``ReadinessReport``.

Eight steps, in order, against the shared vLLM + qr-sampler on loopback:

1. ``GET /health/entropy`` — ``rpc_ok``, ``currently_degraded``, the
   ``fallback_count`` baseline (:class:`~qr_llm_evals.store.schema.EntropyHealth`).
2. Envelope dry-run — one ``max_tokens: 1`` request per arm; a ``400`` from
   qr-sampler's per-request validation makes the arm ``unavailable(reason)``.
   External-provider arms are not probed here (their BYO key arrives at launch).
3. Amplifier equivalence — the resolved ``qr_*`` dicts of all qr-llm arms may
   differ **only** in ``qr_entropy_source_type`` / ``qr_seed`` /
   ``qr_bias_epsilon`` / ``qr_population_mean`` (the bend of an ε arm);
   otherwise the study would compare pipelines, not entropy, and the check
   **refuses** (:class:`EquivalenceError`).
4. Determinism tier — :mod:`~qr_llm_evals.readiness.determinism`. The load is
   QRNG streams, as many at once as a run of the study has in flight on its
   quantum arms (:func:`~qr_llm_evals.readiness.server_route.quantum_streams`),
   at the study's draw size. Where the engine writes its token log the report
   says which card served each of them and whether a token of them fell back
   (``ReadinessReport.quantum_load``): the load of a run, tried before the run.
5. ``qr_token_log`` accepted **and** the log file appears under
   ``QR_EVALS_TOKEN_LOG_DIR`` ⇒ ``tier0_source=engine_log`` (DEP-1), else the
   degraded ``api_logprobs``; asked before step 4 generates, so that its load
   streams can be read. A bent ``qr_population_mean`` accepted on the seeded
   source ⇒ ε arms available (the stand-in for the DEP-2 epsilon hook).
6. Throughput probe (opt-in) — :mod:`~qr_llm_evals.readiness.throughput`. On a
   quantum arm it opens the same number of streams as step 4, so
   ``measured_tps`` is the rate of the study's quantum streams together.
7. The entropy server's route (spec 8.5, 9.3) —
   :mod:`~qr_llm_evals.readiness.server_route`: what the token rows of the
   server-drawn arms say (the card that served a quantum arm, the serving
   control and its keying, the applied conditioning, a raw arm's reference),
   the stricter equivalence of a quantum arm and its same-route controls, and
   the route test. A failure makes the arm unavailable; every result is in
   ``ReadinessReport.checks``. The report also says when ``max_inflight``
   leaves the quantum arms of the study no stream: the runner refuses to
   start such a run (``cards/schedule.inflight_problem``).
8. Prerequisites — what the selected evals need on this machine and it does not
   have (:mod:`~qr_llm_evals.readiness.prerequisites`). The report lists them;
   the check refuses nothing because of them.

The report is persisted through the store when a ``RunStore`` is given
(``readiness.json`` plus the ``readiness`` / ``tier0_source`` /
``determinism_tier`` fields of ``run.json``). A refused report is persisted
too — ``equivalence_ok=false`` is a finding worth keeping — and then raised.

Layer 2: imports ``config``, ``client``, ``models`` (layer 0), ``store`` and
``tier0`` (layer 1). Nothing here touches the process environment; build a
:class:`ReadinessConfig` via :meth:`ReadinessConfig.from_settings`.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import httpx

from qr_llm_evals.cards import result_checks
from qr_llm_evals.cards.arm_roles import QUANTUM_SOURCE
from qr_llm_evals.cards.loader import load_cards
from qr_llm_evals.cards.prerequisites import MissingPrerequisite
from qr_llm_evals.cards.schema import EvalCard
from qr_llm_evals.client.metrics import fetch_max_model_len, fetch_metrics
from qr_llm_evals.client.openai_client import OpenAIClient
from qr_llm_evals.config import Settings
from qr_llm_evals.models.envelope import (
    TOP_LOGPROBS,
    EnvelopeError,
    bent_population_mean,
    build_envelope,
    equivalence_violations,
)
from qr_llm_evals.models.schema import (
    EPSILON_LEVELS,
    Arm,
    Conditioning,
    DeterminismTier,
    ModelRef,
    StudyConfig,
    Tier0Source,
)
from qr_llm_evals.readiness import components as engine_components
from qr_llm_evals.readiness import engine_sharing
from qr_llm_evals.readiness.determinism import (
    DEFAULT_LOAD_STREAMS,
    DEFAULT_LOAD_TOKENS,
    DEFAULT_REPLAY_TOKENS,
    DEFAULT_REPLAYS,
    ReplayOutcome,
    measure_determinism,
)
from qr_llm_evals.readiness.prerequisites import missing_prerequisites
from qr_llm_evals.readiness.probe import (
    REQUEST_ID_PREFIX,
    EngineProbe,
    ProbeResult,
    probe_context,
    request_id,
)
from qr_llm_evals.readiness.server_route import (
    RouteFindings,
    check_equivalence,
    check_raw_references,
    check_route,
    check_server_arms,
    inflight_warning,
    quantum_streams,
)
from qr_llm_evals.readiness.throughput import DEFAULT_STREAMS, DEFAULT_TOKENS, measure_throughput
from qr_llm_evals.store.schema import (
    ArmReadiness,
    EngineSettings,
    EntropyHealth,
    KvBudget,
    QuantumLoad,
    ReadinessReport,
)
from qr_llm_evals.store.store import RunStore
from qr_llm_evals.tier0.acquire import (
    AcquisitionError,
    engine_log_path,
    log_version_problem,
    parse_engine_log,
    read_engine_log,
)

logger = logging.getLogger("qr_llm_evals.readiness")

ENTROPY_HEALTH_PATH: Final[str] = "/health/entropy"
#: Id of the synthetic probe arms the check derives when the study lacks a seeded / QRNG arm.
PROBE_ARM_PREFIX: Final[str] = "readiness_probe"
#: Reason recorded on external-provider arms (never probed at readiness).
PROVIDER_ARM_REASON: Final[str] = (
    "external provider arm: not probed at readiness (BYO key arrives at launch)"
)

Clock = Callable[[], datetime]
Sleep = Callable[[float], None]


class ReadinessError(RuntimeError):
    """The readiness check could not produce an honest report."""


class EquivalenceError(ReadinessError):
    """Spec §2.7 step 3: the qr-llm arms do not share one pipeline; refuse to proceed."""

    def __init__(self, violations: list[str], report: ReadinessReport) -> None:
        self.violations = violations
        self.report = report
        super().__init__(
            "refusing: qr-llm arms differ in more than the entropy source / seed / epsilon, "
            "so the study would compare sampling pipelines, not randomness. "
            "Give every arm the same sampling (and the pinned amplifier); "
            "violations: " + "; ".join(violations)
        )


@dataclass(frozen=True, slots=True)
class ReadinessConfig:
    """Process-level knobs for the check (``from_settings`` maps them from the env)."""

    vllm_origin: str
    priority: int = 0
    token_log_dir: str | None = None
    #: The asset store; ``None`` skips step 7 (a caller that has no machine to look at).
    assets_dir: str | None = None
    tier2_replay_active: bool = False
    top_logprobs: int = TOP_LOGPROBS
    replays: int = DEFAULT_REPLAYS
    replay_tokens: int = DEFAULT_REPLAY_TOKENS
    load_streams: int = DEFAULT_LOAD_STREAMS
    load_tokens: int = DEFAULT_LOAD_TOKENS
    throughput_probe: bool = False
    throughput_streams: int = DEFAULT_STREAMS
    throughput_tokens: int = DEFAULT_TOKENS
    request_timeout_s: float = 120.0
    health_timeout_s: float = 5.0
    token_log_wait_s: float = 2.0
    #: The run's in-flight cap. Where it leaves the quantum arms no stream the
    #: report says so (spec 9.3); the quantum load of the check is half of it,
    #: which is what a run has in flight on its quantum arms.
    max_inflight: int | None = None

    @classmethod
    def from_settings(
        cls, settings: Settings, *, throughput_probe: bool = False
    ) -> ReadinessConfig:
        return cls(
            vllm_origin=settings.vllm_origin,
            priority=settings.priority,
            token_log_dir=settings.token_log_dir,
            assets_dir=settings.assets_dir,
            tier2_replay_active=settings.tier2_replay_active,
            top_logprobs=settings.top_logprobs,
            throughput_probe=throughput_probe,
            max_inflight=settings.max_inflight,
        )


# ── step 1: entropy health ───────────────────────────────────────────────────


def fetch_entropy_health(
    origin: str, *, transport: httpx.BaseTransport | None = None, timeout: float = 5.0
) -> EntropyHealth:
    """``GET /health/entropy``; an unreachable engine is reported as not ok, degraded."""
    url = origin.rstrip("/") + ENTROPY_HEALTH_PATH
    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            resp = client.get(url)
        if resp.status_code >= 400:
            return EntropyHealth(
                rpc_ok=False,
                currently_degraded=True,
                fallback_count=0,
                detail={"error": f"HTTP {resp.status_code} from {url}"},
            )
        data: Any = resp.json()
    except (httpx.HTTPError, ValueError) as err:
        return EntropyHealth(
            rpc_ok=False,
            currently_degraded=True,
            fallback_count=0,
            detail={"error": f"{type(err).__name__}: {err}"},
        )
    if not isinstance(data, dict):
        return EntropyHealth(
            rpc_ok=False,
            currently_degraded=True,
            fallback_count=0,
            detail={"error": "non-object health body"},
        )
    sampler = data.get("sampler")
    sampler = sampler if isinstance(sampler, dict) else {}
    source = data.get("last_source_used") or data.get("source_type")
    known = {"rpc_ok", "currently_degraded", "fallback_count", "source_type", "last_source_used"}
    return EntropyHealth(
        rpc_ok=bool(data.get("rpc_ok", False)),
        currently_degraded=bool(
            data.get("currently_degraded", False) or sampler.get("currently_degraded", False)
        ),
        fallback_count=max(0, int(data.get("fallback_count", 0) or 0)),
        source_type=None if source is None else str(source),
        detail={k: v for k, v in data.items() if k not in known},
    )


def last_refusal(health: EntropyHealth) -> str | None:
    """The entropy server's last refusal that the engine reports, as one sentence.

    qr-sampler keeps the last ``RESOURCE_EXHAUSTED`` of its gRPC source as
    ``last_refusal`` somewhere in the sampler's health (nested under the
    fallback and named wrappers); ``None`` when there is none.
    """
    stack: list[Any] = [health.detail]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            found = node.get("last_refusal")
            if isinstance(found, dict) and found.get("code"):
                return f"the entropy server's last refusal: {found['code']}: {found.get('message', '')}"
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return None


# ── helpers ──────────────────────────────────────────────────────────────────


def _models(study: StudyConfig) -> dict[str, ModelRef]:
    return {m.id: m for m in study.models}


def _qr_arms(study: StudyConfig) -> list[Arm]:
    models = _models(study)
    return [a for a in study.arms if models[a.model].provider == "qr_server"]


def _probe_arm(study: StudyConfig, template: Arm, source: str) -> Arm:
    """A synthetic seeded / QRNG arm sharing ``template``'s model and sampling."""
    sampling = template.sampling
    if sampling == "greedy":
        sampling = "creative"  # greedy consults no randomness; cannot be a QRNG / replay arm
    seed = study.seeds[0] if source == "prng_seeded" else None
    return Arm(
        id=f"{PROBE_ARM_PREFIX}_{source}",
        model=template.model,
        sampling=sampling,
        source=source,  # type: ignore[arg-type]
        study_seed=seed,
        deterministic=template.deterministic,
    )


def _pick(arms: list[Arm], accepted: dict[str, bool], source: str) -> Arm | None:
    for arm in arms:
        if arm.source == source and accepted.get(arm.id):
            return arm
    return None


def _streams_on(arm: Arm | None, wanted: int, run_streams: int | None) -> int:
    """How many probe streams the check opens on ``arm`` at once.

    On a quantum arm, as many as a run of the study has in flight on its
    quantum arms (``run_streams``), so the check tries the load the run will
    put on the entropy server's cards. ``wanted``, the check's own default,
    for any other arm and where the run's number is not known.
    """
    if arm is not None and arm.source == QUANTUM_SOURCE and run_streams is not None:
        return run_streams
    return wanted


def _quantum_load(
    results: tuple[ProbeResult, ...],
    config: ReadinessConfig,
    *,
    read_logs: bool,
    sleep: Sleep,
    perf: Callable[[], float],
) -> QuantumLoad:
    """What the load streams of step 4 say: how many completed, on which cards, how many fell back.

    The cards and the fallback tokens are read from the streams' token logs
    and stay empty when the engine writes none (``read_logs``) or a log
    cannot be read. A reply stays on one card, so a stream counts once for
    each card its rows name.
    """
    accepted = [result for result in results if result.accepted]
    cards: dict[str, int] = {}
    tokens = fallback = 0
    if read_logs and config.token_log_dir is not None:
        for result in accepted:
            path = engine_log_path(Path(config.token_log_dir), result.request_id)
            if not _wait_for(path, timeout_s=config.token_log_wait_s, sleep=sleep, perf=perf):
                continue
            try:
                rows = parse_engine_log(path)
            except AcquisitionError:
                continue
            tally = result_checks.entropy_tally(
                (
                    (row.get("entropy_is_fallback"), row.get("entropy_device"), row.get("keying"))
                    for row in rows
                ),
                quantum=True,
            )
            if tally is not None:
                tokens += tally.tokens
                fallback += tally.fallback
            served = {
                str(row["entropy_device"])
                for row in rows
                if row.get("entropy_is_fallback") is False
                and result_checks.served_by_card(row.get("entropy_device"), row.get("keying"))
            }
            for card in served:
                cards[card] = cards.get(card, 0) + 1
    return QuantumLoad(
        streams=len(results),
        completed=len(accepted),
        cards=dict(sorted(cards.items())),
        tokens=tokens,
        fallback_tokens=fallback,
    )


def load_warning(load: QuantumLoad | None) -> str | None:
    """What the report says when the quantum load of the check did not hold."""
    if load is None:
        return None
    parts: list[str] = []
    if load.completed < load.streams:
        parts.append(f"{load.streams - load.completed} of them did not complete")
    if load.fallback_tokens:
        parts.append(
            f"{load.fallback_tokens} of their {load.tokens} tokens were not drawn from a card "
            "(the engine fell back to its own source)"
        )
    if not parts:
        return None
    return (
        f"The check generated {load.streams} quantum replies at once, as many as a run of this "
        f"study has in flight on its quantum arms, and {' and '.join(parts)}. At this many "
        "streams and this draw size the entropy server may not keep up during a run; a reply "
        "above the fallback share is then generated again, or excluded."
    )


def _wait_for(path: Path, *, timeout_s: float, sleep: Sleep, perf: Callable[[], float]) -> bool:
    deadline = perf() + timeout_s
    while True:
        if path.is_file():
            return True
        if perf() >= deadline:
            return False
        sleep(0.05)


# ── the check ────────────────────────────────────────────────────────────────


def run_readiness(
    study: StudyConfig,
    config: ReadinessConfig,
    client: OpenAIClient | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
    run_store: RunStore | None = None,
    clock: Clock | None = None,
    sleep: Sleep = time.sleep,
    perf: Callable[[], float] = time.perf_counter,
    cards: Mapping[str, EvalCard] | None = None,
) -> ReadinessReport:
    """Run the steps and return (and persist, when ``run_store`` is given) the report.

    Args:
        study: The frozen study whose arms are checked.
        config: Process knobs (see :class:`ReadinessConfig`).
        client: Optional prepared generation client; built from ``config`` if absent.
        transport: Injectable ``httpx`` transport for both the health probe and the
            default client (tests pass the stub engine's).
        run_store: When given, ``readiness.json`` and ``run.json`` are updated.
        clock / sleep / perf: Injectable time sources.
        cards: The registry, for the study's largest token limit in the KV budget;
            loaded when it is not given.

    Raises:
        EquivalenceError: step 3 failed; the report (persisted if possible) is attached.
    """
    now = clock or (lambda: datetime.now(UTC))
    gen_client = client or OpenAIClient(
        config.vllm_origin, timeout=config.request_timeout_s, transport=transport
    )
    models = _models(study)
    probe = EngineProbe(
        gen_client,
        models,
        priority=config.priority,
        top_logprobs=config.top_logprobs,
        conditioning=study.conditioning,
    )

    # 1. entropy health
    entropy = fetch_entropy_health(
        config.vllm_origin, transport=transport, timeout=config.health_timeout_s
    )
    logger.info(
        "readiness: entropy rpc_ok=%s degraded=%s fallbacks=%d source=%s",
        entropy.rpc_ok,
        entropy.currently_degraded,
        entropy.fallback_count,
        entropy.source_type,
    )

    # 2. envelope dry-run per arm
    arms: dict[str, ArmReadiness] = {}
    envelopes: dict[str, dict[str, Any]] = {}
    accepted: dict[str, bool] = {}
    dry_ctx = probe_context("dry_run", max_tokens=1)
    for arm in study.arms:
        if models[arm.model].provider != "qr_server":
            arms[arm.id] = ArmReadiness(available=True, reason=PROVIDER_ARM_REASON)
            continue
        try:
            envelope = build_envelope(arm, dry_ctx, conditioning=study.conditioning)
        except EnvelopeError as err:
            arms[arm.id] = ArmReadiness(available=False, reason=str(err))
            accepted[arm.id] = False
            continue
        envelopes[arm.id] = envelope
        result = probe.generate(arm, dry_ctx, request_id=request_id(arm.id, "dry_run"))
        accepted[arm.id] = result.accepted
        refusal = None if result.accepted else last_refusal(entropy)
        arms[arm.id] = ArmReadiness(
            available=result.accepted,
            reason=(
                None
                if result.accepted
                else result.reason
                if refusal is None
                else f"{result.reason} ({refusal})"
            ),
            resolved_qr_args=envelope,
        )

    # 3. amplifier equivalence over the resolved qr_* dicts
    violations = equivalence_violations(envelopes)
    equivalence_ok = not violations

    qr_arms = _qr_arms(study)
    template = next((a for a in qr_arms if accepted.get(a.id)), None)

    # 4. determinism tier (seeded replay; QRNG load) — only on an equivalent, accepted pipeline
    outcome = ReplayOutcome("none", None, None, "not measured")
    epsilon_supported = False
    tier0_source: Tier0Source = "api_logprobs"
    tier0_detail = "not measured"
    measured_tps: float | None = None
    quantum_load: QuantumLoad | None = None
    if equivalence_ok and template is not None:
        seeded = _pick(qr_arms, accepted, "prng_seeded") or _accepted_probe_arm(
            probe, study, template, "prng_seeded", accepted
        )
        load = _pick(qr_arms, accepted, "qrng") or _accepted_probe_arm(
            probe, study, template, "qrng", accepted
        )
        # 5 (DEP-1) first: with the engine's token log, the load streams of step 4
        # say which card served each of them and whether a token fell back.
        tier0_source, tier0_detail = detect_tier0_source(
            probe, template, config, sleep=sleep, perf=perf
        )
        logger.info("readiness: tier0_source=%s (%s)", tier0_source, tier0_detail)
        engine_log = tier0_source == "engine_log"
        run_streams = quantum_streams(study, config.max_inflight)
        outcome = measure_determinism(
            probe,
            seeded,
            load,
            replays=config.replays,
            replay_tokens=config.replay_tokens,
            load_streams=_streams_on(load, config.load_streams, run_streams),
            load_tokens=config.load_tokens,
            tier2_replay_active=config.tier2_replay_active,
            load_xargs={"qr_token_log": True} if engine_log else None,  # nosec B105 - a flag
        )
        logger.info("readiness: determinism_tier=%s (%s)", outcome.tier, outcome.detail)
        if run_streams is not None and outcome.load:
            quantum_load = _quantum_load(
                outcome.load, config, read_logs=engine_log, sleep=sleep, perf=perf
            )
            logger.info(
                "readiness: quantum load of %d streams, %d completed, cards %s, "
                "%d of %d tokens fell back",
                quantum_load.streams,
                quantum_load.completed,
                quantum_load.cards,
                quantum_load.fallback_tokens,
                quantum_load.tokens,
            )

        # 5 (DEP-2): the epsilon capability probe
        if seeded is not None:
            epsilon_supported, eps_detail = detect_epsilon_support(
                probe, seeded, study.conditioning
            )
            logger.info("readiness: epsilon_supported=%s (%s)", epsilon_supported, eps_detail)

        # 6. optional throughput probe (prefers the QRNG arm: the slowest pipeline)
        if config.throughput_probe:
            tp = measure_throughput(
                probe,
                load or template,
                streams=_streams_on(load or template, config.throughput_streams, run_streams),
                max_tokens=config.throughput_tokens,
                perf=perf,
            )
            measured_tps = tp.tps
            logger.info(
                "readiness: throughput %d/%d streams, %d tokens in %.2fs → %s tok/s",
                tp.accepted,
                tp.streams,
                tp.tokens_generated,
                tp.elapsed_s,
                None if measured_tps is None else f"{measured_tps:.1f}",
            )

    # 7. the entropy server's route (spec 8.5, 9.3): only arms that are still available
    route = RouteFindings()
    if equivalence_ok:
        route = check_server_route(
            probe,
            study,
            config,
            envelopes,
            accepted,
            outcome.tier,
            engine_log=tier0_source == "engine_log",
            sleep=sleep,
            perf=perf,
        )
    warnings = [
        text
        for text in (inflight_warning(study, config.max_inflight), load_warning(quantum_load))
        if text is not None
    ]
    for text in warnings:
        logger.warning("readiness: %s", text)

    # 8. what the selected evals need on this machine
    prerequisites: list[MissingPrerequisite] = []
    if config.assets_dir is not None:
        prerequisites = missing_prerequisites(
            (selection.card_id for selection in study.cards), root=Path(config.assets_dir)
        )
        for piece in prerequisites:
            logger.warning("readiness: %s", piece.line)

    # 9. which sampler and which entropy server this was (audit R-09). Asked now,
    # after the probes have drawn: the engine knows its entropy server only from
    # the server's answers.
    health = engine_components.fetch_health(
        config.vllm_origin, transport=transport, timeout=config.health_timeout_s
    )
    found = engine_components.read_components(health)
    logger.info(
        "readiness: qr-sampler %s (token log layout %s), entropy server %s (api level %s)",
        found.sampler_version,
        found.token_log_version,
        found.entropy_server_version,
        found.entropy_api_level,
    )
    arms = route.apply(_annotate(arms, study, outcome.tier, epsilon_supported))
    arms = engine_components.apply(arms, found, study)

    # 10. how the study shares the engine with people: what the engine reports of its
    # slots, queue and freeze, and its KV cache against the study's worst case.
    engine: EngineSettings | None = None
    budget: KvBudget | None = None
    if qr_arms:
        engine = engine_sharing.read_engine(
            health, max_inflight=config.max_inflight, priority=config.priority
        )
        metrics = fetch_metrics(
            config.vllm_origin, transport=transport, timeout=config.health_timeout_s
        )
        limit = engine_sharing.largest_token_limit(
            study, cards if cards is not None else load_cards()
        )
        engine = engine.model_copy(
            update={
                "max_model_len": fetch_max_model_len(
                    config.vllm_origin, transport=transport, timeout=config.health_timeout_s
                ),
                "largest_request_tokens": (
                    None if limit is None else limit + engine_sharing.PROMPT_ALLOWANCE
                ),
            }
        )
        if metrics is not None and metrics.kv_capacity_tokens() is not None:
            budget = engine_sharing.kv_budget(metrics, config.max_inflight, limit)
        sharing = engine_sharing.cautions(engine, budget, metrics_read=metrics is not None)
        for text in sharing:
            logger.warning("readiness: %s", text)
        warnings = [*warnings, *sharing]
    report = ReadinessReport(
        at=now(),
        entropy=entropy,
        arms=arms,
        equivalence_ok=equivalence_ok,
        determinism_tier=outcome.tier,
        tier0_source=tier0_source,
        epsilon_supported=epsilon_supported,
        measured_tps=measured_tps,
        checks=route.checks,
        warnings=warnings,
        prerequisites=prerequisites,
        components=found,
        quantum_load=quantum_load,
        engine=engine,
        kv_budget=budget,
    )
    if run_store is not None:
        # A run is sampled by one sampler and one entropy server; when this
        # check finds others than the run's last one, the report says so.
        report = engine_components.note_change(report, run_store.read_run().readiness)
        persist(report, run_store)
    if violations:
        raise EquivalenceError(violations, report)
    return report


def check_server_route(
    probe: EngineProbe,
    study: StudyConfig,
    config: ReadinessConfig,
    envelopes: dict[str, dict[str, Any]],
    accepted: dict[str, bool],
    tier: str,
    *,
    engine_log: bool = True,
    sleep: Sleep = time.sleep,
    perf: Callable[[], float] = time.perf_counter,
) -> RouteFindings:
    """The checks of :mod:`~qr_llm_evals.readiness.server_route`, on the accepted arms.

    ``engine_log`` says that step 5 found the engine's token log: a quantum arm
    of a study without a conditioning block is asked for its card only then.
    """

    def read_rows(result: ProbeResult) -> tuple[list[dict[str, Any]], str | None]:
        if config.token_log_dir is None:
            return [], "QR_EVALS_TOKEN_LOG_DIR is unset, so the engine's token log is not read"
        path = engine_log_path(Path(config.token_log_dir), result.request_id)
        if not _wait_for(path, timeout_s=config.token_log_wait_s, sleep=sleep, perf=perf):
            return [], f"no token log appeared at {path}"
        try:
            return parse_engine_log(path), None
        except AcquisitionError as err:
            return [], str(err)

    findings = RouteFindings()
    check_equivalence(study, envelopes, findings)
    check_server_arms(probe, study, accepted, read_rows, findings, token_log=engine_log)
    check_raw_references(probe, study, accepted, read_rows, findings)
    check_route(probe, study, accepted, read_rows, findings, tier=tier)
    for check in findings.checks:
        log = logger.info if check.ok else logger.warning
        log("readiness: %s %s ok=%s (%s)", check.name, check.arm_id, check.ok, check.detail)
    return findings


def _accepted_probe_arm(
    probe: EngineProbe, study: StudyConfig, template: Arm, source: str, accepted: dict[str, bool]
) -> Arm | None:
    """Derive a synthetic arm and dry-run it; ``None`` when the engine refuses it."""
    arm = _probe_arm(study, template, source)
    result = probe.generate(arm, probe_context("dry_run"), request_id=request_id(arm.id, "dry_run"))
    accepted[arm.id] = result.accepted
    if not result.accepted:
        logger.info("readiness: synthetic %s arm refused: %s", source, result.reason)
        return None
    return arm


def _annotate(
    arms: dict[str, ArmReadiness],
    study: StudyConfig,
    tier: DeterminismTier,
    epsilon_supported: bool,
) -> dict[str, ArmReadiness]:
    """Fold the tier / ε findings into per-arm availability and reasons."""
    out = dict(arms)
    for arm in study.arms:
        entry = out[arm.id]
        if arm.source == "prng_epsilon" and not epsilon_supported:
            # Either the dry-run already got the engine's 400 (keep its text) or the
            # capability probe failed later; both mean DEP-2 is absent.
            reason = "bent qr_population_mean (epsilon arms) not accepted by the engine"
            if entry.reason:
                reason = f"{reason}: {entry.reason}"
            out[arm.id] = entry.model_copy(update={"available": False, "reason": reason})
        elif arm.deterministic and entry.available and tier != "serialized_replay":
            out[arm.id] = entry.model_copy(
                update={
                    "reason": (
                        f"deterministic requested; measured determinism_tier={tier} "
                        "(Tier-2 serialized replay is not active on the engine)"
                    )
                }
            )
    return out


# ── step 5 probes ────────────────────────────────────────────────────────────


def detect_tier0_source(
    probe: EngineProbe,
    arm: Arm,
    config: ReadinessConfig,
    *,
    sleep: Sleep = time.sleep,
    perf: Callable[[], float] = time.perf_counter,
) -> tuple[Tier0Source, str]:
    """DEP-1: ``engine_log`` when ``qr_token_log`` is accepted, its file lands in
    ``token_log_dir`` and the file has a layout this harness reads."""
    rid = request_id(arm.id, "token_log")
    result = probe.generate(
        arm,
        probe_context("token_log"),
        request_id=rid,
        extra_xargs={"qr_token_log": True},  # nosec B105 - a per-request flag, not a credential
    )
    if not result.accepted:
        return "api_logprobs", f"qr_token_log refused: {result.reason}"
    if config.token_log_dir is None:
        return "api_logprobs", "qr_token_log accepted but QR_EVALS_TOKEN_LOG_DIR is unset"
    path = engine_log_path(Path(config.token_log_dir), result.request_id)
    if not _wait_for(path, timeout_s=config.token_log_wait_s, sleep=sleep, perf=perf):
        return "api_logprobs", f"qr_token_log accepted but no log file appeared at {path}"
    # A log this harness cannot read is no token log: every sample's records
    # would be refused one by one. Say so once, here.
    try:
        unreadable = log_version_problem(read_engine_log(path).header)
    except (AcquisitionError, OSError) as err:
        unreadable = f"the token log could not be read ({type(err).__name__})"
    if unreadable is not None:
        return "api_logprobs", f"qr_token_log accepted but {unreadable}"
    return "engine_log", f"qr_token_log accepted; log file present at {path}"


def detect_epsilon_support(
    probe: EngineProbe, seeded_arm: Arm, conditioning: Conditioning | None = None
) -> tuple[bool, str]:
    """Can ε arms run: is a bent ``qr_population_mean`` accepted on the seeded source?

    The engine has no ``qr_bias_epsilon`` hook (DEP-2); ε arms bend ``u`` by
    shifting the amplifier's reference mean (``models/envelope.bent_population_mean``)
    by the standard error of the study's own draw (its size and, in a study
    with ``conditioning``, the pinned standard deviation of a byte).
    """
    eps = EPSILON_LEVELS[0]
    mean = bent_population_mean(eps, conditioning)
    result = probe.generate(
        seeded_arm,
        probe_context("epsilon"),
        request_id=request_id(seeded_arm.id, "epsilon"),
        extra_xargs={"qr_population_mean": mean},
    )
    if result.accepted:
        return True, f"qr_population_mean={mean} (epsilon {eps}) accepted"
    return False, f"qr_population_mean refused: {result.reason}"


# ── persistence ──────────────────────────────────────────────────────────────


def run_fields(report: ReadinessReport) -> dict[str, Any]:
    """The fields of ``run.json`` a readiness report sets.

    The runner reads them: ``tier0_source`` says whether a sample without its
    token log is a finding, and ``determinism_tier`` what a replay may claim.
    """
    return {
        "readiness": report,
        "tier0_source": report.tier0_source,
        "determinism_tier": report.determinism_tier,
    }


def persist(report: ReadinessReport, run_store: RunStore) -> None:
    """Write ``readiness.json`` and mirror the summary fields into ``run.json``."""
    run_store.record_readiness(report)


__all__ = [
    "ENTROPY_HEALTH_PATH",
    "PROBE_ARM_PREFIX",
    "PROVIDER_ARM_REASON",
    "REQUEST_ID_PREFIX",
    "EquivalenceError",
    "ReadinessConfig",
    "ReadinessError",
    "detect_epsilon_support",
    "detect_tier0_source",
    "check_server_route",
    "fetch_entropy_health",
    "persist",
    "run_fields",
    "run_readiness",
]
