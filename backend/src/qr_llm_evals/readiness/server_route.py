"""Readiness checks of the entropy server's route (spec 8.5, 9.3; R55, R58).

These run after the envelope dry-run, on the arms that draw from the entropy
server, and read the engine's token log of short probes. Each check gives one
:class:`~qr_llm_evals.store.schema.ReadinessCheck` per arm; a check that fails
makes its arm unavailable with the same text as reason.

* ``server_control``: a keyed same-route control's token rows say that the
  control served the draw (``entropy_device``) and that it was keyed by the
  seed (``keying: seed``). That is the server itself reporting pseudorandom
  bytes.
* ``same_route_equivalence``: the envelopes of a quantum arm and of each of
  its same-route controls differ in ``qr_entropy_source_type``, ``qr_seed``
  and, on a pinned raw quantum arm, ``qr_entropy_card``, and in nothing else.
* ``route_test``: one probe on ``seeded_prng`` and one on
  ``qbert_prng_uniform`` with the same seed, raw, the ideal reference, the
  study's draw size and the same prompt: ``sample_mean`` and ``u_value`` are
  equal at every token position both have. The bytes are a function of seed
  and position, so this holds even where the two replies part.
* ``raw_reference``: a raw arm with a frozen or sliding reference probes each
  registered card (pinned) and compares the rows' ``ref_fingerprint`` and
  ``ref_window`` with ``conditioning.fingerprints`` and ``window_draws``.
* ``conditioning_applied``: an arm on the conditioned path gets token rows
  that carry the canonical string the study registers.
* ``quantum_card``: a quantum arm's token rows each name a card of the entropy
  server as the source that served the draw, and carry no keying. A lane of
  the engine that is bound to a pseudo-random source by mistake names that
  source, or keys its bytes, and its replies would otherwise be labelled
  quantum. The runner applies the same rule to every reply
  (``cards/result_checks.entropy_tally``). It is asked of every quantum arm
  of a study with a conditioning block, and of any quantum arm where the
  engine's token log was found.

A check cannot be confirmed without the token log, so a study that needs one
of them and has no log directory, or whose log does not appear, gets the
check failed with that reason.

The module also says whether the limit on requests in flight leaves the
quantum arms of the study a stream (:func:`inflight_warning`): the runner
refuses to start a run where it does not. And it says how many quantum replies
a run of the study has in flight at once (:func:`quantum_streams`: half of the
limit), which is the load the check opens.

Layer 2: imports ``cards``, ``models``, ``store`` and the probe.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import EllipsisType
from typing import Any, Final

from qr_llm_evals.cards import arm_roles, result_checks, schedule
from qr_llm_evals.models.schema import Arm, Conditioning, StudyConfig
from qr_llm_evals.readiness.probe import EngineProbe, ProbeResult, probe_context, request_id
from qr_llm_evals.store.schema import ArmReadiness, ReadinessCheck, ReadinessCheckName

#: Envelope keys in which a quantum arm and its same-route control may differ.
SAME_ROUTE_KEYS: Final[frozenset[str]] = frozenset({"qr_entropy_source_type", "qr_seed"})
#: Added for a raw quantum arm that pins a card: the control is no card.
PINNED_CARD_KEY: Final[str] = "qr_entropy_card"
#: Tokens each probe of this module generates.
PROBE_TOKENS: Final[int] = 4
#: Tokens of each of the two route-test replies.
ROUTE_TOKENS: Final[int] = 8
#: The determinism tier under which seeded replies are not expected to replay.
NO_REPLAY_TIER: Final[str] = "none"
#: References the entropy server computes (``ideal`` is computed by the engine).
SERVER_REFERENCES: Final[frozenset[str]] = frozenset({"frozen", "sliding"})

#: Reads the token rows a probe's log holds: ``(rows, None)`` or ``([], why not)``.
ReadRows = Callable[[ProbeResult], tuple[list[dict[str, Any]], str | None]]


@dataclass
class RouteFindings:
    """What the checks found: one entry per check and arm, and the arms they leave unavailable."""

    checks: list[ReadinessCheck] = field(default_factory=list)
    failed: dict[str, list[str]] = field(default_factory=dict)

    def add(self, name: ReadinessCheckName, arm_id: str, ok: bool, detail: str) -> None:
        self.checks.append(ReadinessCheck(name=name, arm_id=arm_id, ok=ok, detail=detail))
        if not ok:
            self.failed.setdefault(arm_id, []).append(f"{name}: {detail}")

    def apply(self, arms: Mapping[str, ArmReadiness]) -> dict[str, ArmReadiness]:
        """``arms`` with every arm that failed a check made unavailable, the failures as reason."""
        out = dict(arms)
        for arm_id, reasons in self.failed.items():
            entry = out.get(arm_id)
            if entry is None:
                continue
            reason = "; ".join(reasons)
            if entry.reason and entry.available:
                reason = f"{reason}; {entry.reason}"
            out[arm_id] = entry.model_copy(update={"available": False, "reason": reason})
        return out


def _dumped(study: StudyConfig) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    arms = [a.model_dump(mode="json") for a in study.arms]
    block = None if study.conditioning is None else study.conditioning.model_dump(mode="json")
    return arms, block


def _probe(
    probe: EngineProbe,
    arm: Arm,
    label: str,
    *,
    max_tokens: int = PROBE_TOKENS,
    extra_xargs: Mapping[str, Any] | None = None,
    conditioning: Conditioning | None | EllipsisType = ...,
) -> ProbeResult:
    return probe.generate(
        arm,
        probe_context(label, max_tokens=max_tokens),
        request_id=request_id(arm.id, label),
        extra_xargs={"qr_token_log": True, **(extra_xargs or {})},  # nosec B105 - a flag
        conditioning=conditioning,
    )


def _rows_of(result: ProbeResult, read_rows: ReadRows) -> tuple[list[dict[str, Any]], str | None]:
    if not result.accepted:
        return [], f"the probe was not accepted: {result.reason}"
    rows, problem = read_rows(result)
    if problem is not None:
        return [], problem
    if not rows:
        return [], "the probe's token log has no token rows"
    return rows, None


def _fallbacks(rows: Sequence[Mapping[str, Any]]) -> list[int]:
    return [int(r["token_index"]) for r in rows if r.get("entropy_is_fallback")]


def _values(rows: Sequence[Mapping[str, Any]], key: str) -> list[Any]:
    """The distinct values of ``key`` in the rows, in order, ``None`` for a missing key."""
    seen: dict[str, Any] = {}
    for row in rows:
        value = row.get(key)
        seen.setdefault(repr(value), value)
    return list(seen.values())


# ── same_route_equivalence ───────────────────────────────────────────────────


def same_route_violations(
    quantum: Mapping[str, Any], control: Mapping[str, Any], *, pinned: bool
) -> list[str]:
    """The envelope keys outside the allowed ones in which the two envelopes differ."""
    allowed = SAME_ROUTE_KEYS | ({PINNED_CARD_KEY} if pinned else frozenset())
    keys = sorted(set(quantum) | set(control))
    return [
        k
        for k in keys
        if k not in allowed and quantum.get(k, "<absent>") != control.get(k, "<absent>")
    ]


def check_equivalence(
    study: StudyConfig,
    envelopes: Mapping[str, Mapping[str, Any]],
    findings: RouteFindings,
) -> None:
    """Each quantum arm against each of its same-route controls (spec 9.3)."""
    arms, block = _dumped(study)
    by_id = {a["id"]: a for a in arms}
    for quantum in arms:
        if quantum["source"] != arm_roles.QUANTUM_SOURCE or quantum["id"] not in envelopes:
            continue
        pinned = (
            arm_roles.path_of(quantum, block) == "raw"
            and PINNED_CARD_KEY in envelopes[quantum["id"]]
        )
        for control in arm_roles.controls_of(quantum, arms, block):
            if not arm_roles.same_route_control(by_id[control["id"]]):
                continue
            if control["id"] not in envelopes:
                continue
            diffs = same_route_violations(
                envelopes[quantum["id"]], envelopes[control["id"]], pinned=pinned
            )
            allowed = sorted(SAME_ROUTE_KEYS | ({PINNED_CARD_KEY} if pinned else set()))
            if diffs:
                findings.add(
                    "same_route_equivalence",
                    control["id"],
                    False,
                    f"its envelope differs from {quantum['id']}'s on {diffs}; "
                    f"only {allowed} may differ",
                )
            else:
                findings.add(
                    "same_route_equivalence",
                    control["id"],
                    True,
                    f"differs from {quantum['id']}'s envelope only in {allowed}",
                )


# ── server_control and conditioning_applied ─────────────────────────────────


def check_server_arms(
    probe: EngineProbe,
    study: StudyConfig,
    available: Mapping[str, bool],
    read_rows: ReadRows,
    findings: RouteFindings,
    *,
    token_log: bool = True,
) -> None:
    """One token-log probe per server-drawn arm that has something to confirm.

    ``token_log`` says whether readiness found the engine's token log
    (``tier0_source == "engine_log"``). A quantum arm is asked for its card
    where the study registers its entropy (a conditioning block: such a study
    needs the log anyway) and wherever the log was found. A study without the
    block on an engine without the log is checked as it always was: nothing
    there can say what served a draw.
    """
    _arms, block = _dumped(study)
    canonical = None if study.conditioning is None else study.conditioning.canonical()
    for arm in study.arms:
        dumped = arm.model_dump(mode="json")
        if not available.get(arm.id) or not arm_roles.server_drawn(dumped):
            continue
        keyed_control = arm_roles.same_route_control(dumped) and arm.study_seed is not None
        conditioned = arm_roles.path_of(dumped, block) == "conditioned"
        quantum = arm.source == arm_roles.QUANTUM_SOURCE and (block is not None or token_log)
        if not (keyed_control or conditioned or quantum):
            continue
        rows, problem = _rows_of(_probe(probe, arm, "server_route"), read_rows)
        if quantum:
            findings.add("quantum_card", arm.id, *_card_verdict(rows, problem))
        if keyed_control:
            findings.add(
                "server_control",
                arm.id,
                *_control_verdict(arm, rows, problem),
            )
        if conditioned and canonical is not None:
            findings.add(
                "conditioning_applied",
                arm.id,
                *_conditioning_verdict(canonical, rows, problem),
            )


def _card_verdict(rows: Sequence[Mapping[str, Any]], problem: str | None) -> tuple[bool, str]:
    """Whether a quantum arm's probe was served by a card, by the runner's own rule."""
    if problem is not None:
        return False, f"cannot confirm that a card of the entropy server serves this arm: {problem}"
    tally = result_checks.entropy_tally(
        ((r.get("entropy_is_fallback"), r.get("entropy_device"), r.get("keying")) for r in rows),
        quantum=True,
    )
    devices = _values(rows, "entropy_device")
    if tally is None:
        return False, "the token rows do not say whether the engine fell back"
    if tally.fallback:
        return False, f"the engine fell back to its own source at tokens {_fallbacks(rows)}"
    if tally.off_card:
        return False, (
            f"{tally.off_card} of {tally.tokens} token rows name no card of the entropy server "
            f"(entropy_device {devices}, keying {_values(rows, 'keying')}): the arm's bytes "
            "are not a card's"
        )
    return True, f"{tally.tokens} token rows name the card {devices} and carry no keying"


def _control_verdict(
    arm: Arm, rows: Sequence[Mapping[str, Any]], problem: str | None
) -> tuple[bool, str]:
    if problem is not None:
        return False, f"cannot confirm that the entropy server serves this control: {problem}"
    fallen = _fallbacks(rows)
    if fallen:
        return False, f"the engine fell back to its own source at tokens {fallen}"
    devices = _values(rows, "entropy_device")
    keyings = _values(rows, "keying")
    if devices != [arm.source]:
        return False, (f"the token rows name the serving source {devices}, expected {arm.source!r}")
    if keyings != ["seed"]:
        return False, f"the token rows say keying {keyings}, expected 'seed'"
    return True, (
        f"{len(rows)} token rows say entropy_device {arm.source!r} and keying 'seed': "
        "the entropy server reports pseudo-random bytes keyed by the request's seed"
    )


def _conditioning_verdict(
    canonical: str, rows: Sequence[Mapping[str, Any]], problem: str | None
) -> tuple[bool, str]:
    if problem is not None:
        return False, f"cannot confirm the conditioning the server applies: {problem}"
    fallen = _fallbacks(rows)
    if fallen:
        return False, f"the engine fell back to its own source at tokens {fallen}"
    applied = _values(rows, "conditioning")
    if applied != [canonical]:
        return (
            False,
            f"the token rows say conditioning {applied}, the study registers {canonical!r}",
        )
    return True, f"{len(rows)} token rows carry the registered conditioning {canonical!r}"


# ── raw_reference ────────────────────────────────────────────────────────────


def check_raw_references(
    probe: EngineProbe,
    study: StudyConfig,
    available: Mapping[str, bool],
    read_rows: ReadRows,
    findings: RouteFindings,
) -> None:
    """A probe per card of each raw arm with a server reference (spec 9.3)."""
    block = study.conditioning
    if block is None or block.reference not in SERVER_REFERENCES:
        return
    dumped_block = block.model_dump(mode="json")
    for arm in study.arms:
        dumped = arm.model_dump(mode="json")
        if not available.get(arm.id) or arm_roles.path_of(dumped, dumped_block) != "raw":
            continue
        if not arm_roles.server_drawn(dumped):
            continue
        if arm.source == arm_roles.QUANTUM_SOURCE:
            # The registered cards; a fingerprint of a control is no card to pin.
            registered = [
                d for d in sorted(block.fingerprints or {}) if d not in arm_roles.SERVER_DRAWN
            ]
            cards = [block.card] if block.card else registered
        else:
            cards = [arm.source]
        problems: list[str] = []
        confirmed: list[str] = []
        probed: list[str | None] = list(cards) or [None]
        for card in probed:
            pin = (
                {PINNED_CARD_KEY: card}
                if card is not None and arm.source == arm_roles.QUANTUM_SOURCE
                else None
            )
            label = "raw_reference" if card is None else f"raw_reference/{card}"
            rows, problem = _rows_of(_probe(probe, arm, label, extra_xargs=pin), read_rows)
            verdict = _reference_problem(block, card, rows, problem)
            if verdict is None:
                confirmed.append(card or "the unpinned source")
            else:
                problems.append(verdict if card is None else f"{card}: {verdict}")
        if problems:
            findings.add("raw_reference", arm.id, False, "; ".join(problems))
        else:
            findings.add(
                "raw_reference",
                arm.id,
                True,
                f"{block.reference} reference with the registered fingerprint"
                + (f" and window {block.window_draws}" if block.window_draws else "")
                + f" on {', '.join(confirmed)}",
            )


def _reference_problem(
    block: Conditioning,
    card: str | None,
    rows: Sequence[Mapping[str, Any]],
    problem: str | None,
) -> str | None:
    if problem is not None:
        return f"cannot confirm the reference: {problem}"
    fallen = _fallbacks(rows)
    if fallen:
        return f"the engine fell back to its own source at tokens {fallen}"
    devices = _values(rows, "entropy_device")
    if card is not None and devices != [card]:
        return f"the token rows name the serving source {devices}, expected {card!r}"
    kinds = _values(rows, "ref_kind")
    if kinds != [block.reference]:
        return f"the token rows say ref_kind {kinds}, the study registers {block.reference!r}"
    fingerprints = _values(rows, "ref_fingerprint")
    if None in fingerprints:
        return "a token row carries no ref_fingerprint"
    expected = None
    if block.fingerprints is not None:
        device = card if card is not None else (devices[0] if len(devices) == 1 else None)
        expected = None if device is None else block.fingerprints.get(device)
        if expected is None:
            return f"the study registers no fingerprint for {devices}"
        if fingerprints != [expected]:
            return f"ref_fingerprint {fingerprints} differs from the registered {expected!r}"
    if block.window_draws is not None:
        windows = _values(rows, "ref_window")
        if windows != [block.window_draws]:
            return f"ref_window {windows} differs from the registered {block.window_draws}"
    return None


# ── route_test ───────────────────────────────────────────────────────────────


def route_conditioning(block: Conditioning | None) -> Conditioning | None:
    """The study's block made raw with the ideal reference; the draw size stays."""
    if block is None:
        return None
    return Conditioning(
        mode="raw", key=block.key, discard_bits=block.discard_bits, draw_bytes=block.draw_bytes
    )


def route_arms(arm: Arm) -> tuple[Arm, Arm]:
    """The in-engine and the server arm of the route test, on ``arm``'s seed, model and sampling."""
    engine = Arm(
        id=f"{arm.id}_route_engine",
        model=arm.model,
        sampling=arm.sampling,
        source="prng_seeded",
        study_seed=arm.study_seed,
        deterministic=arm.deterministic,
    )
    server = Arm(
        id=f"{arm.id}_route_server",
        model=arm.model,
        sampling=arm.sampling,
        source="prng_uniform",
        study_seed=arm.study_seed,
        deterministic=arm.deterministic,
    )
    return engine, server


def compare_route(
    engine_rows: Sequence[Mapping[str, Any]],
    server_rows: Sequence[Mapping[str, Any]],
    *,
    control: str,
) -> list[str]:
    """What differs between the two probes' token rows (spec 8.5 points 2 and 4)."""
    problems: list[str] = []
    for row in server_rows:
        if row.get("keying") != "seed" or row.get("entropy_device") != control:
            problems.append(
                f"server token {row.get('token_index')} says keying {row.get('keying')!r} "
                f"and entropy_device {row.get('entropy_device')!r}, "
                f"expected 'seed' and {control!r}"
            )
            break
    shared = min(len(engine_rows), len(server_rows))
    for e_row, s_row in zip(engine_rows[:shared], server_rows[:shared], strict=True):
        for key in ("sample_mean", "u_value"):
            if e_row.get(key) is None or e_row.get(key) != s_row.get(key):
                problems.append(
                    f"{key} differs at token {e_row.get('token_index')}: "
                    f"{e_row.get(key)!r} in the engine, {s_row.get(key)!r} on the server"
                )
                return problems
    return problems


def check_route(
    probe: EngineProbe,
    study: StudyConfig,
    available: Mapping[str, bool],
    read_rows: ReadRows,
    findings: RouteFindings,
    *,
    tier: str,
) -> None:
    """Spec 8.5: the route adds nothing. Run once, its verdict holds for every uniform arm."""
    uniform = [
        a
        for a in study.arms
        if a.source == "prng_uniform" and a.study_seed is not None and available.get(a.id)
    ]
    if not uniform:
        return
    engine_arm, server_arm = route_arms(uniform[0])
    raw = route_conditioning(study.conditioning)
    engine = _probe(probe, engine_arm, "route", max_tokens=ROUTE_TOKENS, conditioning=raw)
    server = _probe(probe, server_arm, "route", max_tokens=ROUTE_TOKENS, conditioning=raw)
    engine_rows, engine_problem = _rows_of(engine, read_rows)
    server_rows, server_problem = _rows_of(server, read_rows)
    ok = False
    if engine_problem is not None:
        detail = f"the in-engine probe gave nothing to compare: {engine_problem}"
    elif server_problem is not None:
        detail = f"the server probe gave nothing to compare: {server_problem}"
    else:
        problems = compare_route(engine_rows, server_rows, control="prng_uniform")
        shared = min(len(engine_rows), len(server_rows))
        same_reply = engine.token_signature == server.token_signature
        if not same_reply and tier != NO_REPLAY_TIER:
            problems.append(
                f"the two replies differ although the determinism tier {tier!r} says "
                "seeded replies replay"
            )
        ok = not problems
        reply = "the two replies are equal" if same_reply else "the two replies differ"
        detail = (
            f"seed {uniform[0].study_seed}: sample_mean and u_value equal at all {shared} "
            f"shared token positions; {reply} (determinism tier {tier})"
            if ok
            else "; ".join(problems)
        )
    for arm in uniform:
        findings.add("route_test", arm.id, ok, detail)


# ── max_inflight ─────────────────────────────────────────────────────────────


def _line_arms(study: StudyConfig) -> tuple[int, int]:
    """How many available arms of ``study`` stand in each line of a run: quantum, others."""
    models = {model.id: model for model in study.models}
    arms = [arm for arm in study.arms if arm.availability == "available"]
    quantum = sum(
        1
        for arm in arms
        if arm.source == arm_roles.QUANTUM_SOURCE and models[arm.model].provider == "qr_server"
    )
    return quantum, len(arms) - quantum


def inflight_warning(study: StudyConfig, max_inflight: int | None) -> str | None:
    """Spec 9.3: why the limit on requests in flight does not carry a run of the study, if not.

    At most half of the limit, rounded down, are streams of the quantum arms,
    so a study with a quantum arm needs a limit of 2 or more
    (``cards/schedule.inflight_problem``). The runner refuses to start a run
    below that, with the same words, so the report says it before the launch.
    """
    if max_inflight is None:
        return None
    problem = schedule.inflight_problem(*_line_arms(study), max_inflight)
    if problem is None:
        return None
    return f"a run of this study will not start: {problem}"


def quantum_streams(study: StudyConfig, max_inflight: int | None) -> int | None:
    """How many replies of quantum arms a run of ``study`` has in flight at once.

    The streams of the quantum line: half of the limit on requests in
    flight, rounded down (``cards/schedule.line_streams``), however many
    quantum arms share them. ``None`` when the study has no quantum arm on
    the engine, the limit is not known or it leaves the line no stream: the
    check then opens its own default load.
    """
    if max_inflight is None:
        return None
    quantum, others = _line_arms(study)
    streams = schedule.line_streams(quantum, others, max_inflight)[schedule.QUANTUM_LINE]
    return streams if streams > 0 else None


__all__ = [
    "PINNED_CARD_KEY",
    "SAME_ROUTE_KEYS",
    "ReadRows",
    "RouteFindings",
    "check_equivalence",
    "check_raw_references",
    "check_route",
    "check_server_arms",
    "compare_route",
    "inflight_warning",
    "quantum_streams",
    "route_arms",
    "route_conditioning",
    "same_route_violations",
]
