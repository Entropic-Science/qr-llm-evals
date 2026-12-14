"""Arm → engine envelope: the single seam producing every generation request (spec §2.2, D-6, D-7).

An arm is ``(model, sampling, source, determinism, observer_mode, seed?)``.
:func:`build_envelope` turns it into the ``vllm_xargs`` dict (the ``qr_*``
keys qr-sampler reads per request) and :func:`build_request_body` wraps that
into the full chat-completions body for the shared vLLM on loopback — or, for
external providers, the plain OpenAI body their profile accepts.

Invariants enforced here (AGENTS.md invariant 1):

* **The harness owns the envelope.** Nothing from the browser or a card can
  set an infrastructure key (:data:`REFUSED_QR_KEYS`), the entropy source, the
  preset or the seed; :func:`validate_overrides` refuses them up front.
* **All arms pin the same amplifier and draw size** (:func:`amplifier_pins`,
  D-7), so nothing is left to the engine's process defaults: without the pins
  the QRNG arm and the seeded arm could sample through different pipelines,
  and a token could draw another number of bytes than the study states. The
  draw size belongs to the study (:func:`sample_count`): the block's
  ``draw_bytes`` (25,600 by default), and 10,000 for a study without the block.
* **A study with a conditioning block pins the byte's standard deviation**
  (``qr_population_std``, :data:`UNIFORM_BYTE_STD`), the value of one uniform
  byte. The engine's default was 0.39% too small until December 2026, and a
  default can change again: the pin makes the amplifier the registered one on
  any engine. A study without the block sends no such key and keeps its bytes
  (:func:`byte_std`).
* **The sampling pins belong to the study too** (:func:`sampling_pins`):
  ``creative`` carries the top-p guard (:data:`CREATIVE_GUARD`) only in a study
  without the block; a study with the block samples ``creative`` without a cut.
* **Arms differ only in the entropy keys** (:data:`EQUIVALENCE_KEYS`);
  :func:`equivalence_violations` is what the readiness check asserts.
* **Conditioning belongs to the study, and every arm says its mode.** A
  study's ``aes128`` conditioning (mode, key, bits discarded) is sent on every
  arm whose source draws from the entropy server (:data:`CONDITIONED_SOURCES`)
  and is not put on the raw path (``entropy: raw``); a seeded or system PRNG
  is made inside the engine and is never conditioned. A server-drawn arm on
  the raw path of a study with the block sends ``qr_conditioning_mode: "raw"``
  with its reference (and the card pin on a quantum arm). Every other arm, and
  every arm of a study without the block, sends ``qr_conditioning_mode:
  "raw"`` alone, which means the ideal byte, so the engine's process default
  never decides the mode. These keys are therefore entropy keys.
* **Biased (epsilon) arms bend the numbers, nothing else.** The engine has no
  ``qr_bias_epsilon`` hook (DEP-2), so a ``prng_epsilon`` arm shifts the
  z-score amplifier's reference mean instead (:func:`bent_population_mean`):
  every ``u`` becomes ``Φ(z + ε)``, as if the bytes averaged ``ε`` standard
  errors above 127.5. Same bytes, same amplifier, same selector. The standard
  error is the one the study's own amplifier has (:func:`sample_mean_se`).
* **Greedy consults no randomness.** On qr lanes ``qr_fixed_temperature: 0``
  is *not* greedy (the one-hot force ignores vLLM ``temperature``); greedy is
  ``qr_bypass: true`` + ``temperature: 0`` and is refused on ``source=qrng``.

Constants copied from sibling repos carry a comment naming the source and are
compared live by ``backend/tests/test_envelope.py`` (``@pytest.mark.live``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from qr_llm_evals.config import DEFAULT_TOP_LOGPROBS, MAX_TOP_LOGPROBS
from qr_llm_evals.hashing import canonical_json, sha256_hex
from qr_llm_evals.models.providers import UNKNOWN_PROFILE, ProviderProfile
from qr_llm_evals.models.schema import (
    CONDITIONED_SOURCES,
    RETIRED_CONDITIONING_MODE,
    RETIREMENT_MESSAGE,
    STANDARD_DRAW_BYTES,
    Arm,
    Conditioning,
    ModelRef,
    Sampling,
    Source,
)
from qr_llm_evals.models.seeds import derive_seed

# ── constants copied from sibling repositories (kept in lockstep) ────────────

#: The creative lane's former top-p guard, now the guard of a study without a
#: conditioning block only (:func:`sampling_pins`), which keeps its bytes
#: (AGENTS.md invariant 9). It was added (qr-llm-api ``CREATIVE_GUARD``, owui's
#: creative envelope) because raw quantum draws were skewed and landed on
#: far-tail tokens; with uniform conditioned numbers that reason is gone and
#: the cut removes real choices, so qr-llm-api and owui dropped theirs and a
#: study with the block sends no ``qr_top_p`` on ``creative``.
CREATIVE_GUARD: Final[dict[str, float]] = {"qr_top_p": 0.95}

#: SOURCE: qr-llm-api ``src/qr_llm_api/lanes.py`` ``DETERMINISTIC_ENVELOPE`` —
#: the seeded control envelope owui's compare proxy composes on top of the
#: ``deterministic_prng`` preset (``qr_seed`` is added per request).
DETERMINISTIC_ENVELOPE: Final[dict[str, Any]] = {
    "qr_signal_amplifier_type": "zscore_mean",
    "qr_entropy_prefetch": False,
    "qr_zscore_calibration_samples": 0,
}

#: SOURCE: qr-sampler ``src/qr_sampler/config/model.py`` ``UNIFORM_BYTE_MEAN``:
#: the z-score amplifier's reference mean, the mean of one uniform byte. The
#: harness sends a reference mean only to bend an epsilon arm.
POPULATION_MEAN: Final[float] = 127.5
#: SOURCE: qr-sampler ``config/model.py`` ``UNIFORM_BYTE_STD``: the standard
#: deviation of one byte drawn uniformly from 0..255, ``sqrt((256**2 - 1) / 12)``.
#: A study with a conditioning block pins it on every arm. The digits are
#: qr-sampler's, so the pin equals the engine's default and a raw arm with a
#: server reference, which may not move the baseline, still accepts it.
UNIFORM_BYTE_STD: Final[float] = 73.90027063549903
#: ``255 / sqrt(12)``, the standard deviation of a continuous uniform on
#: [0, 255]: qr-sampler's default until December 2026, and so what every study
#: without a conditioning block was sampled with. Such a study sends no
#: standard deviation; the harness bends its epsilon arm with this value, as it
#: always did. It is 0.39% too small for a byte.
LEGACY_BYTE_STD: Final[float] = 73.61215932167728
#: Bytes drawn per token by a study without a conditioning block (it keeps its
#: bytes, AGENTS.md invariant 9).
LEGACY_SAMPLE_COUNT: Final[int] = 10_000
#: SOURCE: qr-sampler ``sample_count`` default: the standard draw of a study
#: with the block, 800 AES blocks at the default discard (spec 4).
STANDARD_SAMPLE_COUNT: Final[int] = STANDARD_DRAW_BYTES


def sample_count(conditioning: Conditioning | None) -> int:
    """Bytes the amplifier draws per token in a study with this conditioning."""
    return LEGACY_SAMPLE_COUNT if conditioning is None else conditioning.draw_bytes


def byte_std(conditioning: Conditioning | None) -> float:
    """The standard deviation of one byte the amplifier of such a study compares with.

    :data:`UNIFORM_BYTE_STD` for a study with a conditioning block, which pins
    it; :data:`LEGACY_BYTE_STD` for a study without the block, which sends none.
    """
    return LEGACY_BYTE_STD if conditioning is None else UNIFORM_BYTE_STD


def sample_mean_se(conditioning: Conditioning | None) -> float:
    """Standard error of one token's byte mean in a study with this conditioning.

    ``byte_std / sqrt(sample_count)``, both the study's own.
    """
    return byte_std(conditioning) / math.sqrt(sample_count(conditioning))


def envelope_se(envelope: Mapping[str, Any]) -> float:
    """The standard error the amplifier has under ``envelope``, read from its pins.

    The inverse of what :func:`build_envelope` wrote: an envelope without
    ``qr_population_std`` is a study's without a conditioning block.
    """
    std = float(envelope.get("qr_population_std", LEGACY_BYTE_STD))
    return std / math.sqrt(int(envelope["qr_sample_count"]))


def amplifier_pins(conditioning: Conditioning | None) -> dict[str, Any]:
    """D-7: the amplifier triple and the study's draw size, pinned on every qr-llm arm.

    Including the QRNG arm, so all arms share one pipeline up to the source
    and :func:`bent_population_mean` bends by the standard error the engine
    really has. A study with a conditioning block also pins the byte's
    standard deviation (:data:`UNIFORM_BYTE_STD`).
    """
    pins = {**DETERMINISTIC_ENVELOPE, "qr_sample_count": sample_count(conditioning)}
    if conditioning is not None:
        pins["qr_population_std"] = UNIFORM_BYTE_STD
    return pins


def bent_population_mean(epsilon: float, conditioning: Conditioning | None) -> float:
    """Reference mean that turns every ``u = Φ(z)`` into ``Φ(z + epsilon)`` in such a study.

    The amplifier computes ``z = (M − μ0) / SE``; lowering ``μ0`` by
    ``epsilon · SE`` adds ``epsilon`` to every ``z``. The bend is meaning-blind
    and identical for every token, which is what a biased device would do. It
    is defined in standard errors, so it means the same at every draw size.
    ``SE`` is the study's (:func:`sample_mean_se`): its draw size, and the
    standard deviation its amplifier compares with.
    """
    return POPULATION_MEAN - float(epsilon) * sample_mean_se(conditioning)


#: SOURCE: qr-llm-research ``client/qr_args.py`` ``REFUSED_QR_KEYS`` /
#: ``REFUSED_QR_PREFIXES`` — a local mirror of qr-sampler's server-side rejection
#: of non-per-request fields, extended with the keys THIS builder owns (source,
#: preset, seed, bypass, epsilon) and the diagnostic / draw-size knobs cards
#: must never set (spec §2.2 common body).
REFUSED_QR_KEYS: Final[frozenset[str]] = frozenset(
    {
        # infrastructure (qr-llm-research mirror)
        "qr_fallback_mode",
        "qr_entropy_source_instances",
        # owned by this builder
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
        "qr_conditioning_mode",
        "qr_conditioning_key",
        "qr_conditioning_discard_bits",
        "qr_reference",
        "qr_entropy_card",
        "qr_request_class",
        # diagnostic / draw-size knobs
        "qr_diagnostic_mode",
        "qr_log_level",
        "qr_sample_count",
        "qr_draw_source_id",
    }
)
REFUSED_QR_PREFIXES: Final[tuple[str, ...]] = ("qr_grpc_", "qr_cb_", "qr_qrng_max_")
#: SOURCE: qr-sampler ``config/conditioning.py`` ``RETIRED_KEYS``: the keys of
#: the retired ``hash_truncate`` conditioning, refused with its message.
RETIRED_QR_KEYS: Final[frozenset[str]] = frozenset(
    {"qr_conditioning_hash", "qr_conditioning_in_bytes", "qr_conditioning_keep_bytes"}
)

# ── the sampling / source tables (spec §2.2) ─────────────────────────────────

#: Sampling → (qr_preset, extra pins) of a study with a conditioning block.
#: Greedy has no preset (it bypasses the plugin). A study without the block adds
#: :data:`CREATIVE_GUARD` to ``creative`` (:func:`sampling_pins`).
SAMPLING_TABLE: Final[dict[Sampling, tuple[str | None, dict[str, Any]]]] = {
    "creative": ("creative_sampling", {}),
    "t1_minp": ("normal_t1", {"qr_min_p_base": 0.10}),
    "greedy": (None, {"qr_bypass": True}),
}

#: Source → ``qr_entropy_source_type`` on the wire. ``provider`` has no qr envelope.
SOURCE_TYPES: Final[dict[Source, str]] = {
    "qrng": "quantum_grpc",
    "prng_seeded": "seeded_prng",
    "prng_system": "system",
    "prng_epsilon": "seeded_prng",
    # SOURCE: qr-sampler ``deployments/qr-server/qr-server.env.example``
    # ``QR_ENTROPY_SOURCE_INSTANCES``: the gRPC lane whose key is bound to
    # Qbert0G's ``prng_resample`` control (seeded windows of a frozen recorded
    # dragonfly-0 pool), the matched control for raw quantum bytes. No picker
    # of the web app offers it; a study file names it.
    "prng_resample": "qbert_prng_resample",
    # The same-route control (spec 9.2): the gRPC lane whose key is bound to
    # Qbert0G's keyed ``prng_uniform`` control. Its envelope is the quantum
    # arm's with two differences, this source and ``qr_seed`` (derived from the
    # arm's study seed, the eval, the prompt and the repetition, as for a
    # seeded arm), so the two arms share the call, the conditioning, the draw
    # size, the amplifier and the reference.
    "prng_uniform": "qbert_prng_uniform",
    # The keyed Markov model of a card, a matched control for raw bytes like
    # ``prng_resample``. No picker of the web app offers it; a study file names it.
    "prng_markov": "qbert_prng_markov",
}

#: The only keys on which qr-llm arms of one study may differ (spec §5.2).
EQUIVALENCE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "qr_entropy_source_type",
        "qr_seed",
        "qr_bias_epsilon",
        "qr_population_mean",
        "qr_conditioning_mode",
        "qr_conditioning_key",
        "qr_conditioning_discard_bits",
        "qr_reference",
        "qr_entropy_card",
    }
)


def on_raw_path(arm: Arm, conditioning: Conditioning | None) -> bool:
    """Whether ``arm`` draws raw bytes from the entropy server in a study with the block."""
    return (
        conditioning is not None
        and arm.source in CONDITIONED_SOURCES
        and (conditioning.mode == "raw" or arm.entropy == "raw")
    )


def conditioning_xargs(arm: Arm, conditioning: Conditioning | None) -> dict[str, Any]:
    """The conditioning keys of ``arm`` under the study's conditioning (spec 3.6).

    * a server-drawn arm on the conditioned path: ``qr_conditioning_mode:
      aes128``, ``qr_conditioning_key``, ``qr_conditioning_discard_bits``;
    * a server-drawn arm on the raw path of a study that has the block:
      ``qr_conditioning_mode: raw``, ``qr_reference`` and, on a quantum arm of
      a study that pins a card, ``qr_entropy_card``;
    * every other case (a study without the block, a seeded or system
      source): ``qr_conditioning_mode: raw`` alone, which means the ideal byte.

    The mode is always sent, so no process default of the engine decides it.
    """
    if conditioning is None or arm.source not in CONDITIONED_SOURCES:
        return {"qr_conditioning_mode": "raw"}
    if not on_raw_path(arm, conditioning):
        return {
            "qr_conditioning_mode": "aes128",
            "qr_conditioning_key": conditioning.key,
            "qr_conditioning_discard_bits": conditioning.discard_bits,
        }
    out: dict[str, Any] = {
        "qr_conditioning_mode": "raw",
        "qr_reference": conditioning.reference or "ideal",
    }
    if arm.source == "qrng" and conditioning.card is not None:
        out["qr_entropy_card"] = conditioning.card
    return out


def sampling_pins(
    sampling: Sampling, conditioning: Conditioning | None
) -> tuple[str | None, dict[str, Any]]:
    """``(qr_preset, extra pins)`` of ``sampling`` in a study with this conditioning.

    Like the draw size (:func:`sample_count`), the creative guard follows the
    study: a study without the block keeps ``qr_top_p: 0.95`` on ``creative``
    and its bytes; a study with the block sends no ``qr_top_p``.
    """
    preset, pins = SAMPLING_TABLE[sampling]
    if sampling == "creative" and conditioning is None:
        return preset, {**pins, **CREATIVE_GUARD}
    return preset, dict(pins)


GREEDY_QRNG_REASON: Final[str] = "greedy consults no randomness"

#: Default per-token ``top_logprobs`` depth for qr-llm targets (spec §2.2). It is a
#: default, not a hard limit: deployments set ``QR_EVALS_TOP_LOGPROBS`` (``Settings.
#: top_logprobs``) up to :data:`MAX_TOP_LOGPROBS`, matched by the engine's
#: ``--max-logprobs``, and pass it to :func:`build_request_body`.
TOP_LOGPROBS: Final[int] = DEFAULT_TOP_LOGPROBS

#: Closest OpenAI-surface approximation of each sampling mode for external
#: providers, in a study with a conditioning block. ``creative`` cannot be
#: reproduced outside qr-sampler (HVH drift is engine-side); its provider form
#: is a fixed T=1, and a study without the block adds the same far-tail guard
#: as on the engine (:func:`provider_sampling`).
PROVIDER_SAMPLING: Final[dict[Sampling, dict[str, float]]] = {
    "creative": {"temperature": 1.0},
    "t1_minp": {"temperature": 1.0, "min_p": 0.10},
    "greedy": {"temperature": 0.0},
}


def provider_sampling(sampling: Sampling, conditioning: Conditioning | None) -> dict[str, float]:
    """The provider form of ``sampling`` in a study with this conditioning.

    ``creative`` is ``temperature 1.0`` with ``top_p 0.95`` in a study without
    the block, and ``temperature 1.0`` alone in a study with it.
    """
    out = dict(PROVIDER_SAMPLING[sampling])
    if sampling == "creative" and conditioning is None:
        out["top_p"] = CREATIVE_GUARD["qr_top_p"]
    return out


class EnvelopeError(ValueError):
    """The arm / overrides cannot be turned into an honest envelope."""


@dataclass(frozen=True)
class SampleContext:
    """The per-request pairing key and card-level generation settings."""

    card_id: str
    prompt_id: str
    epoch: int
    max_tokens: int
    thinking: bool = False
    told_condition: str | None = None

    def sample_ref(self, arm_id: str) -> str:
        """``<arm_id>/<card_id>/<prompt_id>/<epoch>[/<told>]`` — the join key (store schema)."""
        parts = [arm_id, self.card_id, self.prompt_id, str(self.epoch)]
        if self.told_condition:
            parts.append(self.told_condition)
        return "/".join(parts)


def check_top_logprobs(depth: int) -> int:
    """Return ``depth`` if it is a valid per-token ``top_logprobs`` request, else raise.

    ``0`` asks for the chosen token's logprob only; the ceiling is
    :data:`MAX_TOP_LOGPROBS`. Whether the engine honours the depth is a readiness
    question (vLLM answers ``400`` above its ``--max-logprobs``).
    """
    if isinstance(depth, bool) or not isinstance(depth, int):
        raise EnvelopeError(f"top_logprobs must be an integer, got {depth!r}")
    if not 0 <= depth <= MAX_TOP_LOGPROBS:
        raise EnvelopeError(f"top_logprobs={depth} outside [0, {MAX_TOP_LOGPROBS}]")
    return depth


def validate_overrides(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """Refuse infrastructure / owned ``qr_*`` keys and non-``qr_*`` keys (fail before the first request)."""
    out = dict(overrides or {})
    if any(k in RETIRED_QR_KEYS for k in out) or out.get("qr_conditioning_mode") == (
        RETIRED_CONDITIONING_MODE
    ):
        raise EnvelopeError(RETIREMENT_MESSAGE)
    bad = sorted(
        k
        for k in out
        if not k.startswith("qr_") or k in REFUSED_QR_KEYS or k.startswith(REFUSED_QR_PREFIXES)
    )
    if bad:
        raise EnvelopeError(
            f"refused qr_* override keys {bad}: the harness owns the entropy source, preset, "
            "seed, amplifier and bypass; infrastructure and diagnostic keys are never forwarded"
        )
    return out


def request_seed(
    arm: Arm, ctx: SampleContext, conditioning: Conditioning | None = None
) -> int | None:
    """The derived per-request seed for seeded arms, else ``None`` (D-6).

    In a study with a ``conditioning`` block the told condition of the sample
    is part of the key, so the told cells of a prompt are separate draws on a
    seeded arm as they are on the quantum arm (``models/seeds.py``). A sample
    without a told condition, and every sample of a study without the block,
    keeps the key of four fields.
    """
    if arm.study_seed is None:
        return None
    told = ctx.told_condition if conditioning is not None else None
    return derive_seed(arm.study_seed, ctx.card_id, ctx.prompt_id, ctx.epoch, told or None)


def build_envelope(
    arm: Arm,
    ctx: SampleContext,
    overrides: Mapping[str, Any] | None = None,
    *,
    conditioning: Conditioning | None = None,
) -> dict[str, Any]:
    """The ``vllm_xargs`` dict for one generation on a qr-llm target.

    Key order is fixed (source, preset, sampling pins, seed, the amplifier
    triple, the draw size, the byte's standard deviation in a study with a
    conditioning block, bent reference mean, conditioning, card overrides) so
    the JSON bytes are reproducible; tests pin them.
    ``conditioning`` is the study's (:func:`conditioning_xargs`).
    """
    if arm.source == "provider":
        raise EnvelopeError(f"arm {arm.id!r}: provider arms carry no qr_* envelope")
    if arm.sampling == "greedy" and arm.source == "qrng":
        raise EnvelopeError(f"arm {arm.id!r}: {GREEDY_QRNG_REASON}")
    extra = validate_overrides(overrides)

    preset, pins = sampling_pins(arm.sampling, conditioning)
    if arm.sampling == "greedy":
        # qr_bypass hands sampling to vLLM's native sampler; qr-sampler refuses
        # a seed alongside bypass, and no entropy is drawn, so nothing else is sent.
        return {**pins, **extra}

    envelope: dict[str, Any] = {"qr_entropy_source_type": SOURCE_TYPES[arm.source]}
    envelope["qr_preset"] = preset
    envelope.update(pins)
    seed = request_seed(arm, ctx, conditioning)
    if seed is not None:
        envelope["qr_seed"] = seed
    envelope.update(amplifier_pins(conditioning))
    if arm.source == "prng_epsilon":
        # The engine has no epsilon hook (DEP-2); the bend is the amplifier's reference
        # mean, a per-request field. The arm stays `unavailable` until readiness sees it accepted.
        envelope["qr_population_mean"] = bent_population_mean(
            float(arm.epsilon or 0.0), conditioning
        )
    envelope.update(conditioning_xargs(arm, conditioning))
    envelope.update(extra)
    return envelope


def token_log_xargs(request_id: str) -> dict[str, Any]:
    """The two keys that ask qr-sampler for this request's per-token log.

    They are log controls, not sampling settings: qr-sampler keeps them out of
    its configuration, so they change neither what is sampled nor its config
    hash. For the same reason they are added to the request's ``vllm_xargs``
    only, never to the envelope returned by :func:`build_envelope`, whose hash
    is what the pre-registration and the provenance record pin.
    """
    return {"qr_token_log": True, "qr_request_id": request_id}  # nosec B105 - flags, no secret


def attempt_request_id(sample_ref: str, attempt: int, *, run_id: str) -> str:
    """The request id of a sample's ``attempt``-th completed reply, counted from 1.

    ``<run_id>:<sample_ref>`` for the first. The engine names the reply's token
    log after it, so no run reads a log another run left under the same sample
    ref (two studies share arm ids, and old logs are never cleaned; AUDIT-2
    A2-010). A reply generated in place of one the fallback rule set aside gets
    ``@`` and its number: its token log is a file of its own, so the records of
    the reply before stay where they are, and the harness cannot take them for
    this reply's. The join key of the stored rows is the sample ref alone.
    """
    if attempt < 1:
        raise ValueError(f"attempt must be >= 1, got {attempt}")
    ref = sample_ref if attempt == 1 else f"{sample_ref}@{attempt}"
    return f"{run_id}:{ref}"


def reply_id_xargs(request_id: str) -> dict[str, Any]:
    """``qr_request_id`` alone: the reply's identity, sent on every qr-llm request (spec 6.1).

    qr-sampler forwards it to the entropy server as the reply id, which keeps
    the reply on one card. It is a log argument, never part of the envelope.
    """
    return {"qr_request_id": request_id}


#: The two classes of a request (spec 7.2): a research reply may be frozen while
#: an interactive one is generating, an interactive one never is.
REQUEST_CLASSES: frozenset[str] = frozenset({"interactive", "research"})


def request_class_xargs(request_class: str) -> dict[str, Any]:
    """``qr_request_class``: whether the engine may freeze this reply (spec 7.2, R46).

    A log argument like ``qr_request_id``: qr-sampler keeps it out of its
    configuration, so it is never part of the envelope or of any hash.
    """
    if request_class not in REQUEST_CLASSES:
        raise EnvelopeError(f"qr_request_class must be one of {sorted(REQUEST_CLASSES)}")
    return {"qr_request_class": request_class}


def envelope_json(envelope: Mapping[str, Any]) -> str:
    """Canonical bytes (sorted keys, no whitespace) — what :func:`envelope_hash` hashes."""
    return canonical_json(dict(envelope), ensure_ascii=True)


def envelope_hash(envelope: Mapping[str, Any]) -> str:
    """``sha256(envelope_json)``; stored in ``Provenance.envelope_hash``."""
    return sha256_hex(envelope_json(envelope))


def pipeline_signature(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """The envelope with the entropy keys removed: what must be identical across arms."""
    return {k: v for k, v in envelope.items() if k not in EQUIVALENCE_KEYS}


def equivalence_violations(envelopes: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Readable reasons why the given ``{arm_id: envelope}`` set is not one pipeline.

    Empty ⇒ ``ReadinessReport.equivalence_ok``. Greedy (bypass) arms are
    excluded: they are sanity arms outside the pipeline by construction.
    """
    sigs = {
        arm_id: pipeline_signature(env)
        for arm_id, env in envelopes.items()
        if not env.get("qr_bypass")
    }
    if len(sigs) < 2:
        return []
    ref_id, ref = next(iter(sigs.items()))
    problems: list[str] = []
    for arm_id, sig in sigs.items():
        if sig == ref:
            continue
        keys = sorted(set(ref) | set(sig))
        diffs = [k for k in keys if ref.get(k, "<absent>") != sig.get(k, "<absent>")]
        problems.append(f"{arm_id} differs from {ref_id} on {diffs}")
    return problems


def _provider_sampling(
    arm: Arm,
    ctx: SampleContext,
    profile: ProviderProfile,
    top_logprobs: int = TOP_LOGPROBS,
    conditioning: Conditioning | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {}
    for key, value in provider_sampling(arm.sampling, conditioning).items():
        if profile.accepts(key):
            body[key] = value
    seed = request_seed(arm, ctx, conditioning)
    if seed is not None and profile.accepts("seed"):
        body["seed"] = seed
    if profile.wants_logprobs:
        body["logprobs"] = True
        if profile.accepts("top_logprobs") and profile.top_logprobs_cap > 0:
            body["top_logprobs"] = min(top_logprobs, profile.top_logprobs_cap)
    return body


def build_request_body(
    arm: Arm,
    model: ModelRef,
    ctx: SampleContext,
    messages: list[dict[str, Any]],
    *,
    priority: int = 0,
    stream: bool = True,
    overrides: Mapping[str, Any] | None = None,
    profile: ProviderProfile | None = None,
    top_logprobs: int = TOP_LOGPROBS,
    token_log: bool = False,
    conditioning: Conditioning | None = None,
    request_class: str = "research",
    request_id: str | None = None,
) -> dict[str, Any]:
    """The full chat-completions body (spec §2.2 common body).

    qr-llm targets get ``logprobs`` / ``top_logprobs`` / ``chat_template_kwargs`` /
    ``request_id`` / ``vllm_xargs`` / ``priority``; external targets get only what
    their :class:`ProviderProfile` accepts. The ``request_id`` is the sample's
    join key so engine-side token logs can be matched back (spec D-8).
    ``top_logprobs`` is the deployment's configured depth (default
    :data:`TOP_LOGPROBS`); provider arms are further capped by their profile.
    ``token_log`` asks the engine for the request's per-token log
    (:func:`token_log_xargs`); a greedy arm bypasses the sampler and has none.
    ``request_class`` goes to every qr-llm request (:func:`request_class_xargs`):
    ``research`` unless a person watches the sample.
    ``request_id`` replaces the sample's join key as the id of the request, of
    its token log and of the reply at the entropy server: a sample that is
    generated again in one run sends another id each time
    (:func:`attempt_request_id`), so no reply is read from the log of an
    earlier one. It is a log argument and changes neither the envelope nor a seed.
    """
    if arm.model != model.id:
        raise EnvelopeError(f"arm {arm.id!r} targets {arm.model!r}, got model {model.id!r}")
    depth = check_top_logprobs(top_logprobs)
    body: dict[str, Any] = {
        "model": model.served_name,
        "messages": messages,
        "max_tokens": ctx.max_tokens,
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}

    if model.provider == "qr_server":
        if arm.source == "provider":
            raise EnvelopeError(f"arm {arm.id!r}: source 'provider' is not a qr-llm source")
        envelope = build_envelope(arm, ctx, overrides, conditioning=conditioning)
        sent_id = request_id if request_id is not None else ctx.sample_ref(arm.id)
        if arm.sampling == "greedy":
            body["temperature"] = 0.0
        if token_log and arm.sampling != "greedy":
            envelope = {**envelope, **token_log_xargs(sent_id)}
        else:
            # The reply's identity (spec 6.1): the entropy server keeps one card
            # per reply by it. Like the log flag it is not configuration, so it
            # stays outside the envelope and every hash.
            envelope = {**envelope, **reply_id_xargs(sent_id)}
        envelope = {**envelope, **request_class_xargs(request_class)}
        body.update(
            {
                "logprobs": True,
                "top_logprobs": depth,
                "chat_template_kwargs": {"enable_thinking": ctx.thinking},
                "request_id": sent_id,
                "vllm_xargs": envelope,
                "priority": priority,
            }
        )
        return body

    if arm.source != "provider":
        raise EnvelopeError(
            f"arm {arm.id!r}: source {arm.source!r} needs the pinned qr-llm target, "
            f"not provider {model.provider!r}"
        )
    body.update(_provider_sampling(arm, ctx, profile or UNKNOWN_PROFILE, depth, conditioning))
    return body


__all__ = [
    "CREATIVE_GUARD",
    "DETERMINISTIC_ENVELOPE",
    "EQUIVALENCE_KEYS",
    "GREEDY_QRNG_REASON",
    "LEGACY_BYTE_STD",
    "LEGACY_SAMPLE_COUNT",
    "MAX_TOP_LOGPROBS",
    "POPULATION_MEAN",
    "PROVIDER_SAMPLING",
    "REQUEST_CLASSES",
    "REFUSED_QR_KEYS",
    "REFUSED_QR_PREFIXES",
    "RETIRED_QR_KEYS",
    "SAMPLING_TABLE",
    "SOURCE_TYPES",
    "STANDARD_SAMPLE_COUNT",
    "TOP_LOGPROBS",
    "UNIFORM_BYTE_STD",
    "EnvelopeError",
    "SampleContext",
    "amplifier_pins",
    "attempt_request_id",
    "bent_population_mean",
    "build_envelope",
    "build_request_body",
    "byte_std",
    "check_top_logprobs",
    "conditioning_xargs",
    "envelope_hash",
    "envelope_json",
    "envelope_se",
    "equivalence_violations",
    "on_raw_path",
    "request_class_xargs",
    "pipeline_signature",
    "provider_sampling",
    "reply_id_xargs",
    "request_seed",
    "sample_count",
    "sample_mean_se",
    "sampling_pins",
    "token_log_xargs",
    "validate_overrides",
]
