"""The frozen study configuration and its canonical hash (spec §4.1, §2.8, D-11).

A :class:`StudyConfig` is what the SPA builds, the prereg is rendered from and
the study record freezes at launch. Two properties matter more than anything
else here:

* **Strictness.** ``extra="forbid"`` and closed ``Literal`` enums, so an
  unknown key or an inadmissible combination (``greedy`` on the QRNG source, a
  seeded arm without a study seed, an ε value outside the pre-registered grid)
  fails at parse time rather than at run time.
* **Canonical bytes.** :func:`canonical_json` renders a config with sorted keys,
  no whitespace and NaN forbidden; :func:`config_hash` is the SHA-256 of those
  UTF-8 bytes. The prereg embeds this hash, and any later config diff flips
  ``prereg_stale`` on the run (spec §2.8). The vectors in
  ``backend/tests/test_schemas.py`` pin the byte layout.
* **Legacy bytes.** A config without a ``design`` block is a study from before
  the block existed and serializes without the key, so its hash, its study id
  and its frozen ``study.json`` are what they always were
  (``backend/tests/test_legacy_bytes.py``). A new optional field must follow the
  same rule: ``None`` by default and omitted when ``None``.

Layer 0: this module imports nothing internal. ``EstimateAssumptions`` is
therefore declared here as well as in :mod:`qr_llm_evals.cards.estimates`;
``test_schemas.py`` asserts the two JSON Schemas are identical so they cannot
drift apart.

``scripts/export_schemas.py`` exports these models for ``@qr-evals/contracts``;
keep field names stable and add a CHANGELOG entry when they change.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from qr_llm_evals import hashing

# ── shared identifiers and enums ─────────────────────────────────────────────

Slug = Annotated[str, Field(pattern=r"^[a-z0-9_]+$", min_length=1, max_length=64)]
CardId = Slug
ArmId = Slug
#: ``"qr-llm"`` | ``"openai:gpt-…"`` | ``"custom:<base_url>#<model>"``.
ModelId = Annotated[str, Field(min_length=1, max_length=256)]
Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

ModelFamily = Literal["qr_llm", "external"]
Provider = Literal["qr_server", "openai", "anthropic_compat", "custom"]
Sampling = Literal["creative", "t1_minp", "greedy"]
Source = Literal[
    "qrng",
    "prng_uniform",
    "prng_seeded",
    "prng_system",
    "prng_epsilon",
    "prng_resample",
    "prng_markov",
    "provider",
]
ObserverMode = Literal["supervised", "unsupervised"]
Availability = Literal["available", "unavailable"]
Display = Literal["single", "tiled"]
TextSize = Literal["sm", "md", "lg"]
StudyTemplate = Literal["study1"]
DataLicence = Literal["CC-BY-4.0"]

#: Achieved engine determinism (spec §2.2, §2.7 step 4); recorded, never assumed.
DeterminismTier = Literal["none", "sampling_deterministic", "serialized_replay", "load_invariant"]
#: Where Tier 0 records come from (spec D-8).
Tier0Source = Literal["engine_log", "api_logprobs"]
#: Provenance labels per source (spec §2.2). ``quantum`` is the only label that
#: may ever carry ``quantum=true`` (AGENTS.md invariant 2).
SourceLabel = Literal[
    "quantum",
    "seeded_prng",
    "system_prng",
    "seeded_prng_biased",
    "resampled_prng",
    "provider_prng",
    "server_uniform_prng",
    "server_markov_prng",
]
SOURCE_LABELS: dict[str, str] = {
    "qrng": "quantum",
    "prng_seeded": "seeded_prng",
    "prng_system": "system_prng",
    "prng_epsilon": "seeded_prng_biased",
    "prng_resample": "resampled_prng",
    "provider": "provider_prng",
    "prng_uniform": "server_uniform_prng",
    "prng_markov": "server_markov_prng",
}

#: Entropy conditioning (what the entropy server does to its raw bytes before
#: serving them). SOURCE: qr-sampler ``src/qr_sampler/config/conditioning.py``
#: ``CONDITIONING_MODES``, ``DISCARD_BITS_ALLOWED``, ``DEFAULT_KEY``,
#: ``DEFAULT_DISCARD_BITS`` and Qbert0G ``qbert0g.config`` (the same names).
#: The allowed values and the key are the stack's; the default discard is this
#: repo's own (below).
#: ``aes128``: every 16-byte raw block is encrypted on its own with AES-128
#: under a public key and the first ``(128 - discard_bits) / 8`` bytes of the
#: result are served. ``raw``: the measured bytes, untouched.
ConditioningMode = Literal["raw", "aes128"]
#: What a raw draw is compared with: a fair byte, the serving card's
#: characterised baseline, or the card's own recent draws (spec 5.3).
RawReference = Literal["ideal", "frozen", "sliding"]
#: The one value of ``Arm.entropy``: the arm draws raw bytes in a study whose
#: mode is ``aes128``.
ArmEntropy = Literal["raw"]
#: Bytes of one AES block.
AES_BLOCK_BYTES = 16
#: Bits of each block that may be thrown away: whole bytes, at least half.
DISCARD_BITS_ALLOWED: tuple[int, ...] = (64, 72, 80, 88, 96, 104, 112, 120)
DEFAULT_CONDITIONING_KEY = "0" * 32
#: What a new study discards: 88 bits, so 40 of every 128 are served (5 bytes
#: of each block). The measured min-entropy of a 16-byte raw block is about 89
#: bits on both cards, and half of it must cover the bits served. qr-sampler,
#: Qbert0G, the API and the chat keep 80 as their process default; a study
#: sends its own discard with every request, so their default never reaches one.
DEFAULT_DISCARD_BITS = 88
#: Bytes the amplifier draws per token in a study with a conditioning block that
#: names no size: 5,120 blocks at the default discard, 81,920 raw bytes. The size
#: measured on the box for 12 streams, half of them quantum (13 December 2026). A
#: study without the block draws ``models/envelope.LEGACY_SAMPLE_COUNT``.
STANDARD_DRAW_BYTES = 25_600
#: The refusal texts every repo of the stack shares (spec 2.1).
HALF_RULE_MESSAGE = (
    "Bits discarded must be a whole number of bytes between 64 and 120. Serving more "
    "than half of each block may compromise the integrity of the signal."
)
RETIREMENT_MESSAGE = (
    "`hash_truncate` conditioning (SHA-256, SHA-512, SHA3-256, BLAKE2b) was retired. "
    "Use mode `aes128` with a key and the bits discarded."
)
KEY_LENGTH_MESSAGE = "conditioning.key must be exactly 128 bits (32 hexadecimal characters)."
#: The mode and the keys of a conditioning block from before the retirement.
RETIRED_CONDITIONING_MODE = "hash_truncate"
RETIRED_CONDITIONING_KEYS: tuple[str, ...] = ("hash", "in_bytes", "keep_bytes")
#: Sources whose bytes come from the entropy server, so conditioning applies
#: (``cards/arm_roles.SERVER_DRAWN``; ``test_arm_roles.py`` compares the two).
CONDITIONED_SOURCES: frozenset[str] = frozenset(
    {"qrng", "prng_uniform", "prng_resample", "prng_markov"}
)
#: Same-route controls whose seed may be left out. Such an arm is keyed by
#: nothing the study registers, so it is the control of no contrast
#: (``cards/arm_roles``); with a seed it is one wherever its path is.
OPTIONALLY_SEEDED_SOURCES: frozenset[str] = frozenset({"prng_resample", "prng_markov"})

#: Study 1 seeds (PRD §7.1); each seed runs the full suite.
DEFAULT_SEEDS: tuple[int, ...] = (1, 7, 42)
#: Pre-registered ε grid for the biased-PRNG positive control (spec §4.1 Arm.epsilon).
#: ε is a shift of the amplifier's z in standard errors (``u' = Φ(z + ε)``,
#: ``models/envelope.bent_population_mean``); 0.50 is the thesis study's strong bend.
EPSILON_LEVELS: tuple[float, ...] = (0.01, 0.03, 0.10, 0.50)
#: ``qr_seed`` and study seeds are non-negative 63-bit integers (spec §2.2 derive_seed).
SEED_MAX_EXCLUSIVE = 2**63
#: Sources whose randomness is fixed by a study seed.
SEEDED_SOURCES: frozenset[str] = frozenset({"prng_seeded", "prng_epsilon", "prng_uniform"})
#: Control sources that run on a study seed: a biased arm must not share one.
SEEDED_CONTROL_SOURCES: frozenset[str] = frozenset(
    {"prng_seeded", "prng_uniform", "prng_resample", "prng_markov"}
)
#: Significance levels a designed study may register.
ALPHA_LEVELS: tuple[float, ...] = (0.05, 0.01, 0.005)
#: The most a study may set as an eval's token limit. ``cards/token_limits.py``
#: owns the number (``TOKEN_LIMIT_MAX``); it is repeated here because layer 0
#: modules do not import each other, and ``test_token_limits.py`` compares them.
MAX_TOKENS_CEILING = 64_000


def _on_grid(value: float, levels: tuple[float, ...]) -> bool:
    """Floats on a registered grid are compared with a tolerance, never as literals."""
    return any(abs(value - level) < 1e-12 for level in levels)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


#: Validation-context key of a draft read (:func:`read_draft`): a list that the
#: cross-field checks of ``StudyConfig`` add their problems to instead of raising.
DRAFT_PROBLEMS = "draft_problems"


def _settle(problems: list[str], info: ValidationInfo) -> None:
    """Raise the cross-field problems of a study, or hand them to a draft read."""
    if not problems:
        return
    collected = (info.context or {}).get(DRAFT_PROBLEMS)
    if isinstance(collected, list):
        collected.extend(problems)
        return
    raise ValueError("; ".join(problems))


# ── §4.1 nested models ───────────────────────────────────────────────────────


class ModelRef(_Strict):
    """A model the study talks to; ``served_name`` is the exact wire string."""

    id: ModelId
    family: ModelFamily
    provider: Provider
    served_name: str = Field(min_length=1)
    checkpoint: str | None = Field(
        default=None, description="e.g. HF id + revision, frozen at readiness."
    )


class Arm(_Strict):
    """``(model, sampling, source, determinism, observer_mode, seed?)`` — spec §2.2."""

    id: ArmId
    model: ModelId = Field(description="A ModelRef.id from StudyConfig.models.")
    sampling: Sampling
    source: Source
    study_seed: int | None = Field(
        default=None,
        ge=0,
        lt=SEED_MAX_EXCLUSIVE,
        description=(
            "Required for prng_seeded, prng_epsilon and prng_uniform; allowed for prng_resample "
            "and prng_markov, which are a contrast's control only with one. The per-request "
            "qr_seed is derived from it."
        ),
    )
    epsilon: float | None = Field(
        default=None, description="prng_epsilon only; one of EPSILON_LEVELS."
    )
    deterministic: bool = False
    observer_mode: ObserverMode = "unsupervised"
    availability: Availability = Field(
        default="available",
        description="Filled by the readiness check; unavailable arms are listed, not run.",
    )
    unavailable_reason: str | None = None
    entropy: ArmEntropy | None = Field(
        default=None,
        description=(
            "'raw' puts this arm on the raw path in a study whose conditioning mode is "
            "aes128. Server-drawn sources only. Never serialized as null, so an arm "
            "without it keeps its bytes."
        ),
    )

    @model_validator(mode="after")
    def _check_combination(self) -> Arm:
        if self.entropy is not None and self.source not in CONDITIONED_SOURCES:
            raise ValueError(
                f"arm {self.id!r}: entropy 'raw' applies only to a source that draws from the "
                f"entropy server ({sorted(CONDITIONED_SOURCES)}), not {self.source!r}"
            )
        if self.source in SEEDED_SOURCES and self.study_seed is None:
            raise ValueError(f"arm {self.id!r}: source {self.source!r} requires study_seed")
        if (
            self.source not in SEEDED_SOURCES
            and self.source not in OPTIONALLY_SEEDED_SOURCES
            and self.study_seed is not None
        ):
            raise ValueError(
                f"arm {self.id!r}: study_seed is meaningless for source {self.source!r}"
            )
        if self.source == "prng_epsilon":
            if self.epsilon is None or not any(
                abs(self.epsilon - e) < 1e-12 for e in EPSILON_LEVELS
            ):
                raise ValueError(
                    f"arm {self.id!r}: prng_epsilon requires epsilon in {list(EPSILON_LEVELS)}"
                )
        elif self.epsilon is not None:
            raise ValueError(f"arm {self.id!r}: epsilon is only valid for source 'prng_epsilon'")
        if self.sampling == "greedy" and self.source == "qrng":
            raise ValueError(f"arm {self.id!r}: greedy consults no randomness (not a QRNG arm)")
        if self.availability == "unavailable" and not self.unavailable_reason:
            raise ValueError(f"arm {self.id!r}: unavailable arms must carry unavailable_reason")
        return self

    @property
    def source_label(self) -> str:
        return SOURCE_LABELS[self.source]

    # No return annotation, for the reason given at ``StudyConfig._omit_absent_design``.
    @model_serializer(mode="wrap")
    def _omit_absent_entropy(self, handler: SerializerFunctionWrapHandler):  # type: ignore[no-untyped-def]
        data = handler(self)
        if data.get("entropy") is None:
            data.pop("entropy", None)
        return data


#: A card's device id as the entropy server names it (``dragonfly-0``).
DeviceId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", max_length=64)]
_HEX_KEY = re.compile(r"^[0-9A-Fa-f]{32}$")


class Conditioning(_Strict):
    """How entropy-server bytes reach every arm that draws them (spec 2.1, 3.6).

    ``aes128`` (the default of a new study): the server reads fresh raw bytes,
    cuts them into 16-byte blocks, encrypts every block on its own with
    AES-128 under ``key`` and serves the first ``16 - discard_bits / 8`` bytes
    of each result. No chaining, no key renewal, no secret: the key is public.
    ``raw`` serves the measured bytes untouched; the AES parameters are then
    unused and keep their defaults.

    ``draw_bytes`` is what the amplifier draws per token, on both paths.
    ``reference``, ``window_draws``, ``fingerprints`` and ``card`` describe the
    raw path (spec 5) and are allowed only in a study that has a raw arm;
    they are never serialized as null, so a study without them keeps its bytes.
    """

    mode: ConditioningMode = "aes128"
    key: str = Field(
        default=DEFAULT_CONDITIONING_KEY,
        description="AES-128 key: 32 hexadecimal characters, stored lower case. Public.",
    )
    discard_bits: int = Field(
        default=DEFAULT_DISCARD_BITS,
        description=f"Bits thrown away of each 128-bit block: one of {list(DISCARD_BITS_ALLOWED)}.",
    )
    draw_bytes: int = Field(
        default=STANDARD_DRAW_BYTES,
        ge=1,
        description="Bytes the amplifier draws per token (qr_sample_count).",
    )
    reference: RawReference | None = Field(
        default=None, description="What a raw draw is compared with. Raw arms only."
    )
    window_draws: int | None = Field(
        default=None,
        ge=1,
        description="The entropy server's sliding window W this study registers. Sliding only.",
    )
    fingerprints: dict[DeviceId, Sha256Hex] | None = Field(
        default=None,
        description="Fingerprint file hash per card: the frozen reference and sliding's cold start.",
    )
    card: DeviceId | None = Field(
        default=None, description="The card every raw quantum draw is pinned to."
    )

    @model_validator(mode="before")
    @classmethod
    def _refuse_retired(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and (
            data.get("mode") == RETIRED_CONDITIONING_MODE
            or any(k in data for k in RETIRED_CONDITIONING_KEYS)
        ):
            raise ValueError(RETIREMENT_MESSAGE)
        return data

    @field_validator("key", mode="before")
    @classmethod
    def _check_key(cls, value: Any) -> Any:
        if not isinstance(value, str) or not _HEX_KEY.match(value):
            raise ValueError(KEY_LENGTH_MESSAGE)
        return value.lower()

    @field_validator("discard_bits", mode="before")
    @classmethod
    def _check_discard(cls, value: Any) -> Any:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in DISCARD_BITS_ALLOWED
        ):
            raise ValueError(HALF_RULE_MESSAGE)
        return value

    @model_validator(mode="after")
    def _check_rules(self) -> Conditioning:
        if self.mode == "aes128" and self.draw_bytes % self.kept_bytes:
            raise ValueError(
                f"conditioning.draw_bytes ({self.draw_bytes}) must be a whole number of "
                f"blocks: a multiple of the {self.kept_bytes} bytes kept from each block."
            )
        if self.window_draws is not None and self.reference != "sliding":
            raise ValueError("conditioning.window_draws applies only to the sliding reference")
        if self.fingerprints is not None and self.reference not in ("frozen", "sliding"):
            raise ValueError(
                "conditioning.fingerprints apply only to the frozen and the sliding reference"
            )
        return self

    @property
    def kept_bytes(self) -> int:
        """Bytes served of each 16-byte block (5 at the default)."""
        return AES_BLOCK_BYTES - self.discard_bits // 8

    @property
    def kept_bits(self) -> int:
        return 8 * self.kept_bytes

    def raw_bytes_read(self, served: int | None = None) -> int:
        """Raw device bytes read to serve ``served`` bytes (default: one token's draw).

        81,920 for the standard 25,600-byte draw at the default discard; the
        draw itself on the raw path.
        """
        n = self.draw_bytes if served is None else served
        if self.mode == "raw":
            return n
        return -(-n // self.kept_bytes) * AES_BLOCK_BYTES

    def canonical(self) -> str:
        """``raw`` or ``aes128;<key>;<discard_bits>`` (spec 2.1), what the server echoes."""
        if self.mode == "raw":
            return "raw"
        return f"aes128;{self.key};{self.discard_bits}"

    # No return annotation, for the reason given at ``StudyConfig._omit_absent_design``.
    @model_serializer(mode="wrap")
    def _omit_absent_raw_keys(self, handler: SerializerFunctionWrapHandler):  # type: ignore[no-untyped-def]
        data = handler(self)
        for key in ("reference", "window_draws", "fingerprints", "card"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class CardOverrides(_Strict):
    """Frozen per-card overrides, applied within the card's declared bounds."""

    k: int | None = Field(default=None, ge=1)
    items: int | None = Field(default=None, ge=1)
    max_tokens: int | None = Field(
        default=None,
        ge=1,
        le=MAX_TOKENS_CEILING,
        description=(
            "Token limit of one reply of this eval; absent means the card's own max_tokens. "
            "Never serialized as null, so a study that sets none keeps its bytes."
        ),
    )

    # No return annotation, for the reason given at ``StudyConfig._omit_absent_design``.
    @model_serializer(mode="wrap")
    def _omit_absent_max_tokens(self, handler: SerializerFunctionWrapHandler):  # type: ignore[no-untyped-def]
        data = handler(self)
        if data.get("max_tokens") is None:
            data.pop("max_tokens", None)
        return data


class CardSelection(_Strict):
    card_id: CardId
    overrides: CardOverrides = Field(default_factory=CardOverrides)


#: The study judge when a study names none: the current Claude Haiku.
DEFAULT_JUDGE_MODEL = "claude-haiku-5-5"
JudgeThinking = Literal["disabled", "model_default"]

#: Claude model ids that name one model for good. Anthropic publishes these
#: without a date, and no second name moves between them. An id that is not
#: here and has no date may be an alias that the provider points at a newer
#: snapshot one day (``claude-haiku-4-5`` is one: its snapshot is
#: ``claude-haiku-4-5-20251001``). Add an id only when the provider's model
#: list gives it as the full id.
FIXED_JUDGE_MODELS: frozenset[str] = frozenset(
    {
        "claude-haiku-5-5",
        "claude-sonnet-4-6",
        "claude-sonnet-5",
        "claude-sonnet-5-5",
        "claude-opus-4-6",
        "claude-opus-4-7",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-opus-5-5",
        "claude-fable-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-mythos-5",
        "claude-mythos-5-1",
        "claude-mythos-5-2",
    }
)
#: A dated snapshot ends with the day it was cut: ``-YYYYMMDD``.
_DATED_MODEL_RE = re.compile(r"-20\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])$")


def judge_model_pinned(model: str) -> bool:
    """True when ``model`` names one model for good: a dated snapshot or a fixed id."""
    return model in FIXED_JUDGE_MODELS or _DATED_MODEL_RE.search(model) is not None


class JudgeSpec(_Strict):
    """The study's shared judge: an Anthropic Messages API call on the user's own key.

    Every field is part of the study configuration and so of its
    pre-registration hash; a judge cannot be re-tuned after registration
    without the hashes changing.
    """

    provider: Literal["anthropic"] = "anthropic"
    model: str = Field(
        default=DEFAULT_JUDGE_MODEL,
        min_length=1,
        description=(
            "The exact model id sent with every judge call. A study with a design or a "
            "conditioning block must name one that cannot move: a dated snapshot "
            "(-YYYYMMDD) or an id the provider publishes as fixed."
        ),
    )
    temperature: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Sampling temperature sent with each judge call; None sends none. Current Claude "
            "models reject the parameter, so it is only for older models that accept it."
        ),
    )
    max_tokens: int = Field(
        default=1024, ge=64, le=16000, description="Output cap of one judge call."
    )
    thinking: JudgeThinking = Field(
        default="disabled",
        description=(
            "'disabled' asks for a single pass with no extended thinking; 'model_default' sends "
            "nothing and lets the model decide (needed for models that refuse 'disabled')."
        ),
    )
    rubric_hash: Sha256Hex | None = None


class DisplaySettings(_Strict):
    """Per-display supervised settings (FR-5.5)."""

    session_min: int = Field(ge=1)
    break_min: int = Field(ge=0)
    streams: int = Field(ge=1)
    text_size: TextSize
    show_thinking: bool


class SettingsByDisplay(_Strict):
    single: DisplaySettings = Field(
        default_factory=lambda: DisplaySettings(
            session_min=30, break_min=10, streams=1, text_size="md", show_thinking=True
        )
    )
    tiled: DisplaySettings = Field(
        default_factory=lambda: DisplaySettings(
            session_min=30, break_min=10, streams=4, text_size="sm", show_thinking=False
        )
    )


class SupervisedConfig(_Strict):
    display: Display = "single"
    settings_by_display: SettingsByDisplay = Field(default_factory=SettingsByDisplay)
    intention_timer_min: int = Field(default=3, ge=1, description="2–5 recommended.")
    refocus_s: int = Field(default=30, ge=0)
    group: bool = False
    target_pool_hash: Sha256Hex | None = Field(
        default=None, description="sha256 of evals/_pools/targets_200.yaml (LF bytes)."
    )
    questionnaires_hash: Sha256Hex | None = Field(
        default=None, description="sha256 of config/questionnaires.yaml (LF bytes)."
    )

    @property
    def settings(self) -> DisplaySettings:
        return getattr(self.settings_by_display, self.display)  # type: ignore[no-any-return]


class EstimateAssumptions(_Strict):
    """Mirror of ``cards.estimates.EstimateAssumptions`` (layer-0 rule forbids the import)."""

    tps_by_model: dict[str, float] = Field(
        default_factory=lambda: {"qr-llm": 400.0},
        description="Aggregate generated tokens/s assumed per model id.",
    )
    reading_tps: float = Field(default=45.0, gt=0)
    tiled_streams: int = Field(default=4, ge=1)
    session_min: int = Field(default=30, ge=1)


class PilotConfig(_Strict):
    enabled: bool = True
    prompts: int = Field(default=200, ge=1)


# ── the design block ─────────────────────────────────────────────────────────


class EndpointRef(_Strict):
    """One endpoint of one selected card, named as the card names it."""

    card_id: CardId
    endpoint: str = Field(min_length=1)


class MarginDecl(EndpointRef):
    """An equivalence margin declared for an endpoint whose card states no SESOI."""

    margin: float = Field(gt=0, allow_inf_nan=False)


class StudyDesign(_Strict):
    """What the study claims and tests, declared by the researcher before launch.

    Without this block the analysis plan is the built-in one: the Study 1 plan,
    and in a study with a ``conditioning`` block that plan with all the quantum
    arms of a comparison held against all its controls. With this block,
    the plan is projected from these declarations: the confirmatory endpoints,
    the significance level, whether the absence of an effect may be claimed, and
    the biased-sampler level that has to be detected for that claim to stand.
    Whether an endpoint can carry a confirmatory test is a property of its card
    and is checked where the plan is built; this layer cannot see the cards.
    """

    version: Literal[1] = 1
    claim: Literal["difference", "difference_or_equivalence"]
    confirmatory: list[EndpointRef] = Field(min_length=1, max_length=8)
    alpha: float = Field(default=0.05, json_schema_extra={"enum": list(ALPHA_LEVELS)})
    sensitivity_epsilon: float | None = Field(
        default=None,
        json_schema_extra={"enum": [*EPSILON_LEVELS, None]},
        description="The ε of the biased arm that serves as the positive control.",
    )
    margins: list[MarginDecl] = Field(default_factory=list)

    # A level off its grid is a malformed value of one field, like a claim that
    # is not one of the two. It is refused here and not with the cross-field
    # checks of ``StudyConfig``, which a draft read reports instead of raising:
    # the setup page holds both fields as enums and could not show such a draft.
    @field_validator("alpha")
    @classmethod
    def _alpha_on_grid(cls, value: float) -> float:
        if not _on_grid(value, ALPHA_LEVELS):
            raise ValueError(f"design.alpha must be one of {list(ALPHA_LEVELS)}")
        return value

    @field_validator("sensitivity_epsilon")
    @classmethod
    def _epsilon_on_grid(cls, value: float | None) -> float | None:
        if value is not None and not _on_grid(value, EPSILON_LEVELS):
            raise ValueError(
                f"design.sensitivity_epsilon must be one of {list(EPSILON_LEVELS)} or null"
            )
        return value


# ── a study's own decision report ────────────────────────────────────────────

#: A decision module is a folder of ``studies/`` in the deployed repository; a
#: study names it by the folder's name and nothing else, so no path can be given.
DecisionModuleId = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
#: The constants of a decision block, as canonical JSON, may take this many bytes.
DECISION_SETTINGS_MAX_BYTES = 16_384


class StudyDecision(_Strict):
    """The decision report a study computes beside the harness's own analysis.

    ``module`` names a folder of ``studies/`` that holds a ``study_module.py``
    (:mod:`qr_llm_evals.analysis.study_module` says what that file offers).
    ``settings`` are the module's constants: the thresholds its decision rules
    use. They are frozen with the study, so the config hash fixes them, and
    the module reads them from the frozen study and from nowhere else. The
    harness does not know what they mean; the module checks them when the
    study is launched, and a study whose module refuses them is not frozen.
    """

    module: DecisionModuleId
    settings: dict[str, Any] = Field(
        description="The module's constants, as plain JSON. Checked by the module at launch."
    )

    @field_validator("settings")
    @classmethod
    def _plain_json(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            text = hashing.canonical_json(value)
        except (TypeError, ValueError) as err:
            raise ValueError(f"decision.settings must be plain JSON: {err}") from err
        if len(text.encode("utf-8")) > DECISION_SETTINGS_MAX_BYTES:
            raise ValueError(
                f"decision.settings is larger than {DECISION_SETTINGS_MAX_BYTES} bytes"
            )
        return value


# ── §4.1 StudyConfig ─────────────────────────────────────────────────────────


class StudyConfig(_Strict):
    """Everything the prereg freezes. ``config_hash(study)`` is its identity."""

    schema_version: Literal[1] = 1
    title: str = Field(min_length=1)
    authors: list[str] = Field(min_length=1)
    contact: str = Field(min_length=1)
    created_at: AwareDatetime
    template: StudyTemplate | None = None
    models: list[ModelRef] = Field(min_length=1)
    arms: list[Arm] = Field(min_length=1)
    cards: list[CardSelection] = Field(min_length=1)
    design: StudyDesign | None = Field(
        default=None,
        description="Absent on studies from before the design block; never serialized as null.",
    )
    conditioning: Conditioning | None = Field(
        default=None,
        description=(
            "Entropy conditioning of the arms that draw from the entropy server. Absent "
            "on studies from before the field (they ran on raw bytes); never serialized as null."
        ),
    )
    decision: StudyDecision | None = Field(
        default=None,
        description=(
            "The study's own decision report: a module of studies/ and its constants. "
            "Absent on a study that has none; never serialized as null."
        ),
    )
    judge: JudgeSpec
    narrative_model: ModelRef
    supervised: SupervisedConfig | None = None
    seeds: list[int] = Field(default_factory=lambda: list(DEFAULT_SEEDS), min_length=1)
    estimates: EstimateAssumptions = Field(default_factory=EstimateAssumptions)
    pilot: PilotConfig = Field(default_factory=PilotConfig)
    expectations: str = Field(
        default="", description="Researchers' prior expectations, free text, frozen."
    )
    data_licence: DataLicence = "CC-BY-4.0"

    @model_validator(mode="after")
    def _check_cross_references(self, info: ValidationInfo) -> StudyConfig:
        problems: list[str] = []
        model_ids = [m.id for m in self.models]
        for label, ids in (
            ("model", model_ids),
            ("arm", [a.id for a in self.arms]),
            ("card", [c.card_id for c in self.cards]),
        ):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            if dupes:
                problems.append(f"duplicate {label} ids: {dupes}")
        for seed in self.seeds:
            if not 0 <= seed < SEED_MAX_EXCLUSIVE:
                problems.append(f"seed {seed} outside [0, 2**63)")
        if len(set(self.seeds)) != len(self.seeds):
            problems.append("seeds must be distinct")
        for arm in self.arms:
            if arm.model not in model_ids:
                problems.append(f"arm {arm.id!r} references unknown model {arm.model!r}")
            if arm.observer_mode == "supervised" and self.supervised is None:
                problems.append(f"arm {arm.id!r} is supervised but supervised config is null")
            if arm.study_seed is not None and arm.study_seed not in self.seeds:
                problems.append(f"arm {arm.id!r} study_seed {arm.study_seed} not in seeds")
        problems.extend(self._conditioning_problems())
        problems.extend(self._judge_problems())
        _settle(problems, info)
        return self

    def _judge_problems(self) -> list[str]:
        """A study with a design or a conditioning block names a judge model that cannot move.

        A study without either block is from before the rule and keeps what it names.
        """
        if self.design is None and self.conditioning is None:
            return []
        if judge_model_pinned(self.judge.model):
            return []
        return [
            f"judge.model {self.judge.model!r} is not a pinned model id: name a dated "
            "snapshot (an id that ends in -YYYYMMDD) or an id the provider publishes as "
            f"fixed ({', '.join(sorted(FIXED_JUDGE_MODELS))}), so that every reply of the "
            "study is judged by the same model"
        ]

    def raw_arms(self) -> list[Arm]:
        """The arms that draw raw bytes from the entropy server in a study with the block.

        Every server-drawn arm of a raw study, and the ``entropy: raw`` arms of
        an ``aes128`` study. A study without the block has none: its arms run
        against the ideal byte as they always did and send no reference key.
        """
        conditioning = self.conditioning
        if conditioning is None:
            return []
        return [
            a
            for a in self.arms
            if a.source in CONDITIONED_SOURCES
            and (conditioning.mode == "raw" or a.entropy == "raw")
        ]

    def _conditioning_problems(self) -> list[str]:
        conditioning = self.conditioning
        problems: list[str] = []
        if conditioning is None or conditioning.mode == "raw":
            for arm in self.arms:
                if arm.entropy is not None:
                    problems.append(
                        f"arm {arm.id!r}: entropy 'raw' needs a conditioning block with mode "
                        "'aes128' (every server-drawn arm of this study is raw already)"
                    )
        if conditioning is None:
            return problems
        raw = self.raw_arms()
        if not raw:
            for key in ("reference", "window_draws", "fingerprints", "card"):
                if getattr(conditioning, key) is not None:
                    problems.append(
                        f"conditioning.{key} applies only to a study with a raw arm, and this "
                        "study has none"
                    )
            return problems
        if conditioning.reference is None:
            problems.append(
                f"conditioning.reference is required: arms {[a.id for a in raw]} draw raw "
                "bytes, and a raw study names its reference (ideal, frozen or sliding)"
            )
        if conditioning.card is not None and not any(a.source == "qrng" for a in raw):
            problems.append("conditioning.card pins a raw quantum arm, and this study has none")
        return problems

    @model_validator(mode="after")
    def _check_design(self, info: ValidationInfo) -> StudyConfig:
        design = self.design
        if design is None:
            return self
        problems: list[str] = []
        epsilon = design.sensitivity_epsilon
        if design.claim == "difference_or_equivalence" and epsilon is None:
            problems.append(
                "design.claim 'difference_or_equivalence' requires design.sensitivity_epsilon"
            )

        selected = {c.card_id for c in self.cards}
        confirmatory = [(r.card_id, r.endpoint) for r in design.confirmatory]
        margins = [(m.card_id, m.endpoint) for m in design.margins]
        for label, refs in (("confirmatory", confirmatory), ("margins", margins)):
            dupes = sorted({"/".join(ref) for ref in refs if refs.count(ref) > 1})
            if dupes:
                problems.append(f"duplicate design.{label} endpoints: {dupes}")
        for card_id in dict.fromkeys(card_id for card_id, _ in confirmatory):
            if card_id not in selected:
                problems.append(
                    f"design.confirmatory names card {card_id!r}, which is not selected"
                )
        for ref in dict.fromkeys(margins):
            if ref not in confirmatory:
                problems.append(
                    f"design.margins names {'/'.join(ref)}, which is not a confirmatory endpoint"
                )

        # A source cell is one (model, sampling) pair in which quantum sampling
        # is compared with seeded pseudo-random sampling. Cells are never pooled.
        def compared(arm: Arm, source: str) -> bool:
            return (
                arm.source == source
                and arm.observer_mode == "unsupervised"
                and arm.availability == "available"
            )

        conditioning = self.conditioning

        def path(arm: Arm) -> str:
            # ``cards/arm_roles.path_of`` for a server-drawn arm; models may not import cards.
            if conditioning is None or conditioning.mode == "raw" or arm.entropy == "raw":
                return "raw"
            return "conditioned"

        def controls(quantum: Arm, cell_arms: list[Arm]) -> list[Arm]:
            # ``cards/arm_roles.controls_of``: keyed same-route controls of the quantum
            # arm's path first, else the cell's seeded arms.
            same_route = [
                a
                for a in cell_arms
                if a.source in CONDITIONED_SOURCES
                and a.source != "qrng"
                and a.study_seed is not None
                and a.availability == "available"
                and a.observer_mode == quantum.observer_mode
                and path(a) == path(quantum)
            ]
            return same_route or [a for a in cell_arms if compared(a, "prng_seeded")]

        cells = sorted({(a.model, a.sampling) for a in self.arms if compared(a, "qrng")})
        if not cells:
            problems.append(
                "design needs at least one (model, sampling) cell with an available "
                "unsupervised qrng arm"
            )
        for model, sampling in cells:
            cell = f"cell {model}/{sampling}"
            arms = [a for a in self.arms if a.model == model and a.sampling == sampling]
            paths = sorted(
                {path(a) for a in arms if a.source == "qrng" and a.availability == "available"}
            )
            if len(paths) > 1:
                problems.append(
                    f"{cell}: quantum arms on both paths ({', '.join(paths)}); a designed study "
                    "holds one path per cell"
                )
            baseline = next((a for a in arms if compared(a, "qrng")), None)
            kinds: dict[str, list[int | None]] = {}
            for control in controls(baseline, arms) if baseline is not None else []:
                kinds.setdefault(control.source, []).append(control.study_seed)
            # Any number of quantum arms and of controls, at least one of each. Two
            # controls on one seed would be one reply twice, not two replicates.
            found = [seed for s in kinds.values() for seed in s]
            if not found:
                problems.append(
                    f"{cell}: at least one available unsupervised control arm on the quantum "
                    "arms' path is required"
                )
            elif any(len(set(s)) != len(s) for s in kinds.values()):
                problems.append(
                    f"{cell}: control arms of one kind on the quantum arms' path must run on "
                    f"distinct seeds, found seeds {found}"
                )
            if epsilon is None:
                continue
            # The positive control may be unavailable (it then resolves to an
            # absent control), but it must be declared, and on a seed of its
            # own: sharing a seed with a control arm ties its stream to that arm.
            biased = [
                a
                for a in arms
                if a.source == "prng_epsilon"
                and a.epsilon is not None
                and abs(a.epsilon - epsilon) < 1e-12
            ]
            if len(biased) != 1:
                problems.append(
                    f"{cell}: exactly one prng_epsilon arm at epsilon {epsilon} is required, "
                    f"found {[a.id for a in biased]}"
                )
            else:
                shared = next(
                    (
                        a
                        for a in arms
                        if a.study_seed == biased[0].study_seed
                        and a.source in SEEDED_CONTROL_SOURCES
                    ),
                    None,
                )
                if shared is not None:
                    problems.append(
                        f"{cell}: prng_epsilon arm {biased[0].id!r} shares study_seed "
                        f"{biased[0].study_seed} with a {shared.source} arm"
                    )
        _settle(problems, info)
        return self

    # No return annotation on purpose: pydantic would take it as the model's
    # serialization schema, and the OpenAPI document would lose every field.
    @model_serializer(mode="wrap")
    def _omit_absent_design(self, handler: SerializerFunctionWrapHandler):  # type: ignore[no-untyped-def]
        data = handler(self)
        if data.get("design") is None:
            data.pop("design", None)
        if data.get("conditioning") is None:
            data.pop("conditioning", None)
        if data.get("decision") is None:
            data.pop("decision", None)
        return data


# ── canonical JSON + hash (spec §2.8, D-11) ──────────────────────────────────


def canonical_json(obj: BaseModel | Mapping[str, Any]) -> str:
    """Sorted keys, no whitespace, NaN/Infinity forbidden, UTF-8 (no ASCII escaping).

    The same bytes for the same config on every platform; this is what
    :func:`config_hash` hashes and what ``study.json`` stores.
    """
    data = obj.model_dump(mode="json") if isinstance(obj, BaseModel) else dict(obj)
    return hashing.canonical_json(data)


def config_hash(obj: BaseModel | Mapping[str, Any]) -> str:
    """``sha256(canonical_json(obj))`` as lowercase hex."""
    return hashing.sha256_hex(canonical_json(obj))


#: The mark of a study whose content somebody still has to confirm. A template
#: writes it into the text of the part that is open (the thesis study names its
#: evals and sizes this way). A study is frozen at its first launch, so a launch
#: is refused while the mark is anywhere in the study; reading, rendering and
#: estimating such a study stay possible. ``apps/web/src/lib/problems.ts``
#: repeats the word and a test there reads it from this file.
UNCONFIRMED_MARK = "TO_BE_CONFIRMED"


def unconfirmed_fields(config: StudyConfig) -> list[str]:
    """The top-level keys of ``config`` whose value holds :data:`UNCONFIRMED_MARK`, in file order."""
    dumped = config.model_dump(mode="json")
    return [
        key
        for key, value in dumped.items()
        if UNCONFIRMED_MARK in json.dumps(value, ensure_ascii=False)
    ]


def read_draft(raw: Any) -> tuple[StudyConfig, list[str]]:
    """``raw`` as a study that may still break the rules that span several fields.

    A study that is being put together can be well formed and not yet
    consistent: an outcome names an eval that was just unticked, the claim
    needs a control that is not there yet. The setup page holds such a draft
    and saves it to a file, so the file has to load again. This reads it:
    every field is validated exactly as ``StudyConfig.model_validate`` does
    (types, ranges, required fields, unknown keys, a level that is not on its
    grid, and the rules of a single arm), so anything malformed still raises
    ``ValidationError``, and the two
    cross-field checks of ``StudyConfig`` (references between models, arms,
    seeds and evals, and the design block against the arms and evals) report
    what they find instead of raising.

    Returns the study with its defaults filled in and the problems, in the
    words the strict validation uses. No problems means the study is valid. A
    study that has problems is a draft: it must not be launched, frozen or
    planned, and every other caller keeps the strict validation.
    """
    problems: list[str] = []
    study = StudyConfig.model_validate(raw, context={DRAFT_PROBLEMS: problems})
    return study, problems


__all__ = [
    "ALPHA_LEVELS",
    "AES_BLOCK_BYTES",
    "CONDITIONED_SOURCES",
    "DEFAULT_CONDITIONING_KEY",
    "DEFAULT_DISCARD_BITS",
    "DISCARD_BITS_ALLOWED",
    "HALF_RULE_MESSAGE",
    "KEY_LENGTH_MESSAGE",
    "RETIRED_CONDITIONING_KEYS",
    "RETIRED_CONDITIONING_MODE",
    "RETIREMENT_MESSAGE",
    "STANDARD_DRAW_BYTES",
    "ArmEntropy",
    "Conditioning",
    "ConditioningMode",
    "DeviceId",
    "RawReference",
    "DEFAULT_SEEDS",
    "DRAFT_PROBLEMS",
    "EPSILON_LEVELS",
    "MAX_TOKENS_CEILING",
    "SEED_MAX_EXCLUSIVE",
    "SEEDED_SOURCES",
    "OPTIONALLY_SEEDED_SOURCES",
    "SOURCE_LABELS",
    "UNCONFIRMED_MARK",
    "Arm",
    "ArmId",
    "Availability",
    "CardId",
    "CardOverrides",
    "CardSelection",
    "DataLicence",
    "DeterminismTier",
    "Display",
    "DisplaySettings",
    "EndpointRef",
    "EstimateAssumptions",
    "DEFAULT_JUDGE_MODEL",
    "FIXED_JUDGE_MODELS",
    "JudgeSpec",
    "JudgeThinking",
    "judge_model_pinned",
    "MarginDecl",
    "ModelFamily",
    "ModelId",
    "ModelRef",
    "ObserverMode",
    "PilotConfig",
    "Provider",
    "Sampling",
    "SettingsByDisplay",
    "Sha256Hex",
    "Source",
    "SourceLabel",
    "StudyConfig",
    "StudyDecision",
    "StudyDesign",
    "StudyTemplate",
    "SupervisedConfig",
    "TextSize",
    "Tier0Source",
    "canonical_json",
    "config_hash",
    "unconfirmed_fields",
]
