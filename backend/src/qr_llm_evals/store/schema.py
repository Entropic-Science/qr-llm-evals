"""Run-time records persisted by the store (spec §4.4, §4.5).

``Run`` lives in ``runs/<run_id>/run.json`` (and the SQLite ``runs`` index),
``GenerationRow`` / ``JudgeRow`` are JSONL lines per ``(arm, card)``, ``Taint``
lines go to ``taints.jsonl``, ``ResultFlag`` lines to ``flags.jsonl``, and
``ReadinessReport`` is ``readiness.json``. A ``Halt`` is one stop of the run by
a result check and is kept in ``Run.halts``.

Two AGENTS.md invariants are enforced *here*, in the schema, so no code path can
violate them by accident:

* **Never label PRNG output as quantum** — :class:`Provenance` rejects
  ``quantum=true`` unless ``source_label == "quantum"`` **and** the engine
  reported zero fallbacks and no degradation for the sample. A reply the
  fallback rule keeps although some of its tokens fell back
  (``Provenance.fallback_share``) is therefore never labelled quantum.
* **Never persist keys** — :class:`Run` carries ``keys_present`` booleans only;
  there is no field a secret could be written into.

Layer 1: may import ``cards`` / ``models`` (layer 0).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from qr_llm_evals.cards.prerequisites import MissingPrerequisite
from qr_llm_evals.cards.result_checks import (
    CAUSE_PHRASES,
    FLAG_PHASE,
    HALT_SAMPLE_REFS,
    REPLY_ATTEMPTS,
    FlagKind,
    FlagPhase,
    HaltPhase,
    JudgeStatus,
    StopRule,
    StopScope,
)
from qr_llm_evals.logging_utils import redact_shapes
from qr_llm_evals.models.schema import (
    SEED_MAX_EXCLUSIVE,
    ArmId,
    CardId,
    DeterminismTier,
    ModelId,
    Sampling,
    Sha256Hex,
    SourceLabel,
    Tier0Source,
)

RunKind = Literal["pilot", "full"]
RunState = Literal["created", "running", "paused", "needs_keys", "analysing", "complete", "aborted"]
TaintKind = Literal["engine_fallback", "qrng_degraded", "stateless_row", "stream_error"]
ToldCondition = Literal["told_qrng", "told_prng", "told_nothing"]
#: Which timing window a generation was dispatched in (spec §2.9).
GenerationWindow = Literal["supervised", "break", "unsupervised"]
FinishReason = Literal["stop", "length", "abort", "error"]

#: ``<arm_id>/<card_id>/<prompt_id>/<epoch>[/<told>]`` — the join key shared by
#: generations, Tier 0 records and judge rows; also sent as the engine ``request_id``.
SampleRef = Annotated[str, Field(min_length=1, max_length=512)]
Identifier = Annotated[str, Field(min_length=1, max_length=128)]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: Fields left out of the stored form when they are ``None`` or empty. The one
    #: reader of this list is ``qr_llm_evals.records.stored_form``, which is what a
    #: file holds (``store.artifacts.dump_row``) and what a pre-registration prints.
    #: A field added to a record after files of it were written is listed here, so
    #: a record that does not use it keeps the bytes it always had and an older
    #: harness can still read it. ``model_dump()`` keeps every field.
    OMIT_WHEN_EMPTY: ClassVar[frozenset[str]] = frozenset()


class Taint(_Record):
    """A sample or window whose quantum claim (or integrity) is compromised."""

    sample_ref: SampleRef | None = None
    window_id: Identifier | None = None
    kind: TaintKind
    detail: str = ""
    at: AwareDatetime

    @model_validator(mode="after")
    def _check_target(self) -> Taint:
        if self.sample_ref is None and self.window_id is None:
            raise ValueError("taint must name a sample_ref or a window_id")
        return self


class ResultFlag(_Record):
    """One line of ``flags.jsonl``: a result check found something about a sample.

    A flag is not an exclusion. The sample stays in every analysis exactly as
    before; nothing in ``analysis/`` reads this file. It is joined to the other
    records by ``sample_ref``.
    """

    OMIT_WHEN_EMPTY: ClassVar[frozenset[str]] = frozenset({"count"})

    sample_ref: SampleRef
    kind: FlagKind
    phase: FlagPhase
    card_id: CardId
    arm_id: ArmId
    detail: str = Field(
        default="",
        max_length=300,
        description=(
            "Written by the harness only: lengths, counts, a stop reason, an HTTP status, an "
            "exception class name. Never a key and never an upstream error message."
        ),
    )
    count: int | None = Field(
        default=None, ge=1, description="How many times the thing was seen in the sample."
    )
    at: AwareDatetime

    @model_validator(mode="after")
    def _check_phase(self) -> ResultFlag:
        if FLAG_PHASE[self.kind] != self.phase:
            raise ValueError(
                f"flag kind {self.kind!r} belongs to phase {FLAG_PHASE[self.kind]!r}, "
                f"not {self.phase!r}"
            )
        return self


#: What a key of ``Halt.causes`` or ``Halt.counts`` may look like:
#:
#: * an HTTP status (``HTTP 502``);
#: * a class name, with or without its module: letters only, starting with a
#:   capital (``ReadTimeout``, ``httpx.ConnectError``);
#: * a name in the catalogue's style (a taint or flag kind, a count): one to six
#:   lower-case words of at most 20 letters joined by ``_``, each with at most
#:   one digit at its end (``in_a_row``, ``tier0_missing``);
#: * an arm and an eval (``qrng/creative``).
#:
#: Besides these, one of the catalogue's phrases (``CAUSE_PHRASES``) is kept. No
#: other text of several words is: a sentence from outside the harness is not a
#: name. The shapes leave no room for a long run of mixed letters and digits,
#: which is what a provider key looks like. They cannot tell a single word from
#: outside (``invalid``, ``Unauthorized``) from a name, and they keep any
#: ``x/y`` of lower-case letters, digits and underscores.
_HALT_NAME = re.compile(
    r"HTTP \d{3}"
    r"|(?:[a-z][a-z0-9_]{0,19}\.){0,3}[A-Z][A-Za-z]{2,39}"
    r"|[a-z]{1,20}\d?(?:_[a-z]{1,20}\d?){0,5}"
    r"|[a-z0-9_]{1,64}/[a-z0-9_]{1,64}"
)
#: The key a cause or count is tallied under when it is not such a name.
OTHER_CAUSE = "other"


def _is_halt_name(key: str) -> bool:
    if key in CAUSE_PHRASES:
        return True
    return _HALT_NAME.fullmatch(key) is not None and redact_shapes(key) == key


def _halt_names(tally: dict[str, int]) -> dict[str, int]:
    """``tally`` with every key that is not a harness name, or holds a secret, merged."""
    named: dict[str, int] = {}
    for key, n in tally.items():
        name = key if _is_halt_name(key) else OTHER_CAUSE
        named[name] = named.get(name, 0) + n
    return named


class Halt(_Record):
    """One stop of a run by a result check, kept in ``Run.halts``.

    A stop is a pause with a stored reason: nothing is removed and nothing
    resumes by itself. ``resumed_at`` is empty while the halt is open and is
    stamped by the run that the host resumes.

    A halt is written to ``run.json``, sent as an event and served on open
    routes, so it must never hold a key (AGENTS.md invariant 3). The Breaker
    writes fixed sentences and the harness's own names, and the record guards
    what it is given all the same. A cause or count is kept under its own name
    only when that name has the shape of one the harness writes
    (``_HALT_NAME``) or is one of the catalogue's phrases; anything else, such
    as an upstream error message, is tallied as :data:`OTHER_CAUSE`. The
    sentence, the recovery text, ``scope_id`` and the sample refs pass through
    a redaction of the known provider key shapes. A halt the runner stores is
    made with :meth:`for_run`, which first takes out the keys the run itself
    holds (its ``SecretBag``), and only those: a key another run registered
    is none of this run's business and must not turn its causes into
    ``other``.

    The limit of that guard: a key the run does not hold and that has no
    known shape is not recognised in those four text fields, nor as a cause
    written like an arm and eval pair (``x/y``). Only a hand-edited
    ``run.json`` or a caller that passes free text can put one there.
    """

    rule: StopRule
    scope: StopScope
    scope_id: str | None = Field(
        default=None, description="The arm or the card the rule fired for; empty otherwise."
    )
    phase: HaltPhase
    at: AwareDatetime
    sentence: str = Field(description="What the rule saw, with the real scope and counts.")
    recovery: str = Field(description="What Resume can and cannot recover after this stop.")
    counts: dict[str, int] = Field(default_factory=dict)
    causes: dict[str, int] = Field(
        default_factory=dict,
        description="A tally by cause in the harness's own words (an HTTP status, a class name).",
    )
    sample_refs: list[SampleRef] = Field(default_factory=list, max_length=HALT_SAMPLE_REFS)
    resumed_at: AwareDatetime | None = None

    @classmethod
    def for_run(cls, *, redact: Callable[[str], str], **fields: Any) -> Halt:
        """A halt of one run, its text cleaned of that run's own keys (``redact``)."""
        for name in ("sentence", "recovery", "scope_id"):
            if isinstance(fields.get(name), str):
                fields[name] = redact(fields[name])
        fields["sample_refs"] = [redact(ref) for ref in fields.get("sample_refs", ())]
        for name in ("counts", "causes"):
            tally: dict[str, int] = {}
            for key, n in dict(fields.get(name) or {}).items():
                kept = key if redact(key) == key else OTHER_CAUSE
                tally[kept] = tally.get(kept, 0) + n
            fields[name] = tally
        return cls.model_validate(fields)

    @field_validator("sentence", "recovery", "scope_id")
    @classmethod
    def _text_without_secrets(cls, value: str | None) -> str | None:
        return None if value is None else redact_shapes(value)

    @field_validator("sample_refs")
    @classmethod
    def _refs_without_secrets(cls, value: list[str]) -> list[str]:
        return [redact_shapes(ref) for ref in value]

    @field_validator("counts", "causes")
    @classmethod
    def _harness_names_only(cls, value: dict[str, int]) -> dict[str, int]:
        return _halt_names(value)

    @model_validator(mode="after")
    def _check_scope(self) -> Halt:
        if (self.scope in ("arm", "card")) != (self.scope_id is not None):
            raise ValueError("scope_id names the arm or the card, and is empty for any other scope")
        return self


class CardProgress(_Record):
    done: int = Field(default=0, ge=0)
    total: int = Field(default=0, ge=0)
    aborted: int = Field(default=0, ge=0)


class ArmProgress(_Record):
    by_card: dict[CardId, CardProgress] = Field(default_factory=dict)


class Progress(_Record):
    by_arm: dict[ArmId, ArmProgress] = Field(default_factory=dict)


class EntropyHealth(_Record):
    """Snapshot of ``GET /health/entropy`` (spec §2.7 step 1)."""

    rpc_ok: bool
    currently_degraded: bool
    fallback_count: int = Field(ge=0)
    source_type: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)


class ArmReadiness(_Record):
    available: bool
    reason: str | None = None
    resolved_qr_args: dict[str, Any] = Field(
        default_factory=dict, description="The qr_* envelope the engine accepted for this arm."
    )


#: The checks of the entropy server's route (spec 8.5, 9.3), by name.
ReadinessCheckName = Literal[
    "server_control",
    "same_route_equivalence",
    "route_test",
    "raw_reference",
    "conditioning_applied",
    "quantum_card",
]


class ReadinessCheck(_Record):
    """One check of the entropy server's route, for one arm (spec 9.3).

    A check that fails makes its arm unavailable with the same text as reason.
    """

    name: ReadinessCheckName
    arm_id: ArmId
    ok: bool
    detail: str = Field(max_length=4000)


class Components(_Record):
    """What the harness ran against: the sampler in the engine and its entropy server.

    Read from the engine's ``GET /health/entropy`` at readiness, after the
    probes have drawn. A value the engine did not report is ``None``; an older
    qr-sampler reports none of them.
    """

    sampler_version: str | None = Field(
        default=None, max_length=128, description="The qr-sampler installed in the engine."
    )
    token_log_version: int | None = Field(
        default=None, ge=1, description="Layout version of the token logs that sampler writes."
    )
    entropy_server_version: str | None = Field(
        default=None,
        max_length=128,
        description="The entropy server (Qbert0G) as it named itself in its latest answer.",
    )
    entropy_api_level: int | None = Field(
        default=None,
        ge=0,
        description="The entropy server's contract level; 2 is the draw context of a reply.",
    )


class QuantumLoad(_Record):
    """The quantum replies a readiness check generated at once, and how they were served.

    As many as a run of the study has in flight on its quantum arms: half of
    the limit on requests in flight, rounded down
    (``cards/schedule.quantum_streams``), at the study's draw size. They run
    beside the seeded replays of the determinism step. ``cards`` is the
    number of those replies each card served, so it says how many quantum
    replies share a card during a run.
    """

    streams: int = Field(
        ge=1,
        description=(
            "Quantum replies generated at the same time: the streams of a run's quantum "
            "line, half of the limit on requests in flight."
        ),
    )
    completed: int = Field(ge=0, description="How many of them completed.")
    cards: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Per card of the entropy server, how many of the replies it served, read from "
            "their token logs. Empty when the engine's token log was not read."
        ),
    )
    tokens: int = Field(
        default=0, ge=0, description="Token rows of those logs that say where they were drawn."
    )
    fallback_tokens: int = Field(
        default=0,
        ge=0,
        description="How many of those tokens the engine drew from its fallback source.",
    )


class EngineSettings(_Record):
    """How the engine shares itself, as it reported at readiness, beside the harness's own numbers.

    Read from the block ``engine`` of the engine's ``GET /health/entropy``
    (qr-sampler writes it when the engine is built). A value the engine did not
    report is ``None``; ``reported`` is false when the block was absent.
    """

    reported: bool = Field(description="The engine sent the block `engine`.")
    max_num_seqs: int | None = Field(
        default=None, ge=1, description="Replies the engine runs at once (its slots)."
    )
    scheduling_policy: str | None = Field(
        default=None, max_length=64, description="How the engine orders the requests that wait."
    )
    freeze: bool | None = Field(
        default=None, description="The engine freezes research replies for people's (archived)."
    )
    max_inflight: int | None = Field(
        default=None,
        ge=1,
        description="This backend's limit on requests in flight (QR_EVALS_MAX_INFLIGHT).",
    )
    priority: int | None = Field(
        default=None,
        description="The priority this backend sends research with (QR_EVALS_PRIORITY).",
    )
    max_model_len: int | None = Field(
        default=None,
        ge=1,
        description="The engine's context length (vLLM GET /v1/models, max_model_len).",
    )
    largest_request_tokens: int | None = Field(
        default=None,
        ge=1,
        description="The study's largest token limit plus the prompt allowance.",
    )


class KvBudget(_Record):
    """The engine's KV cache against a study's worst case (engine sharing, item 3).

    The worst case is every stream of the study at the largest token limit of
    its evals, with a prompt of ``prompt_allowance`` tokens, at once.
    """

    capacity_tokens: int = Field(
        ge=1, description="num_gpu_blocks x block_size of vllm:cache_config_info."
    )
    streams: int = Field(ge=1, description="The study's requests in flight.")
    largest_token_limit: int = Field(ge=1, description="The largest token limit of its evals.")
    prompt_allowance: int = Field(ge=0, description="Tokens allowed for a prompt (an assumption).")
    worst_case_tokens: int = Field(ge=0)
    left_tokens: int = Field(description="Capacity minus the worst case; below 0 it does not fit.")


class ReadinessReport(_Record):
    """Result of ``POST /api/readiness`` (spec §2.7)."""

    OMIT_WHEN_EMPTY: ClassVar[frozenset[str]] = frozenset(
        {"checks", "warnings", "components", "quantum_load", "engine", "kv_budget"}
    )

    at: AwareDatetime
    entropy: EntropyHealth
    arms: dict[ArmId, ArmReadiness] = Field(default_factory=dict)
    equivalence_ok: bool = Field(
        description="All qr-llm arms differ only in entropy source / seed / epsilon."
    )
    determinism_tier: DeterminismTier
    tier0_source: Tier0Source
    epsilon_supported: bool
    measured_tps: float | None = Field(default=None, gt=0)
    checks: list[ReadinessCheck] = Field(
        default_factory=list,
        description="Checks of the entropy server's route; absent when the study needs none.",
    )
    warnings: list[str] = Field(
        default_factory=list, description="Findings that leave every arm available."
    )
    prerequisites: list[MissingPrerequisite] = Field(
        default_factory=list,
        description=(
            "What the selected evals need and this machine does not have: a dataset file, an "
            "optional package, the sandbox service. Empty when nothing is missing."
        ),
    )
    components: Components | None = Field(
        default=None,
        description=(
            "The versions of the sampler and of the entropy server the check ran against. "
            "Absent on a report made before the harness read them."
        ),
    )

    quantum_load: QuantumLoad | None = Field(
        default=None,
        description=(
            "The quantum replies the check generated at once, as many as a run of the study "
            "has in flight, and the cards that served them. Absent for a study without a "
            "quantum arm on the engine, where the load was not measured, and on a report made "
            "before the harness recorded it."
        ),
    )

    engine: EngineSettings | None = Field(
        default=None,
        description=(
            "The engine's slots, queue policy and freeze as it reported them, with this "
            "backend's limit and priority. Absent for a study without an arm on the engine "
            "and on a report made before the harness read them."
        ),
    )
    kv_budget: KvBudget | None = Field(
        default=None,
        description=(
            "The engine's KV cache against the study's worst case. Absent when the engine's "
            "metrics did not report the cache, and on a report made before the harness read it."
        ),
    )

    # The one record whose ``model_dump()`` leaves fields out as well, and only these
    # three: the answer of ``POST /readiness`` never had them when they were empty, and a
    # client renders a pre-registration from the report it was given. Everything else is
    # ``OMIT_WHEN_EMPTY`` and the stored form. No return annotation: pydantic would take
    # it as the serialization schema.
    @model_serializer(mode="wrap")
    def _omit_empty_prerequisites(self, handler: SerializerFunctionWrapHandler):  # type: ignore[no-untyped-def]
        data = handler(self)
        if not data.get("prerequisites"):
            data.pop("prerequisites", None)
        # The same for a report made before the harness read the components
        # or recorded its quantum load.
        for name in ("components", "quantum_load", "engine", "kv_budget"):
            if data.get(name) is None:
                data.pop(name, None)
        return data


class Provenance(_Record):
    """Where a sample's randomness came from (spec §4.4, AGENTS.md invariant 2)."""

    OMIT_WHEN_EMPTY: ClassVar[frozenset[str]] = frozenset(
        {"conditioning", "entropy_devices", "fallback_share"}
    )

    model_id: ModelId
    served_name: str
    checkpoint: str | None = None
    sampling: Sampling
    preset: str | None = Field(default=None, description="qr_preset sent, if a qr-llm target.")
    envelope_hash: Sha256Hex
    source_label: SourceLabel
    quantum: bool
    study_seed: int | None = Field(default=None, ge=0, lt=SEED_MAX_EXCLUSIVE)
    qr_seed: int | None = Field(default=None, ge=0, lt=SEED_MAX_EXCLUSIVE)
    epsilon: float | None = None
    engine_fallback_delta: int = Field(default=0, ge=0)
    engine_degraded: bool = False
    engine_last_source: str | None = None
    determinism_tier: DeterminismTier
    pipeline_pinned: bool
    conditioning: str | None = Field(
        default=None,
        max_length=160,
        description=(
            "What the request asked of the entropy: the canonical conditioning string "
            "(aes128;<key>;<discard_bits>) or raw:<reference>. Absent on older rows."
        ),
    )
    entropy_devices: list[str] | None = Field(
        default=None,
        description=(
            "The distinct cards or controls that served the sample's tokens, in order of "
            "first use, from the engine's token log. Absent when the log names none."
        ),
    )
    fallback_share: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description=(
            "The share of the reply's tokens that were not drawn from the arm's entropy "
            "source, from the reply's own token records: `engine_fallback_delta` over the "
            "number of those records. Absent when every token was drawn from the source, "
            "when the reply has no token records of the engine, and on rows written before "
            "the fallback rule."
        ),
    )

    @model_validator(mode="after")
    def _never_label_prng_as_quantum(self) -> Provenance:
        if self.quantum:
            if self.source_label != "quantum":
                raise ValueError(
                    f"quantum=true is impossible for source_label {self.source_label!r}"
                )
            if self.engine_fallback_delta > 0 or self.engine_degraded or self.fallback_share:
                raise ValueError("quantum=true requires zero engine fallbacks and no degradation")
        return self


class Usage(_Record):
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)


class Timing(_Record):
    started: AwareDatetime
    first_token: AwareDatetime | None = None
    finished: AwareDatetime | None = None
    tps: float | None = Field(default=None, ge=0)


class Freezes(_Record):
    """How often, and for how long, the engine froze a research reply (spec 7.5, R51).

    While a person chats with the engine, qr-sampler holds research replies
    back between two tokens and writes a freeze row to the reply's token log
    when it lets one go on. A freeze is not a failure: it writes no taint and
    excludes nothing.
    """

    count: int = Field(ge=1)
    total_ms: int = Field(ge=0)


class GenerationRow(_Record):
    """One line of ``generations.jsonl``."""

    OMIT_WHEN_EMPTY: ClassVar[frozenset[str]] = frozenset(
        {"freezes", "resumes", "card_wait_ms", "attempt", "set_aside"}
    )

    sample_ref: SampleRef
    arm_id: ArmId
    card_id: CardId
    prompt_id: Identifier
    epoch: int = Field(ge=0)
    told_condition: ToldCondition | None = None
    messages_hash: Sha256Hex
    output: str
    thinking: str | None = None
    finish_reason: FinishReason
    usage: Usage = Field(default_factory=Usage)
    provenance: Provenance
    timing: Timing
    session_id: Identifier | None = None
    window: GenerationWindow = "unsupervised"
    qr_seed: int | None = Field(default=None, ge=0, lt=SEED_MAX_EXCLUSIVE)
    request_id: str
    freezes: Freezes | None = Field(
        default=None,
        description=(
            "No longer written: qr-sampler's freeze of research replies is archived. On a row "
            "of an earlier run, the freezes of the reply from the freeze rows of its token "
            "log. Read so that such a row still loads."
        ),
    )
    resumes: int | None = Field(
        default=None,
        ge=1,
        description=(
            "How often the engine preempted the reply and added it again (the resume rows "
            "of its token log): its KV cache ran out. The tokens are kept and the sampler "
            "state was rebuilt. Counted, never a rule. Absent when there was none."
        ),
    )
    card_wait_ms: int | None = Field(
        default=None,
        ge=1,
        description=(
            "No longer written. On a row of a run under schedule version 1: milliseconds the "
            "reply, or its wave of a matched set, stood in line for a free card of the "
            "entropy server, when at most two replies of quantum arms were in flight. Since "
            "version 2 no reply waits for a card and no row carries the field."
        ),
    )
    attempt: int | None = Field(
        default=None,
        ge=1,
        le=REPLY_ATTEMPTS,
        description=(
            "Which of the sample's completed replies this is, counted from 1, under the "
            "fallback rule (cards/result_checks/). Written on every reply that was set "
            "aside and on a reply generated in place of one; absent on a sample's first "
            "reply that was kept, and on every row written before the rule."
        ),
    )
    set_aside: bool | None = Field(
        default=None,
        description=(
            "True on a reply the fallback rule set aside: more than the rule's share of its "
            "tokens were not drawn from the arm's source, and the sample was generated again "
            "on its arm. Such a row is a line of set_aside/generations.jsonl, never of "
            "generations.jsonl, and is in no analysis. Absent on every other row."
        ),
    )

    @model_validator(mode="after")
    def _check_set_aside(self) -> GenerationRow:
        if self.set_aside is False:
            raise ValueError("set_aside is true or absent")
        if self.set_aside and (self.attempt is None or self.provenance.fallback_share is None):
            raise ValueError("a reply that was set aside names its attempt and its fallback share")
        return self


class JudgeRow(_Record):
    """One line of ``judge/<judge_id>.jsonl``.

    A row whose ``status`` says a reply was received (``ok``, ``unreadable``,
    ``out_of_range``) is final: the judge is not asked again for that sample.
    Only a ``failed`` row, and a row from before rows had a status that has no
    score, is asked again when the run is resumed.
    """

    OMIT_WHEN_EMPTY: ClassVar[frozenset[str]] = frozenset(
        {"status", "stop_reason", "reader_version", "served_model"}
    )

    sample_ref: SampleRef
    judge_id: Identifier
    model: str
    served_model: str | None = Field(
        default=None,
        max_length=200,
        description=(
            "The model id the judge's API named in its reply. `model` is the id the harness "
            "asked for; the two differ when the provider resolved the request to another "
            "model. Empty when no reply came, when the API named none, and on rows written "
            "before the field."
        ),
    )
    rubric_hash: Sha256Hex
    score: float | None = None
    fields: dict[str, float | None] = Field(
        default_factory=dict,
        description=(
            "Further named values the card's judge_fields() read from the judge's reply; "
            "the analysis joins them to the sample's score row."
        ),
    )
    raw: str = ""
    usage: Usage = Field(default_factory=Usage)
    at: AwareDatetime
    status: JudgeStatus | None = Field(
        default=None,
        description=(
            "ok: a score was read. failed: no reply came. unreadable: a reply came and no "
            "score could be read from it. out_of_range: the value read is not one the rubric "
            "allows. Empty on rows written before result checks."
        ),
    )
    stop_reason: str | None = Field(
        default=None, max_length=64, description="The judge's own stop reason, when it gave one."
    )
    reader_version: int | None = Field(
        default=None, ge=1, description="Version of the reader that read this reply."
    )

    @model_validator(mode="after")
    def _check_status(self) -> JudgeRow:
        if self.status == "ok" and self.score is None:
            raise ValueError("a judge row with status 'ok' needs a score")
        if self.status in ("failed", "unreadable", "out_of_range") and self.score is not None:
            raise ValueError(f"a judge row with status {self.status!r} has no score")
        return self


class PublicRun(_Record):
    """What an open route may say about a run: ``run.json`` without its server-only fields.

    A field of the run belongs here unless it must stay on the server; those
    are the four that :class:`Run` adds.
    """

    OMIT_WHEN_EMPTY: ClassVar[frozenset[str]] = frozenset(
        {
            "halts",
            "checks_version",
            "schedule_version",
            "sittings",
            "interrupted_at",
            "engine_preemptions",
        }
    )

    run_id: Identifier
    study_id: Identifier
    kind: RunKind
    state: RunState = "created"
    created_at: AwareDatetime
    prereg_hash: Sha256Hex | None = None
    config_hash: Sha256Hex
    prereg_stale: bool = False
    readiness: ReadinessReport | None = None
    tier0_source: Tier0Source | None = None
    determinism_tier: DeterminismTier = "none"
    progress: Progress = Field(default_factory=Progress)
    taints: list[Taint] = Field(
        default_factory=list,
        description=(
            "Never written: always an empty list. The taints of a run are the lines of "
            "taints.jsonl; their counts are on GET /runs/{id}/health and in StudyView.health."
        ),
    )
    withdrawn: bool = False
    needs_keys: bool = False
    halts: list[Halt] = Field(
        default_factory=list,
        description="Every stop of the run by a result check, oldest first; never shortened.",
    )
    checks_version: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Version of the result checks the run started under; empty for a run made "
            "before result checks."
        ),
    )
    schedule_version: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Version of the schedule (cards/schedule.py) the run started under. Every "
            "version generates the matched sets of an eval in the order fixed by the "
            "config and plan hashes. Under 2 the quantum arms share one line and the "
            "other arms another, each line in that order across its arms and on its "
            "own streams (at most half of the limit on requests in flight for the "
            "quantum line); under 1 the arms of a set were started together and a set "
            "had ended before the next began; a run of version 1 is not resumed under 2. "
            "Empty for a run started before the schedule; such a run keeps the order of its "
            "plan when resumed."
        ),
    )
    sittings: list[AwareDatetime] = Field(
        default_factory=list,
        description=(
            "When each sitting of a scheduled run's generation began: the start, every "
            "resume and every return from a host pause, oldest first. The schedule "
            "report reads it to list the matched sets whose replies were generated in "
            "more than one sitting. Empty for a run without a schedule_version."
        ),
    )
    interrupted_at: AwareDatetime | None = Field(
        default=None,
        description=(
            "When a backend that stopped, or was found to have ended without stopping, "
            "interrupted this run while it was executing. Empty for a run nothing "
            "interrupted, and again once the run was started or resumed afterwards."
        ),
    )
    engine_preemptions: int | None = Field(
        default=None,
        ge=0,
        description=(
            "How far the engine's count of preempted replies (vllm:num_preemptions_total) "
            "moved while this run generated, summed over its sittings. The engine counts "
            "every reply, people's too. A count, never a rule: nothing is excluded or "
            "generated again for it. Empty when the engine's metrics could not be read."
        ),
    )

    def open_halts(self) -> list[Halt]:
        """Halts the host has not resumed past."""
        return [halt for halt in self.halts if halt.resumed_at is None]


#: The fields of ``run.json`` that stay on the server: who launched the run, how its
#: host is recognised and which keys it was given. No open route serves them and a
#: bundle does not carry them.
SERVER_ONLY_RUN_FIELDS: frozenset[str] = frozenset(
    {"key_name", "owner_id", "host_token_hash", "keys_present"}
)


class Run(PublicRun):
    """``runs/<run_id>/run.json``. Secrets never appear here: ``keys_present`` only.

    The four fields added here are :data:`SERVER_ONLY_RUN_FIELDS`. Each has a
    default, so the record of a run read from a bundle, which does not carry
    them, is still a ``Run``: it has no launcher and no host.
    """

    key_name: str = Field(
        default="", description="Name of the launch key that gated the run (never the key)."
    )
    owner_id: str | None = Field(
        default=None,
        description="Account that launched the run; None for a run launched with a bare key.",
    )
    host_token_hash: Sha256Hex | None = Field(
        default=None,
        description="SHA-256 of the host token; None for a run nobody on this server hosts.",
    )
    keys_present: dict[str, bool] = Field(
        default_factory=dict, description="e.g. {'judge': true, 'openai': false}."
    )

    def public(self) -> PublicRun:
        """The record without its server-only fields."""
        return PublicRun.model_validate(self.model_dump(exclude=set(SERVER_ONLY_RUN_FIELDS)))

    def with_halt(self, halt: Halt) -> Run:
        """A copy of the record with ``halt`` added at the end."""
        return self.model_copy(update={"halts": [*self.halts, halt]})

    def with_halts_resumed(self, at: datetime) -> Run:
        """A copy in which every open halt is stamped as resumed at ``at``."""
        stamped = [
            halt if halt.resumed_at is not None else halt.model_copy(update={"resumed_at": at})
            for halt in self.halts
        ]
        return self.model_copy(update={"halts": stamped})


__all__ = [
    "ArmProgress",
    "ArmReadiness",
    "CardProgress",
    "Components",
    "EntropyHealth",
    "FinishReason",
    "EngineSettings",
    "Freezes",
    "KvBudget",
    "GenerationRow",
    "GenerationWindow",
    "Halt",
    "Identifier",
    "JudgeRow",
    "Progress",
    "Provenance",
    "PublicRun",
    "ReadinessCheck",
    "ReadinessCheckName",
    "QuantumLoad",
    "ReadinessReport",
    "ResultFlag",
    "Run",
    "RunKind",
    "RunState",
    "SERVER_ONLY_RUN_FIELDS",
    "SampleRef",
    "Taint",
    "TaintKind",
    "Timing",
    "ToldCondition",
    "Usage",
]
