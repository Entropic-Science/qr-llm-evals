"""Request / response bodies of the HTTP API (spec §4.7).

These are the *wire* shapes of the routes S11 owns; the domain records they
carry (``StudyConfig``, ``Run``, ``ReadinessReport``, ``SelectionEstimate``)
live in their own ``schema.py`` modules. ``scripts/export_schemas.py``
registers the response models here so ``@qr-evals/contracts`` has typed
clients for every route.

Secrets: ``provider_keys`` of :class:`LaunchRequest` and :class:`RunKeysRequest`
are the only places a key enters the process. The model never leaves a
handler; ``LaunchResponse`` carries the host token exactly once, and
:class:`RunView` carries the run without its server-only fields (spec D-14).
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

from qr_llm_evals.cards.estimates import SelectionEstimate
from qr_llm_evals.cards.prerequisites import MissingPrerequisite
from qr_llm_evals.cards.schema import EvalCard
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.cards.token_limits import TokenLimit
from qr_llm_evals.keys.secrets import MAX_SECRET_LENGTH
from qr_llm_evals.models.schema import JudgeSpec, StudyConfig
from qr_llm_evals.runner.preview import CONTENT_LIMIT, ItemSource
from qr_llm_evals.store.health import TaintKey
from qr_llm_evals.store.schema import PublicRun, ReadinessReport, RunKind, ToldCondition
from qr_llm_evals.supervised.schema import (
    AnswerValue,
    Observer,
    ObserverPresence,
    Session,
)

ControlAction = Literal["start", "pause", "resume", "abort"]
#: The provider key slots (``keys.secrets.KNOWN_PROVIDERS``; a test compares the two).
ProviderSlot = Literal["openai", "anthropic", "custom"]
#: Keys a request hands over: known slots only, each value bounded. ``null`` leaves a slot empty.
ProviderKeys = dict[
    ProviderSlot, Annotated[str, StringConstraints(max_length=MAX_SECRET_LENGTH)] | None
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ── GET /health ───────────────────────────────────────────────────────────────


class EngineStatus(_Strict):
    origin: str
    reachable: bool
    detail: str | None = None
    checked_at: str


class HealthResponse(_Strict):
    status: Literal["ok", "degraded"]
    service: str = "qr-llm-evals"
    version: str
    commit: str | None = None
    key_verify: Literal["file", "probe"]
    engine: EngineStatus
    active_runs: int = Field(ge=0)


# ── GET /cards ────────────────────────────────────────────────────────────────


class CardEstimateSummary(_Strict):
    """A card's cost on the default qr-llm target at catalogue throughput."""

    model_id: str
    tokens_per_arm: int = Field(ge=0)
    time_unsupervised_h: float = Field(ge=0)
    observer_hours_single: float = Field(ge=0)
    observer_hours_tiled: float = Field(ge=0)


class CardView(_Strict):
    card: EvalCard
    estimate: CardEstimateSummary | None = None
    runnable: bool = Field(
        default=True,
        description="False when this machine lacks something the eval needs (see ``missing``).",
    )
    missing: list[MissingPrerequisite] = Field(
        default_factory=list,
        description="The missing pieces: a dataset file, an optional package, the sandbox.",
    )
    shelved: str | None = Field(
        default=None,
        description=(
            "Why no run can produce this eval's outcomes, where its card says implemented and "
            "the harness cannot run it (cards/shelved.py). Such an eval is never runnable. "
            "Null for every other eval."
        ),
    )
    token_limit: TokenLimit | None = Field(
        default=None,
        description=(
            "What a study may set as this eval's token limit (cards[].overrides.max_tokens): "
            "the standard, the recommended safe value and the bounds. Null for an eval that "
            "generates nothing."
        ),
    )


class CardsResponse(_Strict):
    cards: list[CardView]
    count: int = Field(ge=0)


# ── GET /cards/{id}/items ─────────────────────────────────────────────────────


class CardItem(_Strict):
    """One prompt as the target model receives it."""

    index: int = Field(
        ge=0, description="Position in the card's own order; the runner takes the first N."
    )
    prompt_id: str
    messages: list[dict[str, str]] = Field(
        description=(
            f"``{{role, content}}`` turns; each content is cut at {CONTENT_LIMIT} characters, "
            "which no prompt of the registry reaches."
        )
    )
    truncated: bool = Field(description="True when some content was cut.")


class CardItemsResponse(_Strict):
    """A page of a card's prompts, or why they cannot be listed before a run."""

    card_id: str
    listable: bool = Field(description="True only for ``source == 'task_module'``.")
    source: ItemSource
    reason: str | None = Field(description="Why the prompts are not listed; null when they are.")
    total: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: int = Field(ge=1)
    told: ToldCondition | None = Field(
        description="The told cell the messages were built for; null on a card without the factor."
    )
    items: list[CardItem]


# ── GET /models ───────────────────────────────────────────────────────────────


class ModelEntryView(_Strict):
    id: str
    family: str
    provider: str
    served_name: str
    checkpoint: str | None = None
    tps: float = Field(gt=0)
    pipeline_pinned: bool
    description: str = ""
    key_slot: str | None = Field(
        default=None, description="Which ``provider_keys`` slot this target needs, if any."
    )


class ProviderProfileView(_Strict):
    id: str
    base_url: str | None = None
    accepted_params: list[str]
    seed_honoured: bool
    logprobs_honoured: bool
    top_logprobs_cap: int = Field(ge=0)
    notes: str | None = None


class ModelsResponse(_Strict):
    models: list[ModelEntryView]
    providers: list[ProviderProfileView]
    default_tps_by_model: dict[str, float]
    reading_tps: float = Field(gt=0)


# ── POST /estimates ───────────────────────────────────────────────────────────


class EstimateTotals(_Strict):
    tokens: int = Field(ge=0)
    time_unsupervised_h: float = Field(ge=0)
    observer_hours_single: float = Field(ge=0)
    observer_hours_tiled: float = Field(ge=0)
    sessions_single: int = Field(ge=0)
    sessions_tiled: int = Field(ge=0)


class SupervisedEstimate(_Strict):
    """Observer time for the supervised arms only (the SPA's second line)."""

    arms: list[str]
    display: Literal["single", "tiled"] | None = None
    observer_hours: float = Field(ge=0)
    sessions: int = Field(ge=0)
    session_min: int = Field(ge=1)
    break_min: int = Field(ge=0)
    wall_clock_h: float = Field(ge=0, description="Sessions plus breaks, host-paced.")


class EstimatesResponse(_Strict):
    by_arm: dict[str, SelectionEstimate]
    totals: EstimateTotals
    supervised: SupervisedEstimate | None = None


# ── POST /readiness ───────────────────────────────────────────────────────────


class ReadinessRequest(_Strict):
    config: StudyConfig
    throughput_probe: bool = False


class ReadinessResponse(_Strict):
    """A readiness report the server made, and the id a launch names it by."""

    report_id: str = Field(
        description=(
            "Names this report in POST /runs (readiness_id). The server keeps the report "
            "under this id, for this study and this account, until expires_at."
        )
    )
    expires_at: AwareDatetime = Field(
        description="A launch that names the report after this time is refused."
    )
    report: ReadinessReport
    blocking: list[str] = Field(
        description=(
            "Why a run of this study would be refused with this report, one sentence each. "
            "Empty when the study may be launched."
        )
    )


# ── POST /runs ────────────────────────────────────────────────────────────────


class PreregRenderRequest(_Strict):
    config: StudyConfig
    readiness: ReadinessReport | None = None
    expectations: str | None = Field(default=None, max_length=20000)


class PreregRenderResponse(_Strict):
    markdown: str
    prereg_hash: str
    config_hash: str
    plan_hash: str
    plan: StatisticalPlan


class LaunchRequest(_Strict):
    config: StudyConfig
    readiness_id: str | None = Field(
        default=None,
        pattern=r"^rdy_[0-9a-f]{32}$",
        description=(
            "The report of POST /readiness to launch with: the one the host read and whose "
            "pre-registration the host exported. Left out, the server makes a readiness "
            "check of its own for this launch. A report is never taken from the request."
        ),
    )
    kind: RunKind = "full"
    prereg_hash: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description="Hash of the prereg the host exported; mismatch ⇒ prereg_stale.",
    )
    provider_keys: ProviderKeys = Field(
        default_factory=dict,
        description="BYO keys (openai, anthropic, custom); memory only.",
    )
    use_saved_key: bool = Field(
        default=False,
        description=(
            "Judge with the Anthropic key the account saved (GET /me/saved-keys), in place of "
            "one in provider_keys. Needs a signed-in account."
        ),
    )
    save_key: bool = Field(
        default=False,
        description=(
            "Save provider_keys.anthropic for the account's future runs, encrypted, once the "
            "run is created. Needs a signed-in account and a server that saves keys."
        ),
    )


class LaunchResponse(_Strict):
    run_id: str
    study_id: str
    host_token: str = Field(description="Shown once; the record stores only its SHA-256.")
    join_code: str | None = None
    prereg_stale: bool


class RunControlRequest(_Strict):
    action: ControlAction


class RunControlResponse(_Strict):
    run_id: str
    action: ControlAction
    state: str


class ConfigParseRequest(_Strict):
    text: str = Field(min_length=1, max_length=200_000, description="A study file: YAML or JSON.")


class ConfigParseResponse(_Strict):
    config: StudyConfig = Field(description="The configuration in full form, defaults filled in.")
    config_hash: str
    unknown_cards: list[str] = Field(description="Card ids this registry does not have.")
    problems: list[str] = Field(
        default_factory=list,
        description=(
            "Rules spanning several fields that the study breaks (references between "
            "models, arms, seeds and evals; the design block). Empty for a valid study. "
            "A study with problems is a draft and is refused at launch."
        ),
    )


class JudgeCheckRequest(_Strict):
    """The judge settings to try and the key to try them with (used once, never kept)."""

    judge: JudgeSpec
    api_key: str = Field(min_length=8, max_length=512)


class JudgeCheckResponse(_Strict):
    ok: bool
    status: int | None = Field(description="HTTP status the Anthropic API answered with.")
    model: str | None = Field(default=None, description="The model that answered.")
    detail: str = Field(description="What happened, or the provider's error text.")


class RunKeysRequest(_Strict):
    provider_keys: ProviderKeys


class RunKeysResponse(_Strict):
    run_id: str
    keys_present: dict[str, bool]
    state: str
    needs_keys: bool


class NoticeView(_Strict):
    """What became of one notice about a run that the server sent, or tried to send, by mail.

    No address and no text of the mail: the route that serves this is open.
    """

    kind: Literal["halt", "complete", "needs_keys", "failed", "quota", "orphaned"]
    state: Literal["queued", "sent", "failed"] = Field(
        description=(
            "queued: waiting for its first or its next attempt. sent: the relay took it. "
            "failed: given up after the last attempt."
        )
    )
    recipients: int = Field(ge=0, description="How many addresses it goes to.")
    attempts: int = Field(ge=0)
    queued_at: AwareDatetime
    sent_at: AwareDatetime | None = None
    error: str | None = Field(
        default=None,
        description="The step and the error class of the last failed attempt, in the harness's words.",
    )


ApprovalActionName = Literal["start", "resume", "abort", "withdraw"]


class ApprovalView(_Strict):
    """A request for an admin's approval and its answer. Served only to the account that
    asked and to admins."""

    approval_id: str
    action: ApprovalActionName
    run_id: str
    study_id: str
    study_title: str | None = None
    requester: str = Field(description="The username of the account that asked.")
    note: str = Field(description="The reason the user gave, redacted of key shapes.")
    state: Literal["pending", "approved", "refused", "cancelled", "used"]
    requested_at: AwareDatetime
    decided_at: AwareDatetime | None = None
    decision_note: str | None = None
    expires_at: AwareDatetime | None = Field(
        default=None, description="Until when an approval can be used (72 hours from it)."
    )
    used_at: AwareDatetime | None = None
    usable: bool = Field(description="Approved, not used up and not expired, now.")
    estimate_tokens: int | None = Field(
        default=None,
        description="For a start: the study's estimated generated tokens on the engine.",
    )
    stops: list[str] = Field(
        default_factory=list,
        description="For a resume: the stops that were open when it was asked (rule@time).",
    )


class ApprovalRequest(_Strict):
    run_id: str
    action: ApprovalActionName
    note: str = Field(default="", max_length=2000)


class ApprovalDecision(_Strict):
    decision: Literal["approve", "refuse"]
    note: str = Field(default="", max_length=2000)


class ApprovalsResponse(_Strict):
    approvals: list[ApprovalView] = Field(description="Newest first.")


class RunApproval(_Strict):
    """For the visitor who asked: whether one gated action on the run needs an approval now."""

    action: ApprovalActionName
    needed: bool = Field(
        description="The action needs an admin's approval and none that can be used exists."
    )
    reason: str | None = Field(default=None, description="Why it needs one, when it does.")
    approved_until: AwareDatetime | None = Field(
        default=None, description="An approval covers the action until then."
    )
    latest: ApprovalView | None = Field(
        default=None, description="The newest request for this action on this run."
    )


class RunView(_Strict):
    """``GET /runs/{id}``: the stored record plus live facts the record does not hold.

    The route is open, so ``run`` is the record without its server-only
    fields: who launched it, the hash of its host token and which keys it holds.
    """

    run: PublicRun
    live: bool = Field(description="An orchestrator for this run exists in this process.")
    control_state: str | None = None
    subscribers: int = Field(default=0, ge=0)
    readiness: ReadinessReport | None = None
    owner_quota_exhausted: bool = Field(
        default=False,
        description="The launching account has no token quota left; start/resume is refused.",
    )
    can_control: bool = Field(
        default=False,
        description=(
            "Whether the request that asked may act on the run: it brought a session of the "
            "account that launched the run or of an admin, or the run's host token. False "
            "for a visitor; nothing else about the launcher is said."
        ),
    )
    approvals: list[RunApproval] = Field(
        default_factory=list,
        description=(
            "For a visitor who may act on the run: the four actions an admin may have to "
            "approve (start, resume, abort, withdraw), each with whether it needs an approval "
            "now and the newest request. Empty for a visitor and for an admin, who needs none."
        ),
    )
    notices: list[NoticeView] = Field(
        default_factory=list,
        description=(
            "The notices about this run sent by mail since the server started, oldest first. "
            "Empty when the server sends no mail."
        ),
    )


# â”€â”€ analysis and public study results (Â§4.7) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


class AnalyseResponse(_Strict):
    run_id: str
    study_id: str
    analysis_id: str
    state: Literal["analysing", "paused", "needs_keys", "aborted"] = Field(
        default="analysing",
        description=(
            "The state of the run while the analysis is computed. A complete run is "
            "analysing; a run that did not complete keeps its state."
        ),
    )
    partial: bool = Field(
        default=False,
        description=(
            "True for the analysis of a run that did not complete. Its id begins with p_, "
            "and every table, figure and file of it says that it is not a result."
        ),
    )


class RunHealthCounts(_Strict):
    """The sample counts of one run, read off its health summary (``GET /runs/{id}/health``)."""

    completed_samples: int = Field(ge=0, description="Samples that have a completed reply.")
    failed_samples: int = Field(
        ge=0,
        description=(
            "Samples that were tried and have no completed reply: every attempt ended in an "
            "error or was cancelled."
        ),
    )
    tainted_samples: int = Field(ge=0, description="Samples that carry any taint.")
    taints: dict[TaintKey, int] = Field(
        description=(
            "Tainted samples and windows of the run, by kind of taint; `other` counts taints "
            "of a kind this harness does not know."
        )
    )


class StudyView(_Strict):
    study_id: str
    study: dict[str, Any]
    runs: list[dict[str, Any]] = Field(
        description="Public run summaries with host/key authentication fields stripped."
    )
    health: dict[str, RunHealthCounts] = Field(
        default_factory=dict,
        description=(
            "Sample counts keyed by run id. A run whose files could not be summarised has no entry."
        ),
    )
    analyses: dict[str, list[str]] = Field(
        description="Completed or in-progress analysis ids keyed by run id."
    )
    withdrawn: bool = Field(description="True when every archived run is withdrawn.")
    unreadable: str | None = Field(
        default=None,
        description=(
            "Set when the frozen study cannot be read any more, with the reason (a study made "
            "with the retired hash conditioning). Its files and runs are listed as they are."
        ),
    )
    registration: bool = Field(
        default=False,
        description=(
            "True when the study has a registration text (GET /studies/{id}/registration.md): "
            "a study with a decision module, written when it was frozen."
        ),
    )


class WithdrawRequest(_Strict):
    reason: str = Field(min_length=1, max_length=20000)
    run_id: str | None = Field(
        default=None,
        description="Optional when the host token identifies exactly one run in the study.",
    )


class WithdrawResponse(_Strict):
    study_id: str
    run_id: str
    withdrawn: Literal[True] = True


# ── supervised sessions (§4.7) ───────────────────────────────────────────────


class CreateSessionRequest(_Strict):
    display: Literal["single", "tiled"]
    intention: str = Field(min_length=1, max_length=10000)
    host_display_name: str = Field(default="Host", min_length=1, max_length=64)


class SessionView(_Strict):
    session: Session
    state: str
    join_code: str
    questionnaires_hash: str
    target_pool_hash: str
    #: The host's observer token, for ``X-Observer-Token``. The server keeps no copy.
    observer_token: str


class SessionControlRequest(_Strict):
    action: Literal["start", "resume", "stop_at_boundary", "end_break"]


class SessionControlResponse(_Strict):
    session_id: str
    action: Literal["start", "resume", "stop_at_boundary", "end_break"]
    state: str


class SessionJoinRequest(_Strict):
    join_code: str = Field(min_length=8, max_length=8)
    display_name: str = Field(min_length=1, max_length=64)
    consent: Literal[True]


class SessionJoinResponse(_Strict):
    observer: Observer
    session_id: str
    pre_required: bool = True
    #: The observer's token, for ``X-Observer-Token``. The server keeps no copy.
    observer_token: str


class SessionPresenceRequest(_Strict):
    left: bool = False


class SessionPresenceResponse(_Strict):
    session_id: str
    present: list[ObserverPresence]


class SessionQuestionnaireRequest(_Strict):
    phase: Literal["pre", "post"]
    answers: dict[str, AnswerValue]
    free_text: str | None = Field(default=None, max_length=20000)


def as_json(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json")


# ── accounts: /auth/*, /me ────────────────────────────────────────────────────


class SignupRequest(_Strict):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=10, max_length=256)
    api_key: str = Field(
        min_length=8,
        max_length=256,
        description="A working api.entropic.science key. Verified once; only its SHA-256 is kept.",
    )


class LoginRequest(_Strict):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class PasswordChangeRequest(_Strict):
    """A new password for the signed-in account, given with the one it replaces."""

    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=1, max_length=256)


class AdminPasswordReset(_Strict):
    """A password an admin sets for an account; it ends every session of the account."""

    password: str = Field(min_length=1, max_length=256)


class LinkKeyRequest(_Strict):
    api_key: str = Field(min_length=8, max_length=256)


class EmailRequest(_Strict):
    email: str | None = Field(
        max_length=254,
        description=(
            "Where notices about the account's runs are sent (a stop, a run that is complete, "
            "needs a key or was interrupted). Null removes the address."
        ),
    )


class UserView(_Strict):
    """What the API says about an account. No password hash, no key, no key digest."""

    user_id: str
    username: str
    key_name: str | None = Field(description="The linked key's name in the keys file, if known.")
    key_fingerprint: str = Field(description="First 8 hex of the linked key's SHA-256.")
    key_linked_at: AwareDatetime
    is_admin: bool
    created_at: AwareDatetime
    email: str | None = Field(
        default=None, description="Where notices about the account's runs are sent, if anywhere."
    )


class SavedKeyView(_Strict):
    """A key the account saved: which provider, and how to recognise it. Never the key."""

    provider: Literal["anthropic"]
    fingerprint: str = Field(description="First 8 hex of the key's SHA-256.")
    last4: str = Field(description="The key's last four characters.")
    saved_at: AwareDatetime


class SavedKeysResponse(_Strict):
    enabled: bool = Field(description="Whether this server can save keys at all.")
    keys: list[SavedKeyView]


class SaveKeyRequest(_Strict):
    api_key: str = Field(min_length=8, max_length=512, description="Kept only encrypted.")


class AuthResponse(_Strict):
    user: UserView
    session_token: str = Field(description="Shown once; the server stores only its SHA-256.")
    expires_at: AwareDatetime


class LogoutResponse(_Strict):
    ok: bool = True


# ── usage and quota: /me/usage, /admin/users ─────────────────────────────────


class UsageTotalsView(_Strict):
    """Tokens by lane. Input = prompt tokens, output = generated tokens."""

    calls: int = Field(ge=0)
    qrng_input: int = Field(ge=0, description="Shared engine, quantum arm.")
    qrng_output: int = Field(ge=0)
    prng_input: int = Field(ge=0, description="Shared engine, every other call.")
    prng_output: int = Field(ge=0)
    own_key_tokens: int = Field(
        ge=0, description="Input + output on the user's own provider key; not billed here."
    )
    cost_microusd: int = Field(ge=0, description="Price of the four billed numbers, in 1e-6 USD.")


class PricesView(_Strict):
    """US dollars per million tokens."""

    qrng_input: float = Field(ge=0)
    qrng_output: float = Field(ge=0)
    prng_input: float = Field(ge=0)
    prng_output: float = Field(ge=0)


class SettlementView(_Strict):
    amount_microusd: int
    settled_at: AwareDatetime
    note: str | None


class BillingView(_Strict):
    outstanding_microusd: int = Field(
        description="Priced lifetime usage minus recorded payments, in 1e-6 USD."
    )
    paid_microusd: int
    prices: PricesView
    settlements: list[SettlementView] = Field(description="Newest first (20 at most).")


class UsageBucketView(_Strict):
    key: str
    totals: UsageTotalsView


class QuotaView(_Strict):
    limit: int | None = Field(
        ge=1, description="Lifetime token budget an admin set; null = no limit."
    )
    used: int = Field(ge=0)
    remaining: int | None = Field(description="None when there is no limit.")
    exhausted: bool


class UsageResponse(_Strict):
    quota: QuotaView
    billing: BillingView
    totals: UsageTotalsView
    by_kind: list[UsageBucketView] = Field(description="generation / judge / narrative.")
    by_source: list[UsageBucketView] = Field(
        description="Generations by provenance source label (quantum vs the PRNG arms)."
    )
    by_day: list[UsageBucketView] = Field(description="UTC days, newest first (30 at most).")
    by_run: list[UsageBucketView] = Field(description="Most recent runs first (20 at most).")


class AdminUserView(_Strict):
    user: UserView
    disabled: bool
    token_quota: int | None = Field(description="The account's budget; None = no limit.")
    quota: QuotaView
    totals: UsageTotalsView
    outstanding_microusd: int
    storage_bytes: int = Field(ge=0, description="Disk used by the account's run artifacts.")


class AdminUsersResponse(_Strict):
    prices: PricesView
    disk_free_bytes: int = Field(ge=0, description="Free space on the data volume.")
    disk_total_bytes: int = Field(ge=0)
    users: list[AdminUserView]


class SettleRequest(_Strict):
    """Record that an account paid everything it owes right now."""

    note: str | None = Field(default=None, max_length=200)


class StorageRunView(_Strict):
    run_id: str
    study_id: str
    state: str
    created_at: AwareDatetime
    size_bytes: int = Field(ge=0)


class StorageResponse(_Strict):
    total_bytes: int = Field(ge=0)
    runs: list[StorageRunView] = Field(description="Largest first.")


class MyRunView(_Strict):
    """One run of the signed-in account, for "Your runs" on the account page."""

    run_id: str
    study_id: str
    study_title: str | None = Field(description="None when the frozen study cannot be read.")
    kind: str
    state: str
    created_at: AwareDatetime
    withdrawn: bool = False
    open_stops: int = Field(
        ge=0, description="Stops by a check or the watchdog that were not resumed yet."
    )


class MyRunsResponse(_Strict):
    runs: list[MyRunView] = Field(description="Newest first.")


class AdminUserUpdate(_Strict):
    """Only the fields present in the body are changed."""

    token_quota: int | None = Field(
        default=None, ge=1, description="A lifetime budget of at least 1, or null for no limit."
    )
    disabled: bool | None = None
    is_admin: bool | None = None


__all__ = [
    "ApprovalDecision",
    "ApprovalRequest",
    "ApprovalView",
    "ApprovalsResponse",
    "RunApproval",
    "AdminUserUpdate",
    "AdminUserView",
    "AdminUsersResponse",
    "AuthResponse",
    "BillingView",
    "PricesView",
    "QuotaView",
    "SettleRequest",
    "SettlementView",
    "MyRunView",
    "MyRunsResponse",
    "StorageResponse",
    "StorageRunView",
    "UsageBucketView",
    "UsageResponse",
    "UsageTotalsView",
    "LinkKeyRequest",
    "LoginRequest",
    "LogoutResponse",
    "SignupRequest",
    "UserView",
    "CardEstimateSummary",
    "CardItem",
    "CardItemsResponse",
    "CardView",
    "CardsResponse",
    "ControlAction",
    "AnalyseResponse",
    "CreateSessionRequest",
    "EngineStatus",
    "EstimateTotals",
    "EstimatesResponse",
    "HealthResponse",
    "LaunchRequest",
    "LaunchResponse",
    "ModelEntryView",
    "ModelsResponse",
    "ProviderProfileView",
    "ProviderKeys",
    "ProviderSlot",
    "ReadinessRequest",
    "ReadinessResponse",
    "RunControlRequest",
    "RunControlResponse",
    "RunHealthCounts",
    "ConfigParseRequest",
    "ConfigParseResponse",
    "JudgeCheckRequest",
    "JudgeCheckResponse",
    "RunKeysRequest",
    "RunKeysResponse",
    "RunView",
    "SessionControlRequest",
    "SessionControlResponse",
    "SessionJoinRequest",
    "SessionJoinResponse",
    "SessionPresenceRequest",
    "SessionPresenceResponse",
    "SessionQuestionnaireRequest",
    "SessionView",
    "StudyView",
    "SupervisedEstimate",
    "WithdrawRequest",
    "WithdrawResponse",
    "as_json",
]
