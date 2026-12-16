"""Application state and the FastAPI dependencies (auth gates) — spec §2.4, §4.7, D-13.

Four identities cross the wire, each checked by its own dependency:

``Authorization: Bearer qrs_…``  → :func:`require_user`
    A login session token from ``POST /auth/login`` or ``/auth/signup``. Only
    its SHA-256 is stored. Gates the account routes.
``Authorization: Bearer qrs_… | qrk_…``  → :func:`require_launcher`
    Gates ``POST /runs`` and ``POST /readiness``. A session token launches as
    that account; the account's linked key is re-checked by digest when the
    verifier can do that (file mode), so disabling a key locks its account
    out. A bare ``qrk_`` api.entropic.science key is accepted only when
    ``QR_EVALS_ALLOW_KEY_LAUNCH`` is on (operator tooling: such a run has no
    owner, is not metered and bypasses token quotas). It is verified through
    :class:`~qr_llm_evals.keys.verify.KeyVerifier` and only its
    :class:`~qr_llm_evals.keys.verify.KeyIdentity` (name / fingerprint) is kept.
``X-Host-Token``                  → :func:`require_actor`
    The random token returned once at launch; the record stores its SHA-256
    and the check is a constant-time digest compare. A run is acted on with
    this token, or with a session of the account that launched it, or with an
    admin's session (:class:`Actor`): a user who closed the tab that launched
    the run keeps control of it by signing in.
``X-Observer-Token``              → :func:`require_observer`
    The secret an observer was issued at their first join; no account behind
    it. The observer's public id is derived from it
    (:func:`~qr_llm_evals.supervised.groups.observer_id_for`), so presenting
    the token is what proves the id, and the server stores neither.

Failures are ``401`` (nothing presented / not recognised) or ``403``
(presented, recognised, but not allowed here), always in the error envelope.
"""

from __future__ import annotations

import hmac
import secrets as _secrets
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, Protocol

import httpx
from fastapi import Depends, Header, Request

from qr_llm_evals.accounts import SESSION_PREFIX, Accounts, UnknownUser, UsageLedger, User
from qr_llm_evals.accounts.approvals import Approvals
from qr_llm_evals.accounts.saved_keys import SavedKeys
from qr_llm_evals.api.bundles import BundleCache, BundleDownloads
from qr_llm_evals.api.errors import ApiError
from qr_llm_evals.api.guards import AddressResolver, KnownClients, resolve_addresses
from qr_llm_evals.api.notices import Notices
from qr_llm_evals.api.ratelimit import RateLimited, TokenBucketLimiter
from qr_llm_evals.api.registry import LiveRun, OrchestratorFactory, RunRegistry
from qr_llm_evals.api.reports import IssuedReports, LauncherId
from qr_llm_evals.api.session_runtime import restore_sessions
from qr_llm_evals.api.sse import EventStreams
from qr_llm_evals.api.storage import StorageMeter
from qr_llm_evals.api.usage import UsageRecorder
from qr_llm_evals.cards.schema import EvalCard
from qr_llm_evals.config import Settings
from qr_llm_evals.hashing import sha256_hex
from qr_llm_evals.keys.verify import (
    DigestVerifier,
    KeyIdentity,
    KeyRefused,
    KeyVerifier,
    KeyVerifyUnavailable,
    parse_bearer,
)
from qr_llm_evals.models.catalogue import ModelCatalogue
from qr_llm_evals.models.providers import ProviderProfile
from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.readiness.check import ReadinessConfig
from qr_llm_evals.runner.preview import PreviewCache
from qr_llm_evals.store.schema import ReadinessReport, Run
from qr_llm_evals.store.store import RunStore, Store
from qr_llm_evals.supervised.groups import is_observer_token, observer_id_for
from qr_llm_evals.supervised.session import SessionRegistry

HOST_TOKEN_HEADER = "X-Host-Token"  # nosec B105 - a header name, not a credential
OBSERVER_TOKEN_HEADER = "X-Observer-Token"  # nosec B105 - a header name, not a credential
#: Names an observer in a host action (marking one as having left); proves nothing.
OBSERVER_HEADER = "X-Observer-Id"
HOST_TOKEN_BYTES = 32
#: Analyses of one run: three at once, then one every ten minutes.
ANALYSIS_BURST = 3
#: Launches and readiness checks per account (or key): ten at once, then one a minute.
#: Each one asks the engine or a child process for seconds of work.
GENERATION_REQUEST_BURST = 10
GENERATION_REQUEST_RATE_PER_S = 1 / 60
ANALYSIS_RATE_PER_S = 1 / 600


#: Renders the pre-registration Markdown for a config at launch (S12 provides the real one).
class PreregRenderer(Protocol):
    def __call__(
        self, study_config: StudyConfig, readiness: ReadinessReport | None = None
    ) -> str: ...


Clock = Callable[[], datetime]
TargetUniformDrawer = Callable[[str, str], float]
#: Makes the readiness check of a study on the engine. The app's own is
#: ``readiness.check.run_readiness``; a test that is not about the engine gives another.
ReadinessChecker = Callable[[StudyConfig, ReadinessConfig], ReadinessReport]


def new_host_token() -> str:
    return "host_" + _secrets.token_urlsafe(HOST_TOKEN_BYTES)


def host_token_matches(presented: str, stored_hash: str | None) -> bool:
    """Whether ``presented`` is the host token of a run; no token is, for a run without a host."""
    if stored_hash is None:
        return False
    return hmac.compare_digest(sha256_hex(presented), stored_hash)


@dataclass
class AppState:
    """Everything a route needs, built once by ``create_app`` and injected."""

    settings: Settings
    store: Store
    verifier: KeyVerifier
    accounts: Accounts
    ledger: UsageLedger
    usage: UsageRecorder
    cards: dict[str, EvalCard]
    catalogue: ModelCatalogue
    providers: dict[str, ProviderProfile]
    orchestrator_factory: OrchestratorFactory
    prereg_renderer: PreregRenderer
    notices: Notices
    registry: RunRegistry = field(default_factory=RunRegistry)
    sessions: SessionRegistry = field(default_factory=SessionRegistry)
    limiter: TokenBucketLimiter = field(default_factory=TokenBucketLimiter)
    #: Starts of ``POST /runs/{id}/analyse``, per run.
    analysis_limiter: TokenBucketLimiter = field(
        default_factory=lambda: TokenBucketLimiter(ANALYSIS_RATE_PER_S, ANALYSIS_BURST)
    )
    #: ``POST /runs`` and ``POST /readiness``, per launcher.
    generation_limiter: TokenBucketLimiter = field(
        default_factory=lambda: TokenBucketLimiter(
            GENERATION_REQUEST_RATE_PER_S, GENERATION_REQUEST_BURST
        )
    )
    #: The open event streams and their limits.
    streams: EventStreams = field(default_factory=EventStreams)
    #: The readiness reports this server made, which a launch names by id.
    reports: IssuedReports = field(default_factory=IssuedReports)
    #: Replaces the readiness check on the engine; ``None`` is the real one.
    readiness_checker: ReadinessChecker | None = None
    #: Addresses an account has signed in from, which a full login bucket does not hold back.
    logins: KnownClients = field(default_factory=KnownClients)
    #: Looks a custom model's hostname up; tests replace it.
    resolve_host: AddressResolver = resolve_addresses
    #: Built bundles; made from the store unless one is given.
    bundles: BundleDownloads | None = None
    storage: StorageMeter = field(default_factory=StorageMeter)
    previews: PreviewCache = field(default_factory=PreviewCache)
    engine_transport: httpx.AsyncBaseTransport | None = None
    readiness_transport: httpx.BaseTransport | None = None
    analysis_transport: httpx.BaseTransport | None = None
    judge_transport: httpx.BaseTransport | None = None
    repo_root: Path | None = None
    version: str = "0.0.0"
    commit: str | None = None
    clock: Clock = lambda: datetime.now(UTC)
    target_uniform_drawer: TargetUniformDrawer | None = None
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    #: Requests for an admin's approval and the answers; built on ``accounts``.
    approvals: Approvals = field(init=False)
    #: The provider keys the accounts saved, under the server key of ``settings``.
    saved_keys: SavedKeys = field(init=False)

    def __post_init__(self) -> None:
        # The clock is read when asked, so a test that moves ``clock`` moves this too.
        self.approvals = Approvals(self.accounts, clock=lambda: self.clock())
        self.saved_keys = SavedKeys(
            self.accounts, self.settings.key_encryption_file, clock=lambda: self.clock()
        )

    def bundle_downloads(self) -> BundleDownloads:
        if self.bundles is None:
            self.bundles = BundleDownloads(BundleCache(self.store.root))
        return self.bundles

    def run_store(self, run_id: str) -> RunStore:
        rs = self.store.find_run(run_id)
        if rs is None:
            raise ApiError(404, f"run {run_id!r} not found", param="run_id")
        return rs

    def live_run(self, run_id: str) -> LiveRun:
        """The live handle for ``run_id`` — adopted from disk if this process has none."""
        live = self.registry.get(run_id)
        if live is None:
            live = self.registry.adopt(self.run_store(run_id))
        config = self.store.load_study(live.read().study_id).supervised
        if config is not None:
            restore_sessions(
                self.sessions, live.run_store, config, self.cards, live.bus, self.clock
            )
        return live


def get_state(request: Request) -> AppState:
    state: AppState = request.app.state.qr
    return state


State = Annotated[AppState, Depends(get_state)]


# ── launch key ────────────────────────────────────────────────────────────────


async def require_launch_key(
    state: State,
    authorization: Annotated[str | None, Header()] = None,
) -> KeyIdentity:
    key = parse_bearer(authorization)
    if key is None:
        raise ApiError(
            401,
            "a launch key is required: Authorization: Bearer qrk_…",
            headers={"WWW-Authenticate": 'Bearer realm="qr-llm-evals"'},
        )
    try:
        return await state.verifier.averify(key)
    except KeyRefused as err:
        raise ApiError(
            err.status_code,
            err.reason,
            headers={"WWW-Authenticate": "Bearer"} if err.status_code == 401 else None,
        ) from err
    except KeyVerifyUnavailable as err:
        raise ApiError(
            503,
            f"launch keys cannot be verified right now: {err}",
            headers={"Retry-After": "10"},
        ) from err


LaunchKey = Annotated[KeyIdentity, Depends(require_launch_key)]


# ── accounts ──────────────────────────────────────────────────────────────────

_SESSION_CHALLENGE = {"WWW-Authenticate": 'Bearer realm="qr-llm-evals"'}


def _session_user(state: AppState, authorization: str | None) -> User:
    token = parse_bearer(authorization)
    if token is None:
        raise ApiError(
            401, "sign in first: Authorization: Bearer qrs_…", headers=_SESSION_CHALLENGE
        )
    user = state.accounts.user_for_session(token)
    if user is None:
        raise ApiError(
            401, "session is invalid or has expired; sign in again", headers=_SESSION_CHALLENGE
        )
    return user


async def require_user(
    state: State,
    authorization: Annotated[str | None, Header()] = None,
) -> User:
    return _session_user(state, authorization)


CurrentUser = Annotated[User, Depends(require_user)]


async def require_admin(user: CurrentUser) -> User:
    if not user.is_admin:
        raise ApiError(403, "this route needs an admin account")
    return user


AdminUser = Annotated[User, Depends(require_admin)]


@dataclass(frozen=True, slots=True)
class Launcher:
    """Who may launch: the quota bucket and the account behind it (if any)."""

    quota_id: str
    owner_id: str | None


def launched_by(owner_id: str | None, key_name: str) -> LauncherId:
    """Who launched: the account, or the launch key of a run launched without one."""
    return ("account", owner_id) if owner_id is not None else ("key", key_name)


def launcher_id(launcher: Launcher) -> LauncherId:
    return launched_by(launcher.owner_id, launcher.quota_id)


def take_generation_request(state: AppState, launcher: Launcher) -> None:
    """Count one launch or readiness check against its launcher; 429 when too many came at once."""
    who = ":".join(launcher_id(launcher))
    try:
        state.generation_limiter.take(who)
    except RateLimited as err:
        retry = max(1, int(err.retry_after_s + 0.999))
        raise ApiError(
            429,
            f"too many launches and readiness checks just now; retry in {retry}s",
            headers={"Retry-After": str(retry)},
        ) from err


def recheck_linked_key(state: AppState, user: User) -> str:
    """The quota bucket for ``user``; raises 403 if their linked key stopped being valid.

    Only a verifier that can look a key up by digest (file mode) re-checks; in
    probe mode the key was verified when it was linked and is trusted since.
    """
    verifier = state.verifier
    if not isinstance(verifier, DigestVerifier):
        return user.quota_id
    try:
        return verifier.verify_digest(user.key_sha256).quota_id
    except KeyRefused as err:
        raise ApiError(
            403,
            "the API key linked to this account is no longer valid "
            f"({err.reason}); link a working key first",
        ) from err
    except KeyVerifyUnavailable as err:
        raise ApiError(
            503,
            f"launch keys cannot be verified right now: {err}",
            headers={"Retry-After": "10"},
        ) from err


async def require_launcher(
    state: State,
    authorization: Annotated[str | None, Header()] = None,
) -> Launcher:
    token = parse_bearer(authorization)
    if token is not None and token.startswith(SESSION_PREFIX):
        user = _session_user(state, authorization)
        return Launcher(quota_id=recheck_linked_key(state, user), owner_id=user.user_id)
    if not state.settings.allow_key_launch:
        raise ApiError(
            401,
            "sign in to launch: send the session token from POST /api/auth/login as "
            "Authorization: Bearer qrs_…",
            headers=_SESSION_CHALLENGE,
        )
    identity = await require_launch_key(state, authorization)
    return Launcher(quota_id=identity.quota_id, owner_id=None)


LaunchAuth = Annotated[Launcher, Depends(require_launcher)]


# ── who may act on a run ──────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Actor:
    """Who acts on a run, and by which proof.

    Three proofs are accepted, and nothing else: a session of the account that
    launched the run, a session of an admin account, or the run's host token.
    ``user`` is the account behind the action: the session's account, or for
    the host token the run's owner (``None`` for an operator's bare-key run,
    which has no account). ``is_admin`` says whether the action is an
    admin's: an admin's session, the host token of a run an admin launched,
    or an operator's bare-key run.
    """

    user: User | None
    is_admin: bool
    via: Literal["session", "host_token"]

    @property
    def name(self) -> str:
        """For the log: the account id, or ``operator`` for a run without one."""
        return self.user.user_id if self.user is not None else "operator"


def _owner(state: AppState, owner_id: str | None) -> User | None:
    if owner_id is None:
        return None
    try:
        return state.accounts.get_user(owner_id)
    except UnknownUser:
        return None


def run_actor(
    state: AppState, run: Run, authorization: str | None, host_token: str | None
) -> Actor | None:
    """The actor the presented proofs make for ``run``; ``None`` when they make none.

    Never raises: ``GET /runs/{id}`` asks it to say whether the visitor may
    control the run, and a stale session there must not fail the page.
    """
    bearer = parse_bearer(authorization)
    if bearer is not None and bearer.startswith(SESSION_PREFIX):
        user = state.accounts.user_for_session(bearer)  # None when expired or disabled
        if user is not None and (user.is_admin or user.user_id == run.owner_id):
            return Actor(user=user, is_admin=user.is_admin, via="session")
    if host_token and host_token_matches(host_token.strip(), run.host_token_hash):
        owner = _owner(state, run.owner_id)
        operator_run = run.owner_id is None
        return Actor(
            user=owner,
            is_admin=operator_run or (owner is not None and owner.is_admin),
            via="host_token",
        )
    return None


def check_actor(
    state: AppState, run: Run, authorization: str | None, host_token: str | None
) -> Actor:
    """:func:`run_actor`, or the reason the request may not act on the run (401 or 403)."""
    actor = run_actor(state, run, authorization, host_token)
    if actor is not None:
        return actor
    bearer = parse_bearer(authorization)
    session = bearer is not None and bearer.startswith(SESSION_PREFIX)
    if host_token:
        raise ApiError(403, "host token does not match this run")
    if session:
        if state.accounts.user_for_session(bearer or "") is None:
            raise ApiError(
                401,
                "session is invalid or has expired; sign in again",
                headers=_SESSION_CHALLENGE,
            )
        raise ApiError(403, "this run was launched by another account")
    raise ApiError(
        401,
        f"sign in as the account that launched this run, or send its {HOST_TOKEN_HEADER} header",
        headers=_SESSION_CHALLENGE,
    )


@dataclass(frozen=True, slots=True)
class RunAction:
    """A run's live handle and who acts on it."""

    live: LiveRun
    actor: Actor


async def require_actor(
    run_id: str,
    state: State,
    authorization: Annotated[str | None, Header()] = None,
    x_host_token: Annotated[str | None, Header()] = None,
) -> RunAction:
    live = state.live_run(run_id)
    return RunAction(live, check_actor(state, live.read(), authorization, x_host_token))


ActingOn = Annotated[RunAction, Depends(require_actor)]


async def require_host(acting: ActingOn) -> LiveRun:
    """The run, for a route that asks only whether the request may act on it."""
    return acting.live


HostRun = Annotated[LiveRun, Depends(require_host)]


# ── observer token ────────────────────────────────────────────────────────────


def observer_token(presented: str | None) -> str | None:
    """The presented observer token, ``None`` when there is none; 401 when it is not one."""
    value = (presented or "").strip()
    if not value:
        return None
    if not is_observer_token(value):
        raise ApiError(401, f"{OBSERVER_TOKEN_HEADER} is not an observer token")
    return value


async def require_observer(
    x_observer_token: Annotated[str | None, Header()] = None,
) -> str:
    """The id of the observer who holds the presented token."""
    token = observer_token(x_observer_token)
    if token is None:
        raise ApiError(401, f"{OBSERVER_TOKEN_HEADER} header is required")
    return observer_id_for(token)


ObserverId = Annotated[str, Depends(require_observer)]


__all__ = [
    "HOST_TOKEN_HEADER",
    "OBSERVER_HEADER",
    "OBSERVER_TOKEN_HEADER",
    "ActingOn",
    "Actor",
    "AdminUser",
    "AppState",
    "CurrentUser",
    "HostRun",
    "LaunchAuth",
    "LaunchKey",
    "Launcher",
    "ObserverId",
    "PreregRenderer",
    "ReadinessChecker",
    "RunAction",
    "State",
    "TargetUniformDrawer",
    "get_state",
    "host_token_matches",
    "check_actor",
    "launched_by",
    "launcher_id",
    "new_host_token",
    "observer_token",
    "recheck_linked_key",
    "require_actor",
    "require_admin",
    "require_host",
    "require_launch_key",
    "require_launcher",
    "require_observer",
    "require_user",
    "run_actor",
    "sha256_hex",
]
