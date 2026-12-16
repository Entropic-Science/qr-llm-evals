"""Account routes: sign up, log in, log out, and the linked API key.

``POST /auth/signup``
    Username + password + a working api.entropic.science key. The key is
    verified through the same :class:`~qr_llm_evals.keys.verify.KeyVerifier`
    that gates launches; the account is created only if it passes. The key is
    then dropped: the account keeps its SHA-256, name and fingerprint.
``POST /auth/login`` / ``POST /auth/logout``
    Exchange credentials for a session token; revoke it.
``GET /me``
    The signed-in account.
``POST /me/key``
    Link a different key (verified the same way).
``GET /me/usage``
    Token totals and the quota for the signed-in account.

Signup and login are rate-limited per client address. Login is also limited
per username, over all addresses the account has never signed in from: that
slows guesses against one account whatever addresses they come from, and it
cannot lock the account's owner out of an address they have used before
(:class:`~qr_llm_evals.api.guards.KnownClients`; the memory is this process's,
so it starts empty after a restart). Login failures do not say whether the
username exists.
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Request

from qr_llm_evals.accounts import (
    AccountDisabled,
    BadCredentials,
    InvalidEmail,
    InvalidPassword,
    InvalidUsername,
    IssuedSession,
    KeyAlreadyLinked,
    User,
    UsernameTaken,
)
from qr_llm_evals.accounts.saved_keys import (
    SavedKey,
    SavedKeyError,
    SavedKeysOff,
    SavedProvider,
)
from qr_llm_evals.api.deps import AppState, CurrentUser, State
from qr_llm_evals.api.errors import ApiError
from qr_llm_evals.api.ratelimit import client_ip, enforce, enforce_subject
from qr_llm_evals.api.schema import (
    AuthResponse,
    EmailRequest,
    LinkKeyRequest,
    LoginRequest,
    LogoutResponse,
    MyRunsResponse,
    MyRunView,
    PasswordChangeRequest,
    SavedKeysResponse,
    SavedKeyView,
    SaveKeyRequest,
    SignupRequest,
    StorageResponse,
    StorageRunView,
    UsageResponse,
    UserView,
)
from qr_llm_evals.api.usage_views import usage_response
from qr_llm_evals.keys.verify import (
    KeyIdentity,
    KeyRefused,
    KeyVerifyUnavailable,
    parse_bearer,
    sha256_hex,
)
from qr_llm_evals.notify import valid_address

log = logging.getLogger("qr_llm_evals.api.auth")

router = APIRouter(tags=["auth"])


def user_view(user: User) -> UserView:
    return UserView(
        user_id=user.user_id,
        username=user.username,
        key_name=user.key_name,
        key_fingerprint=user.key_fingerprint,
        key_linked_at=user.key_linked_at,
        is_admin=user.is_admin,
        created_at=user.created_at,
        email=user.email,
    )


def _auth_response(user: User, session: IssuedSession) -> AuthResponse:
    return AuthResponse(
        user=user_view(user), session_token=session.token, expires_at=session.expires_at
    )


async def _verify_key(state: AppState, api_key: str) -> KeyIdentity:
    """Verify a presented key or raise the matching 4xx/503. The key is not kept."""
    try:
        return await state.verifier.averify(api_key.strip())
    except KeyRefused as err:
        raise ApiError(
            403, f"this API key was not accepted ({err.reason})", param="api_key"
        ) from err
    except KeyVerifyUnavailable as err:
        raise ApiError(
            503,
            f"API keys cannot be verified right now: {err}",
            headers={"Retry-After": "10"},
        ) from err


@router.post("/auth/signup", response_model=AuthResponse, status_code=201)
async def signup(body: SignupRequest, request: Request, state: State) -> AuthResponse:
    enforce(state.limiter, request, scope="signup")
    if not state.settings.signup_enabled:
        raise ApiError(403, "registration is closed")
    identity = await _verify_key(state, body.api_key)
    try:
        # scrypt takes a few hundred milliseconds: keep it off the event loop.
        user = await asyncio.to_thread(
            state.accounts.create_user,
            body.username,
            body.password,
            key_sha256=sha256_hex(body.api_key.strip()),
            key_name=identity.key_name,
            key_fingerprint=identity.key_fingerprint,
        )
    except InvalidUsername as err:
        raise ApiError(400, str(err), param="username") from err
    except InvalidPassword as err:
        raise ApiError(400, str(err), param="password") from err
    except UsernameTaken as err:
        raise ApiError(409, str(err), param="username") from err
    except KeyAlreadyLinked as err:
        raise ApiError(409, str(err), param="api_key") from err
    state.logins.add(user.username, client_ip(request))
    session = state.accounts.create_session(user.user_id)
    log.info(
        "account created",
        extra={"event": "auth.signup", "user_id": user.user_id, "key_name": user.quota_id},
    )
    return _auth_response(user, session)


@router.post("/auth/login", response_model=AuthResponse)
async def login(body: LoginRequest, request: Request, state: State) -> AuthResponse:
    enforce(state.limiter, request, scope="login")
    username, address = body.username.strip().lower(), client_ip(request)
    if not state.logins.has(username, address):
        # One bucket per username for every address that has not signed in to
        # it: guesses against one account are slowed whatever addresses they
        # come from. An address the account has used is not held back by it,
        # or anybody could lock a user out by guessing in their name.
        enforce_subject(state.limiter, "login-user", username)
    try:
        user = await asyncio.to_thread(state.accounts.authenticate, body.username, body.password)
    except BadCredentials as err:
        raise ApiError(401, str(err)) from err
    except AccountDisabled as err:
        raise ApiError(403, str(err)) from err
    state.logins.add(username, address)
    session = state.accounts.create_session(user.user_id)
    log.info("signed in", extra={"event": "auth.login", "user_id": user.user_id})
    return _auth_response(user, session)


@router.post("/me/password", response_model=AuthResponse)
async def change_password(
    body: PasswordChangeRequest, request: Request, user: CurrentUser, state: State
) -> AuthResponse:
    """Replace the account's password; every other session of the account ends.

    The current password is asked again, under the login's limits, so a
    session left open on another machine cannot lock its owner out. The
    caller gets a new session in the answer and stays signed in.
    """
    enforce(state.limiter, request, scope="login")
    enforce_subject(state.limiter, "login-user", user.username)
    try:
        await asyncio.to_thread(state.accounts.authenticate, user.username, body.current_password)
    except BadCredentials as err:
        raise ApiError(401, "the current password is wrong", param="current_password") from err
    except AccountDisabled as err:
        raise ApiError(403, str(err)) from err
    try:
        await asyncio.to_thread(state.accounts.set_password, user.user_id, body.new_password)
    except InvalidPassword as err:
        raise ApiError(400, str(err), param="new_password") from err
    session = state.accounts.create_session(user.user_id)
    log.info("password changed", extra={"event": "auth.password", "user_id": user.user_id})
    return _auth_response(state.accounts.get_user(user.user_id), session)


@router.post("/auth/logout", response_model=LogoutResponse)
async def logout(request: Request, user: CurrentUser, state: State) -> LogoutResponse:
    token = parse_bearer(request.headers.get("authorization"))
    if token is not None:
        state.accounts.revoke_session(token)
    log.info("signed out", extra={"event": "auth.logout", "user_id": user.user_id})
    return LogoutResponse()


@router.get("/me", response_model=UserView)
async def me(user: CurrentUser) -> UserView:
    return user_view(user)


@router.get("/me/usage", response_model=UsageResponse)
async def my_usage(user: CurrentUser, state: State) -> UsageResponse:
    return usage_response(state.ledger, user)


@router.get("/me/storage", response_model=StorageResponse)
async def my_storage(user: CurrentUser, state: State) -> StorageResponse:
    """Disk used by the account's runs; download a run's study bundle to keep a copy."""
    sized = state.storage.runs_of(state.store, user.user_id)
    return StorageResponse(
        total_bytes=sum(item.size_bytes for item in sized),
        runs=[
            StorageRunView(
                run_id=item.run.run_id,
                study_id=item.run.study_id,
                state=item.run.state,
                created_at=item.run.created_at,
                size_bytes=item.size_bytes,
            )
            for item in sized
        ],
    )


@router.get("/me/runs", response_model=MyRunsResponse)
def my_runs(user: CurrentUser, state: State) -> MyRunsResponse:
    """The account's runs, newest first: where a user who closed the tab finds them again.

    Reads each run's frozen study for its title, so it runs on a worker thread.
    """
    titles: dict[str, str | None] = {}
    views: list[MyRunView] = []
    for run in state.store.list_runs():
        if run.owner_id != user.user_id:
            continue
        if run.study_id not in titles:
            try:
                titles[run.study_id] = state.store.load_study(run.study_id).title
            except (OSError, ValueError):
                titles[run.study_id] = None
        views.append(
            MyRunView(
                run_id=run.run_id,
                study_id=run.study_id,
                study_title=titles[run.study_id],
                kind=run.kind,
                state=run.state,
                created_at=run.created_at,
                withdrawn=run.withdrawn,
                open_stops=len(run.open_halts()),
            )
        )
    views.sort(key=lambda view: view.created_at, reverse=True)
    return MyRunsResponse(runs=views)


@router.post("/me/key", response_model=UserView)
async def link_key(body: LinkKeyRequest, user: CurrentUser, state: State) -> UserView:
    identity = await _verify_key(state, body.api_key)
    try:
        updated = state.accounts.link_key(
            user.user_id,
            key_sha256=sha256_hex(body.api_key.strip()),
            key_name=identity.key_name,
            key_fingerprint=identity.key_fingerprint,
        )
    except KeyAlreadyLinked as err:
        raise ApiError(409, str(err), param="api_key") from err
    log.info(
        "key linked",
        extra={"event": "auth.key", "user_id": user.user_id, "key_name": updated.quota_id},
    )
    return user_view(updated)


@router.post("/me/email", response_model=UserView)
async def set_email(body: EmailRequest, user: CurrentUser, state: State) -> UserView:
    """Set or remove the address the account's run notices go to.

    The address gets no confirmation message. It is only ever sent notices
    about runs this account launched, and only when the server sends mail.
    """
    address = (body.email or "").strip() or None
    if address is not None and not valid_address(address):
        raise ApiError(400, "not an email address", param="email")
    try:
        updated = state.accounts.set_email(user.user_id, address)
    except InvalidEmail as err:
        raise ApiError(400, str(err), param="email") from err
    # The address is personal data: the log says that it changed, not what it is.
    log.info(
        "notice address %s",
        "set" if address else "removed",
        extra={"event": "auth.email", "user_id": user.user_id},
    )
    return user_view(updated)


def _saved_view(saved: SavedKey) -> SavedKeyView:
    return SavedKeyView(
        provider=saved.provider,
        fingerprint=saved.fingerprint,
        last4=saved.last4,
        saved_at=saved.saved_at,
    )


def _saved_keys(state: AppState, user_id: str) -> SavedKeysResponse:
    return SavedKeysResponse(
        enabled=state.saved_keys.enabled,
        keys=[_saved_view(saved) for saved in state.saved_keys.of(user_id)],
    )


@router.get("/me/saved-keys", response_model=SavedKeysResponse)
async def my_saved_keys(user: CurrentUser, state: State) -> SavedKeysResponse:
    """The keys the account saved for its runs, by fingerprint; never a key."""
    return _saved_keys(state, user.user_id)


@router.put("/me/saved-keys/{provider}", response_model=SavedKeysResponse)
async def save_my_key(
    provider: SavedProvider, body: SaveKeyRequest, user: CurrentUser, state: State
) -> SavedKeysResponse:
    """Save a key, or replace the saved one. It is stored encrypted under the server key."""
    try:
        saved = state.saved_keys.save(user.user_id, provider, body.api_key)
    except SavedKeysOff as err:
        raise ApiError(404, str(err), param="provider") from err
    except SavedKeyError as err:
        raise ApiError(400, str(err), param="api_key") from err
    log.info(
        "key saved",
        extra={
            "event": "auth.saved_key",
            "user_id": user.user_id,
            "provider": provider,
            "fingerprint": saved.fingerprint,
        },
    )
    return _saved_keys(state, user.user_id)


@router.delete("/me/saved-keys/{provider}", response_model=SavedKeysResponse)
async def delete_my_key(
    provider: SavedProvider, user: CurrentUser, state: State
) -> SavedKeysResponse:
    """Remove the saved key. The runs that already use it keep it until they end."""
    if not state.saved_keys.delete(user.user_id, provider):
        raise ApiError(404, f"this account has no saved {provider} key", param="provider")
    log.info(
        "key removed",
        extra={"event": "auth.saved_key", "user_id": user.user_id, "provider": provider},
    )
    return _saved_keys(state, user.user_id)


__all__ = ["router", "user_view"]
