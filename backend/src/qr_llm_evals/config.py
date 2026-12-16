"""Process configuration, read once from the environment.

This is the ONLY module in the package that touches ``os.environ`` (spec §3).
Every variable read here has a row in ``infra/ENV_REFERENCE.md``; the
``backend/tests/test_env_reference.py`` test scans this file for ``_env_*(e, "NAME")``
calls and fails when a row is missing, so a variable cannot enter the code
without entering the operator catalogue.

Settings are a frozen pydantic model built by :func:`load_settings`. Tests pass
an explicit mapping instead of mutating the process environment.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

KeyVerifyMode = Literal["file", "probe"]

_Env = Mapping[str, str]

DEFAULT_CORS_ORIGINS: tuple[str, ...] = ("https://evals.entropic.science", "http://localhost:5173")

DEFAULT_WATCH_STATE_FILE = "/var/lib/qr-llm-evals-watch/state.json"
DEFAULT_PUBLIC_URL = "https://evals.entropic.science"
#: The systemd units the box watchdog looks at when none are configured: the
#: harness, the shared engine, the entropy server and the nightly backup.
DEFAULT_WATCH_UNITS: tuple[str, ...] = (
    "qr-llm-evals.service",
    "qr-sampler-vllm.service",
    "qbert0g.service",
    "qr-llm-evals-backup.service",
)

#: Per-token ``top_logprobs`` depth requested when nothing is configured. It equals
#: vLLM's default ``--max-logprobs`` (20), so an unconfigured deployment keeps working.
#: The study judge when a study names none: the current Claude Haiku. The one
#: definition; ``models.schema`` and ``client.anthropic_judge`` import it.
DEFAULT_JUDGE_MODEL = "claude-haiku-5-5"
DEFAULT_TOP_LOGPROBS: int = 20
#: The streams of a run (``QR_EVALS_MAX_INFLIGHT``): the decided 12, at most 6 of them
#: quantum, with the engine at 16 slots so that four stay for people.
DEFAULT_MAX_INFLIGHT: int = 12
#: The vLLM priority of research (``QR_EVALS_PRIORITY``): after every person (the chat
#: sends -100, the API keys -50 to 0). Lower is sooner.
DEFAULT_PRIORITY: int = 100
#: Sanity ceiling on the configured depth. Each extra alternative is sent for every
#: generated token, so the stream grows linearly with it; the engine's own
#: ``--max-logprobs`` must be raised to at least the configured value.
MAX_TOP_LOGPROBS: int = 1000
#: The most judge calls the judge phase runs at a time, whatever is configured.
MAX_JUDGE_CONCURRENCY: int = 16


def _env_str(env: _Env, name: str, default: str) -> str:
    return env.get(name, default).strip() or default


def _env_opt(env: _Env, name: str) -> str | None:
    value = env.get(name, "").strip()
    return value or None


def _env_int(env: _Env, name: str, default: int) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as err:
        raise SystemExit(f"{name}={raw!r} is not an integer") from err


def _env_float(env: _Env, name: str, default: float) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as err:
        raise SystemExit(f"{name}={raw!r} is not a number") from err
    if not 0 <= value < float("inf"):
        raise SystemExit(f"{name}={raw!r} must be zero or a positive number")
    return value


def _env_bool(env: _Env, name: str, default: bool) -> bool:
    raw = env.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise SystemExit(f"{name}={raw!r} is not a boolean (use 1/0, true/false, yes/no, on/off)")


def _env_list(env: _Env, name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def normalise_origin(raw: str) -> str:
    """``http://127.0.0.1:8000/v1/`` → ``http://127.0.0.1:8000`` (origin only, no ``/v1``)."""
    url = "".join(raw.split()).rstrip("/")
    if url.endswith("/v1"):
        url = url[: -len("/v1")]
    return url.rstrip("/")


class Settings(BaseModel):
    """Immutable process settings (see ``infra/ENV_REFERENCE.md`` for each field)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # ── serving stack the harness consumes (spec §1.3) ────────────────────
    vllm_origin: str = Field(description="Shared vLLM + qr-sampler origin on loopback.")
    edge_origin: str = Field(description="qr-llm-api edge origin, used only by probe key checks.")

    # ── launch gate (spec §2.4) ───────────────────────────────────────────
    key_verify: KeyVerifyMode
    keys_file: str
    max_active_runs_per_key: int = Field(ge=1)
    max_inflight: int = Field(ge=1)
    judge_concurrency: int = Field(
        default=4,
        ge=1,
        le=MAX_JUDGE_CONCURRENCY,
        description=(
            "Judge calls under way at a time in the judge phase. It changes how long the "
            "phase takes, never the order in which replies are judged or stored."
        ),
    )

    # ── user accounts ─────────────────────────────────────────────────────
    signup_enabled: bool = Field(description="Whether POST /auth/signup accepts new accounts.")
    allow_key_launch: bool = Field(
        description=(
            "Accept a bare qrk_ key on POST /runs and /readiness. Such runs have no owner, are "
            "not metered and bypass token quotas, so this is for operator tooling only."
        ),
    )
    session_ttl_hours: int = Field(ge=1, description="Lifetime of a login session token.")
    price_qrng_input: float = Field(ge=0, description="USD per million QRNG input tokens.")
    price_qrng_output: float = Field(ge=0, description="USD per million QRNG output tokens.")
    price_prng_input: float = Field(ge=0, description="USD per million PRNG input tokens.")
    price_prng_output: float = Field(ge=0, description="USD per million PRNG output tokens.")

    # ── generation (spec §2.2 common body) ────────────────────────────────
    priority: int = Field(description="vLLM request priority sent with every generation.")
    session_priority: int = Field(
        default=0,
        description=(
            "vLLM request priority of the samples of a supervised session, which a person "
            "watches: lower than research, so the person is not behind the study in the queue."
        ),
    )
    top_logprobs: int = Field(
        default=DEFAULT_TOP_LOGPROBS,
        ge=0,
        le=MAX_TOP_LOGPROBS,
        description=(
            "Per-token top_logprobs depth requested from the engine (not a fixed 20); must not "
            "exceed the engine's --max-logprobs. Recorded in each run's request_settings.json."
        ),
    )

    freeze_max_s: float = Field(
        default=0.0,
        ge=0,
        description=(
            "Longest wait of a research reply in the engine's queue the runner waits out "
            "(spec 7.6; the name is kept from the archived freeze); 0 = no limit."
        ),
    )
    shutdown_drain_s: float = Field(
        default=0.0,
        ge=0,
        description=(
            "How long a backend that is stopping lets the replies in flight finish "
            "before it cuts their streams. No new reply starts meanwhile. 0 cuts at once; "
            "the environment default (QR_EVALS_SHUTDOWN_DRAIN_S) is 60."
        ),
    )

    # ── storage and Tier 0 (spec D-4, §2.6) ───────────────────────────────
    data_dir: str
    assets_dir: str = Field(
        description="Datasets and checkpoints the evals read from disk; read-only to a run."
    )
    generation_lock: str | None = Field(
        default=None,
        description=(
            "File locked while a run of this instance generates, shared by every instance of "
            "the backend on one box (the main service and a pilot), so that one run generates "
            "on the engine at a time. None: this instance is alone."
        ),
    )
    token_log_dir: str | None = Field(
        default=None,
        description="Engine-side per-request token log directory (DEP-1); None = not available.",
    )

    # ── readiness (spec §2.7 step 4) ──────────────────────────────────────
    tier2_replay_active: bool = Field(
        description=(
            "Operator flag: the engine runs qr-sampler's tier2-replay.conf (max_num_seqs=1, "
            "prefix caching off). Readiness still requires the solo replay to pass."
        ),
    )

    # ── notices by mail and the box watchdog ──────────────────────────────
    mail_enabled: bool = Field(
        default=False,
        description="Send notices by mail. Off by default, so a laptop and a test send nothing.",
    )
    smtp_host: str | None = Field(default=None, description="SMTP submission host of the relay.")
    smtp_port: int = Field(
        default=587, ge=1, le=65535, description="587 uses STARTTLS; 465 uses TLS from the start."
    )
    smtp_user: str | None = Field(default=None, description="SMTP login name; None = no login.")
    smtp_password_file: str | None = Field(
        default=None,
        description=(
            "Path of the file that holds the SMTP password. Only the path is configuration: "
            "the password is read when a mail is sent and is kept nowhere else."
        ),
    )
    mail_from: str | None = Field(default=None, description="Sender address of every notice.")
    key_encryption_file: str | None = Field(
        default=None,
        description=(
            "Path of the file that holds the server key the saved judge keys of the accounts "
            "are encrypted with. Only the path is configuration: the key is read at each use "
            "and kept nowhere else. Unset, an account cannot save a key."
        ),
    )
    admin_email: str | None = Field(
        default=None, description="The operator's address; gets every notice."
    )
    public_url: str = Field(
        default=DEFAULT_PUBLIC_URL,
        description="Origin of the web app, for the run link in a notice.",
    )
    watch_units: tuple[str, ...] = Field(
        default=DEFAULT_WATCH_UNITS, description="systemd units the box watchdog looks at."
    )
    watch_state_file: str = Field(
        default=DEFAULT_WATCH_STATE_FILE,
        description="Where the box watchdog keeps the incidents it has already reported.",
    )

    # ── HTTP server ───────────────────────────────────────────────────────
    bind_host: str
    bind_port: int = Field(ge=1, le=65535)
    cors_origins: tuple[str, ...]
    log_level: str
    commit: str | None = Field(
        default=None, description="Deployed git commit, reported by GET /health (set by deploy.sh)."
    )


def child_environment(env: _Env | None = None) -> dict[str, str]:
    """The environment of a child process of the harness.

    It is the parent's (``env``; the process environment by default), with
    UTF-8 text and no bytecode files. The environment of the service holds
    addresses, limits and paths and no secret (provider keys live in memory
    only; AGENTS.md invariant 3), so it is passed on as it is. No variable is
    read here, so there is no row for this in ``infra/ENV_REFERENCE.md``.
    """
    parent: _Env = os.environ if env is None else env
    return {**parent, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def load_settings(env: _Env | None = None) -> Settings:
    """Build :class:`Settings` from ``env`` (defaults to the process environment).

    Invalid values raise ``SystemExit`` with the offending variable named, so a
    misconfigured unit fails at boot rather than mid-run.
    """
    e: _Env = os.environ if env is None else env
    raw_verify = _env_str(e, "QR_EVALS_KEY_VERIFY", "file")
    if raw_verify not in ("file", "probe"):
        raise SystemExit(f"QR_EVALS_KEY_VERIFY={raw_verify!r} must be 'file' or 'probe'")
    key_verify: KeyVerifyMode = "file" if raw_verify == "file" else "probe"
    top_logprobs = _env_int(e, "QR_EVALS_TOP_LOGPROBS", DEFAULT_TOP_LOGPROBS)
    if not 0 <= top_logprobs <= MAX_TOP_LOGPROBS:
        raise SystemExit(
            f"QR_EVALS_TOP_LOGPROBS={top_logprobs} must be between 0 and {MAX_TOP_LOGPROBS}"
        )
    freeze_max_s = _env_float(e, "QR_EVALS_FREEZE_MAX_S", 0.0)
    shutdown_drain_s = _env_float(e, "QR_EVALS_SHUTDOWN_DRAIN_S", 60.0)
    if shutdown_drain_s < 0:
        raise SystemExit(f"QR_EVALS_SHUTDOWN_DRAIN_S={shutdown_drain_s} must not be negative")
    mail_enabled = _env_bool(e, "QR_EVALS_MAIL_ENABLED", False)
    smtp_host = _env_opt(e, "QR_EVALS_SMTP_HOST")
    smtp_port = _env_int(e, "QR_EVALS_SMTP_PORT", 587)
    if not 1 <= smtp_port <= 65535:
        raise SystemExit(f"QR_EVALS_SMTP_PORT={smtp_port} must be between 1 and 65535")
    smtp_user = _env_opt(e, "QR_EVALS_SMTP_USER")
    smtp_password_file = _env_opt(e, "QR_EVALS_SMTP_PASSWORD_FILE")
    mail_from = _env_opt(e, "QR_EVALS_MAIL_FROM")
    key_encryption_file = _env_opt(e, "QR_EVALS_KEY_ENCRYPTION_FILE")
    admin_email = _env_opt(e, "QR_EVALS_ADMIN_EMAIL")
    if mail_enabled:
        # A switch that is on with half a configuration would lose every notice
        # without a word, so the unit fails at boot instead.
        missing = [
            name
            for name, value in (
                ("QR_EVALS_SMTP_HOST", smtp_host),
                ("QR_EVALS_MAIL_FROM", mail_from),
                ("QR_EVALS_ADMIN_EMAIL", admin_email),
            )
            if value is None
        ]
        if smtp_user is not None and smtp_password_file is None:
            missing.append("QR_EVALS_SMTP_PASSWORD_FILE")
        if missing:
            raise SystemExit(f"QR_EVALS_MAIL_ENABLED=1 needs {', '.join(missing)}")
    judge_concurrency = _env_int(e, "QR_EVALS_JUDGE_CONCURRENCY", 4)
    if not 1 <= judge_concurrency <= MAX_JUDGE_CONCURRENCY:
        raise SystemExit(
            f"QR_EVALS_JUDGE_CONCURRENCY={judge_concurrency} must be between 1 and "
            f"{MAX_JUDGE_CONCURRENCY}"
        )
    return Settings(
        vllm_origin=normalise_origin(_env_str(e, "QR_EVALS_VLLM_ORIGIN", "http://127.0.0.1:8000")),
        edge_origin=normalise_origin(_env_str(e, "QR_EVALS_EDGE_ORIGIN", "http://127.0.0.1:8820")),
        key_verify=key_verify,
        keys_file=_env_str(e, "QR_EVALS_KEYS_FILE", "/etc/qr-llm-api/api-keys.json"),
        max_active_runs_per_key=_env_int(e, "QR_EVALS_MAX_ACTIVE_RUNS_PER_KEY", 1),
        max_inflight=_env_int(e, "QR_EVALS_MAX_INFLIGHT", DEFAULT_MAX_INFLIGHT),
        judge_concurrency=judge_concurrency,
        signup_enabled=_env_bool(e, "QR_EVALS_SIGNUP_ENABLED", True),
        allow_key_launch=_env_bool(e, "QR_EVALS_ALLOW_KEY_LAUNCH", False),
        session_ttl_hours=_env_int(e, "QR_EVALS_SESSION_TTL_HOURS", 168),
        price_qrng_input=_env_float(e, "QR_EVALS_PRICE_QRNG_INPUT", 20.0),
        price_qrng_output=_env_float(e, "QR_EVALS_PRICE_QRNG_OUTPUT", 80.0),
        price_prng_input=_env_float(e, "QR_EVALS_PRICE_PRNG_INPUT", 5.0),
        price_prng_output=_env_float(e, "QR_EVALS_PRICE_PRNG_OUTPUT", 20.0),
        priority=_env_int(e, "QR_EVALS_PRIORITY", DEFAULT_PRIORITY),
        session_priority=_env_int(e, "QR_EVALS_SESSION_PRIORITY", 0),
        top_logprobs=top_logprobs,
        freeze_max_s=freeze_max_s,
        shutdown_drain_s=shutdown_drain_s,
        data_dir=_env_str(e, "QR_EVALS_DATA_DIR", "/var/lib/qr-llm-evals"),
        assets_dir=_env_str(e, "QR_EVALS_ASSETS_DIR", "/var/lib/qr-llm-evals-assets"),
        generation_lock=_env_opt(e, "QR_EVALS_GENERATION_LOCK"),
        token_log_dir=_env_opt(e, "QR_EVALS_TOKEN_LOG_DIR"),
        tier2_replay_active=_env_bool(e, "QR_EVALS_TIER2_REPLAY_ACTIVE", False),
        mail_enabled=mail_enabled,
        smtp_host=smtp_host,
        smtp_port=smtp_port,
        smtp_user=smtp_user,
        smtp_password_file=smtp_password_file,
        mail_from=mail_from,
        key_encryption_file=key_encryption_file,
        admin_email=admin_email,
        public_url=_env_str(e, "QR_EVALS_PUBLIC_URL", DEFAULT_PUBLIC_URL).rstrip("/"),
        watch_units=_env_list(e, "QR_EVALS_WATCH_UNITS", DEFAULT_WATCH_UNITS),
        watch_state_file=_env_str(e, "QR_EVALS_WATCH_STATE_FILE", DEFAULT_WATCH_STATE_FILE),
        bind_host=_env_str(e, "QR_EVALS_BIND_HOST", "127.0.0.1"),
        bind_port=_env_int(e, "QR_EVALS_BIND_PORT", 8830),
        cors_origins=_env_list(e, "QR_EVALS_CORS_ORIGINS", DEFAULT_CORS_ORIGINS),
        log_level=_env_str(e, "QR_EVALS_LOG_LEVEL", "INFO").upper(),
        commit=_env_opt(e, "QR_EVALS_COMMIT"),
    )


__all__ = [
    "DEFAULT_TOP_LOGPROBS",
    "DEFAULT_WATCH_UNITS",
    "MAX_TOP_LOGPROBS",
    "KeyVerifyMode",
    "Settings",
    "load_settings",
    "normalise_origin",
]
