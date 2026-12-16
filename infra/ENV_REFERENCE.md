# Environment reference — every variable the backend reads (no secret VALUES live here)

This is the one catalogue for every variable in `/etc/qr-llm-evals/qr-llm-evals.env`
on the `qr-server` box. `backend/src/qr_llm_evals/config.py` is the **only**
module that touches `os.environ`; `backend/tests/test_env_reference.py`
machine-checks that every `_env_*(e, "NAME")` read there has a row in this file,
and that every row here is still read (or is listed as operator-only).
**Adding an env var read by the backend requires a row here.**

> **Thin-client scope.** The harness runs no vLLM engine and no QRNG daemon. The
> shared inference tier (`qr-sampler-vllm.service`, loopback `:8000`) and the
> entropy tier (`qbert0g.service`) are owned by the qr-sampler qr-server profile;
> no engine knob is ever set here. Sampling envelopes (`qr_*`) are built per
> request by `qr_llm_evals.models.envelope` — never from the environment.

Each row gives **name / required / example / source**.

## Serving stack

| Variable | Required | Example | Source / notes |
|---|---|---|---|
| `QR_EVALS_VLLM_ORIGIN` | no (default `http://127.0.0.1:8000`) | `http://127.0.0.1:8000` | Shared vLLM + qr-sampler origin (spec D-1). A trailing `/v1` is stripped. |
| `QR_EVALS_EDGE_ORIGIN` | no (default `http://127.0.0.1:8820`) | `http://127.0.0.1:8820` | qr-llm-api edge; used only when `QR_EVALS_KEY_VERIFY=probe`. |

## Launch gate and quotas (spec §2.4)

| Variable | Required | Example | Source / notes |
|---|---|---|---|
| `QR_EVALS_KEY_VERIFY` | no (default `file`) | `file` or `probe` | `file` = constant-time SHA-256 match against the keys file; `probe` = one `max_tokens: 1` request to the edge. |
| `QR_EVALS_KEYS_FILE` | when `file` (default `/etc/qr-llm-api/api-keys.json`) | `/etc/qr-llm-api/api-keys.json` | qr-llm-api keys file (digests only); must be group-readable by `qr-llm-evals` (`docs/SETUP_GUIDE.md`). |
| `QR_EVALS_MAX_ACTIVE_RUNS_PER_KEY` | no (default `1`) | `1` | Active runs per launch key; over it ⇒ `429` + `Retry-After`. |
| `QR_EVALS_MAX_INFLIGHT` | no (default `12`) | `12` | Global in-flight generation cap: the streams of a run. A run sends its replies in two lines; at most half of the cap, rounded down, are quantum replies and the rest pseudo-random replies, whatever the number of arms on each side (12 gives 6 and 6). A study with a quantum arm needs 2 or more; a run is not started below that. Keep it ≤ the engine's `--max-num-seqs`; on the box 12, with the engine at 16 (`SHARED_MAX_NUM_SEQS`), so four slots stay for people. The default is the decided value, so an env file without the line runs the study as decided; set it lower on a developer's machine. |
| `QR_EVALS_JUDGE_CONCURRENCY` | no (default `4`) | `4` | Judge calls under way at a time in the judge phase (1–16). It changes how long the phase takes and nothing else: replies are judged and stored in the order of the schedule whatever the value is. A rate limit of the judge's provider is waited out as its `retry-after` asks, by all calls together, so a value above what the key's limit allows costs waiting, not judgements. |
| `QR_EVALS_SIGNUP_ENABLED` | no (default `1`) | `1` | Whether `POST /api/auth/signup` accepts new accounts. `0` closes registration; existing users can still log in. |
| `QR_EVALS_ALLOW_KEY_LAUNCH` | no (default `0`) | `0` | Accept a bare `qrk_` key on `POST /api/runs` and `/api/readiness`. Such a run has no owner, is not metered and bypasses token quotas, so leave it off in production; switch it on only for operator tooling such as `scripts/smoke.py --live`. With it off, launching needs a signed-in account. |
| `QR_EVALS_PRICE_QRNG_INPUT` | no (default `20`) | `20` | US dollars per million input tokens of calls on the qr-server engine for a quantum arm. Used only to show what an account owes; nothing is charged automatically. |
| `QR_EVALS_PRICE_QRNG_OUTPUT` | no (default `80`) | `80` | US dollars per million output tokens of the same calls. |
| `QR_EVALS_PRICE_PRNG_INPUT` | no (default `5`) | `5` | US dollars per million input tokens of every other call on the qr-server engine (pseudo-random arms, and judge or narrative calls the engine serves). |
| `QR_EVALS_PRICE_PRNG_OUTPUT` | no (default `20`) | `20` | US dollars per million output tokens of the same calls. Changing a price re-prices past usage; payments already recorded keep their amount. |
| `QR_EVALS_KEY_ENCRYPTION_FILE` | no | `/etc/qr-llm-evals-saved-keys/server-key` | **Path** of the file that holds the server key the saved judge keys of the accounts are encrypted with (AES-GCM; 64 hex characters, `openssl rand -hex 32`). `0640 root:qr-llm-evals`, in a folder of its own that is `0710 root:qr-llm-evals` and outside the folders the nightly backup copies, so no backup holds the key beside the ciphertext in `accounts.sqlite`. `scripts/deploy.sh` makes the file when it is missing and refuses, like `python -m qr_llm_evals.preflight`, when the service user cannot read it or everyone can; neither prints it. Unset or missing, an account cannot save a key and the web app shows no such option. A lost or replaced file makes the saved keys unreadable: each user saves his key again. The key itself is never a variable. |
| `QR_EVALS_SESSION_TTL_HOURS` | no (default `168`) | `168` | Lifetime of a login session token. Accounts live in `<QR_EVALS_DATA_DIR>/accounts.sqlite`, which cannot be rebuilt: back it up, never delete it. |

## Generation

| Variable | Required | Example | Source / notes |
|---|---|---|---|
| `QR_EVALS_PRIORITY` | no (default `100`) | `100` | vLLM `priority` sent with every generation (priority scheduling on the shared engine; lower = sooner). 100 on the box puts research after every interactive client (the chat sends -100, the API keys -50 to 0), so a person's request waiting in the engine's queue takes the next free slot. |
| `QR_EVALS_SESSION_PRIORITY` | no (default `0`) | `0` | vLLM `priority` of the samples of a supervised session, which a person watches. Keep it below `QR_EVALS_PRIORITY` (lower is sooner), so the person waits in the engine's queue like a person in the chat and not behind the study. An unsupervised study sends none of these. |
| `QR_EVALS_TOP_LOGPROBS` | no (default `20`) | `100` | Per-token `top_logprobs` depth requested from the shared engine (0–1000). Not a fixed 20: raise it together with the engine's `--max-logprobs` (vLLM rejects a larger request with `400`), so the API-logprob Tier 0 path sees deeper into each token's distribution. Readiness probes use the same depth; each run records it in `runs/<run_id>/request_settings.json`. |
| `QR_EVALS_FREEZE_MAX_S` | no (default `0`) | `0` | Longest wait of a research reply in the engine's queue that the runner waits out, in seconds (the name is kept from the archived freeze). When a stream has been silent for its read timeout the runner asks the engine's `GET /metrics`, and while `vllm:num_requests_waiting > 0` it keeps waiting. `0` means no limit. A longer wait ends the sample as a `stream_error`. |
| `QR_EVALS_SHUTDOWN_DRAIN_S` | no (default `60`) | `60` | How long a backend that is stopping (a deploy, a reboot) lets the replies in flight finish, in seconds. It pauses every run first, so no new reply starts; when the time is up it cuts the streams that are left, and those replies are generated again when the host resumes. The run is stored as `paused` (or `needs_keys`), never as `aborted`. Keep it below `TimeoutStopSec` of `infra/qr-llm-evals.service` (120) by at least 10 seconds for every run that may be generating. `0` cuts at once. |

## Storage and Tier 0

| Variable | Required | Example | Source / notes |
|---|---|---|---|
| `QR_EVALS_DATA_DIR` | no (default `/var/lib/qr-llm-evals`) | `/var/lib/qr-llm-evals` | SQLite index + JSONL artifact root (spec D-4, §4.5). Never deleted; `store.quarantine()` only. |
| `QR_EVALS_ASSETS_DIR` | no (default `/var/lib/qr-llm-evals-assets`) | `/var/lib/qr-llm-evals-assets` | The asset store: the dataset files and model checkpoints the evals read (`config/assets.yaml`), filled by `python -m qr_llm_evals.assets fetch` and checked by `assets verify`. Outside the data root, so the backups stay small; owned by root and read-only to the service (`ReadOnlyPaths=` in the unit). A run never downloads: a missing asset is an error that names the command. The unit also sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HOME` and `NLTK_DATA` into the store. |
| `QR_EVALS_GENERATION_LOCK` | yes on the box (unset = this instance is alone) | `/run/qr-llm-evals-generation/generating.lock` | File every instance on the box (the main service and a pilot) locks while one of its runs generates: a start or a resume on one instance is refused (409, naming the holder) while a run of the other generates. Both units create its folder (`RuntimeDirectory=qr-llm-evals-generation`). |
| `QR_EVALS_TOKEN_LOG_DIR` | no (unset = DEP-1 unavailable; must equal qr-sampler's `QR_TOKEN_LOG_DIR`) | `/var/lib/qr-sampler/token-log` | Engine-side per-request token log export (spec §2.6 DEP-1). Unset ⇒ `tier0_source=api_logprobs` (degraded, labelled). |

## Readiness check (spec §2.7)

| Variable | Required | Example | Source / notes |
|---|---|---|---|
| `QR_EVALS_TIER2_REPLAY_ACTIVE` | no (default `0`) | `1` | Operator declares that the shared engine runs qr-sampler's `deployments/qr-server/tier2-replay.conf.example` (`max_num_seqs=1`, prefix caching off). The harness never flips engine settings; with this flag **and** a passing 5× solo replay the readiness check records `determinism_tier=serialized_replay` and skips the (meaningless) under-load replay. |

## Notices by mail and the box watchdog

Mail is off unless `QR_EVALS_MAIL_ENABLED=1`. The SMTP password is not a
variable: only the path of its file is (`.\docs\SETUP_GUIDE.md`, "Notices by
mail and the box watchdog"). The backend and the box watchdog
(`qr-llm-evals-watch.service`) read the same file.

| Variable | Required | Example | Source / notes |
|---|---|---|---|
| `QR_EVALS_MAIL_ENABLED` | no (default `0`) | `1` | Send notices by mail. With `1`, a missing host, sender or operator address stops the backend at boot with the variable named. With `0` nothing is queued and nothing is sent, and the box watchdog only writes to the journal. |
| `QR_EVALS_SMTP_HOST` | when mail is on | `smtp.resend.com` | SMTP submission host of the relay. |
| `QR_EVALS_SMTP_PORT` | no (default `587`) | `587` | `587` uses STARTTLS, `465` uses TLS from the start. A server that offers no encryption is refused. |
| `QR_EVALS_SMTP_USER` | no | `resend` | SMTP login name. Empty means the relay needs no login. |
| `QR_EVALS_SMTP_PASSWORD_FILE` | when a user is set | `/etc/qr-llm-evals/smtp-password` | **Path** of the file that holds the SMTP password: `0640 root:qr-llm-evals`, in a folder that is `0710 root:qr-llm-evals` (the service user passes through it without listing it). With mail on, `scripts/deploy.sh` and `python -m qr_llm_evals.preflight` refuse when the service user cannot read the file or everyone can; they look at its mode, never its content. Read each time a mail is sent, so a rotated key needs no restart. The password itself is never a variable. |
| `QR_EVALS_MAIL_FROM` | when mail is on | `evals@entropic.science` | Sender address of every notice; its domain must be verified at the relay. |
| `QR_EVALS_ADMIN_EMAIL` | when mail is on | `ops@example.org` | The operator's address. Gets every notice about a run and every notice of the box watchdog. |
| `QR_EVALS_PUBLIC_URL` | no (default `https://evals.entropic.science`) | `https://evals.entropic.science` | Origin of the web app, for the link to the run page in a notice. |
| `QR_EVALS_WATCH_UNITS` | no (default `qr-llm-evals.service,qr-sampler-vllm.service,qbert0g.service,qr-llm-evals-backup.service`) | `qr-llm-evals.service,qbert0g.service` | Comma-separated systemd units the box watchdog looks at. A unit that failed is a problem; a service that is not of type `oneshot` is also a problem when it is not running. |
| `QR_EVALS_WATCH_STATE_FILE` | no (default `/var/lib/qr-llm-evals-watch/state.json`) | `/var/lib/qr-llm-evals-watch/state.json` | Where the box watchdog keeps the incidents it has reported, so each is mailed once. Inside the unit's `StateDirectory`. |

## HTTP server

| Variable | Required | Example | Source / notes |
|---|---|---|---|
| `QR_EVALS_BIND_HOST` | no (default `127.0.0.1`) | `127.0.0.1` | Loopback only; qr-llm-api's tunnel fronts it (spec D-3). |
| `QR_EVALS_BIND_PORT` | no (default `8830`) | `8830` | Matches the `evals-api.entropic.science` public hostname on qr-llm-api's tunnel (`docs/SETUP_GUIDE.md` section 4). |
| `QR_EVALS_CORS_ORIGINS` | no (default `https://evals.entropic.science,http://localhost:5173`) | `https://evals.entropic.science` | Comma-separated browser origins allowed to call the API. |
| `QR_EVALS_LOG_LEVEL` | no (default `INFO`) | `INFO` | Root logger level; secrets are redacted by `SecretFilter` regardless of level. |
| `QR_EVALS_COMMIT` | no (unset = not reported) | `1a2b3c4d` | Deployed git commit shown by `GET /api/health`; `scripts/deploy.sh` writes it into each release.env at deploy time; the unit loads that after the operator env file. |

## Set by the operator, not read by the backend

| Variable | Required | Example | Source / notes |
|---|---|---|---|
| `PYTHONUTF8` | yes on Windows dev | `1` | Forces UTF-8 for the interpreter (Windows notes in `AGENTS.md`). |

## DO NOT set — anti-list

Engine-side entropy knobs belong to the qr-sampler qr-server profile and must
never appear in this unit's environment:

* `QR_PRESET` — sampling presets are chosen per request by the envelope builder.
* `QR_ENTROPY_SOURCE_TYPE` — the entropy source is an **arm** property, never a process default.
* `QR_FALLBACK_MODE` — refused per-request key; engine-owned.
* `QR_GRPC_SERVER_ADDRESS` / `QR_GRPC_API_KEY` — Qbert0G is never called directly (spec §1.3). The one exception is outside this service: the operator tool `studies/thesis_prompt_or_physics/thesis_device_dump.py`, which reads both from the engine's own environment file to dump raw device bytes for the thesis device check.
* `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` — BYO keys arrive in the launch body and live only in the run's `SecretBag` (spec D-14); never in the environment.


## Deployment and frontend-only settings

These are not backend configuration reads and must not be added to the backend
settings model. The root-owned release environment also fixes **PYTHONPATH**
to its archived source tree. Unit constants **PYTHONDONTWRITEBYTECODE=1** and
**HOME=/var/lib/qr-llm-evals** avoid writes into read-only release directories.
They are interpreter/process settings,
not study knobs. **QR_EVALS_COMMIT** is overridden by the release, not the host.

Cloudflare Workers build variables: **NODE_VERSION=24**, **PNPM_VERSION=10.34.5**
(match `.\package.json`), and **VITE_API_BASE=https://evals-api.entropic.science**
(origin only). VITE_API_BASE is public and compiled into browser assets, never
a place for secrets. For local development set it to an empty string to use the
Vite `/api` proxy. Backend CORS remains explicitly configured independently.

Environment examples are systemd EnvironmentFile syntax, not shell scripts.
Do not source them into an interactive shell or print their values. Keep the
backend file root-owned mode 0600; systemd reads it before dropping
privileges. The harness has no tunnel token of its own. Full installation: `.\docs\SETUP_GUIDE.md`.
