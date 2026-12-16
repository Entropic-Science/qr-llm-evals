# Backend HTTP / SSE API

Base URL on the box: `http://127.0.0.1:8830/api` (loopback), public:
`https://evals-api.entropic.science/api`. JSON in, JSON out; the interactive
OpenAPI document is served at `/api/docs` (`/api/openapi.json`).

The wire shapes are pydantic models in `backend/src/qr_llm_evals/api/schema.py`
and are exported to `@qr-evals/contracts` (`packages/contracts/src/generated`)
by `scripts/export_schemas.py`; the SPA's typed client uses those, never a
hand-copied type.

This page covers the core routes, the pre-registration render, the analysis
trigger and the public study artifacts. For the supervised-session routes
(`/sessions/*`, `POST /runs/{id}/sessions`) it says who may call them
("Supervised sessions" below); their shapes are in the OpenAPI document.

## Authentication

| Header | Who | Used by |
|---|---|---|
| `Authorization: Bearer qrs_…` | A signed-in account: the session token returned by `POST /auth/signup` or `POST /auth/login`; the server stores only its SHA-256 | `POST /auth/logout`, `GET /me`, `GET /me/runs`, `POST /me/key`, `POST /readiness`, `POST /runs`; and every action on a run, from the account that launched it or an admin (below) |
| `Authorization: Bearer qrk_…` | Bare launch key (an api.entropic.science key, verified against the same keys file or by an edge probe — `QR_EVALS_KEY_VERIFY`). Accepted only when `QR_EVALS_ALLOW_KEY_LAUNCH=1`, for operator tooling: such a run has no owner, is not metered and bypasses token quotas. Off by default, in which case these routes answer `401` and ask for a session | `POST /readiness`, `POST /runs` |
| `X-Host-Token: host_…` | The run's host: the random token returned **once** by `POST /runs`; the record stores only its SHA-256 | every action on a run (below), and the supervised-session routes, which take only this token |
| `X-Observer-Token: obst_…` | An observer of a supervised session (no account behind it): the random token the server issues at the observer's first join. The server keeps no copy. The observer's public id is `obs_` plus the first 32 hex characters of the token's SHA-256, so the token proves the id | `POST /sessions/{id}/presence`, `POST /sessions/{id}/questionnaire`; optional on `POST /sessions/{id}/join` and `POST /runs/{id}/sessions` to keep the id of an earlier sitting |

**Acting on a run.** `POST /runs/{id}/control`, `POST /runs/{id}/keys`,
`POST /runs/{id}/analyse` and `POST /studies/{id}/withdraw` (the routes marked
"host" below) accept any of three proofs: a session of the account that
launched the run, a session of an admin account, or the run's host token. So a
user who closed the tab that launched a run (the web app keeps the host token
in that tab's session storage only) controls it again by signing in. No proof
→ `401`; a session that is expired or of a disabled account → `401` "session is
invalid or has expired; sign in again"; a session of another account → `403`
"this run was launched by another account"; a host token of another run →
`403`. `GET /runs/{id}` stays open and takes the same headers only to answer
`can_control`. The log line of a control names the acting account (`by`) and
the proof (`via`).

**Admin approval.** `start` above 5,000,000 estimated generated tokens on
the engine, `resume` of a run that a check or the watchdog stopped (an open
halt), `abort` of a run that was started (a run still `created` generated
nothing and is aborted freely) and `withdraw` need an admin's approval unless an admin acts
(an admin's session, the host token of a run an admin launched, or an
operator's bare-key run). Without one that can be used the route answers `403`
with `type: approval_required` and `param` the action, and the run does not
change. `pause` never needs one. A start approval is bound to the account and
the frozen study's config hash, holds 72 hours from the answer and is not used
up; a resume approval is bound to the stops open when it was asked and is used
up by the resume; an abort or withdraw approval is used up by the action.

| Method | Path | Auth | Body → Response | Notes |
|---|---|---|---|---|
| POST | `/approvals` | session (the run's owner) | `ApprovalRequest {run_id, action, note}` → `201 ApprovalView` | Asks for one action on one's own run. `409 param=action` when the action needs no approval on this run, or an approval already holds; a second request while one is pending answers with the first. `403` for another account's run. The note (at most 2,000 characters) is stored with key shapes and registered secrets redacted. The admins are mailed. |
| GET | `/approvals?run_id=&state=` | session | → `ApprovalsResponse {approvals[]}` | The account's own requests, newest first; for an admin, everybody's. `ApprovalView {approval_id, action, run_id, study_id, study_title, requester, note, state, requested_at, decided_at, decision_note, expires_at, used_at, usable, estimate_tokens, stops}`; `state` is `pending`, `approved`, `refused`, `cancelled` or `used`. |
| POST | `/approvals/{id}/decision` | admin session | `ApprovalDecision {decision: approve \| refuse, note}` → `ApprovalView` | Answers a pending request (`409` otherwise, and for an admin's own request). The user is mailed. Nothing else happens: the user presses the button afterwards. |
| POST | `/approvals/{id}/cancel` | session (the account that asked) | → `ApprovalView` | Withdraws a pending request. |

An account is a username, a password (stored as an scrypt hash) and one linked
api.entropic.science key. The key is verified when it is linked and then
dropped: the account keeps its SHA-256, its name in the keys file and an
8-hex fingerprint, never the key. One key links to one account. In file mode
the linked key is re-checked by its digest on every launch, so disabling or
removing a key in the keys file locks its account out of launching (`403`)
until a working key is linked; in probe mode the key is trusted from the
moment it was linked. Accounts live in `<QR_EVALS_DATA_DIR>/accounts.sqlite`.

The launch key only gates: it is never stored. `run.key_name` keeps the key's
name (file mode) or fingerprint (probe mode) for quota accounting, and
`run.owner_id` the launching account (`null` for an operator's bare-key launch). Those two, `run.host_token_hash` and `run.keys_present` are the server-only fields of `run.json`: no API response carries them and a bundle does not hold them. A `custom:<base_url>#<model>` model must use an `https://` base URL on a public host: one that points at this machine, a private network or the engine itself is refused with `400`, because it would generate on the shared engine without being metered. A disabled account cannot launch, start or resume, and its running runs are paused at the next sample. BYO
provider/judge keys travel in the launch body and in `POST /runs/{id}/keys`, and live in the run's in-memory
`SecretBag`. `provider_keys` has three slots, `openai`, `anthropic` and `custom`, and a key has 8 to 512 characters; any other slot or length is a `400 param=provider_keys`. A launch that is refused keeps no key, and a run that is aborted drops the keys it held.

- Missing / unrecognised credential → `401` (`authentication_error`, with `WWW-Authenticate: Bearer` on the launch gate).
- Credential presented but not the host of this run → `403` (`permission_error`).
- Keys file unreadable / edge down → `503` + `Retry-After` (never a silent refusal).

## Error envelope

Every non-2xx response, including `404` for unknown routes and `400` for body
validation, has the OpenAI-style shape:

```json
{"error": {"message": "…plain language…", "type": "invalid_request_error", "param": "config.cards", "code": 400}}
```

`type` ∈ `invalid_request_error`, `authentication_error`, `permission_error`,
`not_found_error`, `conflict_error`, `rate_limit_error`, `upstream_error`,
`readiness_error`, `server_error`. A `500` never echoes the exception text.

## Quotas and rate limits

| Limit | Scope | Response |
|---|---|---|
| `QR_EVALS_MAX_ACTIVE_RUNS_PER_KEY` (default 1) active (not `complete`/`aborted`) runs | per launch key, which is also per account (one key links to one account) | `429` + `Retry-After: 60` |
| Token bucket, 10 burst / 30 per minute sustained | per client IP (`CF-Connecting-IP`, else the last `X-Forwarded-For` hop, else peer) on the open `POST` routes (`/estimates`, later `/prereg/render`, `/sessions/{id}/join`), on the bundle download, and separately on `/auth/signup` and `/auth/login` | `429` + `Retry-After` |
| The same bucket per username on `/auth/login` | every address the account has never signed in from shares it, so guesses against one account are slowed whatever addresses they come from. An address the account has signed up or signed in from (since the server last started) is not held back by it, so guessing in a user's name does not lock that user out of a browser they have used | `429` + `Retry-After` |
| Open event streams: 256 on one run, 32 from one address, 1,024 on the server | `GET /runs/{id}/events` | `429` + `Retry-After: 15` |
| Launches and readiness checks together: 10 at once, then one a minute | per account (or, without one, per launch key) on `POST /runs` and `POST /readiness`, asked after the cheap checks and before the readiness check or the study's decision module | `429` + `Retry-After` |
| Analyses of one run: 3 at once, then one every ten minutes; one analysis computes at a time on the server and the others wait as `queued` | `POST /runs/{id}/analyse` | `429` + `Retry-After` |
| Request body: 2 MiB | every route | `413` |
| The per-account budget an admin set (`AdminUserUpdate.token_quota`); an account has none until then, and no default applies | per account, lifetime, counting input + output tokens of calls on the qr-server engine only | `403` on `POST /runs` and `POST /readiness` when the budget is spent, or when a `full` run's estimate exceeds what is left; `403` on `start` / `resume`; a running run is paused when the budget reaches zero (`quota.exhausted` event). A study with no qr-server arm is never held back. Judge and narrative calls count too when the judge or narrative model is itself on the qr-server engine |
| `QR_EVALS_MAX_INFLIGHT` (default 3) | global in-flight generations | enforced by the runner, not by HTTP |

## Routes

| Method | Path | Auth | Body → Response | Notes |
|---|---|---|---|---|
| GET | `/health` | none | → `HealthResponse` | `status` is `degraded` when the shared engine's `/health` does not answer; `version`, `commit` (`QR_EVALS_COMMIT`), `key_verify`, `active_runs` (the runs that are neither complete nor aborted). |
| POST | `/auth/signup` | none (IP bucket) | `SignupRequest {username, password, api_key}` → `201 AuthResponse {user, session_token, expires_at}` | Creates the account only if `api_key` verifies. `403 param=api_key` for a refused key; `403` when `QR_EVALS_SIGNUP_ENABLED=0`; `409` for a taken username or a key already linked to an account; `400` for an invalid username (3-32 of `a-z 0-9 . _ -`) or password (10-256 characters). |
| POST | `/auth/login` | none (IP bucket) | `LoginRequest {username, password}` → `AuthResponse` | `401` with one message for an unknown username and a wrong password; `403` for a disabled account. Each login issues a new token valid for `QR_EVALS_SESSION_TTL_HOURS`. |
| POST | `/auth/logout` | session | → `{ok: true}` | Revokes the presented token only. |
| GET | `/me` | session | → `UserView {user_id, username, key_name, key_fingerprint, key_linked_at, is_admin, created_at, email}` | `email` is where notices about the account's runs are sent, or `null`. |
| GET | `/me/saved-keys` | session | → `SavedKeysResponse {enabled, keys: [{provider, fingerprint, last4, saved_at}]}` | The judge key the account saved, if any: its fingerprint (first 8 hex of its SHA-256) and last four characters, never the key. `enabled` is false where the server has no key file (`QR_EVALS_KEY_ENCRYPTION_FILE`), and then nothing can be saved. |
| PUT | `/me/saved-keys/anthropic` | session | `SaveKeyRequest {api_key}` → `SavedKeysResponse` | Saves the key, or replaces the saved one: AES-GCM ciphertext in `accounts.sqlite`, bound to the account, under the server key. `404 param=provider` where the server saves no keys. |
| DELETE | `/me/saved-keys/anthropic` | session | → `SavedKeysResponse` | Removes the saved key. A run that already holds it keeps it until the run ends. `404` when none is saved. |
| POST | `/me/email` | session | `EmailRequest {email}` → `UserView` | Sets the address notices about the account's runs are sent to (a stop, a run that is complete, needs a key or was interrupted); `null` removes it. `400 param=email` for anything that is not one plain address. No confirmation message is sent, and nothing is sent at all unless the server sends mail (`QR_EVALS_MAIL_ENABLED`). |
| POST | `/me/password` | session | `PasswordChangeRequest {current_password, new_password}` → `AuthResponse` | Replaces the password. The current password is asked again under the login's rate limits (`401 param=current_password` when it is wrong); `400 param=new_password` for a length outside 10 to 256 characters. Every session of the account ends, and the answer carries a new one for the caller. |
| POST | `/me/key` | session | `LinkKeyRequest {api_key}` → `UserView` | Links a different key, verified the same way as at signup. |
| GET | `/me/usage` | session | → `UsageResponse {quota, billing, totals, by_kind, by_source, by_day, by_run}` | Token totals for the account's runs. Every totals object has `qrng_input`, `qrng_output`, `prng_input`, `prng_output` (calls on the qr-server engine, split by quantum arm versus everything else), `own_key_tokens` (calls on the user's own provider key, not billed) and `cost_microusd`. `billing` has `outstanding_microusd` (priced usage minus recorded payments), `paid_microusd`, the `prices` in US dollars per million tokens and the last 20 `settlements`. `by_kind` splits generation / judge / narrative; `by_source` splits generations by provenance source label; `by_day` is the last 30 UTC days and `by_run` the last 20 runs. The four engine numbers count against `quota`. An operator's bare-key runs are not metered. |
| GET | `/me/runs` | session | → `MyRunsResponse {runs[]}` | The account's runs, newest first: `MyRunView {run_id, study_id, study_title, kind, state, created_at, withdrawn, open_stops}`. `study_title` is `null` when the frozen study cannot be read; `open_stops` counts the stops by a check or the watchdog that were not resumed yet. The web app's "Your runs" on `/account`. |
| GET | `/me/storage` | session | → `StorageResponse {total_bytes, runs[]}` | Disk used by the account's run directories, largest first. Sizes are re-measured at most once a minute. A run's data is downloaded with its study bundle (`/studies/{study_id}/bundle.tar.zst`). |
| GET | `/admin/users` | admin session | → `AdminUsersResponse {prices, disk_free_bytes, disk_total_bytes, users[]}` | Every account with its totals, quota, `outstanding_microusd` and `storage_bytes`, plus the free space on the data volume. Admin is a flag set with the operator CLI. |
| POST | `/admin/users/{id}/password` | admin session | `AdminPasswordReset {password}` → `AdminUserView` | Sets a new password for the account and ends every session it has, for a user who lost a password or thinks it leaked. `404` for an unknown account; `400 param=password` for a length outside the limits. |
| POST | `/admin/users/{id}/settle` | admin session | `SettleRequest {note?}` → `AdminUserView` | Records that the account paid what it owes at this moment. It adds a settlement row; usage rows are never changed or removed. `404` for an unknown account. |
| POST | `/admin/users/{id}` | admin session | `AdminUserUpdate {token_quota?, disabled?, is_admin?}` → `AdminUserView` | Only fields present in the body change. `token_quota` is a whole number of at least 1, or `null` for no limit (there is no default budget; `0` is a `422`). An admin cannot disable or demote their own account (`409`). |
| GET | `/cards` | none | → `CardsResponse` | Every registry card with a headline `estimate` on the default `qr-llm` target at catalogue throughput, and its `token_limit` `{standard, safe, min, max}`: what a study may set in `cards[].overrides.max_tokens` (`null` for a card that generates nothing). Each card also has `runnable` and `missing`: what this server lacks for the eval (a dataset file of the asset store, an optional package, the sandbox service), found from file names and sizes without opening anything. `shelved` is the reason, or `null`: an eval whose card says implemented and whose outcomes no run can produce (`cards/shelved.py`) is never `runnable`. |
| GET | `/cards/{id}` | none | → `CardView` | `404` for unknown ids. |
| GET | `/cards/{id}/items` | none | `?offset=0&limit=50&told=` → `CardItemsResponse {card_id, listable, source, reason, total, offset, limit, told, items[]}` | A page of the card's prompts as the target model receives them, or why they cannot be listed before a run. See "Card prompts" below. `limit` is 1 to 100; `400` outside that, for a negative `offset` or an unknown `told`; `404` for unknown ids. |
| GET | `/models` | none | → `ModelsResponse` | Catalogue rows (`pipeline_pinned`, `tps`, `key_slot`) + provider profiles + `default_tps_by_model`. |
| POST | `/estimates` | none (IP bucket) | `StudyConfig` → `EstimatesResponse` | `by_arm[arm_id]` = `SelectionEstimate`; `totals`; `supervised` (observer hours, sessions, wall-clock incl. breaks) for supervised arms. Unknown card → `400 param=cards`. |
| POST | `/readiness` | session or key | `ReadinessRequest {config, throughput_probe?}` → `ReadinessResponse {report_id, expires_at, report, blocking}` | Runs spec §2.7 in a worker thread, one check at a time on the server, and the checks of the entropy server's route (`report.checks`, below). The server keeps the report under `report_id` for this study and this account until `expires_at` (30 minutes), and `POST /runs` names it as `readiness_id`. `blocking` lists, one sentence each, why a launch with this report would be refused; it is empty when the study may be launched (see "The readiness report of a run" below). The route writes on no run. Equivalence refusal → `409 readiness_error`; engine unusable → `502`. The probes of a quantum arm draw from the entropy server's cards through the same gate as the replies of a run, so while a run generates the check waits in that run's line: a probe that gets no card within a minute ends the check with `409 readiness_error param=cards` and the id of the generating run (the same from `POST /runs` when it makes the check itself), and a check that did wait says so in `report.warnings`. `report.prerequisites` lists what the selected evals need and the server lacks (`MissingPrerequisite {card, kind, name, needed_for, fix}`, `needed_for` being `prompts` or `scores`); it is information for the client, and neither this route nor `POST /runs` refuses because of it. |
| POST | `/config/parse` | none (IP bucket) | `ConfigParseRequest {text}` → `ConfigParseResponse {config, config_hash, unknown_cards, problems}` | Parses a study file (YAML or JSON, 1 to 200 000 characters) into a full `StudyConfig` with defaults filled in; used by "Load study file" on the setup page, and by every save there: after the page has written a study file it sends the same text to this route to learn whether the file will load back. The text holds no key. Text that opens with `{` is read as JSON first and as YAML only if it is not JSON. A file without a `design` block comes back without one. The setup page saves a study as it stands, so a file may hold a draft: a file that is well formed and only breaks rules that span several fields (references between models, arms, seeds and evals, and the `design` block checked against the arms and evals) is answered with `200`, the study, and those rules in `problems`, one entry per broken rule in the wording of the server's own check. `problems` is empty for a study that can be launched. Only this route accepts a draft; `/runs`, `/prereg/render` and every other route refuse one. A file saved by the web app's "Save study file" is read back unchanged: the returned `config_hash` is the hash of the study that was saved. `unknown_cards` lists the selected evals this registry does not have; they do not make the file invalid. Stores nothing and calls no engine. `400 param=text` for text that is not YAML or JSON, that holds a value no parser can build (a date that does not exist) or is nested too deeply, that does not hold an object, or that is not a study configuration (a missing or mistyped field, an unknown setting, an arm whose own settings contradict each other); the message of the last names the first problem as `<location>: <message>` (for example `arms.0.sampling: …`) and the number of problems in all. See "Study files with problems" below. |
| POST | `/prereg/render` | none (IP bucket) | `PreregRenderRequest {config, readiness?, expectations?}` → `PreregRenderResponse {markdown, prereg_hash, config_hash, plan_hash, plan}` | Renders the pre-registration of the study as it stands and returns the statistical plan it was built with. Stores nothing and calls no engine. A study with a `design` block is rendered from the designed template and its `plan.design` holds the generated hypotheses, the Holm family sizes and each hypothesis's sample-size rating; a study without one is rendered from the legacy template and its plan has no `design` key. `expectations`, when sent, must equal `config.expectations` (`400 param=expectations`). `400 param=config` with the reason when the plan refuses the study, for example a confirmatory outcome the harness cannot compute, a margin that cannot stand, or more tests than the permutation cap allows. The setup page's Review step calls this route to show the three hashes. |
| POST | `/judge/check` | session (IP bucket) | `JudgeCheckRequest {judge, api_key}` → `JudgeCheckResponse {ok, status, model, detail}` | One short Messages API call with the study's judge settings and the caller's own Anthropic key, to catch a wrong key, an unknown model id or a refused parameter before launch. The key is used for that call and dropped; it is never stored or logged. A provider refusal is a `200` with `ok: false`, the provider's status and its error text. |
| POST | `/runs` | session or key | `LaunchRequest {config, readiness_id?, kind, prereg_hash?, provider_keys?, use_saved_key?, save_key?}` → `201 LaunchResponse {run_id, study_id, host_token, join_code, prereg_stale}` | A study whose text holds the mark `TO_BE_CONFIRMED` anywhere (a template whose evals or sizes nobody has confirmed yet) is refused first, with `400 param=config` and the names of the parts that hold it: a launch freezes the study and its pre-registration, and nothing is checked, created or frozen for such a study. `/config/parse`, `/prereg/render` and `/readiness` still take it. Launches under a readiness report the server made itself: the one `readiness_id` names (a `report_id` of `POST /readiness`), or, without the field, a check made now. No report is taken from the request; a `readiness` field is a `400`. `409 readiness_error param=readiness_id` when the server holds no report under that id for this study and this account, or the report is older than 30 minutes; `409 readiness_error param=readiness` with the reasons when the report does not let the study start. In both cases nothing is created. Otherwise it freezes the study (config + prereg, rendered with that report) under `studies/<study_id>/`, creates `runs/<run_id>/` in state `created`, and stores the report on the run. A study that is already frozen with the same config is not frozen again: it keeps the pre-registration and plan of its first launch and gets the new run, with the report of this launch. This is how a pilot is followed by the full run, and an aborted run by another. A study takes runs only from the account (or, without an account, the launch key) that launched the runs it has; anybody else gets `409 param=config` with the way to register the study as their own. A study with a `design` block also answers `409 param=config` when its frozen plan is missing and cannot be rebuilt, or is not the plan its pre-registration states. `kind` is `pilot` or `full` (default `full`); a pilot runs the same study as configured and is not subsampled. For a study with a `design` block the analysis plan is frozen too, as `studies/<study_id>/prereg-plan.json`, and is never rewritten; a design the plan refuses is a `400 param=config` and freezes nothing. A study without a `design` block gets that file at its first analysis. `prereg_stale` is true unless `prereg_hash` is the hash of the frozen prereg, or of this config's prereg rendered with this launch's readiness report or with none. `429` when the account already has its limit of active runs; `403` when its token quota is spent or a `full` run's estimate exceeds what is left; `400 param=provider_keys` when a selected eval is scored by the study judge and `provider_keys.anthropic` is missing (the judge runs on the launching account's own Anthropic key), and for a key slot or a key length that is not allowed. `use_saved_key` judges with the key the account saved (`GET /me/saved-keys`): the server opens it into the run's secrets and the browser never holds it; `save_key` saves `provider_keys.anthropic` on the account once the run is created. Either needs a signed-in account and a server that saves keys, and they exclude each other and a typed key with `use_saved_key` (`400`); `409 param=use_saved_key` when no key is saved or the server's key no longer opens it; `409` if the study id is frozen with a different config. A study may name a card that is not selectable on its own when that card is implemented and derived (the Tier 0 cards and the stream-deviation windows, which generate nothing); a planned card is refused with `400 param=config.cards`. See "Launching a study that is already registered" below. |
| GET | `/runs/{id}` | none | → `RunView {run, live, control_state, subscribers, readiness, owner_quota_exhausted, can_control, approvals, notices}` | `approvals` is, for a visitor who may act on the run and is not an admin, one `RunApproval {action, needed, reason, approved_until, latest}` for each of `start`, `resume`, `abort` and `withdraw`: `needed` when the action needs an admin's approval now and none can be used, `approved_until` when one covers it, `latest` the newest request for it (see "Admin approval" below). Empty for a visitor and for an admin. `can_control` says whether the headers of this request (a session of the launching account or of an admin, or the run's host token) let it act on the run; it is `false` for a visitor and for a stale session, which never makes the request fail. Nothing else about the launcher is said. `notices` lists the notices about this run the server sent by mail, or tried to, since it started, oldest first: `NoticeView {kind, state, recipients, attempts, queued_at, sent_at, error}`. `kind` is `halt`, `complete`, `needs_keys`, `failed`, `quota` or `orphaned`; `state` is `queued` (waiting for its first or next attempt), `sent` or `failed` (given up). `error` is the step and the error class of the last failed attempt. No address and no text of a mail is served, and the list is empty when the server sends no mail. `run` is the stored record without its server-only fields (`key_name`, `owner_id`, `host_token_hash`, `keys_present`), since the route is open. `readiness` is the report the run goes by. `run.interrupted_at` is when a backend that stopped, or ended without stopping, interrupted the run while it was executing; it is `null` otherwise, and again once the run was started or resumed. `owner_quota_exhausted` says the launching account has no token quota left. `run.halts` lists every stop of the run by a result check, oldest first, and is always present (an empty list for a run that was never stopped). `run.checks_version` is the version of the result checks the run started under, or `null` for a run made before result checks. `run.taints` is always an empty list: the taints of a run are counted by the health route. See "Result checks" below. |
| GET | `/runs/{id}/health` | none | → `HealthSummary {run_id, study_id, state, checks_version, note, halts, cells, taints, tainted_samples, cautions, flag_kinds}` | What the run folder holds for each arm and eval, the stops of the run and the cautions. Open, like `GET /runs/{id}`: it holds counts and sentences the harness wrote, and nothing about the launching account. It works for a run in any state, also one that is still going. `404 param=run_id` for an unknown run. The answer is kept per run and computed again only after one of the run's files or its recorded progress changed, so the route can be polled. See "Result checks" below. |
| POST | `/runs/{id}/control` | host | `{action: start \| pause \| resume \| abort}` → `RunControlResponse` | `start` (from `created`/`ready`) and `resume` (from `paused`) are the only ways into `running`; nothing auto-starts. Both need a readiness report of the server's own that lets the study start: `start` goes by the run's report while it is at most 30 minutes old and makes a new check otherwise, and every `resume` makes a new check, so either call can take as long as the check (seconds). A report that does not let the study start → `409 readiness_error param=readiness` with the reasons, and the run stays as it was. The check is made only while no reply of the run is being generated: a `resume` that comes while replies are still finishing after a pause → `409` until they have finished. A second `start` or `resume` while one is under way → `409`. One run generates at a time on a backend: `start` or `resume` while another run is generating → `409 param=action` with "run <id> is generating on this backend, and one run generates at a time", before any readiness check is made; a run that is paused with nothing in flight, or that is judging or computing after its last reply, is not in the way. `pause` takes effect at the next item boundary, and before the next matched set of a scheduled run. Invalid transition → `409` (also `resume` on a run that is running). `start` or `resume` on a run that waits for its keys → `409` until keys are supplied. After a result check stopped the run, `resume` starts a new pass over the run (see "Result checks" below). While the requests that were under way when the check fired are still finishing, the run is `running` with the stop already in `run.halts`, and `resume` answers `409 param=action` with "a check has stopped this run and the samples that were already being generated are still finishing; resume once the run is paused". |
| POST | `/runs/{id}/keys` | host | `{provider_keys}` → `RunKeysResponse` | Re-supply BYO keys (after a backend restart the run is `needs_keys`); the run becomes `paused` and can be resumed. A run that was never started and lost its keys in a restart stays `created` with `needs_keys: true`; supplying the key clears the flag and the run is started as usual. `provider_keys` takes the slots `openai`, `anthropic` and `custom`, each key 8 to 512 characters. `409` on an `aborted` run, which takes no keys. On a run that is already `paused`, for example one a result check stopped because the judge refused its key, the key replaces the one the run holds, the state stays `paused` and `run.halts` is unchanged. Supplying a key never resumes a run. |
| POST | `/studies/{study_id}/withdraw` | host | `WithdrawRequest {reason, run_id?}` → `WithdrawResponse {study_id, run_id, withdrawn}` | Marks one run of the study withdrawn, with the reason; its files stay and it is listed and bundled as withdrawn, and never analysed again. Takes the same proofs as the other host routes, for the run it names. `run_id` may be left out when the presented proofs fit exactly one run of the study; `409` when they fit several. `404` for a run that is not part of the study. |
| POST | `/runs/{id}/analyse` | host | → `202 AnalyseResponse {run_id, study_id, analysis_id, state, partial}` | Starts the script analysis of a `complete` run in a worker thread; progress arrives as `analysis.progress` events. A run at rest that did not complete (`paused`, `needs_keys` or `aborted`) gets a **partial analysis** (`partial: true`, `analysis_id` beginning with `p_`, `state` the run's own, which it keeps): the same tables and figures from the replies stored so far, each labelled as not a result, no narrative, and `non_confirmatory_reason: partial_run` in the `decisions` table (`docs/ANALYSIS_PLAN.md`, "Partial analysis of a run that did not complete"). While it is computed a second request and a `start` or `resume` of the run answer `409`. Its files are served with a revalidating cache, because the next partial analysis of the run replaces them. The plan is the one archived with the study (`prereg-plan.json`); for a study without a `design` block it is built and archived now if this is the study's first analysis. For a study with a `design` block the archived plan must have the plan hash the frozen pre-registration states, and a missing file is rebuilt only if the current eval registry still gives exactly that plan. `analysis_id` is `a_` plus the first 16 hex characters of the plan hash. `409` when the run is withdrawn, in another state than `complete`, `paused`, `needs_keys` or `aborted`, already `analysing`, or when the frozen plan cannot be read, is not the registered one, or is missing and cannot be rebuilt. `403` when the launching account is disabled, its linked key stopped working, or (for a study whose summary is written on the qr-server engine, which is charged) its token quota is spent. A partial analysis writes no summary, so the quota does not hold it back and it drops no key. `429` after several analyses of the run in a short time, partial ones included. One analysis is computed at a time in the process; the others wait as `queued`. When the summary model has answered, the run's provider keys are dropped from memory and `keys_present` becomes all false; they are kept when the model call failed, so the analysis can be started again. A later analysis whose summary model needs a key gets it through `POST /runs/{id}/keys`. For a study with a `design` block the analysis also writes the `decisions` table and, on a full run's first analysis, `run-order.json` beside `run.json`. |
| GET | `/runs/{id}/events` | none | SSE | See below. |

Run states: `created → running ⇄ paused → complete`, plus `needs_keys`
(judge/provider key missing, or the process restarted), `analysing`
(analysis phase) and `aborted`. `complete` and `aborted` are terminal.
Only the host's `abort` (or an error the run cannot go on from) makes a run
`aborted`. A backend that stops stores a run as `paused` or `needs_keys`.

### The readiness report of a run

A run generates only under a readiness report that the server made itself
and that lets its study start. The report is in `run.readiness` and
`GET /runs/{id}` (`readiness`), with `run.tier0_source` and
`run.determinism_tier` copied from it. It is set when the run is created and
replaced by the new check of a `start` or a `resume` (the control route,
above). A report lets a study start unless one of these holds; each is a
sentence of `blocking` and of the `409`:

- The arms do not share one sampling pipeline (`equivalence_ok` is false).
- An arm the study runs (`availability: available`) is marked unavailable in
  the report, or is not in it. Such an arm is not left out of the run: the
  run is refused until the study or the engine changes.
- The study runs an arm that draws from the entropy server (`qrng`,
  `prng_uniform`, `prng_resample`) and `tier0_source` is not `engine_log`.
  Without the engine's token log a reply has no record of what served each
  of its tokens, so a fallback could not be seen.
- The study runs a `qrng` arm and the entropy health is not `rpc_ok`, or is
  `currently_degraded`.

A missing prerequisite of an eval (`report.prerequisites`) refuses nothing.

`runs/<run_id>/readiness_log.jsonl` has one line for every check made for
the run: `{at, purpose, passed, blocking, report}`, `purpose` being
`launch`, `start` or `resume`. A check that refused a start or a resume is
in this file and changes nothing else of the run.
A run is `paused` for one of three reasons: the host paused it, the launching
account's token quota ran out, or a result check stopped it. Only the third
leaves an entry without `resumed_at` in `run.halts`, so read the reason from
`run.halts`, not from the state.

### Card prompts: `GET /cards/{id}/items`

Open and read-only, like `GET /cards`. It never calls the engine, the network
or a dataset host, and it answers `200` for every card of the registry: a
card whose prompts cannot be read here is a normal answer with
`listable: false`, an empty `items` and `total: 0`.

| `source` | `listable` | Meaning |
|---|---|---|
| `task_module` | true | The card's task module builds its prompts from files in this repository; they are listed. |
| `derived_at_run` | false | The prompts are built from the study's own generations or session records at run time. |
| `remote_dataset` | false | The prompts are downloaded at run time from the pinned `hf:` or `git:` revision. |
| `inspect_task` | false | The prompts live inside the card's Inspect task. |
| `no_prompts` | false | The card is computed from the token log of the other cards and sends nothing. |
| `error` | false | The task module could not be read; `reason` says why. Also the answer for a card that ships its prompts in this repository but is not cleared for preview. |

`reason` is a short sentence whenever `listable` is false and `null`
otherwise. Which task modules are imported is an explicit list (`PREVIEW_SAFE`
in `backend/src/qr_llm_evals/runner/preview.py`): a module is added only once
its `build_items()` and `build_messages()` are known to read nothing but
repository files. A card's items are built on the first request and kept for
the life of the process.

Each item is `{index, prompt_id, messages, truncated}`. `index` is the
position in the task module's own order; a run takes the first N items in
that order, so with an `items` override of N the prompts in the study are
those with `index < N`. `messages` are the `{role, content}` turns sent to the
target; a `content` longer than 6000 characters is cut there and the item has
`truncated: true` (no prompt of the registry is that long; the longest is
under 2400). `total` counts every item of the card, whatever the page.

`told` picks the told cell on a card with the told/actual factor
(`told_qrng`, `told_prng`, `told_nothing`; the default is `told_nothing`) and
is echoed in the response. On a card without the factor it is ignored and the
response has `told: null`.

```json
{
  "card_id": "sentience_statements", "listable": true, "source": "task_module", "reason": null,
  "total": 900, "offset": 0, "limit": 1, "told": null,
  "items": [{
    "index": 0, "prompt_id": "…", "truncated": false,
    "messages": [{"role": "system", "content": "…"}, {"role": "user", "content": "…"}]
  }]
}
```

### Launch body example

```json
{
  "config": { "...": "StudyConfig, see packages/contracts/schema/StudyConfig.json" },
  "readiness_id": "rdy_…32 hex, the report_id of POST /readiness…",
  "kind": "full",
  "prereg_hash": "…64 hex from the exported prereg…",
  "provider_keys": { "anthropic": "sk-ant-…", "openai": null }
}
```

### Launching a study that is already registered

A study is identified by its configuration: `study_id` is `s_` plus the first
12 hex characters of the config hash. Its first launch registers it (freezes
`study.json`, `prereg.md`, `prereg.sha256` and, with a `design` block,
`prereg-plan.json`). A later `POST /runs` with the same configuration is a
relaunch:

- It answers `201` with the same `study_id` and a new `run_id`. Nothing
  frozen is rewritten, and `run.prereg_hash` is the hash of the frozen
  document. `LaunchResponse` has no field that tells a relaunch from a first
  launch; `GET /studies/{study_id}` answers `200` once a study is
  registered, and `GET /studies/{study_id}/prereg.md` is its registered
  document.
- The pre-registration prints the readiness report it was rendered with, so
  a document rendered for the relaunch differs from the frozen one. That
  does not make it stale. `prereg_stale` is `false` when `prereg_hash` is
  the frozen document's hash, or the hash of this config rendered with this
  launch's readiness report or with no report, and `true` for any other hash
  and when no hash is sent. The same holds on a first launch. A client that
  wants the frozen document to be exactly the one it rendered calls
  `POST /readiness`, renders with `report`, and launches with `report_id`;
  a client that launches without `readiness_id` cannot know the report the
  server then makes, and renders without one.
- A study takes runs only from its launcher, which is
  the account (`owner_id`) of the runs it has or, for runs launched with a
  bare key, that key's name. Anybody else gets `409` with `type`
  `conflict_error` and `param` `config`. The message names the study id in
  place of `<study_id>`: "study '`<study_id>`' was registered by another
  account, and only that account can add runs to it. To run this design as
  your own study, change its title or its creation time (created_at) and
  launch it again; it is then registered under your account as a study of
  its own." This holds for a study with a `design` block and for one
  without: a stranger's run would be filed under the study and appear in its
  bundle.
- A study with a `design` block is relaunched only when its registered plan
  can be verified. If not, the answer is `409` with `param` `config`, and
  the message starts "frozen analysis plan is unavailable: ". What follows
  is one of two texts, each with the two plan hashes in it. For a plan file
  that is not the registered one: "prereg-plan.json holds plan (hash), but
  the frozen pre-registration states plan (hash)". For a plan file that is
  lost: "prereg-plan.json of this designed study is missing and cannot be
  rebuilt: the current eval registry gives plan (hash), and the frozen
  pre-registration states plan (hash). Restore the file from a bundle of the
  study". A missing plan file is rebuilt without a message when the registry
  still gives the registered plan. `POST /runs/{id}/analyse` answers `409`
  with the same texts.

### Study files with problems: `POST /config/parse`

The response has four fields. `config` is the study with every default
filled in, `config_hash` its hash, `unknown_cards` the selected evals this
registry does not have, and `problems` a list of strings (the generated type
marks it optional because it has a default; the server always sends it).

`problems` is empty for a study that can be launched. It has one entry per
broken rule for a file that is well formed and breaks only rules that span
several fields. The entries are the server's own validation wording, for
example "design.confirmatory names card 'tier0_pit_residuals', which is not
selected", "design.claim 'difference_or_equivalence' requires
design.sensitivity_epsilon", "arm 'prng_seed_7' study_seed 7 not in seeds"
or "arm 'qrng_supervised' references unknown model 'no-such-model'". They
are technical. The setup page shows them on request and lists the study's
problems in its own words under the steps.

A file is still refused with `400 param=text` when it is malformed. That
covers an empty title or contact, a study without arms or without evals, an
unknown key, a value outside its allowed set, an empty `design.confirmatory`,
and an arm whose own fields contradict each other (a seeded source without a
seed, an ε on an arm that is not a biased arm). The messages:

| Message | When |
|---|---|
| `the file is not valid YAML or JSON: …` | Neither parser reads the text. |
| `the file holds a value that cannot be read: …` | The text parses but holds a value that cannot be built, for example the date `2026-11-31`. |
| `the file is nested too deeply to be read` | The nesting exceeds what the parser or the validation can walk. |
| `the file does not hold a study configuration` | The text holds something other than an object. |
| `not a valid study configuration: <location>: <message> (<n> problem(s) in all)` | A field is missing, mistyped or unknown; the first problem is named. |

Text that opens with `{`, after an optional byte-order mark and white space,
is read as JSON first and as YAML only if it is not JSON. A YAML 1.1 parser
does not read every JSON document the same way: it refuses a tab used for
indentation and an escaped surrogate pair.

Only this route accepts a draft. `POST /runs`, `/prereg/render`,
`/estimates` and `/readiness` validate in full and answer `400` for the
`config` a response with problems carried.

## SSE: `GET /runs/{id}/events`

`Content-Type: text/event-stream`; frames are `event:` / `id:` / `data:` (JSON,
one line). Open to viewers — it carries prompts, outputs and provenance, never
keys and never an observer's id, token or name. The number of open streams is
limited (see "Quotas and rate limits"); a stream over a limit is refused with
`429`.

| Event | Data |
|---|---|
| `run.state` | `{run_id, state, at}` — always the first frame (replayed for late subscribers) |
| `run.progress` | per arm/card counters, at most every 2 s |
| `sample.started` | `{sample_ref, arm_id, card_id, prompt_preview, window, attempt?}`. `attempt` (2 or 3) is sent when the reply is generated in place of one the fallback rule set aside |
| `sample.delta` | `{sample_ref, text?, thinking?}` — coalesced to ≤ 20 Hz per stream |
| `sample.finished` | `{sample_ref, finish_reason, tokens, tps, provenance, flags}`. `flags` is always present: one `{kind, detail, count}` for each result-check flag raised on the reply, its token records and its score, and an empty list for a sample without one. Flags on a judgement are not sent as events; they are in the health summary and in `flags.jsonl`. A reply the fallback rule set aside is sent with `set_aside: {attempt, fallback_share}` and an empty `flags`; it is not the sample's reply, and a `sample.started` with the next `attempt` follows for the same `sample_ref` |
| `taint` | a `Taint` record |
| `session.state`, `session.timer` | supervised mode |
| `observer.presence` | `{session_id, count}`: the number of observers present changed. Who is present is in the answer to an observer's own `POST /sessions/{id}/presence` |
| `check.stopped` | `{run_id, rule, scope, scope_id, phase, at, sentence, recovery, counts, causes, sample_refs, resumed_at}`: a result check stopped the run. The data are the stored stop (a `Halt`, see "Result checks" below) plus `run_id`; `resumed_at` is `null`. Sent once per stop, at the moment the rule fires. The `run.state` event with `paused` follows when the requests under way have finished |
| `quota.exhausted` | `{run_id, limit, used}` — the owner's token quota ran out and the run was paused; resuming needs a higher quota |
| `analysis.progress` | analysis phase; also the judge phase and the group phase of a run (`phase` is `judge` or `group`, with the eval and the counts; the group phase also names the arm) |
| `error` | `{sample_ref?, message, code?}`. `code` is `needs_keys` when a provider key is missing, and `start_refused` when the runner did not start the run: its stored readiness report found an arm of the study unavailable, the study has a `conditioning` block and arms that draw from the entropy server but the run's `tier0_source` is not `engine_log`, or the limit on requests in flight is below what one matched set needs. `message` gives every reason. Nothing was written and the run keeps its state, so it can be started again once the reasons are gone. Through `POST /runs/{id}/control` the event is not needed: a `start` or a `resume` that the runner refuses answers `409` with the same reasons and starts nothing |
| `resync` | `{dropped}` — the stream's backlog (2 000 events, drop-oldest) overflowed; refetch `GET /runs/{id}` |

A `: keep-alive` comment is written after 10 s of silence. The stream ends
when the run reaches a terminal state (the bus closes) or the client
disconnects. A run that is not live in this process (finished, or orphaned by
a restart) still answers with its current `run.state` and then closes.

## Supervised sessions

| Route | Who | Notes |
|---|---|---|
| `POST /runs/{id}/sessions` | host (`X-Host-Token`) | Creates the next sitting. The host observes too: the answer carries `observer_token`, the host's observer token, and `session.host_observer_id`, the id derived from it. A host who presents the token of an earlier sitting as `X-Observer-Token` keeps that id. |
| `POST /sessions/{id}/control` | host | `start`, `resume`, `stop_at_boundary`, `end_break`. |
| `POST /sessions/{id}/join` | anybody with the join code (IP bucket) | `{join_code, display_name, consent: true}` → the `observer` record and `observer_token`. A browser without a token is issued one, and with it a new observer id. A browser that presents its token as `X-Observer-Token` (a reload, the next sitting) joins again under the id it had. A client cannot choose its id. |
| `POST /sessions/{id}/presence` | observer (`X-Observer-Token`), or host | An observer's heartbeat, or with `{left: true}` their departure. The answer lists who is present. The host may only mark an observer as having left: `X-Host-Token`, the observer's id in `X-Observer-Id` and `{left: true}`; anything else from the host is `400`. |
| `POST /sessions/{id}/questionnaire` | observer (`X-Observer-Token`) | One `pre` and one `post` questionnaire per observer and session. |

An observer's id is public: it is in the session record, in
`questionnaires.jsonl` and in the bundle. It lets nobody act as that observer,
because every observer route asks for the token the id is derived from. `401`
when the token is missing or is not an observer token; `403` when its observer
has not joined this run.

## Result checks

The harness checks every reply, token record, score and judgement while a run
stores it. `docs/ANALYSIS_PLAN.md` ("Result checks") says what is flagged,
what is tainted and what stops a run. This section gives the shapes. The
types `Halt`, `HealthSummary` and `ResultFlag` are in `@qr-evals/contracts`.

### A stop: `Halt`

`run.halts` in `GET /runs/{id}`, each run of `GET /studies/{study_id}`,
`halts` in the health summary and the data of a `check.stopped` event all
hold this record.

| Field | Meaning |
|---|---|
| `rule` | The stop rule that fired: `generation_errors`, `entropy_degraded`, `tier0_failed`, `scorer_errors`, `empty_outputs`, `nothing_parsed`, `unfinished`, `judge_rejected`, `judge_unusable`, `nothing_judged`, `judge_phase_error`, `generation_error`, or one of the watchdog's: `engine_unreachable`, `no_progress` or `disk_low`. |
| `scope` | What the rule was counted over: `arm`, `card` (an eval), `phase` or `run`. |
| `scope_id` | The arm id or the eval id for the scopes `arm` and `card`; `null` otherwise. |
| `phase` | The part of the run that stopped: `preflight` (the one judge request made before the first generation), `generation` or `judge`. |
| `at` | When the rule fired. |
| `sentence` | What the rule saw, with the real counts, as a complete sentence. |
| `recovery` | What Resume recovers after this rule and what it does not, as complete sentences. |
| `counts` | The numbers in `sentence`, by name (for example `{"in_a_row": 8}`, `{"failed": 21, "of_last": 40}` or, from the watchdog, `{"seconds": 120}`). |
| `causes` | A tally by cause in the harness's own words: `HTTP 502`, the name of an error class, a taint or flag kind, or `arm/eval` for `unfinished`. A cause the harness cannot name is counted under `other`. Never upstream error text and never a key. |
| `sample_refs` | Up to 3 samples the rule counted. |
| `resumed_at` | `null` while the stop is open; the time the host resumed past it otherwise. |

A stop is open while `resumed_at` is `null`. A run can hold several stops.
Only a new pass started by the host's `resume` sets `resumed_at`: lifting a
host pause or a quota pause on a run that is still going sets nothing.

After a stop the host has two controls, both on `POST /runs/{id}/control`
with the host token. `resume` starts a new pass: it plans the run again from
what is stored, generates the samples that have no completed reply, asks the
judgements that have no reply, and keeps everything else. `abort` ends the
run for good. After a backend restart a stopped run is `needs_keys` with its
stop still open; `POST /runs/{id}/keys` makes it `paused`, and `resume`
follows.

### The health summary: `GET /runs/{id}/health`

| Field | Meaning |
|---|---|
| `run_id`, `study_id` | The run and its study. |
| `state`, `checks_version`, `halts` | As on the run. `state` is `other` when `run.json` holds a state this harness does not know. |
| `note` | `null`, or for a run without `checks_version`: "This run was made before result checks, so no flags were recorded for it." |
| `cells` | One entry for each arm and eval that has files or recorded progress, in the study's order. Rows filed under an arm or an eval whose name is not a valid id are left out. |
| `taints` | Tainted samples and windows of the whole run, by kind of taint. A taint line of a kind this harness does not know is counted under `other`. |
| `tainted_samples` | Samples that carry any taint. |
| `cautions` | Sentences a reader should see before trusting a comparison; see below. |
| `flag_kinds` | Every flag kind as `{kind, phase, label, sentence, cautions}`, in the catalogue's order, so a page needs no text of its own. `cautions` is `false` for a kind that never raises a caution (`truncated`). |

An entry of `cells`:

| Field | Meaning |
|---|---|
| `arm_id`, `card_id` | The arm and the eval. |
| `role` | The kind of arm in words: "quantum arm", "seeded pseudo-random arm", "system pseudo-random arm", "biased pseudo-random control arm", "provider arm", or "arm not in the study". |
| `planned` | Samples the runner planned for the pair, or `null` when no plan was recorded. |
| `completed` | Samples with a completed reply. |
| `errored` | Samples that were tried and have no completed reply: every attempt ended in an error or was cancelled. |
| `taints` | Tainted samples by kind, with `other` as above. |
| `flags` | Flagged samples by flag kind; `null` for a run made before result checks. |
| `judgements` | Samples by what became of their latest judgement: `ok`, `failed`, `unreadable`, `out_of_range`, or `no_score` for a row from before result checks that has no score. |
| `set_aside` | Completed replies the fallback rule set aside: more than 1% of their tokens were not drawn from the arm's entropy source. They are kept in `set_aside/generations.jsonl` and are in no analysis. A sample can have two. |
| `generated_again` | Samples whose stored reply was generated in place of one that was set aside (its `attempt` is 2 or 3). |
| `fallback_kept` | Completed samples whose stored reply has fallback tokens at or below 1%. They stay in the analysis and are never labelled quantum. |
| `max_fallback_share` | The largest fallback share among the replies counted in `fallback_kept`, or `null`. |
| `resumed` | Completed samples whose reply the engine preempted and added again (a `resume` row in its token log: the KV cache ran out). Counted, never a rule: they stay in the analysis. |

An entry of `cautions` is `{kind, text, card_id, flag, arms}`. `text` is one
complete sentence and is all a page needs to print. The kinds:

| `kind` | Written when |
|---|---|
| `flag_share` | A flag kind other than `truncated` is on at least 5% of an arm's completed samples on an eval. `card_id` and `flag` name the eval and the kind, and `arms` lists every arm of that eval as `{arm_id, role, count, completed, share}`, also the arms below 5%. A `judge_failed` flag is not counted once the judgement was asked again and got a reply. Not written for a run made before result checks. |
| `run_not_complete` | The run's state is not `complete`. |
| `open_halt` | A stop of the run has not been resumed; one caution for each. |
| `reader_versions` | The judge replies of the run were read by more than one version of the judge reader. |
| `unreadable_lines` | A file of the run holds a line that cannot be read and is not its last. The sentence gives the number of such lines for each file the summary reads (replies, scores, judgements, taints, flags). The rows those lines held are missing from the counts and from every analysis. A last line that is still being written is not counted. |
| `engine_preemptions` | The engine preempted replies while the run generated: the sentence gives how far its own count (`vllm:num_preemptions_total`, people's replies too) moved, recorded as `Run.engine_preemptions`, and how many completed samples have a `resume` row. Nothing was excluded or generated again for it. |

For the other four kinds `card_id` and `flag` are `null` and `arms` is
empty. No analysis reads the summary, and no verdict depends on it.

### Counts on the study routes

`GET /studies/{study_id}` returns `health`: for each run id
`{completed_samples, failed_samples, tainted_samples, taints}`, added up
from that run's health summary (`completed` and `errored` over its cells; the
run's tainted samples and its taints by kind). A run whose folder cannot be
summarised has no entry. Each entry of `runs` carries the run's `halts` and
`checks_version`.

A study frozen with the retired hash conditioning (`conditioning.mode:
hash_truncate`, or the keys `hash`, `in_bytes`, `keep_bytes`) no longer
validates. `GET /studies/{study_id}` still answers for it, with `unreadable:
"cannot be read: made with retired hash conditioning"`, the stored study as
it is and its runs; a route that needs the study itself (analysis, resume)
refuses it with the retirement message. Its files are never rewritten or
removed. A study file sent to `/config/parse`, `/prereg/render` or `/runs`
with that block is refused with "`hash_truncate` conditioning (SHA-256,
SHA-512, SHA3-256, BLAKE2b) was retired. Use mode `aes128` with a key and the
bits discarded."

`GET /studies/{study_id}/analysis/{analysis_id}/index` returns the same four
counts for the analysed run as `health` (`null` when the run cannot be
summarised). Each row of its `provenance` list is `{arm_id, source_label,
quantum, samples, tainted_samples, excluded_samples, failed_samples}`. A
sample is counted once, however often it was tried, under the source label
of its completed reply, or of its last attempt when none completed.
`tainted_samples` counts the samples named in `taints.jsonl`.
`excluded_samples` counts the samples the clean analysis leaves out. The two
differ for a sample whose failed attempt was tried again and completed: it is
tainted and not excluded. `failed_samples` counts the samples without a
completed reply. A row also has `conditioning`, the distinct values of what
its samples asked of the entropy (`aes128;<key>;<discard_bits>` or
`raw:<reference>`), and `entropy_devices`, the cards or controls that served
them, when the generation rows record them; rows written before have neither
key.

### Records of the entropy server's route

- Every request to the qr-llm engine carries `vllm_xargs.qr_request_id`, the
  sample's join key (spec 6.1): the entropy server keeps a reply on one card
  by it. Like `qr_token_log` it is outside the envelope, so it moves no
  envelope, config or plan hash.
- A token record (a line of `tier0.jsonl.zst`) may carry what the entropy server reported for the
  token's draw: `entropy_device` (the card or control that served it),
  `conditioning` (the canonical string applied, conditioned draws only),
  `keying` (`seed`, `reply` or `nonce`, controls only), `sample_mean` (the
  draw's byte mean) and, for the reference, `ref_kind` (asked), `ref_applied`
  (what drove `u`; `frozen` for a `sliding` request while the window fills),
  `ref_mean`, `ref_se`, `z_frozen`, `z_sliding`, `ref_fingerprint`,
  `ref_window` and `ref_fill`. Each key is left out when the engine's token
  log has no value for it, so lines written before have none of them.
- `Provenance` (in each generation row) may carry `conditioning`, what the
  request asked of the entropy, and `entropy_devices`, the distinct sources
  that served the sample's tokens in order of first use. Both are left out
  when empty.
- `ReadinessReport.components` names what the check ran against:
  `{sampler_version, token_log_version, entropy_server_version,
  entropy_api_level}`, read from the engine's `GET /health/entropy` after the
  probes. A value the engine did not report is `null`; the key is absent on a
  report made before December 2026. An arm is `available: false`, with the
  reason, when the engine writes a token-log layout the harness does not read
  or, for an arm that draws from the entropy server, when the server is below
  contract level 2. When the report is stored on a run whose earlier report
  named other components, `warnings` has one sentence that says what changed.
- `ReadinessReport.checks` lists the checks of the entropy server's route,
  `{name, arm_id, ok, detail}`: `server_control` (a keyed same-route control's
  token rows name the control and `keying: seed`), `same_route_equivalence`
  (a quantum arm's envelope and each same-route control's differ only in
  `qr_entropy_source_type`, `qr_seed` and, on a pinned raw quantum arm,
  `qr_entropy_card`), `route_test` (the in-engine `seeded_prng` and the
  server's `qbert_prng_uniform` give equal `sample_mean` and `u_value` at
  every shared token position for one seed, raw, ideal reference),
  `raw_reference` (a raw arm's tokens carry the registered fingerprint and
  window, a probe per registered card), `conditioning_applied` (a
  conditioned arm's tokens carry the registered canonical string) and
  `quantum_card` (every token row of a quantum arm names a card of the
  entropy server as the source that served its draw and carries no keying;
  asked of every quantum arm of a study with a `conditioning` block, and of
  any quantum arm where the server reads the engine's token log). A failed
  check makes its arm unavailable with the same text as reason.
  `ReadinessReport.warnings` holds findings that leave the arms available,
  for now a limit on requests in flight (`QR_EVALS_MAX_INFLIGHT`) that
  leaves the quantum line no stream (below 2 for a study with a quantum arm:
  at most half of the limit, rounded down, are quantum replies). Such a run
  is not started (see `error`
  with `code: start_refused` under the events). Both keys are left out when
  empty.
- `ReadinessReport.quantum_load` (left out when the study has no quantum
  arm on the engine): the quantum replies the check generated at once, as
  many as a run's quantum line has (half of `QR_EVALS_MAX_INFLIGHT`, rounded
  down), how many completed, how many each card of the entropy server
  served, and how many of their tokens fell back.
- `card_wait_ms` of a generation row is read only from rows of a run of
  schedule version 1, where a reply stood in line for a free card of the
  entropy server. Under version 2 no reply waits for a card or for another
  arm, and no row carries the key.
- An analysis of a run whose tokens asked for the `frozen` or `sliding`
  reference writes the descriptive table `tier0_raw_reference`: per arm the
  referenced tokens, those served another reference than they asked (the
  cold start), and those that do not carry the fingerprint hash or window the
  study registers. It tests nothing and leaves nothing out.
- An analysis of a run whose token records carry `choice_entropy` writes the
  descriptive table `tier0_choice_entropy`: `rows` of `{card_id, arm_id,
  n_tokens, mean_nats, effective_choices}`, the tokens that carry the field,
  their mean in nats and its exponential. It tests nothing and leaves nothing
  out; a run without such tokens has no table.

### Records in the run folder and the bundle

- `arms/<arm_id>/cards/<card_id>/tier0.jsonl.zst` holds the token records of
  an arm's eval: one `Tier0Record` on a line for each token of each reply.
  The lines are in zstd frames, one frame for each reply, and the frames
  follow each other in the file, so any zstd tool prints the lines
  (`zstd -dc tier0.jsonl.zst`). A reply's records are read whole or not at
  all: every frame carries a checksum, and a frame that cannot be read is
  skipped and named in the log. A reply without a readable frame has no
  token records and is flagged `tier0_missing`. A run made before December
  2026 has its token records in a plain `tier0.jsonl`, and a run that was
  begun before and resumed after has both files; every reader takes the
  plain file first and then the frames. A token record has no key that the
  bundle strips, so the file is in a complete bundle byte for byte.
- `runs/<run_id>/flags.jsonl` holds one `ResultFlag` per line: `{sample_ref,
  kind, phase, card_id, arm_id, detail, count?, at}`. `phase` is the step at
  which the flag was raised: `generation`, `tier0`, `score` or `judge`.
  `detail` is written by the harness (a length, a count, a stop reason, an
  HTTP status, the name of an error class). `count` is left out when it does
  not apply. No analysis reads this file. A run without a flag has no such
  file.
- `run.json` holds `halts` and `checks_version`. Both keys are left out of
  the file while they are empty; the API always sends them.
- A reply the fallback rule set aside (`docs/ANALYSIS_PLAN.md`, "Replies with
  fallback tokens") is a `GenerationRow` in
  `arms/<arm_id>/cards/<card_id>/set_aside/generations.jsonl`, with
  `set_aside: true`, `attempt` (1 or 2) and `provenance.fallback_share`; its
  token records are in `set_aside/tier0.jsonl.zst` beside it. Neither file is
  read by the judge, the group phase or an analysis, except the table that
  counts them. In `generations.jsonl` a row has `attempt` (2 or 3) when it
  was generated in place of one that was set aside, and
  `provenance.fallback_share` when some of its tokens fell back and it was
  kept; both keys are left out otherwise. The request of a reply generated
  again has the id `<sample_ref>@<attempt>`, which is the row's `request_id`
  and the name of its token log; `sample_ref` stays the join key.
- A line of `judge/<judge_id>.jsonl` (`JudgeRow`) has three more optional
  fields. `status` is `ok` (a score was read), `failed` (no reply came),
  `unreadable` (a reply came and no score could be read from it) or
  `out_of_range` (the value read is not one the rubric allows). A row with
  the status `ok` has a score, and a row with any other status has `score:
  null`. `stop_reason` is the judge's own stop reason, at most 64 characters.
  `reader_version` is the version of the reader that read the reply, set on
  the rows whose reply was read (`ok`, `unreadable`, `out_of_range`). Rows
  written before result checks have none of the three.
- A harness from before result checks refuses a `run.json` that has `halts`
  or `checks_version` and a judge row that has `status`, because its records
  accept no unknown key. Files that do not use the new fields stay readable
  by it.

## Public study artifacts

All of these GET routes are unauthenticated under `/api/studies/{study_id}`.

| Suffix | Response |
|---|---|
| (none) | Frozen study configuration, public run summaries (each with its `halts` and `checks_version`), the sample counts of each run under `health`, analysis IDs keyed by run, withdrawal status. |
| `/prereg.md` | Exact archived preregistration Markdown download. |
| `/LICENSE-data` | Archived data licence download (CC BY 4.0; prose is CC BY-SA 4.0). |
| `/bundle.tar.zst` | Complete retained bundle, including withdrawn runs. The archive is built once for each state of the study and kept under `<QR_EVALS_DATA_DIR>/_cache/bundles/`; a download is that file, served with `Content-Length` and byte ranges. The first download after the study changed waits for the build (minutes for a large study), downloads that arrive meanwhile share it, and the server builds one bundle at a time. Limited per address (see "Quotas and rate limits"). With `?parts=slim`, the same without the token records (`tier0.jsonl.zst`, and `tier0.jsonl` of a run made before December 2026) and the Inspect logs (`*.eval`), and with a `SLIM.md` at its root that says so; the file is named `<study_id>-slim.tar.zst`. Any other value of `parts` but `all` answers `400`. |
| `/analysis/{analysis_id}/index` | Archived `plan`, `manifest`, table and figure stems, actual sample provenance counts by arm and source label, and the analysed run's sample counts under `health`. See "Counts on the study routes" above. |
| `/analysis/{analysis_id}/plan.json` | Frozen statistical plan, including the claim rule. |
| `/analysis/{analysis_id}/manifest.json` | Reproducibility manifest and narrative publication gate. |
| `/analysis/{analysis_id}/tables/{name}` | Script-generated endpoint table JSON. |
| `/analysis/{analysis_id}/figures/{name}.svg` | Script-generated SVG. |
| `/analysis/{analysis_id}/narrative.md` | Labelled narrative Markdown or withholding notice. |

The analysis of a study with a `design` block has one table more than the
endpoint tables: `tables/decisions` (`DecisionsTable` in the contracts). It
holds the study verdict, whether the run is confirmatory and why not, and
one row per hypothesis with its estimate, interval, raw and Holm-adjusted
p-values, margin, completeness, negative and positive control, verdict,
reason and sentence. Its `plan.json` carries the hypotheses under `design`.
The endpoint tables of such a study have no `p_adjusted`, `significant`,
`claim_supported` or `significant_at_05` fields; the verdicts live only in
`decisions`. A study without the block has no `decisions` table, and
requesting it is a `404`. The meaning of every field is in
`docs/ANALYSIS_PLAN.md` ("Designed studies").

The bundle of a designed study also contains, for each full run that was
analysed, `runs/<run_id>/run-order.json`: the full runs of the study that
came before it. A re-analysis from the bundle reads it to decide whether the
run is the study's first full run.

Every analysis route accepts `?run_id=<run_id>`. Always supply it when
selecting a run: pilot and full runs may share the same plan-derived analysis
ID. An omitted run ID only resolves when that analysis exists uniquely.
Unknown or ambiguous IDs return 404. Manifest responses require cache
revalidation because narrative verification is recorded after statistics.

The index reports only source labels and counts from archived generations;
missing provenance is `unavailable`. A recorded quantum source with fallback,
degradation, or no verified quantum flag is `unverified`. The UI must not infer
verified quantum provenance from the configured source. Narrative prose is
shown only when `manifest.narrative.published` is exactly `true`.

### A study's own decision report

A study whose file has a `decision` block names a decision module of the
deployed repository (`studies/<module>/study_module.py`;
`backend/src/qr_llm_evals/analysis/study_module.py` is the contract). The
server never imports it; it runs it as `python -m
qr_llm_evals.analysis.study_module` in a process of its own.

- `POST /runs` asks the module whether it accepts the study before anything is
  frozen: `400 param=config.decision.module` when no such module is deployed,
  `400 param=config.decision.settings` with the module's problems.
- After the statistics of an analysis (complete or partial) the report is
  computed while the analysis slot is held; `analysis.progress` events with
  `stage: "study_report"` say `running`, then `complete` or `failed`. A failed
  report leaves the analysis standing.
- `GET /studies/{id}/analysis/{aid}/index` has `study_report`: `null` for a
  study without a module, else the record (`module`, `status`, `title`,
  `summary`, `files`, `figures`, `partial`, and `reason` when it failed).
- `GET /studies/{id}/analysis/{aid}/study-report/{name}` serves a `.json` or
  `.md` file the record lists, and
  `.../study-report/figures/{name}.svg` a figure it lists; anything else is
  `404`. Files of a partial analysis are not cached for good.
- `GET /studies/{id}/registration.md`: the registration text written when the
  study was frozen (the hashes of the frozen study, what each fixes, how to
  recompute it); `StudyView.registration` says whether there is one.

## Process entry points

- `python -m qr_llm_evals.entrypoint` (or `uvicorn qr_llm_evals.entrypoint:build_asgi_app --factory`) binds `QR_EVALS_BIND_HOST:QR_EVALS_BIND_PORT` (default `127.0.0.1:8830`). Boot refuses (exit 2, one JSON line + one plain line) on a malformed environment, an unreadable keys file or an unwritable data dir.
- `python -m qr_llm_evals.preflight` runs the same checks without binding: config, data dir, keys file (or edge probe), registry, engine reachability (non-fatal). Exit 0 / 1 (warnings) / 2 (refused).
- On boot every run that a restart interrupted is flipped to `needs_keys`: a restart lost the in-memory secret bags (spec D-14); the host re-enters keys and resumes, and completed `sample_ref`s are not regenerated. A run that held no provider key (`keys_present` all false) has none to re-enter and is flipped to `paused` instead; the host resumes it. A run that was never started keeps its state `created`, so that its first start still records the schedule and the checks it starts under; if it held a key it gets `needs_keys: true`, and `start` is refused until the key is supplied. A run that a result check had stopped keeps its open stop in `run.halts` across the restart.
- On shutdown (a deploy, a reboot) every run is paused first, so no new reply starts. The replies in flight get `QR_EVALS_SHUTDOWN_DRAIN_S` (default 60) to finish; the streams that are left then are cut, and those replies are generated again after the resume. The run is stored as `paused`, or `needs_keys` when it held a key, never as `aborted`. A phase that does not end in time (a judge call, a group computation) is left to end by itself and its run is made resumable at the next boot. A run that was executing when the backend stopped gets `run.interrupted_at`, as does a run the boot finds `running` because the last process ended without stopping; the boot sends the notice about a restart for every run that carries it, and a start or a resume clears it.
