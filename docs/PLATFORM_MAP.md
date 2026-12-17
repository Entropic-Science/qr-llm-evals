# Platform map: qr-llm-evals and the stack under it

How the platform works, for developers and operators. Updated 17 December 2026 at `e6a1ce8`.

The harness side (`qr-llm-evals`) was checked against the code at that commit. The sibling repositories
(qr-sampler, Qbert0G, qr-llm-api, qr-llm-owui) were read at the commits below and **not re-read since**; section
16 lists what this map does not verify.

| Repo | Commit read |
|---|---|
| qr-llm-evals | `e6a1ce8` (this repository) |
| qr-sampler | `fffb182` |
| Qbert0G | `632d8ab` (package 1.1.0) |
| qr-llm-api | `74aa2e6` |
| qr-llm-owui | `63015fd` |

`AGENTS.md` holds the rules for changing the code, `docs/DESIGN.md` the binding design, `docs/SETUP_GUIDE.md`
the operator's steps, `docs/API.md` every route and `infra/ENV_REFERENCE.md` every setting. This file says how
the parts fit together. Paths are relative to the repository root; the backend's modules are under
`backend/src/qr_llm_evals/` and are written without that prefix in sections 2 to 8.

Contents: 0 changes since 14 December · 1 the stack in one picture · 2 the path of a study · 3 one token's
draw · 4 the life of a run · 5 what a run stores · 6 sharing the engine with people · 7 the backend's layers ·
8 module index · 9 the web app, page by page · 10 contracts between the repos · 11 every setting and where it is
set · 12 where each invariant is enforced · 13 operations · 14 still open · 15 audit · 16 what this map does
not verify.

---

## 0. Changes since 14 December

| Topic | Before | Now |
|---|---|---|
| Study paths | a study without a `conditioning` block was a second, pinned legacy path (10,000-byte draw, byte deviation 255/sqrt(12), a top-p guard on `creative`, a second pre-registration template) | **one path**: every study has a conditioning block (AES-128, 88 bits, 25,600 bytes by default); one template, `docs/prereg-template.md.j2`; a study without a `design` block registers no hypothesis and reports every endpoint as an estimate with its interval |
| Compatibility key | not recorded | `Run.compat` (`cards/compat.py`), written when a run starts; `GET /runs/{id}/compat?with=` |
| Result checks | `CHECKS_VERSION` 6, one module `cards/result_checks.py` | `CHECKS_VERSION` **10**, the package `cards/result_checks/` (`catalogue.py`, `detectors.py`, `breaker.py`); new stop rule `generation_error`; `no_progress` discounts queue time |
| Decision matrix | version 2 (a check of replicate arms gated the verdict) | version **3**: the check is reported and decides nothing; a plan frozen under version 2 keeps it |
| Defaults | 3 streams, priority 0 in code | `DEFAULT_MAX_INFLIGHT = 12`, `DEFAULT_PRIORITY = 100` in `config.py`; the runner has no defaults of its own |
| Freeze support | in the harness | removed (`client/idle.py` keeps the queue rule only; no `freeze_report`); `GenerationRow.freezes` and `card_wait_ms` stay readable and are not written; the run state `ready` is gone |
| Request id | `<sample_ref>[@n]` | `<run_id>:<sample_ref>[@n]`; a token log written for another request is refused |
| Pause | stored as soon as asked | stored as `paused` only when no reply is in flight; refused once generation has ended |
| One generating run | per backend | across the main service and a pilot instance (`QR_EVALS_GENERATION_LOCK`) |
| Accounts | | `POST /me/password`, `POST /admin/users/{id}/password`; launches and readiness checks rate-limited per account; disabling an account pauses its run |
| Evals | | every eval has one category (`cards/eval_groups.py`); `novelty_bench` reads its dataset from the asset store |
| Modules | one 2,300-line orchestrator and one result-check module | `runner/reply.py`, `lines.py`, `check_feed.py`, `inspect_dispatch.py`, `headless.py` hold methods of the orchestrator; `cards/result_checks/` is a package |
| Judge default | defined twice | `DEFAULT_JUDGE_MODEL` once, in `config.py` |

---

## 1. The stack in one picture

One box (`qr-server`, `ssh qr`) holds everything but the web app's static files. Five repositories, one
engine, two QRNG cards.

```mermaid
flowchart TB
  subgraph cf [Cloudflare]
    SPA["Web app, static assets<br/>evals.entropic.science<br/>built from branch release"]
    T1["Tunnel qr-llm-api-edge<br/>api.entropic.science to 8820<br/>evals-api.entropic.science to 8830"]
    T2["Tunnel of the chat<br/>chat.entropic.science to 8810"]
  end

  subgraph op [Operator's machine]
    PW["scripts/pilot-web.sh<br/>local web app on 5173<br/>SSH forward 8831"]
  end

  subgraph box [qr-server]
    subgraph evals [repo qr-llm-evals]
      H["Harness backend, FastAPI<br/>qr-llm-evals.service, 127.0.0.1:8830"]
      HP["Pilot backend, same code from one release folder<br/>qr-llm-evals-pilot@RELEASE.service, 127.0.0.1:8831<br/>started by hand"]
      D[("/var/lib/qr-llm-evals<br/>studies, runs, accounts.sqlite with approvals, index.sqlite")]
      DP[("/var/lib/qr-llm-evals-pilot/data")]
      DM["Decision module child process<br/>python -m qr_llm_evals.analysis.study_module"]
      W["Box watchdog, timer every 2 min<br/>qr-llm-evals-watch"]
      B["Nightly backup, 03:30<br/>qr-llm-evals-backup"]
      SB["Sandbox socket<br/>livecodebench scoring"]
      GL["Generation lock file<br/>one generating run on the box"]
    end
    subgraph api [repo qr-llm-api]
      A["Public API edge<br/>qr-llm-api.service, 127.0.0.1:8820"]
      K[("/etc/qr-llm-api/api-keys.json<br/>SHA-256 digests of qrk_ keys")]
    end
    subgraph owui [repo qr-llm-owui]
      C["Chat, Open WebUI<br/>qr-llm-owui.service, 127.0.0.1:8810"]
    end
    subgraph sampler [repo qr-sampler]
      V["vLLM with the qr-sampler plugin<br/>qr-sampler-vllm.service, 127.0.0.1:8000<br/>priority queue"]
      TL[("/var/lib/qr-sampler/token-log<br/>one JSONL per request")]
    end
    subgraph qb [repo Qbert0G]
      Q["Entropy server, gRPC<br/>qbert0g.service, unix socket"]
      P[("/var/lib/qbert0g/provenance.jsonl<br/>one line per draw")]
      DF0["Dragonfly card 0"]
      DF1["Dragonfly card 1"]
    end
  end

  EXT["Anthropic Messages API<br/>the judge, on the user's own key"]
  SMTP["Resend SMTP relay"]

  SPA -->|"HTTPS, SSE"| T1
  T1 --> H
  T1 --> A
  T2 --> C
  PW -->|"ssh -L 8831"| HP
  H -->|"chat completions with the envelope<br/>priority 100, class research"| V
  HP -.->|"same, only when the main service is not generating"| V
  H -.-> GL
  HP -.-> GL
  A -->|"lane envelope, per-key priority"| V
  C -->|"filter envelope, priority -100, class interactive"| V
  H -.->|"GET /health/entropy, GET /metrics"| V
  H -.->|"reads digests, read-only"| K
  H -->|"reads after each reply"| TL
  V -->|writes| TL
  V -->|"gRPC GetEntropy per token"| Q
  Q --> DF0
  Q --> DF1
  Q --> P
  H --> D
  HP --> DP
  H -->|"runs at analysis"| DM
  H -->|"judge calls"| EXT
  H -->|"notices, approval mails"| SMTP
  W -->|notices| SMTP
  W -.->|"health checks"| H
  W -.->|"health checks"| V
  B -.->|copies| D
  B -.->|copies| DP
  H -.-> SB
```

What matters in this picture:

- **The harness calls the engine directly** on loopback `:8000`. It does not go through qr-llm-api, which
  strips every client `qr_*` key: the harness must own the sampling envelope (invariant 1).
- **Three tenants share one engine**: research (the harness), API users and chat users. vLLM's priority
  queue tells them apart by the request's `priority` (lower goes first: chat -100, API keys by their entry,
  research 100), and Qbert0G's card lock by `qr_request_class` (`research` waits behind everything else).
  Section 6 is the whole rule.
- **Nobody but the engine talks to Qbert0G.** The harness learns about the entropy server only through the
  engine: `GET /health/entropy` and the token log.
- **The web app is static.** It holds no secret; `VITE_API_BASE` points a production build at
  `evals-api.entropic.science` (and, for the pilot, at `http://localhost:8831` through an SSH forward).
- **The routing of `evals-api.entropic.science` is in no repository.** It is a public-hostname entry of
  qr-llm-api's tunnel in the Cloudflare dashboard. Restarting that tunnel takes the API and the harness's
  public address down together.
- **The pilot instance is not public.** It has no hostname; the operator reaches it from his machine with
  `scripts/pilot-web.sh`. The two backends share the engine, the cards and the keys file, and take one lock
  file (`QR_EVALS_GENERATION_LOCK`) while a run generates, so a start or resume on one is refused while a run
  of the other generates.

---

## 2. The path of a study, from file to bundle

### 2.1 The study file and the setup pages

A study is one `StudyConfig` (`models/schema.py`): title, authors, models, **arms**, selected evals
(`cards`, each with optional `overrides`: `items`, `k`, `max_tokens`), an optional `design` block (the
registered hypotheses), a `conditioning` block (how the entropy server's bytes are conditioned and how many
bytes a token draws; a file without one gets the default), an optional `decision` block (a study's own
decision module and its constants), the judge, an optional narrative model, optional supervised settings,
seeds and expectations. Its identity is the SHA-256 of its canonical JSON (`config_hash`); the study id is
`s_` plus the first 12 hex characters. A field that is absent is not serialized, so an older study keeps its
hash.

An **arm** is `(model, sampling, source, study_seed?, epsilon?, observer_mode, entropy?)`. Sources:
`qrng`, `prng_uniform`, `prng_seeded`, `prng_system`, `prng_epsilon`, `prng_resample`, `prng_markov`,
`provider`. `cards/arm_roles.py` decides which arm is whose control (`controls_of`, `comparisons`); nothing
else may assume a count of arms.

The default conditioning is AES-128 with the zero key, **discard 88 bits** (`DEFAULT_DISCARD_BITS`) and
**25,600 bytes a draw** (`STANDARD_DRAW_BYTES`), both in `models/schema.py`: 5,120 AES blocks, 81,920 raw
bytes a token. 25,600 is no whole number of 6-byte blocks, so a block that names a discard of 80 must also
name its own draw.

A study with a `design` block registers its hypotheses and is decided by the decision matrix (section 2.8). A
study without one registers none: every endpoint is exploratory and is reported as an estimate with its
interval, with no correction and no verdict. Both go through the same planning, analysis and
pre-registration code.

In the web app (`apps/web`, React 19, routes in `src/App.tsx`), the setup is the page `/`: five steps listed
as data in `src/routes/configure/steps.ts` (Compare, Measure, Design, Instruments, Review) over one shared
study (`StudyContext.tsx`). Every editable field lives in exactly one panel (`src/lib/panels.ts`,
`src/components/study/panels/`). "Load study file" sends the text to `POST /config/parse`, the only route
that accepts a draft. The page rates sample sizes in the browser with `src/lib/power.ts` and
`src/lib/design.ts`, which mirror `cards/power.py` and `cards/design.py`. A new study starts at each eval's
token limit from its card (`src/lib/token-limits.ts`). Section 9 walks every page.

The web app makes AES-conditioned studies only. Raw conditioning, `entropy: raw` on an arm and the sources
`prng_resample` and `prng_markov` (`FILE_ONLY_SOURCES` in `src/routes/configure/fields/compare.tsx`) are
options of the study file; the app loads, shows and runs such a file and never converts it silently. "Use
AES-conditioned entropy" sets discard 88 and draw 25,600 and keeps the key. The `decision` block is shown
read-only under "Recorded with the study" (`fields/advanced.tsx`).

The thesis study's files (`studies/thesis_prompt_or_physics/`):

| File | What it is |
|---|---|
| `study.yaml` | the full study's template: 3 `qrng` arms, 3 `prng_uniform` controls on seeds 1, 7, 42; a design block; a decision block; its `expectations` holds `TO_BE_CONFIRMED`, so `POST /runs` refuses it |
| `smoke.yaml` | generated by `scripts/gen_smoke_study.py`: one `qrng` arm, one `prng_uniform` control on seed 1, 41 evals, the recommended design |
| `smoke_tenth.yaml` | `gen_smoke_study.py --scale 0.1`: the same with a tenth of each eval's prompts (rounded up, at least one), every k kept |
| `study_module.py`, `thesis.py`, `thesis_figures.py`, `thesis_report.py` | the decision module the server runs in a child process (section 2.8) |
| `settings.json` | the source of the decision constants; a test compares it with the `decision.settings` block of the study files |
| `README.md`, `HANDOVER.md`, `HYPOTHESES-OPTIONS.md`, `POST_DRAFT.md`, `battery/`, `archive/` | the study's description, the runbook, options for after the smoke, a draft post, the eval battery, archived code |
| `thesis_launch.py`, `thesis_dry_run.py`, `thesis_device_check.py`, `thesis_device_dump.py` | operator scripts |

`studies/` also holds `study1.yaml` (a frozen, archived study), `study2.yaml` and the two generated canary
files (`registry_canary.yaml`, `registry_canary_long.yaml`).

### 2.2 Accounts, and who may do what

A person who launches runs has an account (`accounts/service.py`, `accounts.sqlite`): a username, a password
(scrypt) and one linked `api.entropic.science` key, of which only the SHA-256, the name and an 8-hex
fingerprint are kept. The key is checked against qr-llm-api's keys file (`QR_EVALS_KEY_VERIFY=file`,
constant-time digest match; the harness's group has read access, restored by `qr-llm-evals-keys-perms.path`)
or, in `probe` mode, by one `max_tokens: 1` request to the API edge. In file mode the linked key is checked
again at every launch and every start or resume (`check_owner_can_generate`). A user changes his password
with `POST /me/password` (which ends his other sessions); an admin resets one with
`POST /admin/users/{id}/password`.

`accounts.sqlite` holds the tables `users`, `sessions`, `usage_events`, `settlements`, `approvals` and
`schema_migrations`. It cannot be rebuilt and is never deleted.

| Credential | Header | Proves | Used for |
|---|---|---|---|
| Session token `qrs_…` | `Authorization: Bearer` | a signed-in account (SHA-256 stored, 168 h) | readiness, launch, `/me/*`, judge check, asking for an approval, **controlling the account's own runs** |
| Admin flag on the account | the same session | an admin | `/admin/users*`, deciding approvals, controlling **any** run, never needing an approval |
| Host token `host_…` | `X-Host-Token` | the launcher of this run; returned once by `POST /runs`, stored as SHA-256, kept in the browser tab's `sessionStorage` | control, keys, analyse, withdraw (as the owner); supervised sessions (only this) |
| Observer token `obst_…` | `X-Observer-Token` | an observer of a supervised session; never stored | presence, questionnaires |
| Bare launch key `qrk_…` | `Authorization: Bearer` | an operator tool; only with `QR_EVALS_ALLOW_KEY_LAUNCH=1` | readiness, launch (unmetered; such a run has no owner and counts as an admin's) |

**Who may act on a run** (`api/deps.py`: `Actor`, `run_actor`, `check_actor`): the session of the run's
owner, any admin's session, or the run's host token. The host token acts as the owner, and as an admin when
the owner is one or the run has no owner (an operator's bare-key run). `run_actor` never raises, so
`GET /runs/{id}` can say `can_control` for the presented headers (a stale session is a visitor, not an
error). `POST /runs/{id}/control` takes `ActingOn` (the live run and the actor) and logs `by` and `via`;
`keys` and `analyse` go through `HostRun`, which asks the same proofs; `POST /studies/{id}/withdraw` uses
`run_actor` and `check_actor`. Supervised sessions (`/runs/{id}/sessions`, `/sessions/{id}/…`) take the host
token only.

**"Your runs"**: `GET /me/runs` (`MyRunView`: title, kind, state, withdrawn, open stops), shown at the top of
`/account`; the navigation's "Runs" link points there. The owner's session controls the run from any browser.

**No default token budget.** An account has no limit unless an admin sets one (`Quota.limit: int | None`,
at least 1). With a limit, a full run whose estimate exceeds what is left is refused at launch, and a run
pauses when the limit is spent (`quota.exhausted`). The usage ledger (`accounts/usage.py`) prices every
generated token by source (`QR_EVALS_PRICE_*`) and is settled by an admin. One account has at most
`QR_EVALS_MAX_ACTIVE_RUNS_PER_KEY` active runs (a withdrawn run does not count). Disabling an account pauses
its running run at the run's next usage row.

### 2.3 Admin approval

The rule (`api/approvals.py`; the backend enforces it, the pages only show it):

| Action | Needs an approval when | Bound to | Used up |
|---|---|---|---|
| `start` | the study's estimate is above **`PILOT_FREE_TOKENS = 5,000,000`** generated tokens on the shared engine (the qr-server arms of `estimate_study`), whatever the run's kind | the account and the frozen study's config hash; any run of it | no: valid 72 hours from the answer |
| `resume` | the run has an open halt (a stop rule or the watchdog paused it) | the run and the halts open when asked (`rule@at` keys) | yes; a later stop needs its own |
| `abort` | the run has generated; a run still `created` needs none | the run | yes |
| `withdraw` | always | the run | yes |
| `pause` | never | | |

An admin's own action needs none (`Actor.is_admin`), and an admin cannot ask for one. Nobody answers his
own request. A user's resume after his own pause, after a restart or after supplying keys needs nothing.
Asking needs a session (a request names an account). An approval **never acts**: the user presses the
button afterwards, and a start or a resume still makes its readiness check (invariants 6 and 11). What is
gated is the *start*, not `POST /runs`: the user freezes the study, publishes the pre-registration, asks,
and starts.

| Piece | Where |
|---|---|
| Table and state machine (`pending` → `approved` / `refused` / `cancelled`, `approved` → `used`); expiry `decided_at + 72 h` (`APPROVAL_VALID`) compared when asked; notes (at most `NOTE_MAX` = 2,000 characters) pass the log redaction | `accounts/approvals.py` (layer 0, on the accounts connection) |
| The rule, `require_approval` (403 `approval_required`, `param` = the action, naming a waiting request), `spend` | `api/approvals.py`; called from `control_run` in `api/routes/runs.py` and from the withdraw route |
| `POST /approvals` (ask, with a reason), `GET /approvals` (own; every request for an admin; `?run_id`, `?state`), `POST /approvals/{id}/decision` (admin: approve or refuse with a note), `POST /approvals/{id}/cancel` (the requester) | `api/routes/approvals.py` |
| `RunView.approvals`: one `RunApproval` per gated action for a visitor who may act (needed, pending, approved until, refused with the note) | `api/routes/runs.py`, `get_run` |
| Mails: `approval_request_notice` to `QR_EVALS_ADMIN_EMAIL` and every admin account with an address; `approval_answer_notice` to the requester. Queued without a run id, so the open run page never lists them | `api/notices.py`, `notify/messages.py` |
| Pages: `ApprovalAsk` in place of a gated button, "Approved by an admin until …", a sentence in the stop notice, a warning in the launch dialog, "Requests" on `/admin`, "Your requests" on `/account`, a pending count in the navigation for an admin | `apps/web/src/lib/approvals.ts` (all copy), `components/run/ApprovalAsk.tsx`, `ControlBar.tsx`, `WithdrawForm.tsx`, `LaunchDialog.tsx`, `routes/Admin.tsx`, `routes/Account.tsx`, `components/Nav.tsx` |

### 2.4 Readiness

`POST /readiness` (and every `start` with a report older than 30 minutes, every `resume`, and a launch that
names no report) runs `readiness/check.run_readiness` in a worker thread, one check at a time on the
server, never beside a generating run (`state.reports.engine` lock and `RunRegistry`). A launcher may ask for
ten checks and launches at once, then one a minute (`deps.take_generation_request`, 429). The steps:

1. **Entropy health**: `GET /health/entropy` of the engine.
2. **Envelope dry run** per arm (one token). When the entropy server refused an arm, the report quotes its
   last refusal (`check.last_refusal`).
3. **Envelope equivalence**: the arms' envelopes may differ only in `EQUIVALENCE_KEYS`
   (`models/envelope.equivalence_violations`).
4. **Determinism tier**: solo and under-load replays of a seeded arm (`readiness/determinism.py`).
5. **Tier 0 source and the ε probe**: does the engine write the token log where the harness reads it
   (`QR_EVALS_TOKEN_LOG_DIR`)? `engine_log`, or the degraded `api_logprobs`.
6. **Optional throughput probe** (`readiness/throughput.py`), after a 16-token warm-up request that is
   not timed, and the quantum line's streams opened at once (`ReadinessReport.quantum_load`).
7. **The entropy server's route** (`readiness/server_route.py`): the conditioning was applied as asked, a
   same-route control is keyed by the seed, a raw arm got its reference, a quantum reply stayed on a card.
8. **Prerequisites** (`readiness/prerequisites.py`): datasets, optional packages, the sandbox. Reported,
   never a refusal.
9. **Components** (`readiness/components.py`): which qr-sampler and which Qbert0G answer, read after the
   probes; an arm is unavailable when the token-log layout is not `SUPPORTED_LOG_VERSIONS = {2}` or a
   server-drawn arm meets an entropy server below `api_level` 2.
10. **Engine sharing** (`readiness/engine_sharing.py`): what the engine reports of its slots and queue, its
    context length and the KV budget against the study's worst case (section 6). Cautions; two refusals.

`readiness/gate.blocking()` turns a report into the sentences that refuse a start: arms that do not share
one pipeline; an arm the study runs that the report found unavailable or did not check; a server-drawn arm
without `tier0_source == engine_log`; a `qrng` arm while the entropy health is not `rpc_ok` or is degraded;
a limit on requests in flight above the engine's slots (`inflight_above_slots`); a study whose longest
request is longer than the engine's context (`context_too_short`). The server keeps each report it made for
30 minutes (`READINESS_MAX_AGE`) under a `report_id` bound to the study and the account (`api/reports.py`).
No report is taken from a request.

### 2.5 Pre-registration and freeze

`POST /prereg/render` renders the pre-registration Markdown with Jinja2 (`prereg/render.py`) from the one
template `docs/prereg-template.md.j2`. It prints the arms and their envelopes, the entropy paragraphs
(`prereg/entropy_text.py`: the draw with its blocks, the conditioning, the cards, **the two lines and their
validity limit** (the replies of a set are not generated together, and a quantum reply and its control of the
same prompt may start minutes or hours apart), **the shared engine** (`SHARED_CARDS_LIMIT`, statements about
people's slots, the queue, preemptions and one generating run), the seeds), the statistical plan
(`cards/statistical_plan.py`, `cards/design.py`; a study without a design block states that it registers no
hypothesis), the result checks and stop rules (printed from `cards/result_checks/`), and the readiness report
it was rendered with. Three hashes identify it: the config hash, the plan hash and the document hash (SHA-256
of the UTF-8, LF bytes).

**The freeze is the first launch.** `POST /runs` (`launch_run` in `api/routes/runs.py`) asks, in this order:
the `TO_BE_CONFIRMED` mark; the selected evals; the provider keys' shape; external models; the quota
(account state and active-run limit); that the owner may generate; the token quota against the estimate of a
`full` run (only where an admin set a limit); the judge key (a judged eval needs `provider_keys.anthropic`);
the launcher's request bucket; then the **decision module** (`_check_decision`: the module named by
`decision.module` exists in the deployed repository and its `check()`, run in a child process, finds nothing
wrong with the study); the frozen plan if the study was frozen before. Only then does it take the readiness
report (the named one or a new one) and, for a study not yet registered, renders the document, builds the
plan (for a study with a design or a decision block), and writes `studies/<study_id>/`: `study.json`,
`prereg.md`, `prereg.sha256`, `expectations.md`, `LICENSE-data`, `README.md`, the plan `prereg-plan.json` and,
for a study with a decision block, **`registration.md`** (the module's `registration()` text: the hashes,
what each fixes and how anyone recomputes it). Nothing frozen is ever rewritten. A later launch of the same
config is a relaunch: same study, new run. The run is created in state `created` with a `SecretBag` holding
the provider keys in memory only, and the host token is returned once.

`kind` is `pilot` or `full`. A pilot runs the same study at the same size; its analysis is marked
`not_confirmatory`. For a designed study only the first full run is confirmatory (`run-order.json`).

### 2.6 Start, and the runner's two lines

`POST /runs/{id}/control {action: start | resume}` goes through `control_run` and `_enter` in
`api/routes/runs.py`:

1. `require_approval` (section 2.3): 403 when an approval is needed and none holds.
2. `RunRegistry.entering` (`api/registry.py`) refuses with `409` and the other run's id while another run
   of the backend, or of another instance holding the generation lock, is generating.
3. The owner may still generate (account enabled, key valid, quota left).
4. The run's readiness report must be the server's own and at most 30 minutes old; otherwise, and on every
   `resume`, a new check is made (only when nothing of the run is in flight, `check_at_rest`). A report that
   blocks refuses the action and is still written to `readiness_log.jsonl`.
5. A readiness check of another study that is generating probes refuses too (`state.reports.engine`).
6. `LiveRun.start` / `resume` builds an orchestrator through the factory in `api/app.py`, wraps it with the
   run watchdog (`runner/watchdog.Watched`) and the notices tap (`api/notices.py`), and starts its thread.
   `spend` marks a used approval.

The orchestrator (`runner/orchestrator.py`; four modules hold methods of its class moved whole, section 8.3)
then runs, in `run()`:

1. **`start_refusals()`** once more, before anything is written: an arm the run's report found unavailable;
   a study whose server-drawn arms have no engine token log; a limit that leaves the quantum line no stream
   (`schedule.inflight_problem`: a study with a quantum arm needs a limit of 2 or more); a run whose
   compatibility key (`Run.compat`) names other checks or another schedule than this harness has
   (`compat.resume_changes`).
2. **Judge preflight**: one call with the judge settings, so a refused key stops the run before it spends
   engine time.
3. **Generation**, in three phases, each planned when it starts (`_run_phase`): the thin evals that are not
   derived; the Inspect evals, one child process per arm and eval (`inspect_bridge/`), whose model calls
   come back to the same `dispatch()`; the derived evals (the guessers), whose prompts are built from
   replies stored by the first phase. An error the harness did not expect while generating stops the run with
   the rule `generation_error`; it is a pause that a resume goes on from.
4. **Judge phase** (`runner/judge_phase.py`); then `control.end_generation()` lets another run generate.
5. **Group phase** (`runner/group_phase.py`).
6. State `complete` (or `paused` when a check stopped the run, `aborted` after an abort).

**The two lines** (`cards/schedule.py`, `SCHEDULE_VERSION = 2`; `runner/lines.py`):

- An arm whose source draws from a card of the entropy server (`qrng` on the qr-server) stands in the
  **quantum line**; every other generating arm in the **pseudo-random line** (`schedule.line_of`).
- A line holds the phase's evals in the run's order; within an eval the matched sets in the registered
  order (ascending `sha256(schedule_key:card:set_id)`), within a set the line's arms in the registered arm
  order: prompt 1 of every arm of that source, then prompt 2 (`schedule.line_key`). The order depends only on
  the config hash and the frozen plan hash, so anyone can recompute it and a resume follows it. No random
  number generator.
- Of `QR_EVALS_MAX_INFLIGHT` streams, `limit // 2` belong to the quantum line (`quantum_streams`) and the
  rest to the pseudo-random line (`line_streams`): 12 gives 6 and 6. A study with no quantum arm gives every
  stream to its one line.
- Each stream is a thread that takes the next sample of its own line when its last one has ended; nothing
  waits for the other line. A request holds a slot of its line's `BoundedSemaphore` while it is in flight,
  in a line's own streams and in an Inspect eval alike, so the half holds for both.
- Supervised arms of a source stand in a line of their own (`<line>/supervised`); a waiting sample holds no
  slot.
- Several quantum replies share a card: Qbert0G gives a new reply the card with the fewest active replies
  and keeps it there (section 3.2). Nothing in the harness counts cards.
- The matched set is the unit of the analysis only. `RunnerConfig.allow_shared_streams` (tests only; no
  setting reaches it) puts every arm in one line under a limit below 2.

**One reply** (`Orchestrator.dispatch()`, `runner/reply.py`):

1. Take a slot of the arm's line; honour a pause, an abort and a stop before sending.
2. Build the request body (section 3.1) with `priority_of(window, QR_EVALS_PRIORITY,
   QR_EVALS_SESSION_PRIORITY)` and the request id `<run_id>:<sample_ref>` (`<run_id>:<sample_ref>@<attempt>`
   for a reply generated in place of one that was set aside).
3. Probe `GET /health/entropy` before and after (`runner/entropy_probe.py`).
4. Stream the reply (`client/openai_client.py`, `client/sse.py`; a line of the stream ends at a line feed
   only) under the idle rule (`client/idle.py`: a stream that falls silent waits while requests wait in the
   engine's queue); deltas go to the run's event bus, coalesced to 20 Hz.
5. Read the engine's token log for the request and build the token records (`tier0/acquire.py`); a log whose
   header names another request is refused; count its `resume` rows.
6. **The fallback rule** (`cards/result_checks.fallback_verdict`), blind to the reply's text and score:
   from the fallback marks of the reply's own token records, `keep` (share 0, or at most 1%), `set_aside`
   (above 1%; the reply goes to `set_aside/` and the sample is generated again on this arm in the same slot,
   at most three replies in all) or `taint` (`engine_fallback` on the third).
7. Provenance (`models/provenance.py`): `quantum=true` only for source `qrng` with zero fallback tokens.
8. Score the reply (`runner/scoring.score_reply` calling the task module's `score()` on a blinded sample).
9. The result checks raise **flags**.
10. Under one lock, append in this order: taints, the generation row, the token records, the flags, and the
    score row last (a completed row without a score row is repaired at the next resume,
    `runner/repair.py`). Feed the **Breaker** (`runner/check_feed.py`).

At the start and the end of each sitting's generation the orchestrator reads the engine's preemption
counter (`/metrics`) and adds the difference to `Run.engine_preemptions`.

### 2.7 Flags, taints, stops

Three different things, kept apart on purpose (invariant 11):

| | What | Where | Effect on the analysis |
|---|---|---|---|
| **Taint** | one of four kinds: `engine_fallback`, `qrng_degraded`, `stateless_row`, `stream_error` | `taints.jsonl` | the sample is excluded (`store/exclusion.py`) |
| **Flag** | 13 kinds: `empty_output`, `truncated`, `repetition`, `garbled`, `reasoning_in_output`, `tier0_missing`, `u_outside_bracket`, `score_error`, `unparsed`, `judge_failed`, `judge_unreadable`, `judge_out_of_range`, `judge_cut` | `flags.jsonl` | none; it marks a sample |
| **Stop** | 15 rules (below) | `Run.halts` in `run.json`, event `check.stopped` | none; the run pauses with a stored reason; resuming it needs an admin's approval |

Stop rules, all constants of `cards/result_checks/catalogue.py` (`CHECKS_VERSION = 10`), the same for every
study:

| Rule | Fires when | Fed by |
|---|---|---|
| `generation_errors` | 8 failed generations in a row, or half of the last 40 (from 20) | each reply |
| `entropy_degraded` | 10 replies in a row with an entropy taint, 3 bad probes in a row, a tenth of an arm's last 40 completed samples tainted for the entropy source, or (watchdog) the entropy check degraded for 120 s | each reply, watchdog |
| `tier0_failed` | 10 replies in a row without token records | each reply |
| `scorer_errors` | 10 scorer errors in a row | each reply |
| `empty_outputs` | 20 empty replies in a row over at least 2 arms | each reply |
| `nothing_parsed` | none of the first 30 replies of an eval can be read | each reply, end of an eval |
| `unfinished` | more than 2% (and at least 3) of a cell's samples are missing at the end of a phase | end of generation, end of judging |
| `judge_rejected` | the judge answers 401, 403 or 404 (400 too in the preflight) | preflight, judge phase |
| `judge_unusable` | 10 judge failures in a row, or half of the last 40 | judge phase |
| `nothing_judged` | none of the first 30 judge replies of an eval can be read | judge phase |
| `judge_phase_error` | the judge phase ended on an unexpected error | judge phase |
| `generation_error` | an error the harness did not expect while generating | the orchestrator |
| `engine_unreachable` | the engine's `/health` has not answered for 120 s while replies generate | watchdog |
| `no_progress` | no reply received a token for 300 s, not counting up to 1,800 s in which requests waited in the engine's queue | watchdog |
| `disk_low` | less than 10 GiB free on the data disk | watchdog |

The **run watchdog** (`runner/watchdog.py`) is a thread beside a running run that looks every 15 s at the
engine's health, its entropy check, the engine's queue, token progress (read from the run's events) and the
disk. It measures; the Breaker decides. A stop is always a pause: the requests in flight finish, the `Halt`
is stored, and only a `resume` (by the owner, approved by an admin, with a new readiness check) goes on. A
run of a study is not resumed under another `CHECKS_VERSION`: a release with other checks is refused by
`scripts/deploy.sh` while such a run waits, unless it gets `--allow-checks-change`.

### 2.8 Analysis, decisions, the study's own report, bundle

`POST /runs/{id}/analyse` (the owner, an admin or the host token; rate-limited per run, 3 at once and then
one every 10 minutes, 429) starts `analysis/run.run` in a worker thread, one analysis at a time on the
server. The groups of the run that are still open are computed first (`runner/group_phase.py` under
`groups.lock` in the run folder). Input: the run folder and the **frozen plan** (`prereg-plan.json`, which
must have the plan hash the frozen document states). Steps:

1. `analysis/data.load_data`: the stored rows of the run; the token records as one `TokenTable` per arm
   (`tier0/table.py`, one numpy array per field).
2. `analysis/endpoints.execute`: every endpoint table of the plan. The token-stream measurements are in
   `tier0/endpoints.py` and `analysis/mmd.py`; `analysis/told_actual.py` and `analysis/source_detection.py`
   do the told-by-actual decomposition and the source guessing; the reports `fallback_report.py` and
   `schedule_report.py` (per line: its arms, most replies in flight, start differences within a set, within
   a line and between the lines, sittings) count what the fallback rule and the schedule did. Nothing here
   reads a flag or a stop.
3. For a study with a design, `analysis/decisions.py`: per registered hypothesis the tests of
   `analysis/stats.py` (the source test with labels permuted within a prompt, the equivalence test at the
   registered margin; the replicate gap test is computed beside them and decides nothing under decision matrix
   version 3), Holm over the hypotheses, and one **verdict**: `unavailable`, `invalid`, `effect`,
   `effect_within_margin`, `equivalent` or `inconclusive`. The study verdict is `not_confirmatory`, `invalid`,
   `effect`, `no_effect_within_margins` or `mixed_or_inconclusive`. A study without a design block gets
   estimates with intervals and no verdict.
4. `analysis/tables.py` writes JSON tables, `analysis/figures.py` SVG figures, `analysis/manifest.py` the
   reproducibility manifest.
5. **The study's own decision report** (`analysis/study_module.py`; called from `api/routes/analysis.py`,
   `_study_report`): for a study with a `decision` block the server runs
   `python -m qr_llm_evals.analysis.study_module` as a **child process** (`subprocess.run`, fixed argv, no
   shell; environment `config.child_environment()`: the service's own plus `PYTHONUTF8=1` and
   `PYTHONDONTWRITEBYTECODE=1`; 120 s for `check` and `registration`, 4 h for `report`). The child loads
   `studies/<module>/study_module.py` (a name, never a path; only modules in the deployed repository) and
   calls `report(run_dir, plan, study, tables, out)`, which writes JSON, Markdown and SVG files under
   `analysis/<id>/study_report/` and a record `report.json`. A report that fails or runs out of memory ends
   its own process: the server, a generating run and its keys are untouched. On a run that did not complete
   every file says it is not a result.
6. The narrative (`analysis/narrative.py`, called from `api/routes/analysis.py`): the study's narrative model
   writes a summary, and `verify_numbers` withholds any summary with a number that is not in the tables.
   When the summary is written, the run's provider keys are dropped.

A run at rest that did not complete gets a **partial analysis** (`analysis/partial.py`): another folder
(`p_<plan>`), every table, figure and study-report file stamped, no narrative.

The output is `runs/<run_id>/analysis/<analysis_id>/`, served by the open routes of
`api/routes/studies.py` (index, tables, figures, narrative, plan, manifest, the study report's files and
figures, `registration.md`, `prereg.md`, `LICENSE-data`). The web app shows it on `/studies/:studyId`
(section 9).

**The bundle**: `GET /studies/{id}/bundle.tar.zst` (and `?parts=slim`, without the token records) streams
the whole study tree (`store/bundle.py`), built once per state of the study and cached under
`_cache/bundles/` (`api/bundles.py`, the one remover of files, of derived files only). Every JSON file
passes through `strip_provider_metadata`, which also removes the four server-only fields of `run.json`.
`python -m qr_llm_evals.analysis <bundle>` repeats the analysis offline. `POST /studies/{id}/withdraw`
(`{reason, run_id}`; the reason passes the log redaction; needs an approval unless an admin acts) marks a run
withdrawn; nothing is deleted.

---

## 3. One token's draw

This section describes the sibling repositories as read at the commits in the header; the harness's side (the
envelope, the token log it reads) was checked at `e6a1ce8`.

### 3.1 The request the harness sends

`models/envelope.build_request_body` is the single seam. For an arm on the shared engine the body is a
chat-completions request with `priority` (`QR_EVALS_PRIORITY`, default 100; `QR_EVALS_SESSION_PRIORITY` for
a supervised session's samples), `logprobs` and `top_logprobs` (`QR_EVALS_TOP_LOGPROBS`, 20), the eval's
`max_tokens`, the thinking flag, and `vllm_xargs` holding the **envelope**:

| Key | Value | Same on every arm? |
|---|---|---|
| `qr_preset` and the sampling extras | `creative_sampling`, or `normal_t1` with `qr_min_p_base: 0.1`; `creative` is sent without a top-p cut (no `qr_top_p`) | yes |
| `qr_signal_amplifier_type` | `zscore_mean` | yes |
| `qr_zscore_calibration_samples` | `0` | yes |
| `qr_entropy_prefetch` | `false` | yes |
| `qr_sample_count` | the study's `conditioning.draw_bytes` (25,600 by default) | yes |
| `qr_population_std` | `73.90027063549903` (`UNIFORM_BYTE_STD`) | yes |
| `qr_entropy_source_type` | `quantum_grpc`, `qbert_prng_uniform`, `qbert_prng_resample`, `qbert_prng_markov`, `seeded_prng`, `system` | **differs** |
| `qr_seed` | `H(study_seed, card, prompt, epoch, told)` (`models/seeds.py`) on a seeded arm | **differs** |
| `qr_population_mean` | only on a biased (ε) control arm | **differs** |
| `qr_conditioning_mode`, `_key`, `_discard_bits` | `aes128`, the key and 88 on a server-drawn arm; `raw` alone on every other arm | **differs** |
| `qr_reference`, `qr_entropy_card` | only on a raw arm of a study with the block | **differs** |
| `qr_token_log`, `qr_request_id`, `qr_request_class` | `true`, the request id (`<run_id>:<sample_ref>`, with `@<attempt>` for a regenerated reply), `research` (`interactive` in a supervised window) | log arguments, not part of the envelope hash |

`EQUIVALENCE_KEYS` (`models/envelope.py`) names the keys on which arms may differ; readiness asserts the rest
are equal. A card or the browser can set none of the infrastructure keys (`REFUSED_QR_KEYS`,
`REFUSED_QR_PREFIXES`). Greedy is `qr_bypass: true` with temperature 0 and is refused on a `qrng` arm.

### 3.2 The draw, step by step

```mermaid
sequenceDiagram
  autonumber
  participant H as Harness stream of a line
  participant V as vLLM scheduler
  participant S as qr-sampler adapter
  participant Q as Qbert0G gate
  participant C as Dragonfly card
  participant L as Token log file

  H->>V: POST /v1/chat/completions, priority 100, vllm_xargs holds the envelope
  V->>S: validate_params, every qr_ key allowed, source on the allowlist
  Note over V: waits in the priority queue until a slot is free
  loop every token of the reply
    V->>S: apply logits for the batch
    S->>S: temperature from the preset's strategy
    S->>Q: GetEntropy bytes_needed, reply_id, token_index, request_class, conditioning metadata
    Q->>Q: authenticate the key, rate limit, check raw size, bind the reply to one card
    Q->>C: under the ranked lock, flush the FIFO once, read ceil(n / 5) x 16 raw bytes
    C-->>Q: fresh raw bytes
    Q->>Q: AES-128 each 16-byte block on its own, keep the first 5 bytes of each
    Q->>Q: append one provenance line
    Q-->>S: data, device_id, api_level, keying, qr-conditioning-applied
    S->>S: require the confirmations, else a labelled fallback to os.urandom
    S->>S: u = Phi of (mean - 127.5) over (73.900 / sqrt n)
    S->>S: token = first token whose cumulative probability reaches u
    S->>L: one row per token
    S-->>V: one-hot logits for the chosen token
  end
  S->>Q: end_of_reply releases the card
  V-->>H: SSE stream of tokens, finish reason, usage
  H->>L: read the file named after the request id
  H->>H: token records, fallback rule, provenance, score, flags, store
```

The same steps in words:

1. **The slot.** vLLM runs with `--scheduling-policy priority`; the number of slots (`--max-num-seqs`) is
   the study's streams plus four. A lower `priority` is scheduled first; research sends 100, so a person's
   request (the chat sends -100, an API key what its entry says) takes the next free slot ahead of it. Under
   KV-cache pressure vLLM preempts the highest number first; a preempted reply gets a `resume` row in its
   token log (its sampler state is rebuilt, so a stateful temperature strategy starts again at that token).
2. **The plugin.** qr-sampler is a vLLM logits processor (`engines/vllm/adapter.py`). For each row of the
   batch it calls `SamplingPipeline.sample_token` (`core/pipeline.py`): temperature, entropy fetch,
   amplifier, selection, log.
3. **The source.** `qr_entropy_source_type` names a source the engine pre-built: `quantum_grpc` (the gRPC
   client to Qbert0G), a named instance of `QR_ENTROPY_SOURCE_INSTANCES` (`qbert_prng_uniform` and the
   like: the same client with **another API key**), `seeded_prng` (a Philox generator inside the engine, per
   request) or `system`. The route at Qbert0G is decided by **which pool, card or control the API key is
   bound to**, not by a field of the request. That makes `prng_uniform` a same-route control: the same call,
   the same conditioning, the same draw size; only the key's binding differs.
4. **The card.** Qbert0G (`affinity.py`, `devices.py`, `gate.py`) binds a reply (`reply_id`) to one card of
   the pool for its whole length: among the online cards, the one with the fewest active replies (bound and
   drawn within the last 5 s); a tie goes to the earlier card; a request without a reply id gets the first
   card unbound. The binding ends at `end_of_reply` or 6 h after the last draw; a bound reply is never moved,
   also when its card fails. Several replies share a card; a `RankedLock` serialises the reads, everything
   that is not `research` (rank 0, including the coherence monitor) before research (rank 1), first come
   first served within a rank. The card's FIFO is flushed once per request, inside the lock, so every byte is
   measured after the request arrived.
5. **The conditioning** (`profiles.py`, `aes128_truncate`). The raw read is cut into 16-byte blocks; each
   block is encrypted on its own with AES-128 (ECB, no chaining) under a public key (zeros); the first
   `(128 - discard_bits) / 8` bytes of each result are served. At discard 88 that is 5 bytes a block, so a
   draw of 25,600 bytes reads 81,920 raw bytes. The server echoes what it applied
   (`aes128;<key>;<bits>`), and the sampler uses the bytes only with that echo. Qbert0G checks a request's
   **raw** size against `limits.max_bytes_per_request` (or the key's `--max-bytes`): the default at the commit
   read, 16,384, refuses a 25,600 draw, so the box's config raises it. A refusal reaches the harness as
   fallback tokens; readiness quotes the server's last refusal when it refuses an arm.
6. **The control's bytes** (`controls.py`). `prng_uniform` is a Philox generator keyed by the request's seed
   with the token index as its position (`counter=[0,0,0,token_index]`); its output takes the place of the
   raw read and is conditioned like it. `prng_resample` replays windows of a recorded pool of device bytes;
   `prng_markov` steps a fitted order-1 byte chain.
7. **The amplifier** (`amplification/zscore.py`). `u = Φ((M − 127.5) / (σ / √n))` with `M` the mean of the
   `n` bytes and `σ = 73.900`, clamped to `[1e-10, 1 − 1e-10]`.
8. **The selection** (`selection/selector.py`). Temperature, min-p (and top-k, top-p where a preset sets
   them), descending sort, cumulative sum, and the first token whose cumulative probability reaches `u`. One
   draw decides one token; speculative decoding must stay off.
9. **The fallback.** If Qbert0G is unreachable, the circuit breaker is open, or a confirmation is missing,
   the token is drawn from `os.urandom` and its log row says `entropy_is_fallback: true` with no device and
   no conditioning. The harness's fallback rule reads exactly these marks, and on a quantum arm also counts a
   row that names no card.
10. **The token log** (`logging/token_log.py`, `TOKEN_LOG_VERSION = 2`).
    `$QR_TOKEN_LOG_DIR/<request_id with / as __>.jsonl`: a header row (`log_version`, `sampler_version`,
    `entropy_source`, and, in a qr-sampler that writes it, `request_id`), one row per token (`token_index`,
    `token_id`, `timestamp_ns`, `u_value`, `cdf_lo`, `cdf_hi`, `token_rank`, `token_prob`,
    `temperature_used`, `min_p_used`, `num_candidates`, `choice_entropy`, `entropy_is_fallback`,
    `sample_mean`, `sample_count`, `entropy_device`, `keying`, the `ref_*` and `z_*` fields of a byte-path
    token, `conditioning` on a conditioned token, `top_entries` on token 0), and event rows (`resume`; the
    harness reads the file from disk after the reply, so `QR_EVALS_TOKEN_LOG_DIR` must be the same path) and
    stores the rows as `Tier0Record`s.
11. **Provenance at Qbert0G** (`sources.ProvenanceLog`): one JSON line per served request before the bytes
    leave: source, pool, card, affinity, reply id, token index, request class, served bytes, the inputs with
    their raw byte counts, the conditioning (`mode`, key, bits), the digests of the raw and served bytes, the reference. The
    file rotates at 256 MiB and keeps 3 archives by default (`keep_files`); the operator sizes it for the
    draws of a study.

---

## 4. The life of a run

```mermaid
stateDiagram-v2
  [*] --> created: POST /runs freezes the study on its first launch
  created --> running: start by owner, admin or host token
  running --> paused: pause, a stop rule, the watchdog, quota spent, backend shutdown
  paused --> running: resume, always a new readiness check
  running --> needs_keys: judge or provider key missing
  created --> needs_keys: backend restarted, keys lost
  paused --> needs_keys: backend restarted, keys lost
  needs_keys --> paused: owner supplies keys
  running --> complete: generation, judge phase, group phase done
  complete --> analysing: analyse
  analysing --> complete: tables, figures, study report, narrative written
  created --> aborted: abort
  running --> aborted: abort, or an error the run cannot go on from
  paused --> aborted: abort
  complete --> [*]
  aborted --> [*]

  note right of created
    Gate on start: admin approval when the estimate
    is above 5,000,000 tokens, bound to the config
    hash, 72 hours. Then one generating run on the box,
    readiness at most 30 minutes old.
  end note
  note left of paused
    Gate on resume: admin approval when a stop rule
    or the watchdog paused the run, one per stop.
    A resume after the user's own pause, a restart
    or new keys needs none.
  end note
  note right of aborted
    Gate on abort of a run that has generated, and on
    withdraw: admin approval every time. Pause is never
    gated. An admin needs no approval.
  end note
```

Rules that hold in every transition:

- **Only an explicit `start` or `resume` enters `running`.** No timer, no check, no approval and no restart
  starts or resumes a run (invariant 6). An approval only allows the user's own press. A supervised session
  has its own state machine (`supervised/session.py`): briefing, consent, intention, explicit start, windows
  of about 30 minutes, break, refocus, explicit resume.
- **A pause takes effect at a boundary.** Every stream of both lines stops taking samples; replies in flight
  finish (and a sample whose reply was set aside finishes its regeneration). The run is stored as `paused`
  only when `RunControl.quiet` says nothing is in flight and nothing is on its way; until then the run page
  says "Pausing…" and offers only Abort. A resume is refused until then. A pause is refused once the run has
  finished generating (`PAUSE_AFTER_GENERATION`).
- **`paused` has three causes** (the user, quota, a stop). Only a stop leaves an entry without
  `resumed_at` in `run.halts`; that open halt is what makes a resume need an approval.
- **A backend that stops** pauses every run, gives the replies in flight `QR_EVALS_SHUTDOWN_DRAIN_S` (60)
  seconds, and stores the run as `paused` or `needs_keys`, never `aborted`. At boot, `mark_orphans`
  (`api/registry.py`) flips every run that was executing (an `analysing` run becomes `complete`) and the
  notices mail an `orphaned` notice; its provider keys are gone with the process.
- **A resume** builds a new orchestrator and a new Breaker; completed samples are found on disk and never
  generated again; a host pause's return begins a new sitting (`Run.sittings`). `api/registry.py` states, per
  phase, what is stored at once and what a resume does.
- **A run at rest** (`paused`, `needs_keys`, `aborted`) can get a partial analysis.
- Every change of `run.json` goes through `RunStore.update_run` under one lock per run.

Events of a run go out on `GET /runs/{id}/events` (SSE, `api/sse.py`, `runner/events.py`): `run.state`,
`run.progress`, `sample.started`, `sample.delta`, `sample.finished`, `taint`, `check.stopped`,
`quota.exhausted`, `analysis.progress` (with the `study_report` status), `error`, `resync`, and the session
events. Viewers never slow generation: each subscriber has a bounded queue that drops its oldest events
(at most 256 streams a run, 32 a client, 1,024 in all).

---

## 5. What a run stores

Everything is under `QR_EVALS_DATA_DIR` (`/var/lib/qr-llm-evals`; the pilot instance uses
`/var/lib/qr-llm-evals-pilot/data`). Files are append-only JSON lines or small JSON documents written
whole; `store/paths.py` is the one place that names them.

```mermaid
erDiagram
  DATA_ROOT ||--o{ STUDY : "studies/STUDY_ID/"
  DATA_ROOT ||--|| ACCOUNTS_DB : "accounts.sqlite, cannot be rebuilt"
  DATA_ROOT ||--|| INDEX_DB : "index.sqlite, rebuildable"
  DATA_ROOT ||--o{ QUARANTINE : "_quarantine/DATE/"
  DATA_ROOT ||--o{ BUNDLE_CACHE : "_cache/bundles/STUDY_ID/"
  ACCOUNTS_DB ||--o{ USER : "users, sessions"
  ACCOUNTS_DB ||--o{ USAGE : "usage_events, settlements"
  ACCOUNTS_DB ||--o{ APPROVAL : "approvals"
  STUDY ||--|| FROZEN_FILES : "study.json, prereg.md, prereg.sha256, prereg-plan.json, registration.md"
  STUDY ||--o{ RUN : "runs/RUN_ID/"
  RUN ||--|| RUN_JSON : "run.json: state, hashes, readiness, halts, sittings, compat"
  RUN ||--o{ READINESS_LOG : "readiness_log.jsonl, one line per check"
  RUN ||--o{ TAINT : "taints.jsonl"
  RUN ||--o{ FLAG : "flags.jsonl"
  RUN ||--o{ ARM_CARD : "arms/ARM/cards/EVAL/"
  RUN ||--o{ SESSION : "sessions/, questionnaires.jsonl, observers.jsonl"
  RUN ||--o{ ANALYSIS : "analysis/ANALYSIS_ID/"
  ARM_CARD ||--o{ GENERATION : "generations.jsonl, one row per reply"
  ARM_CARD ||--o{ TOKEN_RECORD : "tier0.jsonl.zst, one row per token"
  ARM_CARD ||--o{ SCORE : "scores/SCORER.jsonl, group.jsonl, group_summary.json"
  ARM_CARD ||--o{ JUDGEMENT : "judge/JUDGE_ID.jsonl"
  ARM_CARD ||--o{ SET_ASIDE : "set_aside/, replies the fallback rule set aside"
  ANALYSIS ||--o{ TABLE : "tables/*.json"
  ANALYSIS ||--o{ FIGURE : "figures/*.svg"
  ANALYSIS ||--o| STUDY_REPORT : "study_report/, report.json, files, figures"
  ANALYSIS ||--|| MANIFEST : "plan.json, manifest.json, narrative.md"
  APPROVAL }o--|| RUN : "run_id, config_hash"
  GENERATION }o--|| SAMPLE_REF : "joined by"
  TOKEN_RECORD }o--|| SAMPLE_REF : "joined by"
  SCORE }o--|| SAMPLE_REF : "joined by"
  JUDGEMENT }o--|| SAMPLE_REF : "joined by"
  TAINT }o--|| SAMPLE_REF : "joined by"
  FLAG }o--|| SAMPLE_REF : "joined by"
```

- **The join key** is the sample reference `<arm>/<eval>/<prompt>/<epoch>[/<told>]` (`sample_refs.py`). The
  request id sent to the engine is `<run_id>:` followed by it, and that is the name of the engine's
  token-log file, so no run reads a log another run left under the same sample reference.
- **A generation row** (`store/schema.GenerationRow`): the reply and its reasoning, finish reason, usage,
  provenance (source label, `quantum`, envelope hash, seed, devices, `fallback_share`), timing, the session
  and window, `request_id`, **`resumes`** (the token log's `resume` rows), `attempt` and `set_aside`. The
  fields `freezes` and `card_wait_ms` of earlier runs stay readable and are not written.
- **A token record** (`tier0/schema.Tier0Record`): token id, raw log-probability and rank, the
  post-truncation probability and rank, candidate count, `u`, `cdf_lo`, `cdf_hi`, `choice_entropy`,
  temperature, min-p, timestamp, `is_fallback`, the source used, the device, the conditioning, the keying,
  the draw's mean and the reference fields. Nearly all the bytes of a run; stored as JSON lines in zstd
  frames, one frame per reply with a checksum (`store/frames.py`).
- **`run.json`** is `PublicRun` (`run_id`, `study_id`, `kind`, `state`, `created_at`, `prereg_hash`,
  `config_hash`, `prereg_stale`, `readiness` with its `engine` and `kv_budget`, `determinism_tier`,
  `progress`, `taints`, `withdrawn`, `needs_keys`, `halts`, `checks_version`, `schedule_version`, `compat`,
  `sittings`, `interrupted_at`, `engine_preemptions`) plus four server-only fields (`key_name`, `owner_id`,
  `host_token_hash`, `keys_present`) that no open route serves and no bundle holds.
- **`index.sqlite`** (`store/db.py`) indexes studies, runs, progress and taints; `Store.find_run` answers
  from it alone, and `python -m qr_llm_evals.store reindex` rebuilds it. **`accounts.sqlite`** cannot be
  rebuilt and is never deleted.
- **Nothing is deleted.** `store.quarantine()` moves a folder under `_quarantine/`; a withdrawn run gets a
  `WITHDRAWN.md`. The backend removes only built bundles that a newer build replaced and partially fetched
  asset files (`assets/fetch.py`).

On the engine's side a run leaves the token-log files and Qbert0G's provenance lines. The harness copies
what it needs from the former; the latter is the entropy server's own account and rotates.

---

## 6. Sharing the engine with people

Binding text: `docs/SETUP_GUIDE.md` ("People first") and `docs/ANALYSIS_PLAN.md` ("Sharing the engine with
people").

**The rule.** The engine has the study's streams plus four slots (16 for `QR_EVALS_MAX_INFLIGHT` = 12).
Beyond four, a person's request waits in vLLM's priority queue and takes the next slot that frees, ahead of
research, because research sends a higher `priority`. No running reply is touched. On a card a person's
draw goes first (rank 0 before research's rank 1).

| Piece | Where | What it does |
|---|---|---|
| The `engine` block of `GET /health/entropy` | qr-sampler `engines/vllm/health.py`, written at engine start by `adapter.py` into `QR_SAMPLER_ENGINE_FILE` | `{max_num_seqs, scheduling_policy, freeze}`, or `null` until a sampler is built |
| `read_engine` | `readiness/engine_sharing.py` | the block beside this backend's limit and priority → `ReadinessReport.engine` (`EngineSettings`, with `reported: false` for an older engine, and the engine's context length from `GET /v1/models`) |
| `/metrics` | `client/metrics.py` (layer 0): five vLLM names (`vllm:cache_config_info`, `num_requests_waiting`, `num_requests_running`, `num_preemptions_total`, `kv_cache_usage_perc`), `EngineQueueProbe`, `fetch_max_model_len` | qr-sampler passes `/metrics` through untouched |
| KV budget | `engine_sharing.kv_budget`, `largest_token_limit`; `PROMPT_ALLOWANCE = 500`, `PEOPLE_TOKENS = 32,000` (`SPARE_SLOTS` 4 × 8,000) | the study's worst case (streams × (largest token limit + 500)) against the engine's capacity → `ReadinessReport.kv_budget` |
| Cautions (one sentence each, only when something disagrees) | `engine_sharing.cautions` | `QR_EVALS_PRIORITY` at 0 or below; the engine's slots below streams + 4; a queue that is not `priority`; a freeze reported on; no `engine` block; the KV budget above capacity or less than 32,000 tokens left for people; metrics that could not be read |
| The two refusals | `engine_sharing.inflight_above_slots`, `context_too_short`, asked by `readiness/gate.blocking` | a limit on requests in flight above the engine's slots; a longest request (largest token limit + 500) above the engine's context |
| The idle rule | `client/idle.py` (`IdleRule`, a `QueueProbe`) | a stream silent for the read timeout (600 s) keeps waiting while `vllm:num_requests_waiting > 0`, up to `QR_EVALS_FREEZE_MAX_S` (0 = no limit; the name is kept from the archived freeze); else it ends as a `stream_error` |
| The watchdog's share | `runner/watchdog.py` with `QUEUE_ALLOWANCE_S` | seconds of a silence in which requests waited in the engine's queue are not counted by `no_progress`, up to 1,800 |
| Preemptions | `tier0/acquire.read_resumes` → `GenerationRow.resumes` → `CellHealth.resumed`; `Run.engine_preemptions` (engine-wide, summed over sittings); caution `engine_preemptions` in the health summary | counted and reported; no rule, no exclusion, nothing under `analysis/` reads them |
| Session priority | `QR_EVALS_SESSION_PRIORITY` (default 0), `runner/sample.priority_of` | a supervised session's samples may go ahead of the rest of research |
| Warm-up | `readiness/throughput.py` | a 16-token untimed request before the throughput batch |
| Web | `components/run/ReadinessPanel.tsx` ("Engine sharing", "KV cache"), `components/run/OutputHealth` (preempted count) | |

The three tenants of the engine, as read in the sibling repositories:

| Tenant | Reaches the engine | `priority` | `qr_request_class` | Draw size | Discard |
|---|---|---|---|---|---|
| Research (harness) | directly, at most `QR_EVALS_MAX_INFLIGHT` (12) | `QR_EVALS_PRIORITY` (100); `QR_EVALS_SESSION_PRIORITY` in a session | `research` | the study's `draw_bytes`: 25,600 | the study's: 88 |
| API users | through qr-llm-api, six lanes, at most `QR_API_MAX_INFLIGHT` | per key in the keys file; 0 is not sent | the key's `class` (default `interactive`) | 4,800 | 80 |
| Chat users | qr-llm-owui, directly | `QR_CHAT_PRIORITY` (blank or 0: omitted) | `interactive` | 4,800 | 80 |

The API's `qr-llm-prng` lane draws from `os.urandom` (`system`), not from a Qbert0G control. A second
tenant of the cards outside this table is the `qthought` key of Qbert0G, bound to `dragonfly-0` only. The API
and the chat together can exceed the four spare slots; the surplus waits in the queue, still ahead of
research.

---

## 7. The backend's layers

Imports point down only; `backend/tests/test_layering.py` is the oracle.

```mermaid
flowchart TB
  subgraph entry [Process entry points, may import anything]
    EP[entrypoint.py]
    PF[preflight.py]
  end
  subgraph top [Top, nothing imports it]
    API["api: app, deps, registry, routes, approvals, gates, notices, reports, bundles, sse"]
  end
  subgraph l2 [Layer 2]
    RUN["runner: orchestrator, reply, lines, check_feed, inspect_dispatch, control, sample, judge_phase, group_phase, watchdog, scoring, repair, tasks"]
    RDY["readiness: check, gate, probe, determinism, throughput, server_route, components, prerequisites, engine_sharing"]
    INS[inspect_bridge]
    SUP[supervised]
    AN["analysis: data, endpoints, decisions, reports, study_module, figures, narrative<br/>imports store, cards, tier0, assets only"]
    ST["analysis.stats, a leaf"]
  end
  subgraph l1 [Layer 1]
    T0["tier0: acquire, table, endpoints"]
    STO["store: store, artifacts, frames, paths, schema, bundle, health, exclusion, quarantine, db"]
    PRE["prereg: render, entropy_text"]
    NOT["notify: mail, outbox, messages, watch"]
  end
  subgraph l0 [Layer 0, no internal imports but config]
    CFG["config, the only reader of os.environ"]
    CL["client: openai_client, sse, anthropic_judge, metrics, idle, profiles, cancel"]
    KEY["keys: verify, secrets"]
    CARDS["cards: schema, loader, result_checks package, design, power, schedule, arm_roles, statistical_plan, compat"]
    MOD["models: schema, envelope, seeds, provenance, catalogue"]
    ACC["accounts: service, usage, approvals, passwords"]
    ASS[assets]
  end
  subgraph root [Root modules, import nothing of the harness]
    R["hashing.py, sample_refs.py, records.py, logging_utils.py, file_lock.py"]
  end
  entry --> top
  top --> l2
  l2 --> l1
  l1 --> l0
  l0 --> root
  AN --> ST
```

Outside the package and never imported by it: the eval task modules (`evals/<id>/`, loaded by path by
`runner/tasks.py`; `evals/_shared/` holds the one reader of replies, the judge quoting and the derived
helpers) and the study folders (`studies/…`), whose decision modules run only in a child process
(`analysis/study_module.py`).

---

## 8. Module index

File, job, and the rule a change there must keep. `AGENTS.md` lists the same layout with the reasons.

### 8.1 Root and layer 0

| File | Job | Keep |
|---|---|---|
| `config.py` | `Settings`, read once from the environment (39 variables), `DEFAULT_MAX_INFLIGHT`, `DEFAULT_PRIORITY`, `DEFAULT_JUDGE_MODEL`; `child_environment()` for the decision module's child | the only module that touches `os.environ`; every read has a row in `infra/ENV_REFERENCE.md` (inv. 8) |
| `hashing.py` | `canonical_json`, `canonical_sha256`, `text_sha256` | every pinned hash goes through here; one definition |
| `sample_refs.py` | parse and place a sample reference | the join key of every record |
| `records.py` | `stored_form`: what a file holds of a record | the one reader of `OMIT_WHEN_EMPTY` |
| `logging_utils.py` | root logger, `SecretFilter`, `redact` | no secret in a log line (inv. 3) |
| `file_lock.py` | `FileLock` (fcntl or msvcrt) | the generation lock the main service and a pilot share |
| `models/schema.py` | `StudyConfig`, `Arm`, `Conditioning`, `Decision`, `JudgeSpec`, `config_hash`, `read_draft` | `UNCONFIRMED_MARK`; `DEFAULT_DISCARD_BITS = 88`; `STANDARD_DRAW_BYTES = 25,600`; a field that is absent is not serialized |
| `models/envelope.py` | arm to `qr_*` envelope and request body; `attempt_request_id` | the harness owns the envelope; arms differ only in `EQUIVALENCE_KEYS` (inv. 1) |
| `models/seeds.py` | per-request seed `H(study_seed, card, prompt, epoch, told)` | the told cell is in a control's seed |
| `models/provenance.py` | the source label and the `quantum` claim | never label PRNG output as quantum (inv. 2) |
| `models/catalogue.py`, `providers.py` | the model catalogue, external provider profiles | no SDK; thin HTTP only |
| `cards/schema.py`, `loader.py`, `validate.py` | the eval card, its loader and admission check | the card snapshot feeds `cards_hash` |
| `cards/result_checks/` | the catalogue (`catalogue.py`: versions, flag kinds, stop rules, thresholds, sentences, lists), `detectors.py`, `breaker.py` | constants no study can change; a change raises `CHECKS_VERSION` and moves the docs and fixtures (inv. 11); the files import each other and nothing else of the harness |
| `cards/compat.py` | the compatibility key of a run (`COMPAT_KEYS`, `comparable`, `resume_changes`) | standard library and the catalogue only (inv. 9) |
| `cards/arm_roles.py` | which arm is whose control; `comparisons` | never assume a number of arms; mirrored by `apps/web/src/lib/roster.ts` |
| `cards/schedule.py` | the order of a run's samples and the two lines: `schedule_key`, `set_id`, `line_of`, `line_key`, `quantum_streams`, `line_streams`, `inflight_problem`; `SCHEDULE_VERSION = 2` | no random number generator; quantum replies never more than half the limit |
| `cards/statistical_plan.py` | the frozen analysis contract and its hash | `COMPARISON_VERSION` |
| `cards/design.py`, `design_schema.py`, `power.py` | hypotheses, problems, sample-size ratings, decision matrix version 3 (`VERDICT_RULES`; `VERDICT_RULES_V2` for a frozen plan) | mirrored by `apps/web/src/lib/design.ts` and `power.ts`; fixtures compare |
| `cards/endpoint_meta.py`, `token_limits.py`, `shelved.py`, `prerequisites.py`, `availability.py`, `estimates.py`, `eval_groups.py` | facts about evals kept outside the card snapshot (eval categories among them) | never move a `cards_hash` |
| `client/openai_client.py`, `sse.py`, `cancel.py`, `profiles.py` | streaming chat completions over httpx; external provider profiles | a stream without a finish reason is not a completed reply |
| `client/idle.py` | the idle rule: a silent stream waits while the engine keeps requests waiting | nothing retries a request; the client only keeps reading |
| `client/metrics.py` | `GET /metrics`, five vLLM names, `EngineQueueProbe`, `fetch_max_model_len` | reads, never acts |
| `client/anthropic_judge.py` | the Messages API judge client | the key is sent and never stored; the returned model id is recorded |
| `keys/verify.py`, `keys/secrets.py` | launch-key verification; the per-run `SecretBag` | keys live in memory only; `redact` on every outside text (inv. 3) |
| `accounts/service.py`, `usage.py`, `passwords.py`, `cli.py` | accounts, sessions, the usage ledger and quota, the operator CLI | digests only; `accounts.sqlite` is never deleted |
| `accounts/approvals.py` | the table `approvals`: request, decide, cancel, use, list, `usable` | expiry compared when asked; notes redacted; nothing on a timer |
| `assets/` | the asset store (`config/assets.yaml`): fetch, verify, read | a run never downloads |

### 8.2 Layer 1

| File | Job | Keep |
|---|---|---|
| `tier0/acquire.py` | token records from the engine's log, or the degraded API-logprob path; `read_resumes` | require a known log version; never approximate a missing `u` |
| `tier0/schema.py`, `records.py` | `Tier0Record` and its stored rows | |
| `tier0/table.py` | token records as columns (numpy) | values and term order equal to a loop over records (`test_token_table.py`) |
| `tier0/endpoints.py` | the token-stream measurements | |
| `store/paths.py` | every path under the data root; `safe_segment`; `registration_md` | no identifier escapes the root |
| `store/store.py`, `artifacts.py`, `frames.py` | `Store`, `RunStore`, append-only JSONL, zstd frames, `append_set_aside` | `update_run` under one lock; a damaged row is logged and counted |
| `store/schema.py` | `Run`, `GenerationRow`, `Taint`, `ResultFlag`, `Halt`, `JudgeRow`, `EngineSettings`, `KvBudget` | four taint kinds, no more; server-only fields stay on the server |
| `store/exclusion.py` | which samples the analysis leaves out | the one exclusion rule |
| `store/health.py` | the health summary of a run | counts and sentences only |
| `store/bundle.py` | the frozen study folder and the bundle stream | strip provider metadata and server-only fields |
| `store/quarantine.py`, `db.py` | move-never-delete; the SQLite index | (inv. 4) |
| `prereg/render.py`, `entropy_text.py`, `hashes.py` | the pre-registration, from the one template | may not import `analysis`; never promise what is not built (inv. 10) |
| `notify/mail.py`, `outbox.py`, `messages.py`, `watch.py` | SMTP transport, the retrying outbox, every text, the box watchdog | the password is read from its file at each send; `submit` never blocks or raises |

### 8.3 Layer 2

| File | Job | Keep |
|---|---|---|
| `runner/orchestrator.py` | the run: phases, dispatch, storing a reply, preemption counts. Methods moved whole as functions of `orch`: `reply.py` (one reply, the fallback rule), `lines.py` (the two lines and their streams), `check_feed.py` (what the Breaker is fed, the stop latch), `inspect_dispatch.py` (Inspect evals) | nothing regenerated because of what a reply says (inv. 11); storage order ends with the score row |
| `runner/headless.py` | `run_headless` | tests and scripts |
| `runner/control.py` | `RunControl`: start, pause, resume, abort, shutdown, `quiet`, `end_generation` | only explicit actions enter `running` |
| `runner/sample.py`, `config.py`, `entropy_probe.py`, `progress.py`, `events.py` | the small types around one reply, the runner's settings (no defaults for streams or priority), the event bus | slow viewers never slow generation |
| `runner/tasks.py`, `scoring.py`, `repair.py`, `preview.py` | task-module loader and `blind_sample`; the score row; repair of a torn sample; prompt preview | a scorer never sees the arm; a cut or unread reply is `None`, never 0 |
| `runner/judge_phase.py` | the judge phase | replies quoted with the run's nonce |
| `runner/group_phase.py`, `groups.py` | values over several replies | raises no flag, feeds no stop, excludes nothing |
| `runner/watchdog.py` | the run watchdog | measures; the Breaker decides; never aborts or resumes |
| `readiness/check.py`, `gate.py`, `probe.py`, `determinism.py`, `throughput.py`, `server_route.py`, `components.py`, `prerequisites.py`, `engine_sharing.py` | section 2.4 | reports are the server's own; prerequisites and engine cautions never refuse |
| `inspect_bridge/*` | Inspect evals in a child process, calls routed back to `dispatch` | importing the package never imports Inspect |
| `supervised/*` | sessions, boundary rule, observers, questionnaires, target draws | timers never start a session (inv. 6); an observer's token is never stored |
| `analysis/stats.py` | permutation tests, equivalence, replicate gap, estimates | a leaf; no test of a single arm or pair |
| `analysis/data.py`, `endpoints.py`, `mmd.py`, `told_actual.py`, `source_detection.py` | the stored data and every endpoint table | reads no flag, caution or stop |
| `analysis/decisions.py` | verdicts and `run-order.json` | imports cards and `analysis.stats` only |
| `analysis/fallback_report.py`, `schedule_report.py`, `partial.py` | what the rules and the schedule did; partial analyses | a partial analysis is never readable as a result |
| `analysis/study_module.py` | a study's own decision module, run in a child process: `find`, `check`, `registration`, `run_report`; the child's `main` | the server never imports a study module; a name, never a path |
| `analysis/figures.py`, `tables.py`, `manifest.py`, `narrative.py`, `run.py`, `cli.py` | output files, the number-checked narrative, the offline command | figures and numbers from scripts only (inv. 5) |
| `analysis/metrics_heavy/*` | embeddings, NLI, Vendi, SaGE | the only place for torch and transformers; lazy, CPU |

### 8.4 The API

| File | Job |
|---|---|
| `api/app.py` | `create_app`: the orchestrator factory (watchdog, notices, Inspect executor), the lifespan (orphans at boot, drain at shutdown, the generation lock's housekeeping) |
| `api/deps.py` | `AppState`; auth dependencies (session, admin, launcher, `Actor`, `run_actor`, `check_actor`, `ActingOn`, `HostRun`, observer); the per-launcher bucket of launches and readiness checks |
| `api/registry.py` | `LiveRun`, `RunRegistry`: one generating run at a time (across instances through the lock file), `at_rest`, orphan handling, what a resume does per phase |
| `api/approvals.py`, `api/routes/approvals.py` | the approval rule and its four routes |
| `api/routes/auth.py`, `admin.py` | accounts, linked key, e-mail, password, usage, storage, `GET /me/runs`; the admin's user list, switches and password reset |
| `api/routes/cards.py`, `models.py`, `estimates.py`, `config_parse.py`, `prereg.py`, `judge.py`, `health.py` | the open planning routes and `/api/health` |
| `api/routes/readiness.py`, `runs.py`, `events.py`, `run_health.py` | readiness, launch, control, keys, `GET /runs/{id}/compat`, SSE; the route `GET /runs/{id}/health` is in `runs.py`, and `run_health.py` holds its cached counts |
| `api/routes/analysis.py`, `studies.py` | analyse (with the study report); the public study pages, files, bundle, withdraw |
| `api/routes/sessions.py`, `api/session_runtime.py` | supervised sessions (host token only) |
| `api/gates.py`, `guards.py`, `ratelimit.py`, `reports.py` | who may spend engine time; body limit (2 MiB), known clients, SSRF check of custom models; token buckets (30 a minute, burst 10); issued readiness reports |
| `api/notices.py` | who is mailed about which run, and about which approval |
| `api/bundles.py`, `storage.py`, `usage.py`, `usage_views.py`, `sse.py`, `errors.py`, `schema.py` | bundle cache, disk use, the ledger glue, SSE framing and limits, the error envelope, wire models |

### 8.5 Outside the backend

| Path | Job |
|---|---|
| `evals/<id>.yaml`, `evals/<id>/` | 47 eval cards and their task modules (`build_items`, `build_messages`, `score`, optional `judge_prompt`, `group_scores`) |
| `evals/_shared/` | `parsing.py` (the one reader of replies), `judging.py` (quoting), `derived.py` |
| `config/` | `providers.yaml`, `models.yaml`, `questionnaires.yaml`, `assets.yaml` |
| `packages/contracts/` | generated TypeScript types, zod schemas and JSON files (`constants.json`: values the web tests compare); shared fixtures |
| `apps/web/src/lib/` | `api.ts` (typed client), `study-file.ts`, `problems.ts`, `design.ts`, `power.ts`, `roster.ts`, `panels.ts`, `run-events.ts`, `session.ts`, `host-token.ts` (`RunAuth`), `approvals.ts`, `results.ts`, `prereg.ts`, `docs.ts` |
| `apps/web/src/routes/` and `components/` | section 9 |
| `studies/` | section 2.1 |
| `scripts/` | `check.py` (the gate), the generators (`export_schemas.py`, `gen_design_fixtures.py`, `gen_checks_fixture.py`, `gen_evals_doc.py`, `gen_registry_canary.py`, `gen_smoke_study.py`, `gen_extra_locks.py`), `smoke.py`, `audit_endpoints.py`, `deploy.sh`, `rollback.sh`, `release.sh`, `install-extras.sh`, `pull-backup.sh`, `pilot-web.sh`, `rehearsal/` (the web app walked end to end on the stub engine: `rehearse.py`) |
| `infra/` | the systemd units (section 13), the env templates (`qr-llm-evals.env.example`, `qr-llm-evals-pilot.env.example`), `ENV_REFERENCE.md`, the backup script |

### 8.6 The sibling repos

As read at the commits in the header.

| Repo, file | Job |
|---|---|
| qr-sampler `engines/vllm/adapter.py` | the logits processor: validate, per-request state, sample each row, force one-hot; writes the engine file at start |
| qr-sampler `core/pipeline.py` | `sample_token`: temperature, fetch, amplify, select, log |
| qr-sampler `config/model.py`, `resolve.py`, `conditioning.py`, `log_args.py`, `presets.py` | every `qr_*` key, which are per-request, the presets |
| qr-sampler `entropy/qgrpc/`, `seeded.py`, `fallback.py`, `named.py` | the gRPC client with its circuit breaker, the in-engine Philox, the labelled fallback, named instances |
| qr-sampler `amplification/zscore.py`, `selection/selector.py` | the amplifier and the CDF inversion |
| qr-sampler `logging/token_log.py` | the per-request token log, version 2 |
| qr-sampler `engines/vllm/health.py` | `GET /health/entropy` as an ASGI middleware (passive); the `engine` block |
| qr-sampler `engines/vllm/scheduler.py`, `freeze.py` | the freeze scheduler, off, vLLM 0.24 only; no harness code reads it |
| qr-sampler `deployments/qr-server/` | the engine's and Qbert0G's systemd units, env template and config example |
| Qbert0G `server.py`, `gate.py` | three gRPC services (entropy, purity, qrng); the one request path; `API_LEVEL = 2` |
| Qbert0G `sources.py`, `devices.py`, `affinity.py` | the source router and provenance log; the cards and the ranked lock; one card per reply |
| Qbert0G `profiles.py`, `controls.py`, `baseline.py`, `fingerprint.py` | AES conditioning; the keyed PRNG controls; the frozen and sliding references |
| Qbert0G `accounting.py`, `database.py` | keys and usage in memory, written behind the request |
| Qbert0G `coherence.py`, `purity.py`, `integrators.py`, `cli.py`, `config.py` | the purity service and coherence monitor (not used by a study), the CLI, the config |
| Qbert0G `scripts/` | `characterise.py`, `record_pool.py`, `conditioning_check.py`, `throughput_check.py`, `draw_latency.py`, `fit_fingerprint.py`, `fit_markov.py`, `instrument_check.py`, `record_dump.py` |
| qr-llm-api `lanes.py`, `shaping.py`, `auth.py`, `app.py` | lanes to envelopes; the exact upstream body; the keys file and limits; the routes |
| qr-llm-owui `functions/_sources/qr_sampler_filter.py`, `compare_proxy.py` | the chat's envelope filter; the compare panes |

---

## 9. The web app, page by page

Routes are in `apps/web/src/App.tsx` (wouter, first match wins). Only the setup is in the main bundle; every
other page is its own lazy chunk. **No route has a guard**: the sign-in and admin checks are inside the
pages, and the server is the gate. One `QueryClient` (`retry: 1`, `staleTime` 15 s, no refetch on focus).

**Navigation** (`components/Nav.tsx`): Instrument `/`, Eval registry `/evals`, Methods
`/docs/determinism`; signed in adds **Runs** (`/account#runs`) and the username; an admin also gets
**Requests** (`/admin#requests`) with a badge when approvals are pending (`GET /approvals?state=pending`,
asked again on every navigation). There is no direct "Admin" link.

**Storage in the browser**: the session in `localStorage` (`qr-evals.session.v1`, with expiry and a
cross-tab event); the host token of a run in **`sessionStorage`** (per tab,
`qr-evals.host-token.v1.<runId>`); the study draft, the study-file mark, the observer token and name, a
saved live session and display settings in `localStorage`; provider keys in memory only, cleared after a
launch.

**The API base** (`lib/api.ts`, `apiBase`): `VITE_API_BASE` wins. Without it a dev server sends `/api` to its
own origin, which Vite proxies to the local backend `127.0.0.1:8830` (`vite.config.ts`); only a production
build defaults to `https://evals-api.entropic.science`. Production CSP (`public/_headers`) allows only that
origin.

| Route | Page | Shows | Calls (method → path) | Polls / SSE | Gated |
|---|---|---|---|---|---|
| `/` | `routes/configure/index.tsx` | the setup: header and title, `StudyBar` (load/save file, view switch), five steps (`steps.ts`: Compare, Measure, Design, Instruments only for a judged eval or supervised config, Review) or the study map (`?view=map`), estimate sidebar (local maths), All settings, determinism briefing; evals grouped and filterable by category | `GET /cards`, `GET /models` (once); `POST /config/parse` (file load); `POST /prereg/render` (Review step, debounced 400 ms); `POST /judge/check` ("Test the judge"); `GET /cards/{id}/items` (map, paged); launch dialog: `POST /estimates` (non-admins: will the start need an approval?), `POST /readiness`, `POST /prereg/render`, `POST /runs` | none | launch needs a session and no blocking problem; a judged eval needs the Anthropic key |
| `/login`, `/signup` | `routes/Auth.tsx` | username, password (10+ on signup), the api.entropic.science key on signup | `POST /auth/login`, `POST /auth/signup` | none | |
| `/account` | `routes/Account.tsx` | **Your runs** (+ **Your requests**), usage (balance, quota "No limit" or meter, by kind/source/day/run), storage with bundle links, notice address, linked key, password, "All accounts" for an admin | `GET /me/runs`, `GET /approvals`, `GET /me/storage`, `GET /me/usage`; `POST /me/key`, `POST /me/email`, `POST /me/password`, `POST /auth/logout` | none | signed in |
| `/admin` | `routes/Admin.tsx` (+ `AdminRequests`) | **Requests** (pending with facts, answer field, Approve/Refuse; answered in the last 30 days), accounts (tokens, outstanding, storage, quota field: whole number ≥ 1 or empty, enable/disable, reset password), prices, disk | `GET /admin/users`, `GET /approvals`, `POST /approvals/{id}/decision`, `POST /admin/users/{id}`, `POST /admin/users/{id}/password`, `POST /admin/users/{id}/settle` | requests again every 30 s | admin (in the page; the server enforces) |
| `/runs/:runId` | `routes/Run.tsx` | output health, stop notice (with the approval sentence), keys form, notices, taints, **control bar** (Start/Abort, Pause/Abort, "Pausing…" with Abort only, Resume/Abort by state; `ApprovalAsk` or "Approved by an admin until …"), **withdraw** form, readiness panel (engine sharing, KV cache), the compatibility line (`CompatLine`), progress grid, recent activity; banners (withdrawn, stale pre-registration, quota spent, keep your own copy) | `GET /runs/{id}` (with `RunAuth`), `GET /runs/{id}/health`, `GET /runs/{id}/compat`; `POST /runs/{id}/control`, `/analyse`, `/keys`; `POST /studies/{id}/withdraw`; `POST /approvals`, `POST /approvals/{id}/cancel` | **every 30 s** until `complete`/`aborted`; SSE `/runs/{id}/events` (a `run.state` or `check.stopped` event re-reads both) | every action only when the server says `can_control`; a signed-out visitor is asked to sign in |
| `/runs/:runId/live` | `routes/Live.tsx` | the host console of a supervised session: briefing, intention, console (stream panes, timer, break, refocus, questionnaire, presence, join link) | `GET /runs/{id}` (no auth), `POST /runs/{id}/sessions`, `POST /sessions/{id}/control`, `POST /sessions/{id}/presence` (+ `left`), `POST /sessions/{id}/questionnaire` | presence every 15 s; SSE | the host token of this tab |
| `/s/:joinCode?session=` | `routes/Join.tsx` | the observer: briefing, identity, pre questionnaire, viewer, post | `POST /sessions/{id}/join`, `/questionnaire`, `/presence` (15 s, and a keepalive `fetch` on leaving) | SSE | none |
| `/prereg` | `routes/Prereg.tsx` | the draft pre-registration of the setup's study (or `?c=`), hash ledger, download; the browser re-hashes the Markdown and refuses to show a mismatch | `POST /prereg/render` (debounced 250 ms) | none | |
| `/studies/:studyId` (+ `/prereg`, `/data`) | `routes/studies/Study.tsx` | three tabs: results (run and analysis picker; verdicts and comparison rows for a study with a design, estimates for one without; **the study's own report**; schedule report by line; output health; provenance; figures; narrative; manifest; partial warning), pre-registration, data and licence; downloads (bundle, slim bundle, `prereg.md`, `registration.md`, `LICENSE-data`) | `GET /studies/{id}`, `.../analysis/{aid}/index`, tables (6 at a time), `narrative.md`, study-report files, `prereg.md`, `GET /runs/{runId}/health`; figures and downloads are plain URLs | none | public |
| `/evals`, `/evals/add` | `routes/Evals.tsx`, `EvalsAdd.tsx` | the registry from the generated contracts, by category; the add-an-eval guide | none | none | |
| `/docs`, `/docs/*` | `routes/Docs.tsx` | the bundled `docs/*.md` (`lib/docs.ts`); the index lists every one | none | none | |
| anything else | `routes/NotFound.tsx` | 404 | | | |

Calls outside `lib/api.ts`: `lib/results.ts` (study files), the leave beacon of `Join.tsx`, and plain links
for bundles, figures and documents.

What a researcher does, page by page, for the smoke: sign up (`/signup`, with the api key the operator
issued) → `/` "Load study file" (`smoke.yaml`) → Review → "Generate pre-registration" (`/prereg`) → "Launch
run" (judge key in the Keys panel; readiness; freeze) → `/runs/:id` Start → watch, Pause/Resume; after a stop
"Ask an admin" → `/runs/:id` "Analyse on the server" → `/studies/:id` (verdicts, the study's own report,
`registration.md`, bundle). Everything is in the web app; nothing needs a shell.

---

## 10. Contracts between the repos

### 10.1 Harness to engine (HTTP, loopback `:8000`)

| What | Direction | Contract |
|---|---|---|
| `POST /v1/chat/completions` | harness → engine | OpenAI-compatible body; `priority`; `vllm_xargs` with the envelope of section 3.1. The engine answers `400` for an unknown or infrastructure `qr_*` key and for a retired conditioning key |
| `qr_request_id` | harness → engine | `^[A-Za-z0-9][A-Za-z0-9._:/@=+-]{0,199}$`, no `..`; `<run_id>:<sample_ref>`, with `@<attempt>` for a regenerated reply. The reply's identity at Qbert0G and the token log's file name |
| `qr_request_class` | harness → engine → Qbert0G | `research` or `interactive`; any class but `research` is rank 0 on a card |
| Token log | engine → harness, a shared directory | `QR_TOKEN_LOG_DIR` of the engine equals `QR_EVALS_TOKEN_LOG_DIR`; layout version 2; the harness refuses another. A header that names a request refuses a log written for another |
| `GET /health/entropy` | harness → engine | `tcp_ok`, `rpc_ok`, `summary`, `fallback_count`, `last_source_used`, `primary_name`, `sampler {currently_degraded, age_s}` (and the entropy source's last refusal where the sampler reports one), `updated_at`, `age_s`, `perf`, optional `gate`, `sampler_version`, `token_log_version`, `entropy_server {api_level, version}` (null until the server answered), **`engine {max_num_seqs, scheduling_policy, freeze}`** (null until a sampler is built) |
| `GET /health` | harness, both watchdogs → engine | liveness (vLLM's own) |
| `GET /metrics` | harness → engine | vLLM's Prometheus text; the harness reads five names (section 6). qr-sampler does not touch it |
| `GET /v1/models` | harness → engine | the context length (`max_model_len`) readiness compares with the study's longest request |

Version gates: an arm is unavailable when `token_log_version` is not 2, or when a server-drawn arm meets an
entropy server below `api_level` 2. A qr-sampler that does not write the token log's layout version 2 is
refused, so the engine is updated **before** the harness.

### 10.2 Engine to entropy server (gRPC, unix socket)

The AES handover's `spec.md` section 2 is normative. In short:

| Field | Sender | Meaning |
|---|---|---|
| header `api-key` | qr-sampler | authenticates and **selects the route** (pool, card or control) |
| metadata `qr-conditioning`, `-key`, `-discard-bits` | qr-sampler | `aes128`, 32 hex, 64 to 120 in whole bytes; absent means raw |
| metadata `qr-conditioning-applied` | Qbert0G | the canonical string of what was applied; required by the sampler |
| `bytes_needed`, `reply_id`, `token_index` | qr-sampler | the draw, the reply's identity, the position |
| `seed`, `has_seed` | qr-sampler | keys a PRNG control; the answer must say `keying == "seed"` |
| `request_class` | qr-sampler | `research` is rank 1 on a card, everything else rank 0 |
| `reference`, `device` | qr-sampler | raw arms only: `ideal`, `frozen`, `sliding`; a card pin |
| `end_of_reply` | qr-sampler | releases the reply's card; sent only to `api_level >= 2`, best effort |
| `device_id`, `api_level` (2), `server_version` | Qbert0G | the serving card or control; the contract level; the package version |
| `ref_*`, `z_frozen`, `z_sliding` | Qbert0G | the reference applied and both z values |

A missing confirmation makes the token a labelled fallback; it is never used silently. The keyed generator
(Philox, counter `[0,0,0,position]`) is the same in both repositories; the AES handover's
`contract-vectors.json` pins it and must never be edited.

### 10.3 Harness to qr-llm-api

| What | Contract |
|---|---|
| Keys file `/etc/qr-llm-api/api-keys.json` | entries `{name, key_sha256, rpm, concurrency, priority, models, class, disabled}`; the harness reads it (group access restored by `qr-llm-evals-keys-perms.path`) and never writes it |
| Probe mode | one `max_tokens: 1` request on the PRNG lane to `:8820`; the API has no key-verification endpoint |
| The tunnel | qr-llm-api's `cloudflared` carries `evals-api.entropic.science` to `:8830`; configured in the Cloudflare dashboard |

### 10.4 Backend to web app

| What | Contract |
|---|---|
| Wire types | pydantic models in `api/schema.py`, `models/schema.py`, `store/schema.py`, exported by `scripts/export_schemas.py` to `packages/contracts/src/generated`; the gate fails on drift |
| Values | `constants.json` (generated): `UNCONFIRMED_MARK`, the conditioning defaults, the readiness and approval durations, and others the web tests compare |
| Mirrored logic | `cards/power.py` ↔ `lib/power.ts`; `cards/design.py` ↔ `lib/design.ts`; `cards/arm_roles.py` ↔ `lib/roster.ts`; compared through `packages/contracts/fixtures/*.json` |
| Mirrored lists | `PROBLEM_CODES` ↔ `REGISTRY_CODES`; `INCONCLUSIVE_REASON_TEXT` ↔ `REASON_TEXT` |
| Study file | what `lib/study-file.ts` writes, `POST /config/parse` reads back with the same hash |
| Release | the web app is built from branch `release`, which `scripts/release.sh` moves only after the box runs the same commit |

---

## 11. Every setting and where it is set

### 11.1 The harness: `/etc/qr-llm-evals/qr-llm-evals.env` (and `pilot.env`)

Read only by `config.py` (`load_settings`); `infra/ENV_REFERENCE.md` has exactly 39 rows and agrees on every
default. The env template is `infra/qr-llm-evals.env.example`. The pilot instance's file
(`/etc/qr-llm-evals/pilot.env`) is the service's file with the four lines of
`infra/qr-llm-evals-pilot.env.example` appended: the port, the data root, CORS and the public URL
(`docs/SETUP_GUIDE.md`, "A pilot instance").

| Variable | Default (code) | Template | Note |
|---|---|---|---|
| `QR_EVALS_VLLM_ORIGIN`, `_EDGE_ORIGIN` | `http://127.0.0.1:8000`, `:8820` | same | |
| `QR_EVALS_KEY_VERIFY`, `_KEYS_FILE` | `file`, `/etc/qr-llm-api/api-keys.json` | same | |
| `QR_EVALS_MAX_ACTIVE_RUNS_PER_KEY` | 1 | 1 | |
| `QR_EVALS_MAX_INFLIGHT` | 12 | 12 | 6 quantum, 6 pseudo-random; must not exceed the engine's slots |
| `QR_EVALS_PRIORITY` | 100 | 100 | research after every person |
| `QR_EVALS_SESSION_PRIORITY` | 0 | 0 | |
| `QR_EVALS_JUDGE_CONCURRENCY` | 4 (1 to 16) | 4 | |
| `QR_EVALS_TOP_LOGPROBS` | 20 | | |
| `QR_EVALS_FREEZE_MAX_S` | 0 (no limit) | | bounds a wait in the engine's queue |
| `QR_EVALS_SHUTDOWN_DRAIN_S` | 60 | | |
| `QR_EVALS_SIGNUP_ENABLED`, `_ALLOW_KEY_LAUNCH` | 1, 0 | same | |
| `QR_EVALS_PRICE_QRNG_INPUT`, `_OUTPUT`, `QR_EVALS_PRICE_PRNG_INPUT`, `_OUTPUT` | 20, 80, 5, 20 | | |
| `QR_EVALS_SESSION_TTL_HOURS` | 168 | 168 | |
| `QR_EVALS_DATA_DIR`, `_ASSETS_DIR` | `/var/lib/qr-llm-evals`, `/var/lib/qr-llm-evals-assets` | same | pilot: `/var/lib/qr-llm-evals-pilot/data` |
| `QR_EVALS_GENERATION_LOCK` | unset (this instance is alone) | `/run/qr-llm-evals-generation/generating.lock` | shared by the main service and the pilot |
| `QR_EVALS_TOKEN_LOG_DIR` | unset | empty | must equal the engine's `QR_TOKEN_LOG_DIR` |
| `QR_EVALS_TIER2_REPLAY_ACTIVE` | 0 | 0 | |
| `QR_EVALS_MAIL_ENABLED` | 0 | 0 (the Resend block commented out) | |
| `QR_EVALS_SMTP_HOST`, `_PORT`, `_USER` | none, 587, none | commented | |
| `QR_EVALS_SMTP_PASSWORD_FILE` | none | commented | the file `0640 root:qr-llm-evals`, the folder `0710 root:qr-llm-evals`; deploy and preflight check it |
| `QR_EVALS_MAIL_FROM`, `QR_EVALS_ADMIN_EMAIL` | none | commented | |
| `QR_EVALS_PUBLIC_URL` | `https://evals.entropic.science` | set | pilot: `http://localhost:5173` |
| `QR_EVALS_WATCH_UNITS`, `_WATCH_STATE_FILE` | the harness, engine, Qbert0G and backup units; `/var/lib/qr-llm-evals-watch/state.json` | | |
| `QR_EVALS_BIND_HOST`, `_BIND_PORT` | `127.0.0.1`, 8830 | same | pilot: 8831 |
| `QR_EVALS_CORS_ORIGINS` | the web app and `http://localhost:5173` | the web app only | pilot: `http://localhost:5173` |
| `QR_EVALS_LOG_LEVEL` | `INFO` | `INFO` | |
| `QR_EVALS_COMMIT` | unset | | written by the deploy into `release.env` |

With mail on, the service refuses to boot unless the host, the sender and the admin address are set (and
the password file when a user is). Never set here: `QR_PRESET`, `QR_ENTROPY_SOURCE_TYPE`, `QR_FALLBACK_MODE`,
`QR_GRPC_*`, any provider key.

### 11.2 Constants of the harness (code, not configuration)

No study, card or env setting changes these.

| Constant | Value | File |
|---|---|---|
| `CHECKS_VERSION` (= `JUDGE_READER_VERSION`) | 10 | `cards/result_checks/catalogue.py` |
| Fallback rule: share, replies | 1% (exactly 1% kept), 3 (`REPLY_ATTEMPTS`) | `cards/result_checks/catalogue.py` |
| Stop-rule thresholds | section 2.7 | `cards/result_checks/catalogue.py` |
| Watchdog: interval, engine unreachable, entropy degraded, no progress, queue allowance, disk | 15 s, 120 s, 120 s, 300 s, 1,800 s, 10 GiB | `cards/result_checks/catalogue.py` |
| `SCHEDULE_VERSION`, `SCHEDULE_PREFIX` | 2, `qr-evals-schedule/1:` | `cards/schedule.py` |
| `MATRIX_VERSION` (decision matrix), `COMPARISON_VERSION` | 3, 2 | `cards/design.py`, `cards/statistical_plan.py` |
| Readiness report's age | 30 minutes | `readiness/gate.py` |
| `SPARE_SLOTS`, `PROMPT_ALLOWANCE`, `PEOPLE_TOKENS` | 4, 500, 32,000 | `readiness/engine_sharing.py` |
| `PILOT_FREE_TOKENS` | 5,000,000 | `api/approvals.py` |
| `APPROVAL_VALID`, `NOTE_MAX` | 72 h, 2,000 | `accounts/approvals.py` |
| `SUPPORTED_LOG_VERSIONS` | `{2}` | `tier0/acquire.py` |
| `UNIFORM_BYTE_STD`, `POPULATION_MEAN` | 73.90027063549903, 127.5 | `models/envelope.py` |
| `DEFAULT_DISCARD_BITS`, `STANDARD_DRAW_BYTES` | 88, 25,600 | `models/schema.py` |
| `DEFAULT_MAX_INFLIGHT`, `DEFAULT_PRIORITY`, `DEFAULT_JUDGE_MODEL` | 12, 100, `claude-haiku-5-5` | `config.py` |
| `MAX_TOKENS_CEILING` = `TOKEN_LIMIT_MAX` | 64,000 | `models/schema.py`, `cards/token_limits.py` |
| Decision module timeouts | 120 s (check, registration), 4 h (report) | `analysis/study_module.py` |
| Rate limits | 30 a minute with a burst of 10 (`ratelimit.py`); launches and readiness checks per launcher: 10, then one a minute; analysis per run: 3, then one every 10 minutes | `api/ratelimit.py`, `api/deps.py` |
| Body limit, SSE limits | 2 MiB; 256 a run, 32 a client, 1,024 in all | `api/guards.py`, `api/sse.py` |
| Stream read timeout | 600 s | `client/openai_client.py` |

### 11.3 Per study (the study file, frozen at the first launch)

`arms[]` (source, sampling, `study_seed`, `epsilon`, `observer_mode`, `entropy`), `cards[].overrides`
(`items`, `k`, `max_tokens`), `design` (claim, confirmatory outcomes, alpha, margins, sensitivity ε),
`conditioning` (`mode`, `key`, `discard_bits` 88, `draw_bytes` 25,600, and for raw: `reference`,
`window_draws`, `fingerprints`, `card`), **`decision`** (`module`, `settings`: the thesis study's tolerance,
tolerance alpha, margins and the rest; frozen with the study), `judge` (model, thinking),
`narrative_model`, `supervised`, `seeds`, `expectations`.

### 11.4 The engine and the entropy server, the API and the chat

These are settings of the sibling repositories, as read at the commits in the header; the box's own values
are in the operator's records, not in this repository. Where a value matters to the harness:

- **qr-sampler** (`/etc/qr-server/qr-server.env` and the unit): the number of slots
  (`SHARED_MAX_NUM_SEQS`, `--max-num-seqs`) must be the study's streams plus four;
  `--scheduling-policy priority`; `QR_TOKEN_LOG_DIR` must equal `QR_EVALS_TOKEN_LOG_DIR`;
  `QR_ENTROPY_SOURCE_INSTANCES` names the three `qbert_prng_*` instances, each with its own key;
  `QR_QRNG_MAX_BYTES_PER_REQUEST` is a startup warning against the process default and never a cap on a
  request; the process defaults of per-request keys (`QR_SAMPLE_COUNT` 4,800, `QR_CONDITIONING_DISCARD_BITS`
  80, …) never reach a study, because the envelope sends every one.
- **Qbert0G** (`/etc/qbert0g/qbert0g.config.yaml`): `limits.max_bytes_per_request` counts **raw** bytes and
  must be at least 81,920 for the default draw; `provenance.keep_files` sets how many draws the log keeps;
  one API key for the pool, one for each control; `failover_enabled`; `conditioning.*`.
- **qr-llm-api** (`/etc/qr-llm-api/qr-llm-api.env`): `QR_API_MAX_INFLIGHT`, `QR_API_DEFAULT_RPM`,
  `QR_API_DEFAULT_CONCURRENCY`, `QR_API_DEFAULT_PRIORITY`, `QR_API_ENTROPY_CONDITIONING`,
  `QR_API_CONDITIONING_DISCARD_BITS` (80), the keys file with a `priority` and `class` per key, and
  `TUNNEL_TOKEN` in `cloudflared.env`.
- **qr-llm-owui** (`/etc/qr-llm-owui/qr-llm-owui.env`): `QR_CHAT_PRIORITY`, the conditioning settings of its
  filter, `VLLM_LOCAL_URL`.

### 11.5 The web app and Cloudflare

Build variables: `NODE_VERSION=24`, `PNPM_VERSION`, `VITE_API_BASE=https://evals-api.entropic.science`.
Production branch: `release`. `wrangler.jsonc` serves static assets only (SPA fallback). The public
hostnames of the tunnels are dashboard settings.

---

## 12. Where each invariant is enforced

`AGENTS.md` holds the invariants and the table of which test fails when one breaks; this section adds the
code that enforces each. Test names were found in the repository; none was run for this map.

| # | Invariant | Enforced in | Tests |
|---|---|---|---|
| 1 | The harness owns the sampling envelope | `models/envelope.py` (`build_envelope`, `build_request_body`, `validate_overrides`, `REFUSED_QR_KEYS`, `EQUIVALENCE_KEYS`, `equivalence_violations`); readiness step 3; `models/schema.py` (88 bits); web `routes/configure/fields/compare.tsx` (`FILE_ONLY_SOURCES`) | `test_envelope.py`; `test_invariants.py` (only the bent control arm carries a reference mean; a launch cannot carry a sampling key; every request carries the harness's envelope); `test_study_files.py`; web `components/study/panels/panels.test.tsx`, `lib/file-only-studies.test.tsx`, `lib/panels.test.ts` |
| 2 | Never label PRNG output as quantum | `models/provenance.quantum_claim`; `cards/result_checks` (`entropy_tally`, `fallback_verdict`); `runner/reply.py`; `store/store.append_set_aside` | `test_schemas.py::test_provenance_quantum_only_for_clean_qrng`; `test_provenance.py`; `test_fallback_rule.py`; web `components/run/ProvenanceBadge.test.tsx` |
| 3 | Never persist keys | `keys/secrets.SecretBag` (`redact`); `logging_utils.redact`, `SecretFilter`; `SERVER_ONLY_RUN_FIELDS`; `store/bundle` stripping; `accounts/service.py` (digests); `accounts/approvals.py` (notes redacted); `notify/mail.py` (password file) | `test_run_secrets.py`; `test_invariants.py` (no key of a whole run reaches a file, an event or the bundle); `test_accounts.py::test_database_holds_no_plaintext_secret`; `test_notify_mail.py`; `test_api_notices.py`; `test_approvals.py` |
| 4 | Never `rm` paid-for artifacts | `store/quarantine.py`; only `api/bundles.py` (`BundleCache`) and `assets/fetch.py` delete; `infra/qr-llm-evals-backup.py` (the copy only grows) | `test_store.py` (`test_store_package_never_deletes`, `test_quarantine_moves_never_deletes`); `test_invariants.py`; `test_backup.py` |
| 5 | Figures and statistics from scripts | `analysis/narrative.verify_numbers`; the route's gate in `api/routes/analysis.py` | `test_narrative.py`; `test_invariants.py` (a narrative with a number of its own is withheld) |
| 6 | Timers never start a session | `supervised/session.py`, `boundary.py`; `runner/control.py`; `api/routes/runs.control_run` (only `start` and `resume` enter `running`; an approval never acts); the watchdogs only pause or report | `test_supervised.py`, `test_session_integration.py`; `test_invariants.py` (who may start or resume); web `components/run/ControlBar.test.tsx`, `components/supervised/supervised.test.tsx` |
| 7 | Generated files are generated | the gate rows `schemas` and `evals-doc` (`--check` of each generator) | `test_gate.py`, `test_design_parity.py`, `test_study_files.py`, `test_audit_endpoints.py`; web `lib/study-file.test.ts`, `lib/backend-parity.test.ts` |
| 8 | Every env var has a row | `config.py` | `test_env_reference.py`; `test_invariants.py` |
| 9 | Every run records its compatibility key | `cards/compat.py`; `Run.compat` written at start; `Orchestrator.start_refusals`; `GET /runs/{id}/compat` | `test_compat.py`; `test_api_run_health.py::test_run_compat_route`; `test_lines.py::test_a_run_whose_key_names_other_checks_and_another_schedule_is_refused`; web `CompatLine.test.tsx` |
| 10 | Never promise what the harness does not do | review; `docs/ANALYSIS_PLAN.md` ("Limits of designed studies", "What the checks do not do") | named sentences only: `test_prereg.py`, `test_docs_result_checks.py`, `test_docs_eval_requirements.py` |
| 11 | A flag is not an exclusion, a stop is a pause | `store/schema.TaintKind` (four); `store/exclusion.excluded_refs`; `cards/result_checks` (`Breaker`, `fallback_verdict`); `Orchestrator.stop_for`; `runner/watchdog.py` | `test_docs_result_checks.py`; `test_run_stops.py`; `test_watchdog.py`; `test_fallback_rule.py`; `test_invariants.py`; `test_layering.py` |

Rules built since 14 December, and their tests:

| Rule | Code | Tests |
|---|---|---|
| Two lines, at most half quantum | `cards/schedule.py`, `runner/lines.py` | `test_lines.py`, `test_schedule.py`, `test_independent_streams.py` |
| Engine sharing | `readiness/engine_sharing.py`, `client/metrics.py`, `client/idle.py` | `test_engine_sharing.py` |
| Admin approval | `api/approvals.py`, `accounts/approvals.py` | `test_approvals.py`; web `ControlBar.test.tsx` |
| Who may control a run | `api/deps.py` (`Actor`) | `test_run_control.py` |
| No default budget | `accounts/usage.py` | `test_usage.py` |
| Mail password permissions | `scripts/rollback.sh` (`check_mail_secret`), `preflight.check_mail` | `test_infra.py::test_the_deploy_refuses_mail_whose_password_file_is_set_wrong`; `test_api.py` |
| Pilot unit and generation lock | `infra/qr-llm-evals-pilot@.service`, `scripts/pilot-web.sh`, `file_lock.py`, `api/registry.py` | `test_infra.py`; `test_one_generating_run.py` |
| Decision module in a child process | `analysis/study_module.py` | `test_study_module.py`, `test_thesis_study.py`, `test_thesis_launch.py` |
| One generating run at a time | `RunRegistry.entering` | `test_one_generating_run.py` |
| Readiness at most 30 minutes old | `readiness/gate.py` | `test_run_lifecycle.py`, `test_api.py` |
| A pause stored only when no reply is in flight | `runner/control.py`, `api/registry.py` | `test_lines.py`, `test_runner_rules.py`; web `ControlBar.test.tsx` |
| A release with other result checks refused while a run waits | `preflight --checks`, `scripts/rollback.sh` | `test_operations_cli.py`, `test_infra.py` |

Also enforced by test: the layering (`test_layering.py`), one definition of each shared helper
(`test_shared_helpers.py`), the module split (`test_module_layout.py`), no forbidden import (`openai`,
`vllm`, `modal`), and that no tracked file is a result or a key (`test_hygiene.py`). Counts at this commit:
149 top-level backend test files with about 2,100 test functions, 77 web test files. Skips are conditional
(live tests without `--run-live`, POSIX-only, Unix sockets, optional extras).

---

## 13. Operations

### 13.1 The gate

`python scripts/check.py`: lint (ruff) → format → types (mypy) → security (bandit) → tests (pytest with
`-n auto --dist loadfile` against `backend/tests/stub_engine.py`) → schemas (the generators with `--check`) →
evals-doc → web (typecheck, lint, vitest, build) → smoke (`scripts/smoke.py`). CI runs the same rows. Under
a second suite on the same machine the timing-sensitive tests can fail.

### 13.2 Deploy and release

- **`scripts/release.sh`** (operator's machine): carries a pushed commit to the box as a git bundle, runs
  the deploy there, reads back the commit the box runs, and only then moves the branch `release`.
  `--dry-run`, `--rollback`, `--web`, `--force`, `--allow-checks-change`.
- **`scripts/deploy.sh`** (on the box, root): refuses a dirty tree and, without `--force`, a backend that is
  working on a run; checks the mail password file right after taking its lock (`check_mail_secret` in
  `scripts/rollback.sh`); refuses a release with other result checks while a run of a study with a design or
  conditioning block waits, unless given `--allow-checks-change`; archives the commit to
  `/opt/qr-llm-evals/releases/<UTC>-<commit>/`, builds a venv from the hashed lock files, runs the preflight
  as the service user, flips `current`, restarts, and checks `/api/health` for the exact commit. On failure it
  restores the previous release.
- **`scripts/rollback.sh`**: back to `previous`. Code only, never data.
- **Order across repos**: Qbert0G only if changed → qr-sampler and the engine → API and chat only if changed
  → the harness. Restarting the engine interrupts every tenant.

### 13.3 The units

| Unit | Runs | Notes |
|---|---|---|
| `qr-llm-evals.service` | `entrypoint` as `qr-llm-evals`, `ExecStartPre` the preflight, `EnvironmentFile` the env and `current/release.env` | strict sandbox, `UMask=0077`, `TimeoutStopSec=120` above the 60 s drain, `Restart=on-failure`, `RuntimeDirectory=qr-llm-evals-generation` |
| `qr-llm-evals-pilot@<release>.service` | the same from `/opt/qr-llm-evals/releases/<release>/`, `pilot.env`, `StateDirectory=qr-llm-evals-pilot` | no `[Install]` (cannot be enabled), `Restart=no`; the same runtime directory for the generation lock |
| `qr-llm-evals-watch.service` + `.timer` | `python -m qr_llm_evals.notify watch`, every 2 min | oneshot |
| `qr-llm-evals-backup.service` + `.timer` | `/usr/local/sbin/qr-llm-evals-backup` as root, 03:30 | |
| `qr-llm-evals-keys-perms.path` + `.service` | restores the group's read access to the API's keys file | |
| `qr-llm-evals-sandbox.socket` + `@.service` | livecodebench's scoring worker, `DynamicUser`, no network | |

### 13.4 The pilot instance

A second backend on the box for a trial that must not touch the service's data: the acceptance canary. It
runs one named release folder, on port 8831, with `/etc/qr-llm-evals/pilot.env` and its own data root
`/var/lib/qr-llm-evals-pilot/data` (its own `accounts.sqlite`: the operator creates an account there). It has
no public hostname. The operator runs `bash scripts/pilot-web.sh` on his machine: an SSH forward
`localhost:8831 → qr:127.0.0.1:8831` (`ExitOnForwardFailure`), a wait until `/api/health` answers, then
`VITE_API_BASE=http://localhost:8831 pnpm --filter @qr-evals/web dev`; both stop together. He signs in at
`http://localhost:5173` and types his judge key into the launch dialog; it passes through no file. The two
backends cannot generate at the same time: they take the same lock file. Steps: `docs/SETUP_GUIDE.md`,
"A pilot instance".

### 13.5 Backup

`infra/qr-llm-evals-backup.py`, nightly at 03:30 as root, standard library only: `accounts.sqlite` (online
backup, integrity check), both `/etc` folders, the run artifacts of the service and of the pilot instance,
the engine's settings, Qbert0G's provenance log, and operator-placed assets, to `/var/backups/qr-llm-evals` on
the same disk. The copy of the runs only grows; an appended file (`.jsonl`, `.jsonl.zst`) is appended to, a
changed file's old copy is moved to `changed-<stamp>/`. `scripts/pull-backup.sh` takes it off the box. It is
a guard against a mistake, not against losing the disk.

### 13.6 Two watchdogs and the mail

| | Run watchdog | Box watchdog |
|---|---|---|
| Where | a thread beside each running run (`runner/watchdog.py`) | `python -m qr_llm_evals.notify watch`, a timer every 2 minutes (`notify/watch.py`) |
| Looks at | the engine's health, its entropy check, the engine's queue, token progress, the data disk | the harness, the engine, the entropy check, the configured units, the data disk |
| Does | hands a measurement to the Breaker; a rule that fires pauses the run | mails the operator once when an incident begins (two failed passes) and once when it ends |
| Never | aborts, cancels a request, resumes | restarts, resumes, deletes |

Notices (`api/notices.py`, texts in `notify/messages.py`) go to the admin address and to the launching
account's address, if it gave one: a stop (`halt`), `complete`, `needs_keys`, an unexpected failure, quota
spent, a run a restart interrupted (`orphaned`); and, without a run id, an approval request (to the admin
address and every admin account with an address) and its answer (to the requester). They wait in the outbox
(`notify/outbox.py`), are retried, and what became of each run notice is shown on the run page. A notice
never changes a run. Mail is off until `QR_EVALS_MAIL_ENABLED=1`; `python -m qr_llm_evals.notify test`
sends one test mail. The password file must be `0640 root:qr-llm-evals` in a folder `0710
root:qr-llm-evals` (`docs/SETUP_GUIDE.md`, "Notices by mail"); deploy and preflight refuse anything else.

### 13.7 Other operator commands

`python -m qr_llm_evals.preflight [--runs | --cards | --checks]`, `python -m qr_llm_evals.accounts.cli …`
(make-admin, quotas: a number or `none`), `python -m qr_llm_evals.assets list | fetch | verify`,
`python -m qr_llm_evals.store reindex`, `python -m qr_llm_evals.runner.groups <run_id>`,
`python -m qr_llm_evals.analysis <bundle>`, the thesis scripts (`thesis_report.py`, `thesis_launch.py`,
`thesis_dry_run.py` with `settings.json`), `scripts/rehearsal/rehearse.py`, and in Qbert0G
`qbert0g keys | sources | profiles | coherence`.

---

## 14. Still open

What the code, the documents and the study files say is not done:

| Item | State | Where |
|---|---|---|
| The full study's evals, sizes, hypotheses and statistics | `studies/thesis_prompt_or_physics/study.yaml` holds `TO_BE_CONFIRMED` in its `expectations`, so `POST /runs` refuses it; the smoke files are the runnable versions | the study's owner |
| Evals that no run can produce | `cards/shelved.py` lists them (for example `target_hit_ranking`: no generation of its own, so the judge phase never asks for a ranking); `studies/thesis_prompt_or_physics/smoke.yaml` names what it leaves out and why | `cards/shelved.py` |
| Engine throughput and the Qwen4 upgrade | planned, not built | `docs/IMPROVEMENTS.md` |
| Group outcomes, outcomes that are one value per arm, and other things the harness does not compute | listed so no page promises them | `docs/ANALYSIS_PLAN.md`, "Limits of designed studies" and "What the checks do not do" |
| Supervised sessions take the host token only | an account's session does not open a session console; not checked whether this is meant to stay | `api/routes/sessions.py` |
| A judge key saved to the account | built on the branch `saved-judge-key`, not merged | the owner |
| The memory a full run's decision report needs | not measured | `analysis/study_module.py` |

The table lists the open items found in the code, the study files and `docs/IMPROVEMENTS.md`; it is not a
scan of every document.

---

## 15. Audit

The audit is done: its findings are fixed, or are stated as limits in `docs/ANALYSIS_PLAN.md`, or are in
section 14.

---

## 16. What this map does not verify

- **Nothing was run.** Every statement is from reading code, documents and study files at `e6a1ce8`.
  Constants, defaults, environment variables, routes and module paths were compared with the code; test names
  were found, not run.
- **The sibling repositories** were not re-read since the commits in the header. Whether their later changes
  (a larger default request cap in Qbert0G, `request_id` in qr-sampler's token-log header and a refusal that
  does not open the circuit, a people's context cap in qr-llm-api) are merged and deployed is not known here.
  Sections 3, 6, 8.6, 10.1 to 10.3 and 11.4 describe them as read.
- **The box**: the values the services run with (slots, priorities, limits, the engine's unit, mail, the
  backup's schedule on disk) are not in this repository and were not checked.
- **The Cloudflare dashboard** (the tunnels' public hostnames, the Worker's production branch) was not looked
  at.
- **The memory and time of the thesis decision report on a full run** are not measured.
- **Line counts and test counts** are those of this commit and move with every change.
- **The Mermaid diagrams** were checked by reading their syntax, not by rendering them: `mermaid-cli` was
  not available offline.
