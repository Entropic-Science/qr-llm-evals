# Repository Guidelines — qr-llm-evals

`qr-llm-evals` is the **pre-registered research harness** behind
[evals.entropic.science](https://evals.entropic.science): a Python 3.11 FastAPI
backend on the `qr-server` box (loopback `:8830`, reached at
`evals-api.entropic.science` through qr-llm-api's cloudflared tunnel) plus a
static React SPA served as Cloudflare Workers static assets (`wrangler.jsonc`).
It compares **quantum-random** token sampling (hardware QRNG via
qr-sampler) against **seeded pseudo-random** sampling on identical pipelines,
runs a registry of evals against both, and produces pre-registration documents,
script-generated statistics/figures, and an LLM-written (but number-verified)
narrative.

The binding design is `docs/DESIGN.md` (from the spec); the eval registry is
`docs/evals.md` (**generated** — never hand-edit); operator steps are
`docs/SETUP_GUIDE.md`; every env var is catalogued in `infra/ENV_REFERENCE.md`.
This file is the developer/agent conventions.

## Layout

```
backend/src/qr_llm_evals/   FastAPI backend (see layering below)
backend/tests/              pytest; stub engine; live tests opt-in via --run-live
apps/web/                   Vite + React 19 + Tailwind 4 SPA (@qr-evals/web)
packages/contracts/         @qr-evals/contracts — src/generated is written by scripts/export_schemas.py;
                            fixtures/ holds the vectors and study files the backend and the web app
                            are both checked against (see invariant 7)
evals/                      the eval registry: <id>.yaml cards + <id>/ task modules
studies/                    study templates (study1.yaml), the generated registry_canary.yaml and registry_canary_long.yaml; a study's own decision code, scripts
                            and runbook live in its folder (studies/thesis_prompt_or_physics/: study.yaml, the full study's template, and the
                            generated smoke.yaml)
config/                     providers.yaml, models.yaml, questionnaires.yaml
docs/                       DESIGN, SETUP_GUIDE, API, ANALYSIS_PLAN, ACCEPTANCE, determinism, add-an-eval,
                            evals (generated), and the two pre-registration templates:
                            prereg-template.md.j2 (a study without a design block; frozen) and
                            prereg-design-template.md.j2 (a study with one)
infra/                      systemd units, env templates, ENV_REFERENCE.md, the nightly backup
                            (qr-llm-evals-backup.py: one file, standard library only, no import of the harness)
scripts/                    check.py (the gate), export_schemas.py, gen_design_fixtures.py, gen_checks_fixture.py,
                            gen_evals_doc.py, gen_registry_canary.py, gen_smoke_study.py, audit_endpoints.py, smoke.py, deploy.sh and
                            rollback.sh (on the box), release.sh (on the operator's machine: the box, then the web app)
```

The public web app is built by Cloudflare from the branch `release`, which
only `scripts/release.sh` moves, after the box runs the commit. A merge to
`main` releases nothing. Never push to `release` and never merge into it.

The web app's setup is `apps/web/src/routes/configure/` (five steps listed as
data in `steps.ts`, one shared study in `StudyContext.tsx`). Every editable
field lives in exactly one panel (`apps/web/src/lib/panels.ts`,
`apps/web/src/components/study/panels/`); the steps, the "All settings"
dialog (`components/study/AllSettings.tsx`) and the study map
(`components/map/`, `lib/map/`) all draw those panels, and
`lib/panels.test.ts` fails when a key of `StudyConfig` has no panel. Do not
re-implement a field in a view.

## Layering (enforced by `backend/tests/test_layering.py`; imports point down only)

```
config, client, keys, cards, models,  layer 0: no internal imports except config
accounts, assets
tier0, store, prereg, notify          layer 1
runner, inspect_bridge, supervised,   layer 2
readiness
analysis                              layer 2: imports store/cards/tier0/assets only; analysis.stats is a leaf
api                                   top: nothing imports api
entrypoint.py, preflight.py           process entry points: may import anything
hashing.py, sample_refs.py,           root modules: import nothing of the harness, so every layer may
records.py, logging_utils.py          import them
```

Shared helpers have one definition each, and `backend/tests/test_shared_helpers.py`
fails when a module keeps a copy of its own:

```
hashing.py                  sha256_hex, canonical_json and canonical_sha256 (sorted keys, no whitespace;
                            a caller states ensure_ascii and allow_nan, because the envelope escapes and
                            the messages of a request allow NaN, and every such hash is pinned),
                            normalize_lf and text_sha256 (a document is hashed over its LF bytes)
sample_refs.py              the sample reference <arm>/<card>/<prompt>/<epoch>[/<told>]: the strict
                            parse_sample_ref, and arm_of and cell_of for code that only places a record
records.py                  stored_form: the one reader of OMIT_WHEN_EMPTY. It is what a file holds
                            (store.artifacts.dump_row) and what a pre-registration prints of a readiness
                            report. model_dump() keeps every field, and the API answers with that
cards/result_checks/        COMPLETED_FINISH_REASONS, the finish reasons of a completed reply
store/artifacts.py          iter_card_dirs and iter_completed_generations: the walk over
                            arms/<arm>/cards/<eval>/ that every reader of a whole run starts from
```

A module over about 850 lines is split by job when the cut is a move of
whole definitions. The cuts so far:

```
runner/sample.py            what the orchestrator hands around for one reply: SampleJob, SampleOutcome,
                            TokenFallback, DispatchHooks and the small readers of a request
runner/entropy_probe.py     EntropyProbe and EntropyStatus (GET /health/entropy of the engine)
runner/config.py            RunnerConfig, the runner's process-level settings (not config.py, which
                            reads the environment)
runner/orchestrator.py      the Orchestrator class; it passes the names above on, so
                            `from qr_llm_evals.runner.orchestrator import RunnerConfig` still works.
                            Four modules hold methods of the class moved whole as functions of `orch`
                            (the class keeps a method of each name that calls it):
runner/reply.py             one reply: its request, the fallback rule, its token records, its score
runner/lines.py             the two lines: their arms, streams and order, and the loop of a phase
runner/check_feed.py        what is fed to the Breaker, and the stop latch
runner/inspect_dispatch.py  the evals that run through Inspect
runner/headless.py          run_headless (tests and scripts)
runner/control.py           StartRefused and CheckStopped, beside RunControlError
cards/result_checks/        a package: catalogue.py (versions, kinds, rules, thresholds, sentences,
                            lists), detectors.py, breaker.py; __init__ passes every name on, so
                            `result_checks.X` still works. Its files import each other and nothing
                            else of the harness
analysis/data.py            AnalysisData and load_data: the stored files of a run as the analysis reads
                            them; analysis/endpoints.py computes every table from that object
prereg/entropy_text.py      the paragraphs of a pre-registration about the draw, the conditioning, the
                            shared cards, the schedule and the seeds; prereg/render.py renders the document
```

A web test that needs a value of the backend reads a generated contract
(`packages/contracts/src/generated/constants.json`, the schemas, the
fixtures), never a `.py` file. No web test reads a backend source file; do
not add one: see "Tests" below.

Where the designed-study modules sit:

```
cards/arm_roles.py          layer 0, standard library only, no internal import: path_of, server_drawn,
                            controls_of (same-route controls of the quantum arm's path and observer
                            mode, else the cell's unsupervised prng_seeded arms), control_pairs,
                            comparisons (the quantum arms of a cell that share their controls, against
                            those controls: any number of either); arms as dumped JSON. The built-in
                            plan, the design rules, the runner's taints and stop rules ask it;
                            apps/web/src/lib/roster.ts mirrors it
cards/schedule.py           layer 0, standard library only: the schedule. schedule_key of the config
                            and plan hashes, set_id (prompt_id/epoch[/told]), the set and arm order by
                            ascending SHA-256, SCHEDULE_VERSION (2, Run.schedule_version); no random
                            number generator. The two lines: QUANTUM_LINE (arms that draw from a card)
                            and PSEUDO_RANDOM_LINE (every other arm), line_of, line_key (prompt order
                            across a line's arms), quantum_streams (limit // 2: at most half of the
                            requests in flight are quantum replies), line_streams, inflight_problem (a
                            study with a quantum arm needs a limit of 2 or more), version_refusal (a
                            run of version 1 is not resumed). A free stream takes the next sample of
                            its own line only; no reply waits for the other line. The matched set is
                            the unit of the analysis only. The runner, readiness and the time report
                            use it
runner/control.py           layer 2: RunControl. The orchestrator holds a slot of the job's line in
                            dispatch(), so every loop and the Inspect bridge count against the half.
                            RunControl.quiet: nothing in flight and nothing on its way.
                            RunControl.end_generation(): the runner sends no more replies
api/registry.py             top: one run generates at a time. RunRegistry.entering() refuses a
                            start or a resume (409, with the run's id) while another run is
                            generating (LiveRun.generating: its thread runs, its generation is
                            not over, and it is not paused with nothing in flight)
analysis/schedule_report.py imports store and cards only: the schedule_times table of a run with a
                            schedule_version (starts per arm, per line its arms and most replies in
                            flight, start differences within a set, within a line and between the
                            lines, overlap, sets completed in more than one sitting)
cards/endpoint_meta.py      layer 0, pydantic only: what each headline endpoint is; outside the card
                            snapshot, so it never moves a cards_hash
cards/prerequisites.py      layer 0, pydantic only: the optional packages and the sandbox an eval needs,
                            and MissingPrerequisite. The dataset files an eval needs are in
                            config/assets.yaml (the `cards` of each asset) and are not repeated here.
                            readiness/prerequisites.py (layer 2) looks at the machine; it backs
                            `prerequisites` of POST /readiness, `runnable` and `missing` of GET /cards
                            and `preflight --cards`. It reports and never refuses
readiness/components.py     layer 2: which qr-sampler and which entropy server (Qbert0G) the engine
                            runs, read from GET /health/entropy after the probes have drawn and
                            stored as ReadinessReport.components (so in run.json). It makes an arm
                            unavailable when the engine writes a token-log layout this harness does
                            not read (tier0.acquire.SUPPORTED_LOG_VERSIONS) or, for an arm that
                            draws from the entropy server, when the server is below api_level 2;
                            versions are recorded, levels are required. A change of components
                            between two checks of one run is a warning of the report
cards/token_limits.py       layer 0, card schema only: the standard and safe token limit of an eval and
                            the bounds of a study's own (cards[].overrides.max_tokens); outside the
                            card snapshot like endpoint_meta.py. TOKEN_LIMIT_MAX is repeated as
                            MAX_TOKENS_CEILING in models/schema.py and a test compares the two
cards/design_schema.py      layer 0, pydantic only: PlanDesign, HypothesisPlan, SampleSize, DecisionsTable
cards/power.py              layer 0, stdlib + the two above: sample-size ratings
cards/design.py             layer 0, cards only: eligible, recommend, recommend_k, project, plan_permutations,
                            control_can_fail, VERDICT_RULES, problems (PROBLEM_CODES names every code);
                            takes the config as dumped JSON because cards may not import models
cards/statistical_plan.py   layer 0: COMPARISON_VERSION (StatisticalPlan.comparison_version, set for a
                            study with a design or a conditioning block, absent otherwise),
                            registers_comparison, REPLICATE_KINDS, replicate_groups
analysis/stats.py           the leaf: label_permutation_test (all quantum arms against all controls,
                            arm labels permuted within a prompt), replicate_gap_test (the one check of
                            replicate arms), paired_estimate (a gap with its interval, no p-value)
analysis/decisions.py       imports cards and analysis.stats only: verdicts, run-order.json
runner/preview.py           layer 2: prompt preview for GET /cards/{id}/items; imports only the task
                            modules named in PREVIEW_SAFE
prereg/render.py            layer 1: may import cards and models, never analysis, so the designed
                            template states the gates and the roll-up in prose and a test ties the
                            verdict names to analysis/decisions.py
```

Where the result-check modules sit (`docs/ANALYSIS_PLAN.md`, "Result checks";
decision D-16 in `docs/DESIGN.md`):

```
cards/result_checks/        layer 0, standard library only, no internal import: CHECKS_VERSION, the
                            flag kinds and stop rules with every threshold and sentence, the lists of
                            evals (PARSE_STATUS_CARDS, JUDGE_ALLOWED_VALUES), the detectors, the judge
                            reader (parse_score) and the Breaker, which decides whether a rule fired
store/schema.py             ResultFlag (a line of flags.jsonl), Halt (a stop, kept in Run.halts),
                            Run.checks_version, JudgeRow.status / stop_reason / reader_version; the
                            literals come from the catalogue
store/health.py             layer 1, cards and models only: summarise(), the health summary of a run
                            (counts per arm and eval, the stops, the cautions)
runner/orchestrator.py,     layer 2: raise the flags, write the taints and flags, feed the Breaker,
runner/judge_phase.py       store the Halt and pause; a resume builds a new orchestrator and Breaker
                            The fallback rule is in _generate() and _token_fallback(): a reply the
                            rule sets aside goes to RunStore.append_set_aside() (files of its own
                            under set_aside/), gets no taint, flag or score, feeds the Breaker one
                            outcome (set_aside), and the sample is generated again under the card
                            and the slot it holds, with the request id <sample_ref>@<attempt>
store/exclusion.py          layer 1: excluded_refs (the exclusion rule) and fallback_share_of (the
                            share a kept reply records in its provenance)
analysis/fallback_report.py imports store, cards.arm_roles and analysis.stats only: the table
                            fallback_replies (per arm and reply-length bin; the two rates against
                            the controls as estimates with intervals) and kept_refs, the samples
                            headline_without_fallback_replies leaves out. It may not name
                            result_checks: the table names are repeated there and a test compares
runner/scoring.py           layer 2: score_reply(), the one function that makes a reply's score row
runner/repair.py            layer 2: a completed reply that a crash left without its score row (the
                            row written last) is scored and looked at by the checks when its eval
                            is planned again; token records are never rebuilt
api/routes/run_health.py    the health summary and the per-run counts, kept until a file changes; the
                            route GET /runs/{id}/health is in api/routes/runs.py
```

A sample's `engine_fallback` taint comes from its own token records
(`result_checks.entropy_tally`: the engine's fallback mark, and on a quantum
arm a record that names no card). The engine's count of fallbacks is read
only for a sample that has no such records. The orchestrator refuses to start
a run for the reasons `Orchestrator.start_refusals()` lists, before it writes
anything; `RunnerConfig.allow_shared_streams` lifts the in-flight reason for a
test that wants one request at a time, and nothing in the service sets it. A
line of a run's JSONL file that cannot be read and is not the last is a
damaged row: `store.artifacts.iter_jsonl` logs it and the health summary
counts it.

Where the scoring rules sit (`docs/ANALYSIS_PLAN.md`, "Reading a reply";
`docs/add-an-eval.md`, section 4):

```
runner/tasks.py             blind_sample: the one place that decides what score(), judge_prompt() and
                            judge_fields() are given. No arm id, no sample ref, token records reduced
                            to SCORER_TOKEN_FIELDS; LoadedTask strips ARM_KEYS again. shared_module()
                            loads a module of evals/_shared/; reply_nonce() is the run's quoting code
runner/scoring.py           score_reply: the score row of a reply, for the orchestrator and the repair.
                            It adds source_sample_ref (a derived item's earlier reply) to the row
evals/_shared/parsing.py    the one reader of replies: yes/no, a choice, a number, a rating, a share, a
                            labelled line, a tagged section; status() gives parsed, unparseable or
                            truncated; prompt_of() is the only code that looks at a sample ref
evals/_shared/judging.py    quote(): model-written text between two marker lines with the run's code;
                            judge_data_rule.md is added to every rubric by judge_phase.rubric_text
evals/_shared/derived.py    common(): the items every arm has; item_id(): a name from the source
cards/shelved.py            layer 0, standard library only: evals whose card says implemented and which
                            no run can produce (the card file is pinned and cannot say so itself)
```

A scorer returns `None` for a reply it cannot read and for what a reply cut at
its token limit did not reach; it never returns 0 or a default for either.
`backend/tests/test_scorer_blinding.py` fails when a scorer's value changes
with the arm alone, `test_judge_prompt_quoting.py` when a judged eval pastes a
reply into its prompt unquoted. A change to how replies are read raises
`CHECKS_VERSION` (the `unparsed` flag follows the scorers) and is made
together with `docs/ANALYSIS_PLAN.md` and the designed template.

Where the watchdog and the notices sit (`docs/ANALYSIS_PLAN.md`, "Stop
rules"; `docs/SETUP_GUIDE.md`, "Notices by mail and the box watchdog"):

```
cards/result_checks/        the watchdog's thresholds and rules (engine_unreachable, no_progress,
                            disk_low, two clauses of entropy_degraded) and the Breaker's watch_*
                            methods: the watchdog measures, the Breaker decides
runner/watchdog.py          layer 2: Watchdog, a thread beside a running run that looks at the engine's
                            health, its entropy check, token progress (read from the run's events
                            through a tap on the sink) and the data disk; Watched wraps an
                            orchestrator with it. Its one hook in the orchestrator is stop_for()
notify/                     layer 1, config and cards only: mail.py (smtplib to a relay; the password
                            is read from its file at each send and kept nowhere), outbox.py (a
                            thread, retries, what became of each notice), messages.py (every text),
                            watch.py (the box watchdog, run by a systemd timer),
                            `python -m qr_llm_evals.notify test|watch`
api/notices.py              top: who is told about which run. A tap on the run's event sink queues a
                            notice for check.stopped and for run.state complete or needs_keys; the
                            lifespan reports the runs a restart interrupted
```

A notice never changes a run: a stop is stored and the run pauses whether or
not a mail goes out, `Outbox.submit` never blocks or raises, and nothing
under `runner/` knows that mail exists. The SMTP password is never a
setting, an attribute, a log line or a field of a record (invariant 3): only
the path of its file is configuration.

Where engine sharing sits (`docs/SETUP_GUIDE.md`, "People first";
`docs/ANALYSIS_PLAN.md`, "Sharing the engine with people"):

```
client/metrics.py           layer 0: GET /metrics of the engine, five names of vLLM
                            (cache_config_info, num_requests_waiting / running,
                            num_preemptions_total, kv_cache_usage_perc); EngineQueueProbe
client/idle.py              the idle rule: a silent stream waits while the engine keeps requests
                            waiting in its queue (the freeze is archived and no longer read)
readiness/engine_sharing.py layer 2: reads the block engine of GET /health/entropy and the KV cache;
                            one caution sentence each (priority 0 or below, fewer than four spare
                            slots, a queue that is not priority, a freeze, no block, the KV budget);
                            inflight_above_slots is the one refusal, asked by readiness/gate.py
runner/sample.py            priority_of: QR_EVALS_SESSION_PRIORITY for a supervised session's samples
```

A `resume` row of a token log (`GenerationRow.resumes`) and the engine's
preemption count over a run's generation (`Run.engine_preemptions`) are
counted in the health summary and a caution, and nothing else reads them:
no rule, no exclusion, nothing under `analysis/`.

Where the group phase sits (`docs/ANALYSIS_PLAN.md`, "Limits of designed
studies"; `docs/add-an-eval.md`, "An outcome over several replies"):

```
store/exclusion.py          layer 1: the exclusion rule (excluded_refs). The analysis and the group
                            phase both read it, so a group is formed from the replies the analysis keeps
runner/group_phase.py       layer 2: after the judge phase, calls group_scores() and arm_scores() of the
                            task modules that have them; writes scores/group.jsonl (one row per group,
                            on the sample ref of the group's first reply) and group_summary.json (one
                            file per arm and card). A group with values is never computed again
runner/groups.py            the operator's command for a complete run: computes the groups that are
                            still open (a model that was missing), and nothing a second time
analysis/endpoints.py       reads both like any stored value; it never imports a task module
cards/endpoint_meta.py      `descriptive` marks a headline outcome that is computed this way (or from the
                            token records) and that a designed study cannot register
```

The group phase raises no flag, feeds no stop rule and excludes no sample.

Where the token records sit (one row for each token of each reply; nearly all
the bytes of a run and nearly all the memory of an analysis):

```
store/frames.py             layer 1: the file of token records, tier0.jsonl.zst: JSON lines in zstd
                            frames, one frame for each append (a reply), each with a checksum, read
                            whole or not at all. iter_token_rows reads the plain tier0.jsonl of a run
                            made before December 2026 and then the frames. The two names are
                            TOKEN_FILE_NAMES in store/paths.py
tier0/table.py              layer 1, numpy only: TokenTable, the token records as one array for each
                            field (COLUMN_KINDS names every field of Tier0Record, and a test
                            compares the two). A slice shares its table's arrays
tier0/endpoints.py          every measurement takes a table, or records that it turns into one, and
                            computes on the columns
analysis/data.py            load_data builds one table for each arm; an eval's records are a slice
                            of it
analysis/endpoints.py       _pooled gives the whole stream of an arm without a copy
```

A measurement on token records reads columns (`table.column(name)`,
`table.present(name)`, `table.grouped()`). A loop over a table builds a record
for each row and is for a handful of rows. The value and the order of the
terms must be what a loop over the records gives, because the tables of a
study without a `design` block are pinned byte for byte (invariant 9) and a
float sum depends on the order of its terms: `backend/tests/test_token_table.py`
holds every measurement to a reference written one record at a time, with
exact equality. Whatever copies or leaves out token records by file name (the
slim bundle, `scripts/pull-backup.sh --slim`, the append rule of
`infra/qr-llm-evals-backup.py`) names both files.

Nothing under `analysis/` reads a flag, a caution or a stop, and
`backend/tests/test_docs_result_checks.py` fails if a module there starts to.
A change to the catalogue (a kind, a rule, a threshold, a sentence, a list of
evals) is made together with `docs/ANALYSIS_PLAN.md` and, for a stop rule,
`docs/SETUP_GUIDE.md` ("When a check stops a run"); the same test compares
both with the catalogue. Such a change also moves the designed
pre-registration, so regenerate the fixtures (invariant 7), and raises
`CHECKS_VERSION` when it could flag or stop differently. A key of
`Halt.causes` or `Halt.counts` that is not a harness name (`HTTP nnn`, a
class name, a lower-case name such as `in_a_row`, `arm/eval`, or one of the
phrases in `CAUSE_PHRASES` of the catalogue) is stored as `other`: add a new
phrase to `CAUSE_PHRASES`, or widen `_HALT_NAME` in `store/schema.py` for a
new kind of name. The other text of a halt is only passed through the log
redaction (registered keys and known key shapes). Every
change of `run.json` goes through `RunStore.update_run`, which reads the
record, changes it and writes it under one lock per run: the orchestrator
and every other writer change only their own fields, so neither undoes the
other. `write_run` is for a new run. A field of the run belongs to
`PublicRun` in `store/schema.py` unless it must stay on the server (the four
of `SERVER_ONLY_RUN_FIELDS`, which no open route serves and no bundle holds).

A study with a `design` or a `conditioning` block is planned and analysed
under one rule for q quantum arms and c controls (`docs/ANALYSIS_PLAN.md`,
"Several quantum arms and several controls"; decision matrix version 3). Two
tests decide a hypothesis and nothing else does: the difference between the
two sides and equivalence at the registered margin. One check that replicate
arms agree is computed and reported beside the verdict and decides nothing
(`negative_control.gate` false; a plan frozen under version 2 keeps it as row
3, `VERDICT_RULES_V2`). The gap of a single pair is an estimate with its
interval. Do not add a test of a single arm or pair, and do not assume one
quantum arm or two controls anywhere: the full study has three and three, its
smoke one and one (which is valid, has no check of replicate arms, and resolves
each hypothesis on its own data).

`apps/web/src/lib/power.ts` and `apps/web/src/lib/design.ts` mirror
`cards/power.py` and `cards/design.py` so the setup rates a study in the
browser. Change both sides together and regenerate the fixtures (invariant 7).
Two lists on the web side must equal the backend's, and tests compare them
with `design.json`: `REGISTRY_CODES` in `apps/web/src/lib/problems.ts` equals
`PROBLEM_CODES` of `cards/design.py`, order included, and `REASON_TEXT` in
`apps/web/src/components/results/verdict-text.ts` equals
`INCONCLUSIVE_REASON_TEXT`. The setup adds problems of its own (every
`draft.*`, `review.*` and `instruments.*` code, and further `compare.*`,
`measure.*` and `design.*` codes); those are not in `PROBLEM_CODES` and have
no backend counterpart.

A study whose text holds the mark `TO_BE_CONFIRMED` (`UNCONFIRMED_MARK` in
`models/schema.py`) says that part of it is still a proposal. `POST /runs`
refuses it before anything else is asked, because a launch freezes the study
and its pre-registration; parsing, rendering and estimating stay possible.
The web app shows the same as a problem that blocks a launch
(`review.unconfirmed` in `apps/web/src/lib/problems.ts`, which repeats the
word; a test compares it with the generated `constants.json`). The thesis study's template
carries the mark until the owner has confirmed its evals and sizes.

A new study discards 88 bits of every AES block (`DEFAULT_DISCARD_BITS`, 40
of 128 bits served), and every study file of the repository with a
conditioning block names 88 (`backend/tests/test_study_files.py`). The
process defaults of qr-sampler, Qbert0G, the API and the chat stay 80: a
study sends its discard with every request, so they never reach one.

A study that breaks rules spanning several fields is a draft. Only
`POST /config/parse` reads one (`models.schema.read_draft`), so that a file
the setup saved with problems loads again; every other caller validates with
`StudyConfig.model_validate` and must keep doing so.

Forbidden anywhere in `backend/`: the `openai` SDK, `vllm`, `modal`.
`torch` / `transformers` / `sentence_transformers` only under
`analysis/metrics_heavy`, imported lazily (`[metrics]` extra). Importing the
package must be side-effect free (no network, no writes, no downloads).

## Invariants (do not break)

1. **The harness owns the sampling envelope.** `qr_*` keys come from
   `models/envelope.py` per arm; never forward client-supplied `qr_*` from the
   browser. All arms pin the same amplifier (`zscore_mean`, calibration 0,
   prefetch off) and the same draw size (`qr_sample_count`: the study's
   `conditioning.draw_bytes`, 25,600 by default, and 10,000 for a study
   without the block), so no process default of the engine decides either.
   A study with a conditioning block also pins the standard deviation of a
   byte that the amplifier compares with (`qr_population_std`,
   `UNIFORM_BYTE_STD` = sqrt((256^2 - 1)/12) = 73.900, the value for one
   uniform byte) on every arm; the ε arm is bent with the same value. A
   study without the block sends no such key (invariant 9) and its ε arm is
   bent with the engine's former default, 255/sqrt(12) = 73.612
   (`LEGACY_BYTE_STD`), as it always was.
   Arms differ only in `qr_entropy_source_type`, `qr_seed`,
   `qr_population_mean`, the conditioning keys (`qr_conditioning_mode`,
   `qr_conditioning_key`, `qr_conditioning_discard_bits`) and, on a raw arm
   of a study that has the block, the reference keys (`qr_reference`,
   `qr_entropy_card`). `qr_population_mean` is set only on a biased (ε) control arm:
   it lowers the amplifier's reference mean by ε standard errors, so every
   `u` becomes `Φ(z + ε)`. No arm that is compared as quantum against
   pseudo-random may carry it. The study's conditioning reaches only the
   arms that draw from the entropy server (`qrng`, `prng_uniform`,
   `prng_resample`). A raw arm names its reference; the reference is
   computed by the entropy server from the card that served the draw, and
   the amplifier is still `zscore_mean`. Every other arm, and every arm of a
   study without the block, sends `qr_conditioning_mode: "raw"` and no
   reference key, which means the ideal byte. The field is never
   serialized when absent, so older studies keep their config hash.
   The top-p guard of `creative` (`qr_top_p: 0.95`, `CREATIVE_GUARD`) belongs
   to a study without a conditioning block; a study with the block sends no
   `qr_top_p` on `creative` (`sampling_pins`, `provider_sampling`).
   **Raw conditioning and the `prng_resample` and `prng_markov` arms are
   study-file-only.** The backend, the schema, the envelope and the
   pre-registration support them,
   and they are kept for future experiments. The web app makes
   AES-conditioned studies only: it has no control that sets
   `conditioning.mode: raw`, no control that sets `entropy: raw` on an arm
   and no picker that offers `prng_resample` or `prng_markov` (`FILE_ONLY_SOURCES` in
   `apps/web/src/routes/configure/fields/compare.tsx`). It must still load,
   show and run a study file that names any of them, and must never turn a raw
   study (or a study without the block) into an AES-conditioned one unless
   the user presses "Use AES-conditioned entropy". Do not add a way from
   AES-conditioned to raw to the page, and do not remove any of these options
   from the backend.
2. **Never label PRNG output as quantum.** Provenance `quantum=true` only for
   the `qrng` source with zero engine fallbacks: a reply in which one token
   fell back is never labelled quantum, whatever else becomes of it. What
   becomes of it is the fallback rule (`cards/result_checks.fallback_verdict`,
   `docs/ANALYSIS_PLAN.md`, "Replies with fallback tokens"), for a study with
   a `design` or a `conditioning` block: with at most 1% of its tokens off
   the source the reply is kept and analysed, with its share in
   `provenance.fallback_share` and a sensitivity table without it; with more
   it is set aside (kept on disk, in no analysis) and the sample is generated
   again on its arm, at most three replies in all; a sample whose third reply
   is still above 1% is tainted `engine_fallback` and excluded. In a study
   without either block, in a run started before version 5 of the checks and
   for a reply without the engine's token records, any fallback taints the
   sample, as it always did.
3. **Never persist keys.** The launch bearer key only gates; BYO provider/judge
   keys live in the run's in-memory `SecretBag`, are redacted from every log and
   error path, and never enter `run.json`. `keys_present` booleans only.
   Text from outside the harness (an upstream error body, an exception
   message) passes through `SecretBag.redact` before it is stored in the run
   folder or sent as an event; `backend/tests/test_run_secrets.py` reads
   every file and event of such runs. An
   account's linked api.entropic.science key is verified once and dropped:
   `accounts.sqlite` keeps its SHA-256, name and fingerprint, and session
   tokens as SHA-256 only. Passwords are scrypt hashes. No plaintext secret is
   written anywhere, and `accounts.sqlite` (unlike `index.sqlite`) cannot be
   rebuilt, so it is never deleted. An observer's token is not stored at all:
   the observer's id is derived from it (`supervised/groups.py`), every
   observer route asks for the token, and no event of the open stream carries
   an observer's id, token or name. A run's provider keys are dropped when
   its analysis has its summary.
4. **Never `rm` paid-for artifacts.** Runs cost QRNG time and GPU time;
   `store.quarantine()` moves, never deletes. A built bundle under
   `_cache/bundles/` is derived from a study and is not such an artifact:
   `api.bundles.BundleCache` removes the ones a newer build replaced, and
   the store package itself still deletes nothing.
5. **Figures and statistics come from scripts, never from an LLM.** The
   narrative model may only restate numbers that appear in the tables
   (`analysis.narrative.verify_numbers`).
6. **Timers never auto-start a supervised session.** Every transition into
   `running` requires an explicit host `start`/`resume`.
7. **`docs/evals.md`, `packages/contracts/src/generated` and the design
   fixtures are generated.** Change the source and regenerate; CI fails on
   drift (the `schemas` and `evals-doc` rows of the gate).

   | Generated | Source | Regenerate with |
   |---|---|---|
   | `docs/evals.md` | `evals/*.yaml` | `python scripts/gen_evals_doc.py` |
   | `packages/contracts/src/generated/` (types, zod, `endpoint-meta.json`, `token-limits.json`, `shelved.json`, `constants.json`) and `packages/contracts/schema/` | pydantic schemas, `cards/endpoint_meta.py`, `cards/token_limits.py`, `cards/shelved.py`, the registry, and for `constants.json` the modules named in `constants_export()` of the script | `python scripts/export_schemas.py` |
   | `packages/contracts/fixtures/study1.designed.json`, `power.json`, `design.json` and `backend/tests/fixtures/prereg/golden_designed.md` | `cards/power.py`, `cards/design.py`, `cards/endpoint_meta.py`, `cards/result_checks/` (the "Result checks" section of the designed pre-registration is printed from it), `prereg/render.py`, `docs/prereg-design-template.md.j2`, the registry | `python scripts/gen_design_fixtures.py` |
   | `apps/web/src/components/run/checks-fixture.json` (the stops and health summaries the web tests read) | `cards/result_checks/`, `store/health.py`, `store/schema.py` | `python scripts/gen_checks_fixture.py` |
   | `studies/registry_canary.yaml` and `studies/registry_canary_long.yaml` (the acceptance run in two studies: every eval at its smallest size, the three with long reasoning in the second) | `evals/*.yaml`, `cards/token_limits.py` (the measured limits), `scripts/gen_registry_canary.py` | `python scripts/gen_registry_canary.py` |
   | `studies/thesis_prompt_or_physics/smoke.yaml` (the smoke test of the thesis study: one quantum arm and the control on seed 1, every functional eval, the recommended design) | `evals/*.yaml`, `cards/token_limits.py`, `cards/shelved.py`, `cards/design.py` (the recommended design), `models/schema.py` (the default conditioning), `scripts/gen_smoke_study.py` | `python scripts/gen_smoke_study.py` |
   | `studies/thesis_prompt_or_physics/smoke_tenth.yaml` (the same at a tenth of its prompts, the same k: the rehearsal from a clean account) | the sources of `smoke.yaml` | `python scripts/gen_smoke_study.py --scale 0.1` |
   | `packages/contracts/fixtures/study1.study.yaml`, `study1.designed.study.yaml` | `apps/web/src/lib/study-file.ts` and the two JSON fixtures | `cd apps/web && UPDATE_STUDY_FIXTURES=1 pnpm exec vitest run src/lib/study-file.test.ts` |

   A regenerated designed fixture moves the pins `STUDY1_DESIGNED_PLAN_HASH`
   and, if the study itself changed, `STUDY1_DESIGNED_CONFIG_HASH` in
   `backend/tests/pins.py`; update them in the same change and say
   why.
8. **Every env var read in `config.py` has a row in `infra/ENV_REFERENCE.md`.**
   `config.py` is the only module that touches `os.environ`.
9. **A study without a `design` block keeps its bytes.** Its config hash,
   plan, plan hash, analysis id, tables and pre-registration are pinned in
   `backend/tests/test_legacy_bytes.py` and
   `backend/tests/fixtures/prereg/golden.md`; the archived legacy bundles
   under `backend/tests/fixtures/bundle_mini/` and `bundle_wide/` are the
   inputs of those pins. Never recompute those pins, never regenerate
   `golden.md` or the two bundles, and never edit `docs/prereg-template.md.j2`,
   `studies/study1.yaml` or `packages/contracts/fixtures/study1.json`.
   Anything new for designed studies goes behind `config.design is not None`
   or `plan.design is not None`; the comparison of several quantum arms with
   several controls goes behind `plan.comparison_version` (a study with a
   design or a conditioning block) and leaves a study with neither block as
   it was. The one exception so far: the envelope
   printed in a pre-registration gained `qr_sample_count` and
   `qr_conditioning_mode` when the harness began to send the draw size and
   the conditioning mode with every request, which moved the envelope lines
   of `golden.md` and the six pre-registration hashes, and nothing else.
10. **Never promise what the harness does not do.** No UI copy, document or
    pre-registration text may describe a feature that does not exist. Today
    that means pilot subsampling, pilot-derived margins, a confirmatory
    test on an outcome over several replies, the group outcome of
    `novelty_bench`, arms sent at the same moments (interleaving in time), the two lines for an Inspect eval, a replay
    control arm, a registration lock, a rating of the positive control, a
    claim of absence or an effect-size threshold on a token-stream outcome,
    a test of a single quantum arm or of a single pair of replicate arms, a
    result corrected for start times, and a narrative that is held to the
    verdicts. For the result checks it
    means a check that asks a model
    whether a reply makes sense, a flag that excludes a sample, scoring a
    stored reply again, flags for runs made before the checks, and score or
    judge checks on an eval that runs through Inspect.
    `docs/ANALYSIS_PLAN.md` ("Limits of designed studies" and, under "Result
    checks", "What the checks do not do") is the list; shorten it in the
    change that builds the feature.
11. **A flag is not an exclusion, and a stop is a pause.** A result-check
    flag (`flags.jsonl`) marks a sample and changes no analysis; exclusions
    stay with the four taint kinds, and no new taint kind is added for a
    check. Nothing is generated again, scored again or judged again because
    of what a reply says: only a sample without a completed reply and a
    judgement without a reply are tried again. A completed reply is
    generated again in exactly one case, the fallback rule of invariant 2,
    and that rule is blind to the outcome: it is given the fallback marks of
    the reply's own token records (`EntropyTally`) and the number of the
    reply, never its text, its length or a score, and it is applied before
    the reply is scored or flagged. A seeded arm sends the same seed again,
    so its new reply is the one it would have given; a quantum arm draws
    anew on the card it holds; the matched set is not generated again. The
    reply that was set aside stays on disk (invariant 4), and the analysis
    counts per arm and reply length what the rule did. Do not add a second
    reason to generate a completed reply again, and do not let the rule read
    anything else. The rules are constants of the harness (the share and the
    number of replies of the fallback rule among them), the same for every
    arm and study: no study, plan, card or env setting may change one. A check that stops a run stores a `Halt`
    and pauses; it never aborts, removes nothing and never resumes by
    itself (invariants 4 and 6).

## Tests

A new test must prove one thing that no other test proves. These rules bind
every change; `backend/tests/test_invariants.py` is where a rule of the whole
package gets its test.

1. **It fails when the code is wrong.** Before you commit a test, break the
   code it is about, see the test fail, and restore the code. A test you have
   never seen fail is not finished. Say in the pull request what you broke.
2. **It asserts the value, not that something came back.** The exact number,
   row, list or sentence. Not `is not None`, not `assert result`, not
   `len(x) > 0`, not `toBeTruthy()`, not a range where the value is known. A
   bound is for a statistic, and then it has two sides. `pytest.raises`
   carries a `match`.
3. **It tests a rule at the lowest layer that holds it, once.** A function's
   rule in a unit test; the route or the page only for what the route or the
   page adds (the wiring, the status code, the words). Do not repeat a table
   of cases one layer up: one case there is enough.
4. **The cases of a table take different branches.** If two rows run the same
   lines, keep one.
5. **It does not wait on the clock.** No `sleep` to let something happen and
   none to show that nothing happened. Hold a reply on an `Event`, inject the
   clock, use fake timers, or ask the object (`control.paused and
   control.quiet`). A wait for another thread is a bounded poll with a
   message.
6. **It needs no network, no real DNS and no port of the machine**, unless it
   is marked `live`.
7. **It reads source only to scan for a forbidden thing** (an import, a call
   that deletes, the shape of a key). It never looks for a sentence or a line
   of code to learn a value. A value another language needs is exported by a
   generator into `packages/contracts` and compared there (invariant 7).
8. **A pin says where its value comes from**: a comment with the derivation,
   or the generator that writes it. A legacy pin (invariant 9) never moves;
   any other pin moves only with its reason in the pull request.
9. **Shared set-up is shared.** A fixture every test of a module builds the
   same way has module scope (return a copy if a test changes it). A helper
   two test files need lives in a helper module (`run_check_helpers.py`,
   `readiness_helpers.py`, `study-test-kit.tsx`), not in another test file.

Do not write: a test of the test set-up, of a mock, or of a constant against
its own literal; a second test of a rule because the first is in another file
(search for the rule's words and extend that test); a test of code that only
a test calls (remove the code); a whole run, app or page where the rule is a
function's; a test that is skipped in every environment.

Never remove or weaken: the legacy pins (`test_legacy_bytes.py`, `golden.md`
and their fixtures), `test_layering.py`, `test_hygiene.py`,
`test_run_secrets.py`, `test_scorer_blinding.py`,
`test_judge_prompt_quoting.py`, the exact references of
`test_token_table.py`, `test_env_reference.py`,
`test_docs_result_checks.py`, `test_shared_helpers.py`,
`test_invariants.py`, the drift checks of generated files, or the only test
of a rule.

Which test fails when an invariant is broken:

| # | Tests |
|---|---|
| 1 | `test_envelope.py` (the bytes of every arm's envelope); `test_invariants.py` (no arm but the ε arm carries `qr_population_mean`; a `qr_*` key in a launch is refused; every request of a run carries the envelope the harness built); web `panels.test.tsx`, `file-only-studies.test.tsx` (no way to raw) |
| 2 | `test_schemas.py::test_provenance_quantum_only_for_clean_qrng`, `test_provenance.py`, `test_fallback_rule.py`; web `ProvenanceBadge.test.tsx` |
| 3 | `test_run_secrets.py` (every error path); `test_invariants.py` (a whole run: no file, index, event or bundle member holds a key); `test_accounts.py::test_database_holds_no_plaintext_secret`; `test_notify_mail.py`, `test_api_notices.py` (the relay password) |
| 4 | `test_store.py::test_store_package_never_deletes`, `::test_quarantine_moves_never_deletes`; `test_invariants.py` (no module deletes but `api/bundles.py` and `assets/fetch.py`); `test_backup.py` |
| 5 | `test_narrative.py` (the checker); `test_invariants.py` (the route withholds a narrative with a number of its own) |
| 6 | `test_supervised.py`, `test_session_integration.py` (timers); `test_invariants.py` (who may start or resume a run); web `ControlBar.test.tsx`, `supervised.test.tsx` |
| 7 | the gate rows `schemas` and `evals-doc`; `test_gate.py`, `test_design_parity.py`, `test_study_files.py`, `test_audit_endpoints.py`; web `study-file.test.ts` |
| 8 | `test_env_reference.py`; `test_invariants.py` (an import of `environ`; a call split over lines) |
| 9 | `test_legacy_bytes.py`, `test_prereg.py::test_deterministic_and_golden_bytes`, `test_token_table.py` |
| 10 | no general test: `test_prereg.py::test_designed_document_promises_no_outcome_the_harness_does_not_compute`, `test_docs_result_checks.py` and `test_docs_eval_requirements.py` hold named sentences; the rest is the reviewer's |
| 11 | `test_docs_result_checks.py::test_no_analysis_module_reads_a_flag_a_caution_or_a_stop`; `test_run_stops.py`, `test_watchdog.py` (a stop is a pause); `test_fallback_rule.py`, `test_invariants.py` (four taint kinds; the fallback rule's two arguments); `test_layering.py` (the catalogue imports nothing, so no setting reaches a constant) |

## The gate

```bash
python scripts/check.py            # lint → format → types → security → tests → schemas → evals-doc → web → smoke
python scripts/check.py --only lint,types
python scripts/check.py --list
```

Run it before marking any step done or opening a PR. CI runs the same table via
`--only`. The `web` row is skipped with a printed reason on a machine without
pnpm, and a skipped row fails the gate unless `--allow-skipped` is given.

Setup:

```bash
py -3.11 -m venv .venv && .venv/Scripts/activate   # Linux/macOS: python3.11 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"                             # + ".[inspect,analysis]" for the engine/analysis phases
pnpm install                                        # pnpm 10, Node 24 (.nvmrc)
```

Lock files: `requirements.lock` (runtime) and `requirements-dev.lock` (runtime +
dev tools) are **Linux/3.11 pins for the box**, generated cross-platform with
`uv pip compile --python-platform linux --python-version 3.11 --generate-hashes`
(see the header comment in each file). `pyproject.toml` keeps the ranges.
`requirements-<extra>.lock` (analysis, mask, inspect, metrics, ifbench) are
written together by `python scripts/gen_extra_locks.py`, because
`scripts/deploy.sh` installs all of them into one environment and they must
agree on every shared pin; never compile one alone. A package that comes from
a git commit is in none of them: its pin is a line of `requirements-git.lock`,
kept by hand in step with `pyproject.toml` (`backend/tests/test_infra.py`
compares them).

## Windows notes

- Set `PYTHONUTF8=1` (`scripts/check.py` sets it for its children). Every
  `open()` / `read_text()` / `write_text()` passes `encoding="utf-8"`.
- Build the venv with `C:\Python311\python.exe`; run tools via the venv
  interpreter (`.venv\Scripts\python.exe -m pytest`).
- pytest keeps `tmp_path` under `.pytest_tmp/` (see `pyproject.toml`). Each
  session clears that directory when it starts, so two pytest sessions in one
  checkout break each other: give a second one its own `--basetemp`.
- Line endings are normalised to LF by `.gitattributes`; prereg hashes are
  computed over LF bytes.

## Commit and PR rules

- Concise imperative subject (`Add readiness probe`, `Pin creative envelope`),
  body only when the *why* is not obvious. **No `Co-Authored-By` trailers.**
- One logical change per PR; fill the PR template, including the eval-card
  checklist when touching `evals/`.
- Add a `CHANGELOG.md` entry under *Unreleased* for user-visible changes.
- Never commit `results/`, `*.jsonl` outside fixtures, `*.eval`, `.env`, or
  `api-keys.json` (`backend/tests/test_hygiene.py` checks tracked files).
