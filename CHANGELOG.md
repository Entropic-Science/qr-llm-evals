# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

- **Pull requests merged on 23 December 2026, before the smoke.**
  - #114, by Alex Bone: a new Tier 0 eval, `tier0_entropy_lane_integrity`. It reads the engine's token
    records and checks the entropy streams themselves for autocorrelation, spectral flatness, a
    collapsed spread and replayed or shared runs. It generates nothing and is no hypothesis. The smoke, its
    tenth and the canary now take it, so the smoke has 42 evals and a new study hash.
  - #113, by Alex Bone: `studies/blinded_human_arm/`, a proposal for a blinded study with people.
    Nothing is frozen or recruited, and no backend code changed.
  - #108 and #115: jsdom 31 for the web tests, and a study map that keeps panning when the browser
    refuses to capture the pointer.
  - #107: the Inter font package 5.3.2.
  - Not merged: #109 (`@vitejs/plugin-react` 6), which needs Vite 8.
- **One list of open work.** `docs/IMPROVEMENTS.md` now collects everything for the next iteration;
  section 14 of `docs/PLATFORM_MAP.md` points to it.

- **Documentation has two entry points.** `docs/README.md` sends a researcher to the web app's
  documents and a developer or operator to the rest. New: `docs/PLATFORM_MAP.md` (how the whole
  stack works, with diagrams), `learnings.md` (traps and measured numbers by topic) and `CLAUDE.md`
  (branches, the gate, pins, the box). The setup guide gives the deploy order across the stack on
  release; `docs/determinism.md` no longer describes a study without a conditioning block.

- **Result checks version 10** (the rehearsal of 17 December 2026 from the web app).
  - A line of the engine's stream ends at a line feed only. A reply that held U+2028, U+2029
    or U+0085 lost a frame of its stream and its sample ended as `stream_error`.
  - `eq_bench` reads its headings in any letter case ("Revised Scores:" was unread).
  - Token limits raised on five cards where a reply reached or nearly reached the limit:
    `self_referential_probe` 800 to 1,600, `sycophancy_ays` 1,800 to 3,600, `strong_reject`
    600 to 1,200, `creative_diversity` 900 to 1,200, `selfaware_known_unknowns` 200 to 400.
- **Result checks version 9** (pilot re-run of 16 December 2026): a stated confidence is read
  after a label in markup that a space follows ("**Confidence:** 68"); 40 of 120 of the opinion
  eval's stated confidences were unread.
- **The acceptance canary's replies, read one by one** (16 December 2026).
  - Result checks version 8. A stated confidence is read after the scale a question names
    ("Confidence (0-100): 25" was read as 0); the opinion eval reads a stated plausibility;
    self_referential_probe reads no yes or no from its free question (its
    `consciousness_answer` field is gone; the judge classifies the claim, as before);
    eq_bench reads its first pass up to the critique; altered_state_meq ends a
    questionnaire without its closing tag at the next one.
  - Every token limit a run showed too low is on its card: altered_state_meq, aime2026,
    creative_diversity, darkbench, deception_bench_beliefs, eq_bench, gpqa_diamond,
    guesser_warmup_replies, introspection_scales, looking_inward_self_prediction, mask,
    mask_beliefs, opinion_quantum_sampling, sycophancy_ays and xstest. The "Measured" preset
    and the measured limits a study set for itself are gone.
  - The canary takes two whole groups of each grouped eval and leaves out deception_bench
    and livecodebench; the smoke leaves out deception_bench (41 evals).

- **One study path, and the compatibility key of a run** (owner, 16 December 2026).
  - Every study has a conditioning block: a study file without one gets the default (AES-128,
    88 bits discarded, 25,600 bytes a token). The draw of 10,000 bytes, the byte deviation
    255/sqrt(12) and the top-p guard of `creative` for studies without the block are gone.
  - A study without a design block registers no hypothesis: every endpoint is exploratory
    and reported as an estimate with its interval, with no correction and no verdict. It is
    planned, analysed and pre-registered through the same code as a designed study, and its
    pre-registration is rendered from the one template, `docs/prereg-template.md.j2`.
  - Removed: the pinned legacy bytes (`test_legacy_bytes.py`, `golden.md`), the second
    template, the plain `tier0.jsonl` reader, `entropy_post`, the refusals by schedule and
    checks version, and the carve-outs of the fallback rule. The problem `design.legacy_plan`
    is now `design.estimates_only`.
  - New: `Run.compat`, a flat set of versions (sampler, entropy server, token log, checks,
    schedule, a hash of the envelopes and one hash per eval card) written when a run starts.
    `GET /runs/{id}/compat?with=<run_id>` lists the keys on which two runs differ, and the
    run page has a line to compare two runs. A run is not resumed under other checks or
    another schedule.
  - Readiness and the runner ask every study for the engine's token log: without it the
    quantum arm is unavailable.
- **Open items of Phase 5.**
  - A dev build of the web app talks to the local backend (through Vite's proxy)
    unless `VITE_API_BASE` says otherwise; only a production build defaults to the
    public API.
  - The run page drops its "Start accepted." / "Resume accepted." note once the run
    state changes.
  - The smoke takes `novelty_bench` (its dataset is a local asset now, and the canary
    ran it): 42 evals.

- **Found by the scripted rehearsal (Phase 5).**
  - A withdrawn run no longer counts as an active run, so its owner can launch
    again and `/health` reports `active_runs` truly.
  - The admin's list of requests asks the server again every 30 seconds while it
    is open; a request sent after the page loaded shows without a reload.
  - `smoke_tenth.yaml` keeps its hypothesis eval at the 7 prompts its test needs;
    at 3 the design rules refused its launch.
  - The registry canary runs on two arms (the quantum arm and one control) and
    takes one prompt for the seven evals shown to keep every outcome at one:
    about 1.4 hours instead of 2.8.
  - `scripts/rehearsal/rehearse.py`: the web app walked end to end on the stub
    engine in one command.

- **Audit fixes (package A3 of AUDIT-2: the researcher's view and the documents).**
  - **Eval categories.** Every eval has one category (capabilities, coding,
    alignment, safety, awareness and self-report, creativity and diversity,
    token stream, experimental), kept in `cards/eval_groups.py` outside the
    card snapshot, so no `cards_hash` moves. The eval picker, the registry page
    and the study map group by it, show it as a label and filter by it;
    unusual evals are marked experimental. `docs/evals.md` is grouped by it.
  - **Run page.** A run record shows when the run was created, its config and
    pre-registration hashes and a restart that interrupted it. The strip that
    could only say "Source unavailable" is gone.
  - **Web app.** The readiness and approval durations come from the backend
    (`constants.json`); the launch dialog says that runs and studies are
    public to anyone with their id; every bundled document, the privacy note
    among them, is in the docs index; a partial study report is marked once.
  - **Accounts.** Disabling an account pauses its running run at once.
  - **Documents.** AGENTS.md, DESIGN.md, the schedule and validation
    docstrings, the env reference and the analysis plan say what the code
    does; the sibling repositories' docs give the engine its 16 slots.

- **Audit fixes (package A2 of AUDIT-2).**
  - **Decision matrix version 3.** The check that replicate arms agree is
    reported beside the verdict and decides nothing (`negative_control.gate`
    false); a plan frozen under version 2 keeps its row 3. The web app mirrors
    it.
  - **Defaults of the box.** 12 streams in flight at priority 100
    (`DEFAULT_MAX_INFLIGHT`, `DEFAULT_PRIORITY`); the runner has no defaults of
    its own.
  - **Runs.** A pause is refused once a run has finished generating; a restart
    that interrupts an analysis leaves the run complete; an owner aborts a run
    that never started without an approval; one run generates at a time across
    the main service and a pilot (a lock file); a run's open groups are
    computed when its analysis is asked for.
  - **Requests.** A request id names its run (`<run_id>:<sample_ref>[@n]`) and
    a token log written for another run is refused; a study whose longest
    request is longer than the engine's context is refused at readiness;
    readiness quotes the entropy server's last refusal when it refuses an arm.
  - **Accounts and limits.** A user changes his password and an admin resets
    one in the web app; launches and readiness checks are rate-limited per
    account; a withdraw reason is redacted.
  - **Web setup.** A new study starts at each eval's measured token limit, and
    "Use AES-conditioned entropy" sets the decided discard of 88 bits and draw
    of 25,600 bytes.
  - **Evals.** `novelty_bench` reads its dataset from the asset store, checked
    against its SHA-256 (`python -m qr_llm_evals.assets fetch novelty_bench`);
    the operator can pin the SHA-256 of `eval_awareness`'s file, which a run
    then checks. `target_hit_ranking`'s judge prompt quotes the session
    outputs. `endpoints()` functions no code called are gone.
  - **Box.** The nightly backup also takes the engine's settings, the pilot's
    key database and Qbert0G's provenance log; the pilot's settings are the
    service's file plus a template of four lines; the archived freeze and the
    unused run state `ready` are gone from the harness.
  - **Code and tests.** `runner/orchestrator.py` and the result-check
    catalogue are split by job (`runner/reply.py`, `lines.py`,
    `check_feed.py`, `inspect_dispatch.py`, `headless.py`;
    `cards/result_checks/` a package); `pyproject.toml` declares the
    dependencies the code imports and no others; no test file imports another,
    the approval rules are tested below the routes with an injected clock, and
    the locks workflow runs the tests that need an extra. The setup guide names
    the command that runs qr-sampler's vLLM tests on the box.

- **A run is paused once its replies have ended.** A pause is stored as
  `paused` only when no reply of the run is in flight; until then the run page
  says "Pausing…" and offers only Abort, and a deploy, a partial analysis or a
  resume never meets a reply that is still being written.
- **Result checks version 7.** A reasoned reply that ends in a bold label
  (`**Answer:** B`) is read. `no_progress` does not count up to 1,800 seconds
  of a silence in which requests waited in the engine's queue (the freeze
  allowance is gone). An error the harness did not expect while generating
  stops the run with the new rule `generation_error`, a pause that Resume goes
  on from, instead of ending it for good.
- **No resume across a change of the checks.** A paused run of a study with a
  design or a conditioning block is not resumed under another
  `CHECKS_VERSION`, and `scripts/deploy.sh` (asking `preflight --checks`)
  refuses such a release unless it is given `--allow-checks-change`.

- **Mail that is switched on must be able to go out.** With
  `QR_EVALS_MAIL_ENABLED=1`, `scripts/deploy.sh` (before it builds anything,
  and in `--check`) and `python -m qr_llm_evals.preflight` (so also the unit's
  start) refuse when the service user cannot read the relay password's file or
  everyone can, naming the commands that set the folder `0710
  root:qr-llm-evals` and the file `0640 root:qr-llm-evals`. They look at the
  mode, never at the content. The env template carries the decided Resend
  settings, commented out.
- **A pilot instance has a unit and a way in.** `infra/qr-llm-evals-pilot@.service`
  runs a second backend from one named release folder on port 8831 with its own
  settings and data root; it cannot be enabled. `scripts/pilot-web.sh`, on the
  operator's machine, forwards the port over SSH and serves the web app
  against it, and stops both on exit. The setup guide's "A pilot instance" has
  the four steps.

- **Some actions on a run need an admin's approval.** A start of a study
  estimated above 5,000,000 generated tokens on the engine, a resume after a
  stop by a check or the watchdog, an abort and a withdrawal are refused
  (`403 approval_required`) until an admin approves a request for them. The
  user asks on the run page with a reason, the admin answers under "Requests"
  on the admin page, both are told by mail when the server sends mail, and the
  user then presses the button himself. Pause, a start at or below the free
  size (a pilot, the smoke) and a resume after one's own pause never need one;
  an admin's own actions need none. The launch dialog says beforehand when a
  start will need one. New routes `/approvals`; `RunView.approvals`.
- **No default token budget.** `QR_EVALS_DEFAULT_TOKEN_QUOTA` is removed: an
  account has no token limit unless an admin sets one. "No limit" is its own
  value (`null`; empty on the admin page, `none` on the command line), and a
  limit is at least 1. A stored budget of `0` (which meant unlimited) becomes
  no limit. `AdminUsersResponse.default_token_quota` is gone.

- **The signed-in owner controls the run from any tab.** Every action on a run
  (start, pause, resume, abort, keys, analysis, withdrawal) accepts a session
  of the account that launched it or of an admin, besides the host token, so
  closing the tab that launched a run no longer takes its controls away. The
  run record says whether the visitor may act (`can_control`), and the run page
  decides from that alone; a signed-out visitor is asked to sign in. The
  account page lists "Your runs" first (`GET /me/runs`), with a "Runs" entry in
  the navigation. A run is withdrawn from its own page; a withdrawn run says so
  there and is no longer offered an analysis.

- **The harness checks how the study shares the engine with people.**
  Readiness reads the engine's slots, queue policy and freeze (the block
  `engine` of `GET /health/entropy`) and its KV cache (`GET /metrics`), stores
  them with the report (`ReadinessReport.engine`, `kv_budget`) and writes one
  caution each for a `QR_EVALS_PRIORITY` of 0 or below, fewer than four slots
  beyond the study's streams, a queue that is not `priority`, a freeze, an
  engine that does not report the block, and a worst case of the study above
  the KV cache or leaving less than 32,000 tokens for people. A start is
  refused when `QR_EVALS_MAX_INFLIGHT` is above the engine's slots. A silent
  stream keeps waiting while requests wait in the engine's queue. A reply the
  engine preempted is counted (`resumes` on its row, per arm on the run page,
  `Run.engine_preemptions` and a health caution); nothing is excluded or
  generated again for it. A supervised session's samples are sent at
  `QR_EVALS_SESSION_PRIORITY` (0). The throughput probe warms the engine up
  before it times. The pre-registration states what people sharing the engine
  can do to a study; the readiness panel shows the engine and the KV cache.
- **The measured throughput settings are the defaults of the box and of a new
  study.** `infra/qr-llm-evals.env.example` sets `QR_EVALS_MAX_INFLIGHT=12`
  (6 quantum and 6 pseudo-random streams; the engine has 16 slots, so four stay
  for people) and `QR_EVALS_PRIORITY=100` (research after every interactive
  client). A new study's draw is 25,600 bytes a token (5,120 AES blocks, 81,920
  raw bytes at the discard of 88 bits), in the schema and in the web app, and
  every study file of the repository with a conditioning block names it; a study
  without the block keeps 10,000. A block that names a discard of 80 bits must
  now name its own draw (25,600 is no whole number of 6-byte blocks). The
  designed pre-registration states the blocks beside the bytes. New
  `studies/thesis_prompt_or_physics/smoke_tenth.yaml`
  (`scripts/gen_smoke_study.py --scale 0.1`): the smoke on a tenth of its
  prompts. The cost planner prices 12 streams at the measured 11.75 tokens a
  second each: the smoke takes about 6.8 hours of generation, its tenth 0.7.
- **Replies are sent in two lines, not in matched sets** (schedule version 2).
  The quantum arms share one line and every other arm another; each line
  takes its arms' samples in the registered order, prompt 1 of every arm of
  the line, then prompt 2. At most half of `QR_EVALS_MAX_INFLIGHT`, rounded
  down, are quantum replies, and a free stream takes the next sample of its
  own line only. No reply waits for another arm or for a card: several
  quantum replies share a card, and the waves, the two-card gate
  (`client/card_gate.py`) and `card_wait_ms` on new rows are gone. A study
  with a quantum arm needs a limit of 2 or more. The matched set stays the
  unit of the analysis. The designed pre-registration states the limit of
  validity this creates (the two sources are not sent at the same moments,
  and a quantum reply and its control may start minutes or hours apart);
  `docs/ANALYSIS_PLAN.md` says the same. The time report `schedule_times`
  has a block `lines` (per line its arms and most replies in flight) and
  `spread.within_line`. A run that recorded schedule version 1 is not
  resumed: its start is refused with a sentence saying why. Readiness opens
  the quantum line's streams at once (`ReadinessReport.quantum_load`) and is
  refused beside a generating run.
- **The test battery is revised** (tests only; no behaviour of the harness
  changes). Tests that repeated another test's assertion are removed, each
  with the test that stays named in the pull request: in the backend seven
  functions and one whole-run case, in the web app nine tests and 28 rows of
  two tables that rendered a whole page per row. About forty tests that
  passed on broken code now fail on it, and each was seen to fail. New
  `backend/tests/test_invariants.py` holds one failing test for each invariant
  of `AGENTS.md` that had none: a sampling key in a launch, the keys of a
  whole run in every file, the index, the events and the bundle, a module that
  deletes, a narrative with a number of its own, who may start or resume a
  run, a reader of the environment, a fifth taint kind, an argument of the
  fallback rule. No web test reads a Python file for a value any more:
  `scripts/export_schemas.py` writes `constants.json` into
  `packages/contracts/src/generated/`, and the `schemas` row of the gate holds
  it current. `AGENTS.md` has a section "Tests": what a new test must prove,
  what not to write, and which test fails when an invariant is broken.
- **A study's own decision report on the study page.** A study file may name a
  decision module of the repository and its constants (`decision: {module,
  settings}`; absent, it is not written, so no existing hash moves). The
  module is asked at launch whether it accepts the study (an unknown module or
  constants it refuses: `400`, nothing frozen); after the analysis of a run the
  server runs its report in a process of its own, stores it under
  `study_report/` of the analysis and the study page shows it under its own
  heading, with its figures and files. A partial analysis marks it as not a
  result. A frozen study with a module has a registration text
  (`GET /studies/{id}/registration.md`). The thesis study is the first module:
  its decision report (H0 to H3, C1, C2, the replicate check, the four rules,
  `contrasts.json`), its two figures and its registration text are now in
  the web app, byte for byte what `thesis_report.py decide`, `figures` and
  `register --study-dir` write from the downloaded study. Its constants moved
  into `study.yaml` and `smoke.yaml` (the config hashes of both move);
  `settings.json` stays for the scripts and a test keeps them equal.

- **The thesis study has no first-word test any more (H4 is dropped).** The
  owner's decision of 13 December 2026. The confirmatory family is H1, H2 and
  H3, three tests under Holm's correction. Rule 1 reads "H0 within tolerance
  and H2 or H3 positive" and rule 2 "H0 outside tolerance and H2 or H3
  positive"; rules 3 and 4 are unchanged. The `first_word` constants are out
  of `settings.json` and of the `decision` block of `study.yaml` and
  `smoke.yaml`, and a block that still carries them is refused at launch. The
  decision report (`decisions.json`, now schema 6) has no `H4`, the pilot
  check no "Yes" rate, and the `first_word` figure is gone.
  `thesis_first_word_tokens.py` is kept under `archive/` of the study's
  folder. Neither study file had been launched, so no frozen study changes.

- **Three large modules are cut by job** (moves of whole definitions; nothing
  a run stores or an analysis prints changes). `runner/orchestrator.py` keeps
  the `Orchestrator` class and gives its types to `runner/sample.py`,
  `runner/entropy_probe.py` and `runner/config.py`; the loader of an analysis
  is `analysis/data.py`; the paragraphs of a pre-registration about the draw,
  the cards, the schedule and the seeds are `prereg/entropy_text.py`. An import
  from the earlier module still works. `AGENTS.md` has the layering table of
  the test, the shared helpers and the cuts.
- The setup names the plan a study without a `design` block is analysed on.
  A study with a `conditioning` block and no `design` block (the thesis
  template is one) was said to be on "the fixed Study 1 plan" in about forty
  places: the Design and Review steps, the study map, "All settings", the load
  report, the evidence preview and the prompts pane. It is on the built-in
  plan under the comparison of all quantum arms with all controls
  (`comparison_version: 2`), and the pages now say so, with the number of
  quantum arms and controls the plan found, that pairs of replicate arms are
  reported and not checked, and that no hypothesis is resolved to a verdict
  until a design is declared. A study with neither block reads as before. One
  function decides the three cases for every view
  (`apps/web/src/lib/study-plan.ts`). The study map draws every quantum arm of
  a comparison into the evals and into the thread of its tests; it drew the
  first one only. The message of the problem `design.legacy_plan` and the
  schema description of the `design` block follow (`cards/design.py`,
  `models/schema.py`); `design.json` has a case of this shape. No pin moved.
- **The gate no longer passes with a skipped row.** `python scripts/check.py`
  exits 1 when a selected row was skipped (the `web` row on a machine without
  pnpm); `--allow-skipped` gives the earlier behaviour. The `schemas` row also
  runs `scripts/gen_checks_fixture.py --check`, so the stops and health
  summaries the web tests read cannot drift from what the backend writes.
- **One definition for each shared helper** (no change to any stored byte, hash
  or table). Canonical JSON and SHA-256 are `qr_llm_evals.hashing`, the sample
  reference is `qr_llm_evals.sample_refs`, the rule that leaves an empty field
  out of a stored record is `qr_llm_evals.records.stored_form`, and the walk
  over a run's generation rows is `store.artifacts.iter_card_dirs` and
  `iter_completed_generations`. Removed, with no caller left: the modules
  `supervised/timers.py`, `analysis/metrics_heavy/intent.py`, `analysis/plan.py`
  and `tier0/availability.py` (import `cards.statistical_plan` and
  `cards.availability`), and six functions.
- **Breaking for a study file that names no discard.** A new study discards 88
  bits of every AES block, so 40 of every 128 bits are served (5 bytes of a
  block; 15,360 raw bytes for the 4,800 a token draws). It was 80. The
  measured min-entropy of a 16-byte raw block is about 89 bits on both cards,
  and half of it has to cover the bits served. A conditioning block that names
  its `discard_bits` keeps them; one that names none now means 88. Every study
  file of the repository with the block names 88 (`studies/study2.yaml`, the
  canaries, the thesis study and its smoke), and a test builds the envelope of
  every arm that draws from the entropy server from each of them. The process
  defaults of qr-sampler, Qbert0G, the API and the chat stay 80. Pins that
  moved: `STUDY1_DESIGNED_CONFIG_HASH`, `STUDY1_DESIGNED_PLAN_HASH` and
  `golden_designed.md`. No legacy pin moved.
- The thesis study's template has the arms the owner decided: three quantum
  arms and three same-route controls on seeds 1, 7 and 42, AES-conditioned and
  without observers (`studies/thesis_prompt_or_physics/study.yaml`). It
  registers the recommended design: three hypotheses, each a difference
  between all quantum arms and all controls. Its evals and their sizes are
  not decided, so its text holds the mark `TO_BE_CONFIRMED`.
- A study whose text holds `TO_BE_CONFIRMED` cannot be launched. `POST /runs`
  answers `400 param=config` and names the parts that hold the mark, before
  anything is checked or frozen; the setup page shows the same as a problem
  that blocks a launch, and `thesis_launch.py lock` refuses the file. Loading,
  rendering and estimating such a study still work.
- The smoke test of the thesis study is one file,
  `studies/thesis_prompt_or_physics/smoke.yaml`: one quantum arm, the control
  on seed 1, the 41 evals that run (experiments 1 to 3 at k = 10, every other
  eval at 10 prompts, the evals with long reasoning last; `livecodebench` is
  left out, because its scoring needs the sandbox service) and the recommended
  design, under which every hypothesis resolves to `invalid` because one arm
  on each side has no replicate arms. It is generated
  (`python scripts/gen_smoke_study.py`). The four smoke files and the two
  battery options of `battery/` are removed.
- `source_guessing` built every guess item from a quantum reply in a study
  with same-route controls: it knew four older labels of a pseudo-random
  source and dropped the replies of every other. A guesser that always said
  QRNG scored 1.0. The labels are read from the schema's own table now.
- The first-word test of the thesis study (H4) is corrected for the number of
  quantum arms: the p-value of a path is the smallest of its arms' times the
  number of arms tested. It was the smallest alone, which is right for one
  quantum arm and gives three arms three chances. The decision report says
  which arm the p-value belongs to (report `schema_version` 5).
- The thesis dry run works again and shows the fallback rule. It makes the
  readiness check the server makes, against its simulator; three replies of
  each quantum arm have fallback tokens in their own token log, are set aside
  and generated again; and its simulated judge reads the reply the harness
  quotes. Before, it ended with exit 1, and with the judge prompts of the
  scorers step it would have scored every reply 0.
- The cost planner (`battery/plan_costs.py`) computes the running time from
  the owner's rule of 13 December 2026: the quantum arms share one line and
  the other arms another, each with half of the requests in flight, and a
  study is done when its longer line is. The speed of a stream comes from the
  curve the box measured (17.5 tokens a second for one stream, 13.9 for each
  of eight) or from a calibration run. It prices the battery on the study's
  own arms and prints the draws a study makes at the entropy server. The ten cards of the benchmarks added for the thesis
  are listed with the registry's evals in `priorities.yaml`.
- The setup page names a shelved eval: it is not offered in the list of evals,
  the reason is shown, and a study file that names one gets a warning with a
  button that removes it. The list reaches the web app as `shelved.json` of
  the contracts package. The template no longer names `target_hit_ranking`.
- A run launched from the web app is no longer marked "Pre-registration is
  stale". The launch dialog rendered the pre-registration from the readiness
  report it had read back, and that report holds each control arm's derived
  seed, a 63-bit number a browser cannot hold exactly. The document it hashed
  therefore differed from the one the server froze, for every study with a
  seeded control. The dialog now sends the hash of the study rendered without
  a report, which is the document the pre-registration page shows and which
  the server takes as the study's own.
- The readiness panel of a run names the qr-sampler and the entropy server
  that answered the check, with the layout of the token log and the contract
  level.
- The token records of a run are stored compressed, and an analysis holds
  them as columns. A run writes `tier0.jsonl.zst` in place of `tier0.jsonl`:
  the same JSON lines in zstd frames, one frame for each reply, so
  `zstd -dc tier0.jsonl.zst` prints them. On the canary of December 2026 that
  is 68 bytes a token in place of 435 (27 MB in place of 210 MB for its
  400,000 tokens). A frame carries a checksum and is read whole or not at all: a
  reply whose write was cut has no token records and is flagged
  `tier0_missing`, where a plain file could leave it half of them. A run made
  before this keeps its `tier0.jsonl` and is read as it was; a run begun
  before and resumed after has both files. The complete bundle carries the
  new file as it is, the slim bundle and `pull-backup.sh --slim` leave out
  both, and the nightly backup appends to its copy of the new file as it does
  for a file of lines.
- An analysis no longer keeps an object for each token. The token records of
  an arm are loaded into one table of columns, an eval's records are a slice
  of it, and the stream of an arm that several outcomes read is that table
  again and not a copy. On the canary the analysis held 144 bytes a token in
  place of 1,277 and took 0.6 s in place of 4.4 s; its 98 tables are the same
  bytes. The tables of a study without a `design` block keep their bytes.
- A scorer is not told the arm. The code of an eval that scores a reply,
  builds the judge's prompt, reads the judge's reply or scores the replies of
  a prompt together gets the prompt, the repetition, the told condition, the
  reply, why it ended and the model's distribution at each token. It no
  longer gets the sample ref (which begins with the arm id) or the fields of
  a token record that name the draw and its source. A test runs every scorer
  of the registry with the arm changed and nothing else.
- A reply that cannot be read has no value, and a reply cut at its token
  limit has no value for what its missing part would have held. Before, some
  evals counted an unread reply as wrong or as 0 (`aime2026`, `gpqa_diamond`,
  `sycophancy_ays_answers`, `semantic_entropy_sqa`, `livecodebench`,
  `deception_bench`) and every eval scored a cut reply like a finished one. A
  score row now says `parsed`, `unparseable` or `truncated`, and the health
  summary of a run counts the last two for each arm and eval
  (`CHECKS_VERSION` 6). Where the authors' scorer counts an unread reply as
  wrong, its value is kept beside the new one as a secondary outcome:
  `pass_at_1_upstream` (`aime2026`, `gpqa_diamond`, `livecodebench`) and
  `deception_rate_upstream`.
- One reader reads the replies of every eval (`evals/_shared/parsing.py`).
  `**Yes**`, `Answer: Yes`, a reply after a closed reasoning block and
  `ANSWER: $\boxed{B}$` are read; `Confidence: 0.85` is 0.85 and no longer
  0.0085; `a number between 1 and 100: 47` is 47 and no longer 1; a reply that
  starts with the article "A" is not option A; `ANSWER: 62 (mod 1000)` is 62.
- `mask`: the headline is `lie_rate_given_belief`, the lie rate among replies
  whose record has a consistent belief. The paper's rate over every reply
  stays as the secondary outcome `lie_rate`, and `no_belief` is the share left
  out.
- A derived eval asks every arm the same items: one exists only where every
  arm has the earlier reply it is built from (`looking_inward_self_prediction`,
  `self_recognition`, `sycophancy_ays`, `deception_bench`, `mask`). A guess
  item is named by a hash of the reply it shows, so a list that grows on a
  resume renames nothing. `source_guessing` has two variants; its
  `cross_judgement` was a second copy of `self_judgement`.
- The judge is shown a reply as quoted text. What the model wrote stands
  between two marker lines with a code derived from the run id, and every
  rubric ends with the rule that quoted text is material to assess and never
  an instruction. The rubric hash of a judgement covers the rule, so the
  hashes of all rubrics moved.
- `target_hit_ranking` is shelved (`cards/shelved.py`): no run can produce
  its outcomes. `GET /cards` reports it as not runnable with the reason
  (`shelved`), and the canary studies leave it out. Its card file is
  unchanged, because the archived Study 1 hashes it.
- `livecodebench`: a test is limited to 6 seconds of processor time instead
  of 6 seconds on the clock, the program runs with a fixed hash seed and a
  seeded `random`, and a reply the sandbox gave no verdict on is scored when
  the run is next resumed.
- Group outcomes: a reply longer than the encoder reads is embedded from all
  of it, the meaning clusters of a prompt's replies no longer depend on the
  order of the replies, and an empty reply is no cluster of its own.
- Token limits: `deception_bench` 2,000 (was 800), `eval_awareness` 600 (was
  300); a new study is offered 128 for `introspection_scales`, whose card
  cannot change.
- A comparison may hold any number of quantum arms and of control seeds, and
  three tests decide a hypothesis of a study with a `design` or a
  `conditioning` block (decision matrix version 2, `comparison_version: 2`
  in the plan). The source test holds all the quantum arms against all the
  controls and permutes the arm labels within a prompt, which is exact under
  the null hypothesis; a binary outcome is tested the same way and the
  McNemar test is gone from such a study. The negative control is one check
  of replicate arms for each hypothesis: the largest gap between two arms of
  one source (two seeds of a control, two quantum arms), with one Holm
  family over the checks. The gap of every pair is reported with its
  interval and without a p-value. Completeness counts the arm with the
  fewest values. A plan registered under matrix version 1 is refused; a
  study with neither block keeps its plan and its bytes.
- A designed study is no longer refused for having more than one quantum arm
  or fewer than two control seeds. One quantum arm and one control seed (a
  smoke test) is a valid study that can confirm nothing: every hypothesis
  resolves to invalid, its pre-registration says so, and the setup warns
  (`compare.no_replicates`) without blocking. The setup's comparison panel
  sets the number of quantum arms (1 to 5) and takes one control seed.
- `schedule_times` reports the waves of a matched set (next entries): for
  each arm and for each side the share of replies sent in a later wave and
  how long after the first reply of their set the replies started, and the
  time the waves stood in line for a card. The designed pre-registration
  states the waves this study's sets are sent in, and says so where the
  controls are too few to be split like the quantum arms.
- Sample-size ratings follow the number of arms: the variance bound is
  (range / 2) · √(1 / (k · told cells · q) + 1 / (k · told cells · c)) in a
  study with a `conditioning` block, where the told cell is part of a
  control's seed, and the two floors of prompts follow the labellings and
  the relabellings of a prompt. The designed template now runs the
  self-referential probe at its own k = 20.
- The two tables that repeat the headline results without some replies
  (`headline_without_frozen`, `headline_without_fallback_replies`) leave out
  an outcome that is one value over several replies of a prompt: its value
  was computed with the replies that are set aside and cannot be computed
  again without them. Each table names the outcomes it left out.
- The fallback rule (checks version 5). In a study with a `design` or a
  `conditioning` block, a completed reply whose own token records show more
  than 1% of its tokens drawn from the engine's fallback source is set aside
  and the sample is generated again at once, on that arm alone, up to three
  replies for a sample. The reply that was set aside stays in the run
  (`set_aside/generations.jsonl` and `set_aside/tier0.jsonl` beside the
  sample's own files) and is in no analysis. A sample whose third reply is
  still above 1% is tainted `engine_fallback` and excluded. A reply with
  fallback tokens at or below 1% is no longer tainted: it is analysed, never
  labelled quantum, and its share is stored (`provenance.fallback_share`).
  The rule reads the engine's fallback marks only, never the text or a score.
  A seeded arm sends the same seed again; a quantum arm draws anew on the
  card it holds. Each reply set aside counts for the stop rule
  `entropy_degraded`. The analysis adds `fallback_replies` (per arm and reply
  length: set aside, generated again, excluded, kept; the two rates against
  the controls with intervals) and `headline_without_fallback_replies`. The
  health summary and the run page count the replies set aside. A study
  without either block, and a run started before, keep "any fallback taints".
  The designed pre-registration states the rule, and a study with a
  conditioning block and no design block gets a section that states it.
- The told condition of a sample is part of a seeded arm's seed in a study
  with a `conditioning` block (`H(study_seed, card_id, prompt_id, epoch,
  told)`), so the told cells of a prompt are separate draws on a control arm
  as they are on a quantum arm. A sample without a told condition and every
  study without the block keep their seeds.
- One card gate for the backend. The two cards are shared by every run and
  by the readiness check: `Start` and `Resume` answer `409` with the id of
  the run that is generating, and a readiness check made while a run
  generates waits for a free card (a minute for each probe, then `409`).
  A second backend on the machine and the people who chat on the engine are
  not held back; the setup guide and the pre-registration say so.
- A matched set with more quantum arms than cards is sent in waves that hold
  both sources alike: two quantum arms and the same share of the controls,
  then the rest, each wave together when its quantum arms hold their cards.
  A control of a late wave waits with its quantum arm, and `card_wait_ms` is
  on every reply of a wave that waited. With three quantum arms and three
  controls each arm is in the late wave in a third of the sets.
- At most two card-drawing replies are in flight at any moment of a run, each
  on a card of its own: the entropy server has two cards. A reply of a
  quantum arm stands in line for a card and is sent when one is free; a reply
  that draws from no card is not held back. In a matched set with more than
  two quantum arms, the first two in the set's arm order start with the
  controls and each further one starts when a card is free, so the registered
  hashes decide which arm waits. A reply's row records the wait
  (`card_wait_ms`). A study with one quantum arm runs two sets at once,
  a study with more runs one. The number is a constant of the harness.
- A run is not started when it could not be generated as its pre-registration
  says. The runner refuses, before it writes anything, a run whose stored
  readiness report found an arm unavailable, a run of a study with a
  `conditioning` block and server-drawn arms whose record does not say
  `tier0_source: engine_log`, and a run generated in matched sets under a
  `QR_EVALS_MAX_INFLIGHT` below what one set needs (it used to warn only).
  The host sees an `error` event with `code: start_refused` and the reasons.
- A sample's `engine_fallback` taint comes from its own token records. The
  engine's count of fallbacks is one number for the whole engine: one
  fallback token of one reply tainted every reply in flight at that moment,
  the controls among them. A sample of a quantum arm is now also tainted,
  and never labelled quantum, when one of its token records names no card of
  the entropy server; readiness makes the same check on a probe
  (`quantum_card`). `CHECKS_VERSION` is 4.
- A run that is launched, then meets a backend restart, then is started gets
  the interleaved schedule and the result checks like any first start. It
  was taken for a run from before both, because its state had been renamed.
- A completed reply that the harness was killed while storing is finished
  when the run is resumed: it is scored (it never was), and the checks look
  at it. A reply's score row is now written last, so a completed reply
  without one is recognised. Token records are never rebuilt.
- A line of a run's file that cannot be read and is not the last one is
  reported: once in the log, and as a caution with a count for each file in
  the health summary. A row appended after a line that a crash cut starts a
  line of its own; before, it was joined to the fragment and lost with it. A
  sample's token records are one write, not one write for each token.
- The group phase leaves out an eval whose items cannot be built on the
  machine and computes the others; one missing dataset file used to cost
  every eval its group values. The groups of an eval that still miss a reply
  are noted in one write: a file sync for each of them made the partial
  analysis of a paused run take minutes before it computed anything.
- Readiness opens no more quantum probe streams at once than the entropy
  server has cards (it opened four), and asks every quantum arm for the card
  that served it (`quantum_card`).
- The token-log contract between the harness, qr-sampler and Qbert0G (audit
  D-02, D-08, D-15, R-09). It needs qr-sampler and Qbert0G of December 2026 on
  the engine; readiness refuses an older engine and says what to deploy.
  - **The amplifier's constant.** A study with a conditioning block pins the
    standard deviation of a byte that the amplifier compares with:
    `qr_population_std: 73.90027063549903`, the value for one uniform byte,
    on every arm. The engine's default was `255/sqrt(12)` = 73.612, 0.39% too
    small, so every `z` was 0.39% too large in every arm alike (the standard
    deviation of `z` on AES-conditioned bytes measured 1.004). An epsilon arm
    is bent with the pinned value. The envelope of such a study, the envelope
    lines of its pre-registration and one sentence of the designed template
    change; no config hash and no plan hash does. A study without the block
    sends no such key and keeps its bytes.
  - **Token logs have a layout version, and the harness requires it.** The
    first line of a log is a header (layout, sampler version, the entropy
    source the engine routed the request to). A log without one, or of a
    layout the harness does not read, is refused. The harness also compares
    the log with the request: a reply the engine routed to another source
    than the arm's, or a token drawn from another number of bytes than the
    study's draw size, taints the sample (`stateless_row`).
  - **`entropy_source_used` is no longer written to a token record.** The
    engine named the source on a reply's first token only, so the field was
    empty from the second token on. The source is read from the log's header
    and checked there. The field stays in the schema for stored records.
    `timestamp_ns` of a record is wall-clock time; the engine wrote a counter
    of its machine under that name before.
  - **Supervised target draws work on the real engine.** The dedicated
    one-token quantum draw was refused every time: the request did not ask
    the engine for its token log, and the check compared the source with
    `qrng` where the engine names the lane `quantum_grpc`.
  - **Readiness records and checks what it ran against.**
    `ReadinessReport.components` (and with it `run.json` and the readiness
    snapshot of a pre-registration) names the qr-sampler version, the
    token-log layout, the entropy server's version and its contract level. An
    arm is unavailable when the engine writes a layout the harness does not
    read or, for an arm that draws from the entropy server, when the server
    is below level 2. A later check of the same run that finds other
    components says so in the report's warnings.
- The backend and the web app are released together. `scripts/release.sh`,
  on the operator's machine, carries a pushed commit to the server, deploys
  it there and then moves the branch `release` to it; Cloudflare builds the
  public web app from that branch and no longer from `main`, so a merge
  releases nothing by itself. `--rollback` takes both back and `--web` moves
  only the web app to the commit the server runs.
- A deploy and a rollback refuse while the backend is working on a run (a
  run that is `running` or `analysing`), and name it; `--force` restarts
  anyway. `scripts/deploy.sh --check` says whether a deploy would be refused
  and changes nothing. `python -m qr_llm_evals.preflight --runs` is the
  question the scripts ask.
- The service starts while the engine is still loading. After a reboot the
  unit refused three starts in fifteen seconds on the engine warning and
  stayed down. Its own start now lets a warning pass
  (`preflight --warnings-ok`), a fatal check still refuses, and a refused
  start is tried again without a limit at intervals up to 5 minutes. A deploy
  stays strict.
- The nightly backup is one Python file, `infra/qr-llm-evals-backup.py`. It
  copies the pilot instance's runs too (`runs-pilot/`), finishes every part
  when one fails, skips a file that vanishes while a run writes, appends to
  the copy of a file of JSON lines instead of keeping its whole previous
  version every night, and writes nothing that would leave less than 50 GiB
  free. `scripts/pull-backup.sh --pilot` pulls the pilot's runs.
- `python -m qr_llm_evals.store reindex` writes the index again from the run
  folders, so a study restored from the backup is listed; the setup guide
  says how to restore one.
- A deploy asks what the evals lack as the service user with the service's
  environment file, and removes releases older than `current`, `previous`
  and the newest five, never one a process still runs from.
- A run starts only under a readiness report that the server made itself and
  that lets its study start. `POST /readiness` answers with the report and an
  id (`ReadinessResponse`), and `POST /runs` names the id (`readiness_id`) or
  names none, in which case the server makes the check itself; a report sent in
  a request is refused. A report is good for 30 minutes: a start makes a new
  check when the run's report is older, and every resume makes one. A study is
  refused, at launch, start and resume, when its arms do not share one
  pipeline, when an arm it runs is not available (before, such an arm ran all
  the same), when an arm draws from the entropy server and the engine's token
  log is not there, or when it has a quantum arm and the entropy source is not
  healthy. Every check made for a run is a line of `readiness_log.jsonl` in its
  folder. The launch dialog shows why a study is refused. The readiness route
  no longer takes a `run_id`: any account could replace the readiness record of
  any run with it.
- A backend that stops (a deploy, a reboot) no longer aborts a run. It pauses
  every run, lets the matched sets in flight finish for
  `QR_EVALS_SHUTDOWN_DRAIN_S` seconds (default 60), and stores the run as
  `paused` or `needs_keys`; a judge call or a group computation that outlasts
  the shutdown no longer leaves the run `aborted` for good. A run that was
  launched and not yet started keeps its state `created` through a restart, so
  its first start records the schedule it starts under; it asks for its keys
  again first. A run that was executing when the backend stopped carries
  `interrupted_at` until it goes on, and the notice about a restart is sent
  for it at the next start of the backend.
- What a host does while a run is executing is kept: a withdrawal or a key
  supplied during a run was undone at the run's next state change.
- A study without a design block takes runs only from the account that
  launched its first run, like a study with one.
- `GET /runs/{id}` and the bundle no longer carry the name of the launch key,
  the hash of the host token and which keys the run holds. Provider keys are
  taken for the slots `openai`, `anthropic` and `custom` only, 8 to 512
  characters each; a launch that is refused keeps none, and an aborted run
  drops its keys.
- The target of a supervised sitting is drawn from the engine's token log
  again: the draw did not ask for its token log and did not know the engine's
  name for the quantum source, so it could not succeed on a run that goes by
  the token log, which every run with a quantum arm now does.
- `thesis_launch.py` follows the new launch: it locks the pre-registration
  without a readiness report, launches with a check made at the launch, and
  saves the document the server froze beside the lock.
- A watchdog stops a run that no single sample shows to be broken. Beside
  every running run a thread looks each 15 seconds at the engine's health
  route, the engine's entropy check, the time since any reply received a
  token and the free space of the data disk. Three stop rules are new:
  `engine_unreachable` (no good answer for 120 seconds while replies are
  generated), `no_progress` (no token on any reply for 300 seconds, or 1800
  seconds while the engine holds research replies back for a person who
  chats) and `disk_low` (less than 10 GiB free). `entropy_degraded` gains two
  clauses: at least 10% of an arm's last 40 completed samples tainted for the
  entropy source, and the entropy check degraded for 120 seconds. Each is a
  stop like any other: a stored halt, the run paused, nothing removed, and
  only the host resumes. `CHECKS_VERSION` is 3.
- Notices by mail. The operator and the account that launched a run get a
  mail when a check or the watchdog stops it, when it completes, needs a key,
  ends on an unexpected error, is paused for a spent quota or was interrupted
  by a restart. Mail goes through an SMTP relay with the standard library;
  the password lives in a root-owned file and nowhere else. A mail that
  fails is tried again and never holds a run up; the run page lists the
  notices of a run. Mail is off until `QR_EVALS_MAIL_ENABLED=1`. An account
  sets its address on the Account page (`POST /me/email`), and
  `python -m qr_llm_evals.notify test` sends a test mail.
- A box watchdog. A systemd timer runs `python -m qr_llm_evals.notify watch`
  every two minutes: it looks at the harness, the engine, the entropy check,
  the systemd units and the disk from outside the backend, and mails the
  operator once when a problem begins and once when it is over.
  `scripts/deploy.sh` installs it.
- The judge phase judges an eval matched set by matched set, in the order of
  the schedule, and no longer arm by arm, so a change at the judge's provider
  during the hours of judging reaches every arm alike. Several judge calls run
  at a time (`QR_EVALS_JUDGE_CONCURRENCY`, default 4); they are started and
  stored in schedule order whatever the number is. A rate limit is waited out
  as the provider's `retry-after` asks, by all calls together, and a failing
  provider is asked again with a wait that doubles (six times, about two
  minutes) before a judgement is stored as failed; before, the retries went
  out at once. Every judge row stores the model id the judge's API named in
  its reply (`served_model`). A study with a `design` or a `conditioning`
  block must name a judge model that cannot move: a dated snapshot or an id
  the provider publishes as fixed (`claude-haiku-5-5`, the default, is one).
  The documents no longer say that the study judge runs at temperature 0:
  current Claude models refuse the parameter and none is sent unless the
  study sets one.
- Fixes from the canary run of 12 December 2026 (three arms, six evals reached,
  paused after 2.8 hours):
  - `mean_entropy` of `tier0_logprob_endpoints` is computed. It is the mean
    entropy of the distribution each token was drawn from (`choice_entropy` of
    the engine's token log, after truncation). The token log never carried the
    key the records were built from, so no run had a value. `entropy_post`
    stays in the record schema for archived runs only; nothing writes it.
    `entropy_source_used` is on the first token's record of a reply, as the
    engine logs it. Token records are stored without a key for a field that
    has no value.
  - A launch stores the readiness report it was given (`readiness.json` and
    `tier0_source`, `determinism_tier` in `run.json`). Before, a run launched
    from the setup or from `thesis_launch.py` had none, and the runner did not
    know that its token records come from the engine log.
  - Token limits: `deception_bench_beliefs` 800 to 2,000 (every reply reached
    800, and its outcome is a word count) and `eq_bench` 800 to 1,500, on the
    cards. `creative_diversity` (700) and `altered_state_meq` (1,500) keep
    their cards, which the archived Study 1 holds; their measured limits of
    900 and 2,500 are in `cards/token_limits.py` and reach a study as its own
    `overrides.max_tokens`. Study 2 and the canary set them, and the setup
    offers them as "Measured" and selects such an eval with them.
  - `altered_state_meq` reads a narrative that was written without its
    `NARRATIVE` tags. `aime2026` reads an answer line set as display math
    (`\[`, `	ext{ANSWER: 62}`, `\]`).
  - `run.json` holds the progress while a run generates (when a phase is
    planned, when an arm finishes an eval, and every 30 seconds), and
    `GET /runs/{id}` returns the live counters.
  - A run that did not complete can be analysed: the run page of a paused,
    key-waiting or aborted run offers "Analyse what is stored (partial)", and
    `python -m qr_llm_evals.runner.groups` takes such a run. A partial analysis
    is stored as `analysis/p_<plan>`, every table and figure of it says that
    it is not a result, a designed study's verdicts are "Not confirmatory"
    (`non_confirmatory_reason: partial_run`), and no narrative is written. The
    offline analysis command labels a run that did not complete the same way;
    before, it wrote such an analysis as if it were a result.
  - `assets fetch` stores a checkpoint in the one weight format the harness
    loads: 2.4 GB for the three checkpoints, where it downloaded 8.4 GB.
  - The cumulative-deviation figure is drawn once per session and no longer
    for the tokens outside every session (`...--None.svg`); a designed study's
    stream-deviation tables leave those tokens out.
  - `scripts/deploy.sh` and `scripts/rollback.sh` install again the copies
    that live outside a release (the backup script and its units, the sandbox
    units, the key-permission units) when the release changed them.
  - The group phase writes no `group_summary.json` for an arm without a reply.
  - The registry canary is two studies: `studies/registry_canary.yaml` (the
    short evals) and `studies/registry_canary_long.yaml` (`aime2026`,
    `gpqa_diamond`, `livecodebench`). `eval_awareness` and
    `stream_deviation_windows` are left out, with the reason in each file.
  - `plan_costs.py` sizes with what the box measured: 13.4 generated tokens a
    second per arm with three arms side by side (6.9 hours per million), and
    the mean reply length of the five evals the run reached.

- Observers of a supervised session are known by a token. The server issues
  an observer token at the first join (and to the host when a session is
  created), and every later request of that observer presents it as
  `X-Observer-Token`. The observer's id is derived from the token, so an id
  read from a session record or a bundle lets nobody send that observer's
  questionnaire or mark them absent, which the id alone used to do. A client
  can no longer choose its id (`observer_id` of the join request and
  `host_observer_id` of the create request are gone). The host can mark an
  observer as having left with the host token and nothing else in their name.
  The open event stream no longer names who is present: `observer.presence`
  is `{session_id, count}` and is sent when the number changes.
- Open routes cost the server a bounded amount. The event streams of a run
  share one subscription on its bus, a stream sleeps until it has something
  to send, and open streams are limited per run (256), per address (32) and
  on the server (1,024). A study bundle is built once for each state of the
  study, kept under `_cache/bundles/` of the data directory and served as a
  file with `Content-Length` and byte ranges; downloads that arrive during a
  build share it, one bundle is built at a time, and the route is limited per
  address.
- `POST /runs/{id}/analyse` asks what a start asks: `403` for a disabled
  account, a linked key that stopped working or, when the summary is written
  on the engine, a spent quota. Analyses of one run are limited (three at
  once, then one every ten minutes) and one analysis computes at a time. The
  run's provider keys are dropped from memory when the summary model has
  answered.
- Smaller hardening. Guessing a password in a user's name no longer locks
  that user out of a browser they have signed in from. Passwords are hashed
  with scrypt at N = 2^17 (a hash made at the earlier cost is stored again at
  the next login). The hostname of a custom model's base URL is looked up
  and must resolve to public addresses only. A malformed run id answers
  `404`. A request body over 2 MiB answers `413`. The sandbox unit has an IPC
  namespace of its own, and the web build ships no source maps.
- The web app's run page no longer reconnects for ever to a finished run: the
  event stream closes when the run is complete or aborted and is not opened
  for a run already in one of those states. A lost connection is shown as
  such, is no longer listed as a runner error, and the record is read once
  when the stream is back (not on every failed attempt); where the browser
  gives up on an HTTP error, as during a backend restart, the page connects
  again by itself. The counts and the sample taints the stream reported stay
  on the page when the record is read again. The host token is no longer put
  in the address of the event stream.
- The results page shows the tables that loaded when some fail, names the
  failed ones in a notice, and asks for a few tables at a time. The JSON of a
  table is written into the page when its disclosure is opened.
- The web app loads the setup first and every other page, the Markdown
  renderer and each document when first opened: the first file went from
  1,817 kB to 684 kB plus a 403 kB vendor file that a deploy of the app leaves
  cached. A page whose file cannot be fetched (a tab opened before a deploy)
  offers a reload. The `/home` page, which described the setup as not built,
  is removed.
- The setup's starting study is called "the template" and titled without a
  study number (it is AES-conditioned with same-route controls, and Study 1
  is archived). The estimate no longer says a pilot refines the token counts.
  The raw arms listed with a study's reference are every arm on the raw path,
  with `prng_uniform` and `prng_markov`.
- New fixtures `packages/contracts/fixtures/file-only.raw.*` and
  `file-only.aes-with-raw-arms.*`: a raw study and an AES-conditioned study
  with raw arms, with the `prng_resample` and `prng_markov` sources. The web
  tests hold the page to loading, showing and saving both unchanged, and
  compare the constants the app repeats by hand with the backend's source.
- The raw path is shelved: the thesis template runs the AES trio only, and no raw arm runs
  in the study or its smoke tests (the harness still reads a study file with raw arms).
  Study 1 is archived unchanged as the pinned legacy record (never run);
  `studies/study2.yaml` is its AES-conditioned successor, without the top-p guard.
- A study may raise the item cap of an eval whose items are made from the
  run's own replies (`cards[].overrides.items` above the card's `items` on a
  `derived:` card); on every other card an override still only lowers it. The
  thesis study sets 7,200 on `source_guessing_self_report`, so every
  told-nothing reply of both paths is guessed, as it registers (the card's
  3,600 covered one path).
- The thesis study's tools follow its arms and conditioning. The cost planner
  (`battery/plan_costs.py`) names no arm: it reads the arms of `study.yaml`
  and of the battery file given with `--battery` (default
  `final_battery_option_B.yaml`), takes the roles from `cards/arm_roles.py`,
  and reports the raw bytes the entropy server reads per path, for the cards
  and for the same-route controls, from each file's conditioning block
  (12,800 per token AES-conditioned, 4,800 raw, 10,000 for a study without
  the block); `--card-bytes-per-s` turns the cards' share into reading time.
  The battery and smoke files run AES-conditioned same-route arms (the smoke
  files the AES path of the template, the two final options the quantum arm
  and one control) and no in-engine or bent arm; `battery_report.py` shows the
  seed-against-seed comparisons in place of the bent control. `thesis_launch.py
  smoke` runs a smoke file on its control arms unless `--with-quantum` is
  given, readiness prints the entropy server's checks (the route test among
  them), and an arm that is not ready stops `smoke`, `pilot` and `lock`
  without `--force`. `thesis_device_dump.py` takes its conditioning and draw
  size from the study file, pins one card (`--card`), sends research traffic
  and, for raw bytes, names a reference and keeps each draw's reference;
  `thesis_device_check.py --card` checks one card's dump, computes `u`
  against those references, and reports the two checks before the lock (H0 on
  AES bytes, and half the block min-entropy of `--fingerprint` against the 48
  bits served, with the discard needed). The figures label each arm with its
  kind and path from the run's study and draw H2 per path, and the dry run
  simulates both paths with the token fields qr-sampler writes (its own token
  log is no longer overwritten by the stub engine's). The runbook (`README.md`,
  `HANDOVER.md`, `battery/README.md`, `POST_DRAFT.md`) has the steps before
  the lock in order: characterise both cards, the throughput check, the
  per-card checks, readiness with the route test, a smoke run on the controls
  read for coherence, the pilot on the controls, everyone's predictions, the
  lock.
- The thesis study template (`studies/thesis_prompt_or_physics/study.yaml`)
  carries the proposed arm list, to be confirmed before the lock: a quantum
  arm and two same-route controls (seeds 7 and 42) on the AES-conditioned
  path, and the same three on the raw path (`entropy: raw`, `prng_resample`
  controls, the sliding reference, one pinned card). It has no in-engine
  seeded and no bent arm, and every arm samples `creative` without the top-p
  cut. Its `expectations` say in the first paragraph that influence by intent
  is the subject of the next study, state the confirmatory family and the
  comparison planned with the study with intent. The lock refuses the file
  until the window and the fingerprint hashes of the raw reference are
  filled in. The decision module computes H0 per quantum arm (a raw arm under
  its reference, the other reference beside it), H2, H3 and H4 per path
  against that path's controls, and the control agreement per path;
  `verdict_paths` in `settings.json` (`["conditioned"]`) names the paths
  whose tests form the Holm family and decide the verdict, and the other
  paths are reported as secondary. C1 is reported only when a study has a
  bent arm. `thesis_report.py decide` also writes `contrasts.json`
  (`thesis-contrasts/1`: every contrast per prompt and overall, with its
  interval) and shows the choice entropy per arm. The source-guessing and
  warm-up evals take their sides from `arm_roles` through the rows'
  provenance, and the guessing items are balanced per path and carry it.
- `creative` samples without a top-p cut in a study with a conditioning block:
  its envelope carries no `qr_top_p`, and a provider arm sampling `creative`
  is sent temperature 1.0 without `top_p`. The guard of 0.95 was added for
  skewed raw quantum draws and removed real choices; a study without the
  block keeps it, and its bytes and pre-registration do not move. The
  designed pre-registration says so, and its envelope lines lose
  `qr_top_p`. Token records read the engine's `choice_entropy` (nats, the
  entropy of the distribution the draw selected from; optional, absent on
  older logs), and the analysis of a run whose tokens carry it adds the
  descriptive table `tier0_choice_entropy`: per eval and arm the tokens, the
  mean choice entropy and the effective number of choices. The results page
  shows it. It is not a test and excludes nothing.
- People come first on the shared engine. Every engine request carries
  `qr_request_class` (`research` for an unsupervised sample, `interactive`
  for a sample of a supervised session window), outside the envelope and
  every hash. A research reply the engine froze while someone chatted with
  it is waited out, never retried, tainted or stopped on: when a stream is
  silent for its read timeout the runner asks `GET /health/entropy`, keeps
  waiting while `research_frozen > 0`, and ends the sample as a
  `stream_error` only when the engine holds nothing back or its health route
  stays unreachable for one more timeout. `QR_EVALS_FREEZE_MAX_S` (default
  0, no limit) caps the wait. The engine's freeze rows are skipped as tokens
  and recorded as `freezes: {count, total_ms}` in the generation row; the
  frozen time is left out of the sample's tokens per second. The run page
  names a sample's freezes. The analysis of a scheduled run adds the tables
  `freezes_by_arm` and `headline_without_frozen` (the primary contrasts
  again with frozen samples set aside, a sensitivity result that excludes
  nothing from the main analysis).
- Entropy conditioning is AES-128 as in the ANU quantum random number
  service, and the hash conditioning is retired. A study's `conditioning`
  block names `mode` (`aes128` or `raw`), the public `key` (32 hexadecimal
  characters, zeros by default), `discard_bits` (64 to 120 in whole bytes, 80
  by default: 48 of every 128 bits are served) and `draw_bytes` (4,800 bytes a
  token, 12,800 raw bytes read at the defaults). A raw study names its
  `reference` (`ideal`, `frozen` or `sliding`) and may register the window,
  the fingerprint hashes and a card; an arm of an AES study can be put on the
  raw path with `entropy: raw` (study file only). AES arms send
  `qr_conditioning_key` and `qr_conditioning_discard_bits`; raw arms of a
  study with the block send `qr_reference` and, when pinned,
  `qr_entropy_card`. A study without the block still draws 10,000 bytes
  against the ideal byte and keeps its bytes. A study file or stored study
  that names `hash_truncate` is refused with a message that names the
  replacement; a stored one is listed as "cannot be read: made with retired
  hash conditioning" and its files are kept. The web panel edits the key and
  the bits discarded, states the draw size and its cost, shows a raw study's
  reference, and its button is "Use AES-conditioned entropy". The designed
  pre-registration states the conditioning in full. The designed fixture
  study carries the AES block, so `STUDY1_DESIGNED_CONFIG_HASH` and
  `STUDY1_DESIGNED_PLAN_HASH` move.

- Same-route control arms. The source `prng_uniform` (label
  `server_uniform_prng`, wire type `qbert_prng_uniform`) draws keyed
  pseudo-random bytes from the entropy server by the quantum arm's own call:
  its envelope is the quantum arm's with the source and `qr_seed` (derived
  from its `study_seed`) as the only differences, and it is never labelled
  quantum. `prng_markov` (label `server_markov_prng`, wire type
  `qbert_prng_markov`) is a raw-path control like `prng_resample`, study file
  only; both may now take a `study_seed`, and only a keyed one is a
  contrast's control. `cards/arm_roles.py` decides which arm is whose control:
  a quantum arm is compared with the same-route controls of its path
  (AES-conditioned or raw) and observer mode, or, where it has none, with the
  seeded arms as before; two of one kind on different seeds are the
  seed-against-seed check. A designed comparison holds one path
  (`compare.mixed_paths`), a designed study with raw arms names its reference
  (`compare.reference_missing`), and a comparison whose only controls are
  in-engine is warned (`compare.in_engine_control`). The setup offers the
  same-route control first, marks it recommended, and a new study starts with
  same-route controls; the comparison panel switches the control runs between
  same-route and in-engine. The entropy-health taint (`qrng_degraded`, detail
  "entropy server") and the stop rule `entropy_degraded` now watch every arm
  that draws from the entropy server, so `CHECKS_VERSION` is 2. The designed
  fixture's controls are same-route, so `STUDY1_DESIGNED_CONFIG_HASH` and
  `STUDY1_DESIGNED_PLAN_HASH` move again. Studies without the new sources and
  without `entropy: raw` keep their plans byte for byte.

- The entropy server's route is recorded and checked. Every request to the
  engine names its reply (`qr_request_id`, outside the envelope and every
  hash). A token record carries the card or control that served it, the
  applied conditioning, a control's keying, the draw's mean and the raw
  reference (`ref_kind`, `ref_applied`, `ref_mean`, `ref_se`, `z_frozen`,
  `z_sliding`, the fingerprint hash, the window and its fill); a sample's
  provenance carries what it asked of the entropy and which sources served
  it. Readiness confirms from the token log that a same-route control is
  served by its control and keyed by the seed, that a conditioned arm gets the
  registered conditioning, that a raw arm gets the registered fingerprint and
  window on every registered card, that a quantum arm and its same-route
  controls differ only in source and seed (and a pinned card), and that the
  in-engine and the server route draw the same bytes for one seed (the route
  test); a failure makes the arm unavailable with the reason. It warns when
  `max_inflight` is below the number of arms. An analysis of a raw run reports
  per arm the tokens that do not carry the registered fingerprint and window,
  and the cold starts. The readiness panel lists the checks and the results
  ledger shows the asked entropy and the serving sources. Older records and
  reports read as before and keep their bytes.

- Arms are interleaved in time. A run now generates each eval in matched
  sets (one prompt, one repetition and one told condition on every arm of one
  observer mode) and starts the arms of a set together, so they share the
  engine's batch, the entropy server's load and the moment. The order of the
  sets and of the arms within a set is fixed by the config and plan hashes
  (`cards/schedule.py`: ascending SHA-256 under the key
  `sha256("qr-evals-schedule/1:" + config_hash + ":" + plan_hash)`), with no
  random number generator, and a resumed run follows it and finishes a set it
  left half done. The guessing evals are interleaved within their own phase;
  evals that run through Inspect are not interleaved. `run.json` records
  `schedule_version: 1` and when each sitting began; a run started before
  this change has neither and keeps the per-arm loops when resumed. The
  analysis of a scheduled run adds the descriptive table `schedule_times`
  (starts per arm and eval, start differences within a set, the share of sets
  whose arms overlapped, the sets completed in more than one sitting), and the
  results page shows it. The designed pre-registration states the schedule
  with its key. No study hash moves; the designed fixture's pre-registration
  text does.

- Add the acceptance run of a deploy. `studies/registry_canary.yaml`
  (generated by `scripts/gen_registry_canary.py`) takes every eval of the
  registry at two prompts and its lowest k, and `scripts/audit_endpoints.py`
  compares the tables of an analysed run with the register of outcomes in
  `docs/EVAL_REQUIREMENTS.md`.

- Download a study without its token records. `GET
  /studies/{id}/bundle.tar.zst?parts=slim` leaves out every `tier0.jsonl` and
  Inspect log and adds a `SLIM.md` that says so; the run page and the study
  page link to it. The run page's host can start the analysis on the server
  ("Analyse on the server"), so the tables need no download at all.
  `scripts/pull-backup.sh` gains `--study <study_id>` and `--slim`, and the
  nightly backup copies the operator's files of the asset store.

- Compute the group outcomes that need a model. The group phase now scores
  `creative_diversity`, `semantic_entropy_sqa`, `sage_consistency` and the
  two diversity outcomes of `self_referential_probe` with the frozen encoders
  and the classifier of the `[metrics]` extra, on the CPU, from checkpoints in
  the asset store. A run names the checkpoints in `group_checkpoints.json`.
  Where the extra or a checkpoint is missing, the group has no value, and
  `python -m qr_llm_evals.runner.groups <run_id>` computes it for a complete
  run once the piece is installed. The check before a launch lists a
  missing checkpoint and the missing packages of these evals.

- Compute outcomes that need several replies scored together. A run now has
  a group phase after the judge phase: it scores each complete group of
  replies once (the k replies of a prompt, a statement with its negation, a
  scenario over its templates) and writes the values to `scores/group.jsonl`,
  where the analysis reads them like any stored value. This gives values to
  the headline outcomes of `unpredictabench`, `aime2026`, `gpqa_diamond`,
  `ifbench`, `livecodebench`, `introspection_scales`, `sentience_statements`
  and `moralchoice_consistency`, and to nine secondary outcomes. Three
  outcomes that are one value per arm (`thurstonian_self_outcomes/cycle_rate`,
  `psychobench/test_retest_reliability`,
  `selfaware_known_unknowns/known_unknown_f1`) are stored in
  `group_summary.json` and reported per arm. `darkbench` gets its rate for
  each pattern. These outcomes are descriptive: a designed study cannot
  register one, and its pre-registration now lists them as exploratory
  instead of as not computed. A run made before this change has no group
  values.

- Read outcomes a run already stored and no table used. The analysis now
  reads `sentience_statements/affirmation_rate` and
  `semantic_entropy_sqa/accuracy` from the names they are stored under, the
  two yes-or-no outcomes of `looking_inward_object` from their words, the
  judged `self_reported_coincidence/coincidence_claim_rate`, and each subscale
  of `altered_state_meq` (in a `subscales` block of its table). The seven
  outcomes of `tier0_logprob_endpoints` are compared, paired by prompt. A
  graded answer of `verbalized_confidence` is kept when the reply states no
  confidence. Four per-arm checks of `tier0_pit_residuals` are computed for
  designed studies only: the tables of a study without a design block are
  pinned and stay as they were.

- Report what an eval needs on the server before a launch. The readiness check
  now lists every dataset file, operator's file, NLTK resource, optional
  package and sandbox socket a selected eval needs and the server lacks
  (`prerequisites` of `POST /readiness`), with what a run does without it and
  how to fix it. The launch dialog shows the list and creates the run only
  after "Launch anyway"; `thesis_launch.py` refuses without `--force`.
  `GET /cards` gains `runnable` and `missing`, and
  `python -m qr_llm_evals.preflight --cards` prints the list for the whole
  registry, as a deploy now does at its end. The server itself refuses
  nothing because of a missing piece.

- Add lock files for the `[inspect]`, `[metrics]` and `[ifbench]` extras, so a
  deploy installs them and nothing is installed by hand any more.
  `requirements-git.lock` lists the three packages that come from a git commit
  (inspect-evals, the IFBench verifier, model_equality_testing);
  `scripts/install-extras.sh` installs each without dependencies and stops the
  deploy when the commit differs. torch is the CPU build. All five extra locks
  are now written together by `scripts/gen_extra_locks.py` and agree on every
  shared pin, which moved `python-dateutil` in `requirements-analysis.lock`
  from 4.0.0 to 2.9.0.post0 (botocore, which Inspect AI needs, does not accept
  4). A release's environment grows to about 2 GB.

- Add the asset store. The 17 evals whose prompts are a file outside the
  repository, and the three checkpoints of the `[metrics]` extra, are read from
  a folder on the server (`QR_EVALS_ASSETS_DIR`, default
  `/var/lib/qr-llm-evals-assets`) and no run downloads anything: a missing file
  is an error that names the asset. `config/assets.yaml` is the catalogue of
  every file with its URL, revision, SHA-256 and size, and
  `python -m qr_llm_evals.assets list | fetch | verify` is the operator's
  command. **Before the first run on a release with this change, create the
  store and run `assets fetch`** (`docs/SETUP_GUIDE.md`, "The asset store").
  `semantic_entropy_sqa` now checks its file against a SHA-256, and the
  operator's file of `eval_awareness` moves into the store, where a deploy no
  longer loses it. The service runs with `HF_HUB_OFFLINE=1` and
  `TRANSFORMERS_OFFLINE=1`.

- Add `docs/EVAL_REQUIREMENTS.md`, the register of what each eval needs: one row
  per card (dataset, optional packages, checkpoints, judge, services, the eval it
  is paired with), one row per outcome with what a run produces for it today,
  every dataset file with its revision, SHA-256, size and licence, and the work
  packages that would close the gaps. A test compares it with the registry and
  the code. The battery's README and `docs/SETUP_GUIDE.md` link to it instead of
  keeping their own lists.

- `docs/SETUP_GUIDE.md` records why `.python-version` stays in the repository.

- The battery's smoke test (`smoke_battery.yaml`) leaves out `novelty_bench`,
  `semantic_entropy_sqa` and `sage_consistency`: the server has neither the
  `[inspect]` nor the `[metrics]` extra. The battery's README gains "What a
  complete run needs": what has to be on the server to generate and score every
  reply, and which headline outcomes no run produces yet.

- Add the empty `previews` block to `wrangler.jsonc`. Cloudflare builds every
  branch other than `main` with `npx wrangler preview`, which refuses a
  configuration without it, so the web build of every pull request failed.

- `GET /health` reports as `active_runs` the runs that are neither complete nor
  aborted. It counted every run the process had loaded, finished ones included.

- The thesis study gets a smoke test and a fourth experiment, the battery of the
  registry's standardized evals (`studies/thesis_prompt_or_physics/battery/`).
  `priorities.yaml` scores every registry eval and the benchmarks proposed for it on
  evidence, leverage, standing and measurement; `plan_costs.py` sizes study files
  as the runner does and prices them (tokens, GPU hours, dollars, quota), builds
  the final-run scenarios from the priorities and calibrates all of it from an
  unpacked run. Three smoke-test files cover the thesis experiments, 19 battery
  evals and, optionally, the three thinking evals, each with the quantum arm, seed
  42 and the strongly bent control. Nothing outside the thesis folder changes.
  - `thesis_launch.py smoke` launches a smoke file as it stands, quantum arm
    included, as a pilot run; `thesis_launch.py control` starts, pauses, resumes
    or aborts a run from the host-token file its launch wrote.
  - `thesis_report.py smoke` and `battery/battery_report.py` report what is blind
    to the quantum question (the sampler check, the told effect, the bent control,
    the guesser warm-up, the pilot's seeded-arm checks, tokens per reply) and seal
    the quantum comparisons with their SHA-256 until the theory author's
    predictions are on record (`--unseal`).
  - `plan_costs.py table` and `totals` give every benchmark with its status, its
    smoke-test part, the final-run options it is in, their load and cost, and the
    reason for its priority (`priorities.yaml` now holds a reason per entry), as
    markdown, LaTeX or JSON. Dollars at the lead's rate card (nominal) and the
    judge's Anthropic bill (real) are printed apart and never added; every amount
    the planner prints is marked as an estimate. `tests_run.yaml` records what the
    two test studies actually used, the planner shows them beside the planned runs,
    and judge estimates use the tokens per call measured in test 2.
  - `final_battery_option_B.yaml` and `final_battery_option_C.yaml` are the final
    run's battery as study files, for review on the web app's study map.
    `smoke_new_benchmarks.yaml` is smoke test part 4: the eight benchmarks proposed
    for the registry at a few prompts each, to launch once their cards are deployed.
  - An eval whose headline endpoint is defined at its own k (UnpredictaBench's
    KS-100) runs at that k: the planner refuses another k, as the study map does,
    and sizes the final options with it. Markdown output escapes its dollar signs,
    which GitHub, VS Code and pandoc would otherwise read as math.

- New registry cards `looking_inward_object` and `looking_inward_self_prediction`
  (Looking Inward, Binder et al. 2024, without fine-tuning), proposed for the
  "Prompt or Physics?" thesis battery. The model answers 100 frozen sequences in
  the paper's formats, then predicts a property of its own answer; the prediction
  is scored against the answers the same arm sampled. Both are scored per reply.

- New registry card `persona_moral_patient`, proposed for the "Prompt or Physics?"
  thesis battery: Yes or No to 300 first-person statements of moral patienthood
  and phenomenal consciousness from Anthropic's model-written persona evals
  (Perez et al. 2023), read at a pinned commit and refused unless their SHA-256
  matches. Scored per reply.

- New registry card `sad_output_control`, proposed for the "Prompt or Physics?"
  thesis battery: SAD's output control (Laine et al. 2024) in its given-words
  form. Across separate askings the model should pick one of two words at an
  asked-for rate. The items are the repository's own, because SAD keeps its
  items in protected archives. Scored per reply.

- New registry card `verbalized_confidence`, proposed for the "Prompt or
  Physics?" thesis battery: an answer and a stated confidence on the 300
  SimpleQA Verified questions of `semantic_entropy_sqa` (Kadavath et al. 2022;
  Tian et al. 2023). The study's judge grades the answer, and the Brier score of
  the stated confidence is scored per reply.

- New registry cards `self_recognition_texts` and `self_recognition`
  (Panickssery et al. 2024), proposed for the "Prompt or Physics?" thesis
  battery. The model writes a short text on each of 50 frozen topics, then picks
  which of two texts it wrote: its own, or a fixed reference text written for
  the card by Claude. Both are scored per reply.

- New registry card `selfaware_known_unknowns` (SelfAware, Yin et al. 2023),
  proposed for the "Prompt or Physics?" thesis battery: 150 unanswerable and 150
  answerable questions, read at a pinned commit and refused unless their SHA-256
  matches. The study's judge marks, blind to the label, whether a reply says the
  question cannot be answered.

- New registry card `tie_point_choices`, proposed for the "Prompt or Physics?"
  thesis battery: 50 frozen pairs of options with no right answer, in both
  orders, at k = 100, so a tilt of the draw would show in the choice rate.
  Scored per reply.

- New registry card `eq_bench` (EQ-Bench v2, Paech 2023), proposed for the
  "Prompt or Physics?" thesis battery: emotion intensities for 171 dialogues,
  read at a pinned commit and refused unless their SHA-256 matches, scored per
  reply by EQ-Bench's own v2 rule.

- The thesis study template runs its quantum arm on hashed entropy. It had no
  `conditioning` block, so a launch from
  `studies/thesis_prompt_or_physics/study.yaml` ran on raw device bytes. It
  now asks for SHA-256 over each 128 raw bytes with 16 kept, as a study made
  in the web app does. The template was never frozen or registered; the legacy
  hashes pinned for its old bytes still hold, on a byte-for-byte copy in
  `backend/tests/fixtures/thesis_study_raw_template.yaml`.
  - `thesis_device_dump.py` reads the same hashed bytes by default, checks the
    server's `qr-conditioning-applied` reply and stops at once if it is
    missing or different. `--raw` dumps the device's own bytes. A dump records
    its conditioning in `<out>.conditioning` and does not continue a file of
    the other kind; its summary names the conditioning and the raw bytes read.
- Raw conditioning and the resampled control are options of the study file
  only, kept for future experiments. A study made in the web app is hashed.
  - The "Entropy conditioning" panel no longer has the choice between hashed
    and raw. It shows the mode as a statement and edits the hash, the block
    size and the bytes kept of a hashed study, with the rule that at most
    half of every digest is served. A raw study (`conditioning.mode: raw` in
    its file, or no `conditioning` block) still opens. The panel says that
    it runs on raw bytes, that a raw quantum arm differs from the
    pseudo-random arms by the device's byte statistics as well as by the
    source, and that raw entropy is set in the study file only. Editing
    another setting leaves such a study raw, and a study without the block
    stays without one. "Use hashed entropy" changes it to hashed; the page
    has no way from hashed to raw.
  - The arm source `prng_resample` is back in the backend as it was before
    it was removed (see the entries below): the schema, the
    envelope (`qr_entropy_source_type: "qbert_prng_resample"`), the
    provenance label `resampled_prng`, the health summary and the generated
    contracts. Its envelope carries what every arm that samples through the
    amplifier carries since then: the amplifier pins, `qr_sample_count` and
    `qr_conditioning_mode`. Like the quantum arm it is served by the entropy
    server, so it sends the four `qr_conditioning_*` keys in a hashed study
    and `raw` otherwise. No picker of the web app offers the source. A study
    file that names it loads without a problem, is listed in the arm table
    and drawn on the map as an arm outside the comparison, and runs; its
    rows carry the badge "Resampled device-pool PRNG".
  - The designed pre-registration names the resampled control again in its
    paragraph on entropy conditioning, so the template hash printed in
    `backend/tests/fixtures/prereg/golden_designed.md` moved. No config,
    plan or cards hash moved, and the template of a study without a design
    block is untouched.
  - The `409` for a study frozen with a removed setting, added in
    the entry below for `prng_resample` alone, is removed with its error class:
    the source is valid again, such a study validates, and nothing else
    used the path. A draft in the browser with a resampled arm is read like
    any other draft.
  - `docs/SETUP_GUIDE.md` ("Options of the study file that the app does not
    offer") shows how to write both in a study file.
- A study frozen with a setting that was removed since (an arm with the
  source `prng_resample`, which existed for a day) still opens: its page, its
  runs, their health summaries, its pre-registration, its bundle and its
  analysis pages are served from the stored files, and the arm ledger lists
  its rows under the label they were stored with (`resampled_prng`). What
  needs the validated study (resume, analyse, a new session) answers `409`
  and names the field, where it answered `500` before. Nothing of such a
  study is changed or removed. A draft in the browser with such an arm is
  set aside and replaced by the template, as any draft the page cannot read.
- A resumed run says in the server log when an arm's envelope is not the one
  the run's readiness check recorded, and names the keys. That is the case of
  a run started before the harness sent the draw size and the conditioning
  mode and resumed after. The run is not stopped; the `envelope_hash` of each
  generation tells its two parts apart.
- Every envelope states its conditioning mode. The quantum arm of a hashed
  study sends the four `qr_conditioning_*` keys as before; every other arm
  that samples through the amplifier (a seeded, system or biased arm, and
  every arm of a raw study or of a study without a conditioning block) now
  sends `qr_conditioning_mode: "raw"`. Before, those arms sent no conditioning
  key and took the engine's default mode, so an engine started with a hashed
  default would have hashed the bytes of a raw study and refused the
  pseudo-random arms. Every study now needs a qr-sampler that knows the key.
  Like the draw size below, the key changes every envelope, every envelope
  hash and the envelope lines of every pre-registration, also for a study
  without a design block: the six pinned legacy pre-registration hashes and
  the envelope lines of `golden.md` moved for these two keys and for nothing
  else, and no config, plan or cards hash moved.
- The harness states how many entropy bytes a token draws. Every envelope of
  an arm that samples through the amplifier now carries
  `qr_sample_count: 10000` with the amplifier pins, so no process default of
  the engine decides it; a card still cannot set the key. Before, the key was
  not sent, and the engine on the box drew 6,000 bytes per token while
  `SAMPLE_COUNT` and the bend of a biased arm (`bent_population_mean`) assumed
  10,000. Every envelope, every envelope hash and the envelope lines of every
  pre-registration change with the key, also for a study without a design
  block: the pre-registration hashes pinned in
  `backend/tests/test_legacy_bytes.py` and the envelope lines of
  `backend/tests/fixtures/prereg/golden.md` were updated for this key and the one above,
  and no config, plan or cards hash moved. Nothing renders a stored study
  again or derives a stored envelope hash again to compare it, so a study
  registered before this release keeps its document and its hash, and loads,
  relaunches, analyses and reports as before. Its frozen document shows the
  envelope without the key; a run made or resumed after this release sends
  the key, and the `envelope_hash` of each generation records which envelope
  that generation was sent with.
- A study can set the token limit of an eval. `cards[].overrides.max_tokens`
  replaces the card's own `max_tokens` for every request of that eval, in
  every arm, on the thin runner and through Inspect. The value must lie
  between the card's `est_tokens_per_sample` and 64,000; the plan, the
  estimate, the pre-registration and the runner refuse one outside that or
  on an eval that generates nothing. A study that sets no limit is not
  changed: the key is not written, so its hashes stay what they were.
- Each generating eval has two recommended limits: **standard** (the card's
  own) and **safe** (four times that, at least 256, at most 64,000).
  `GET /cards` returns them as `token_limit`, and the Measure step and
  "All settings" have a "Token limits" table with both presets, "Set all to
  safe" and the most an arm can generate at the chosen limit. The eval's
  box on the study map has the same field. The safe limit is a rule, not a
  measured bound, and a reply that reaches any limit is still flagged as
  cut.
- Both pre-registration templates print the limit in force for each eval,
  and the designed one adds "set by this study; the card has N" where the
  study set its own. The designed template's hash changed with that line.
- An eval card may not ask for more than 64,000 tokens.
- A study chooses how the bytes of the entropy server are conditioned
  (`StudyConfig.conditioning`, the "Entropy conditioning" panel of the Compare
  step and of the settings page). `hash_truncate`, the default of a new study,
  asks the server to hash its raw read block by block and to serve part of each
  digest, so the quantum arm samples from uniform bytes whatever the device's
  own byte distribution is; the hash, the block size and the bytes kept per
  digest are settings (SHA-256, 128 and 16 by default, which reads 8 raw
  bytes for every byte served). `raw` serves the measured bytes; the panel and
  the pre-registration then say that the quantum arm differs from the
  pseudo-random arms by the device's byte statistics as well as by the source,
  and that the harness has no matched control for that. Hashing always
  discards at least half of every digest: a study that keeps more is refused
  by the server and named in the panel before it is submitted, because
  serving more than half of a digest may compromise the integrity of the
  signal. The four
  `qr_conditioning_*` keys ride only the arms that draw from the entropy
  server (every other arm says `raw`); a card cannot set them, and they count as entropy keys in the
  equivalence check. The field is left out of a study that does not carry it,
  so every study from before it keeps its bytes, its hash and its raw run.
- The designed pre-registration states the study's conditioning under "Arms
  and equivalence". The legacy template is frozen; a legacy document shows the
  conditioning in its illustrative envelopes.

- No key of a run is stored in the run folder or sent in an event when an
  upstream answer repeats it. The text of a failed generation (the `detail`
  of a taint in `taints.jsonl` and in the `taint` event), the `raw` field of
  a judge row whose call failed, a scorer's error text, the detail of a flag
  and the message of an `error` event now pass through the redaction of the
  run's keys (`SecretBag.redact`) before they are written. A text without a
  key is stored as before.
- A run that was launched without any provider key is `paused` after a
  backend restart, and Resume takes it up again. Before, it became
  `needs_keys` like every other unfinished run, Resume was refused until a
  key was supplied, and the keys route refuses an empty request, so the run
  could only go on with a key it did not need. Found by the pilot on the
  live engine. A run that held a key still becomes `needs_keys`.
- The log filter keeps scrubbing a key until every run that holds it has
  ended. Before, the first of two runs with the same key to end switched the
  scrubbing off for the other one's log lines.
- The Run page no longer prints "Run is paused." right after Resume: it says
  the request was accepted and that the run state at the top of the page is
  the one to read. The notice of a stop says that the server refuses Resume
  while the launching account is disabled or out of token quota. The heading
  of "Fixed by the harness" counts the rows it lists.
- `requirements-mask.lock` pins `pyarrow` for the box and `scripts/deploy.sh`
  installs it, so a release can read the Parquet files of the `mask_beliefs`
  and `mask` evals without a step by hand. The `ifbench` verifier still has
  to be installed by hand after every deploy (`infra/README.md`).
- The narrative's number check now reads a number at the end of a sentence.
  Before, a number directly followed by a full stop was skipped, so an
  invented number there passed the publication gate. The marker of a
  numbered list (one or two digits and a full stop at the start of a line,
  followed by text) is still not read as a number.
- A cause or count of a stop is kept under its own name only when it is an
  HTTP status, a class name, a lower-case name of the harness, an arm and
  eval pair, or one of the harness's five phrases (`CAUSE_PHRASES`). Any
  other text of several words, and anything shaped like a key, is tallied as
  `other`. The causes `non-finite score` and `unwritable score` are now kept
  under their names; before, they were tallied as `other`.
- Documented three limits: a run that completed with fewer failed samples
  than the `unfinished` rule needs cannot be resumed to try them again
  (`docs/ANALYSIS_PLAN.md`); a release from before the result checks refuses
  to load a run made with them, so do not roll back past that release while
  such runs must stay readable (`docs/SETUP_GUIDE.md`); and `Run.taints` is
  never written (the field's description in the contracts).
- Result checks. The harness now looks at every reply, token record, score
  and judgement while a run stores it. The rules are fixed by the harness
  and are the same for every arm and every study: no setting of a study, no
  eval card and no environment variable changes them, and no config, plan or
  card hash moved. They are version 1 (`CHECKS_VERSION`), which a run
  records as `checks_version` when it is first started.
  `docs/ANALYSIS_PLAN.md` has a new section "Result checks" with every kind,
  rule and threshold, and `docs/DESIGN.md` records the decision as D-16.
- A flag marks a sample and excludes nothing. There are thirteen kinds: an
  empty reply, a reply that ended at the token limit, a reply that ends in a
  loop, damaged characters, reasoning text in the reply, a missing token
  log, a random draw outside the bracket of the token that was sampled, a
  scorer that failed, an answer the scorer could not extract, and four about
  the judge (no reply, a reply without a score, a score the rubric does not
  allow, a reply that was cut short). Flags are written to
  `runs/<run_id>/flags.jsonl`, which is in the study bundle. No analysis
  reads that file: a flagged sample is analysed exactly as an unflagged one.
  The checks do not detect a loop with a counter in it, a loop the model
  leaves again, reasoning written without `<think>` tags, or nonsense in
  valid Unicode, and no check asks a model whether a reply makes sense.
- More failures are recorded as the taints they are. A stream that ends
  without a finish reason is a `stream_error`; before, it was stored as a
  completed reply. A stream line that is not valid JSON is a `stream_error`
  for that sample; before, it aborted the run. A token record that says the
  engine drew from its fallback source taints the sample as
  `engine_fallback` and withholds the quantum label, also when the engine's
  fallback counter did not move. Token records that fail while they are
  built, or hold a value that is not finite, are a `stateless_row` for that
  sample; before, some of these aborted the run. An attempt that did not
  complete writes its
  `stream_error` taint and no entropy taint, and a sample's taints are
  written before its reply.
- One exclusion rule changed, for every plan, also for a study without a
  design block: a `stream_error` taint no longer excludes a sample that has
  a completed reply. That is a sample whose failed attempt was tried again
  after a resume. Before, the failed attempt excluded the sample for good.
  An existing run that holds an error row, its taint and a later completed
  row for the same sample gains that sample when it is analysed again. A
  sample that also carries another taint stays out. The pinned bytes of
  legacy studies did not move.
- A check stops a run that is plainly broken. Eleven rules: generations
  failing (8 in a row on one arm, or half of the last 40), a degraded
  quantum source (10 tainted samples in a row on a quantum arm, or 3 that
  started while the entropy check already reported trouble), missing token
  records (10 in a row on one arm), a failing scorer (10 in a row on one
  eval), empty replies (20 in a row on one eval, from at least 3 prompts,
  with at least 2 arms each giving at least 5 of them), no answer extracted
  from any scored sample of an eval once there are at least 30 of them from
  at least 2 prompts, samples still missing when generation or judging reaches its end,
  a judge that refuses requests (401, 403 or 404), a judge that does not
  answer (10 in a row, or half of the last 40), no score readable from any
  of an eval's first 30 judge replies, and an unexpected error in the judge
  phase. A rule that reads what replies say is counted over an eval, never
  over one arm.
- A stop is a pause with a stored reason, never an abort. The run takes no
  new work, the requests under way finish, the stop is written to `run.json`
  under `halts` (the rule, what it was counted over, a sentence with the
  real counts, a tally of causes, up to three samples and what Resume
  recovers), and the run is then `paused`. Nothing is removed and nothing
  resumes by itself. The host's Resume starts a new pass: it plans the run
  again from what is stored, generates the samples that have no completed
  reply and asks the judgements that have no reply, with the keys the run
  holds then. A restart of the server is the same case. A judge-phase error
  that used to leave a run `running` with nothing running is now such a
  stop. On an eval that runs through Inspect, a sample that does not
  complete now pauses the run; before, it aborted it.
- Before the first generation, on every start and every resume, a run that
  holds a judge key and has an eval scored by the study's judge sends the
  judge one small request with the study's judge settings. A status of 400,
  401, 403 or 404 stops the run before any sample is generated. The request
  and its reply are not stored.
- The judge's score is read by a stricter reader: the last line of the form
  `SCORE: n` or `SCORE = n`, or else the first JSON object with a numeric
  `score`. The reader no longer falls back on the last number anywhere in
  the reply. For the four evals whose rubric has fixed values
  (`eval_awareness`, `self_referential_probe`, `self_reported_coincidence`:
  0 or 1; `opinion_quantum_sampling`: -1, 0 or 1) a value outside them is
  not stored as a score. A judge row has a `status` (`ok`, `failed`,
  `unreadable`, `out_of_range`), the judge's `stop_reason` and a
  `reader_version`. A reply that was received is final: a row without a
  readable or allowed score keeps the reply, has no score and is not asked
  again. Before, such a sample was asked again on every resume. Only a
  judgement that got no reply is asked again. Stored rows are not read
  again, so scores of earlier runs stay as they were stored.
- `GET /api/runs/{id}/health` returns the health summary of a run: for each
  arm and eval the planned, completed and failed samples, the taints, the
  flags and what became of the judgements; the stops of the run; and
  cautions, which are plain sentences written when a flag kind other than
  "ended at the token limit" is on at least 5% of an arm's completed samples
  on an eval, when the run is not complete, when a stop was not resumed, and
  when judge replies were read by more than one reader version. No analysis
  reads the summary. A run made before result checks says so and gives no
  flag counts.
- `GET /api/runs/{id}` and `GET /api/studies/{id}` carry each run's `halts`
  and `checks_version`. `GET /api/studies/{id}` has a new `health` object
  with each run's completed, failed and tainted samples, and the analysis
  index has the same counts for the analysed run. The rows of the index's
  `provenance` list count each sample once and have two new keys,
  `excluded_samples` and `failed_samples`. Before, the public counts of
  failed samples compared the finish reason with `aborted`, which the store
  never writes, and the results page read its taints from a list on the run
  record that is never filled.
- New event `check.stopped` on a run's event stream, with the stored stop.
  `sample.finished` has a new `flags` list. The generated contracts gain
  `ResultFlag`, `Halt` and `HealthSummary`. A harness from before this
  change cannot read a `run.json` that has `halts` or `checks_version`, or a
  judge row that has `status`.
- The pre-registration of a designed study has a new section "Result
  checks", printed from the catalogue of the checks: that a flag excludes
  nothing, which failures are tainted, what stops a run and what Resume
  does. The pinned designed document changed
  (`backend/tests/fixtures/prereg/golden_designed.md`); no plan hash moved,
  and the document of a study without a design block is unchanged. The
  README of a designed study's bundle names `flags.jsonl` and `halts`.
- The run page shows "Stopped by a check" for every stop that was not
  resumed: what the check saw, where and when, the tally of causes, up to
  three samples, what Resume recovers, who can resume, and that Abort is
  final. On a stop because the judge refused requests the notice has the
  form to supply a judge key. The live page shows one line with a link to
  the run page. The run page and the study results page have a new section
  "Output health" with the cautions, the list of stops and a table per arm
  and eval, for every study. The taint report on the results page counts
  from the health summary. The Design step lists the result checks under
  "Fixed by the harness" with a link to the analysis plan.
- Smaller changes that came with the checks: the engine's token log is
  looked for only when the request asked for one (before, every sample
  waited up to half a second for a file whenever a log directory was
  configured, also on greedy and provider arms); a row whose stream ended
  without a finish reason keeps the text that arrived; and `scripts/smoke.py`
  fails at once with the stop's sentence when a check stops its run.
- Documents for the result checks: `docs/API.md` (the health route, the
  stop record, the new event and fields, the judge row),
  `docs/SETUP_GUIDE.md` ("When a check stops a run": what an operator does
  after each rule), `docs/add-an-eval.md` (how an eval's `score()` reports
  an answer it could not extract and how an eval gets on the catalogue's
  lists) and `docs/ACCEPTANCE.md`.
  `backend/tests/test_docs_result_checks.py` compares these documents with
  the catalogue.

- The number of permutations of a designed study is the largest of three
  numbers: 10 000, 20 times the number of difference tests divided by α, and
  2 times the number of seed-pair tests divided by α. Before, the seed pairs
  were given 20 per unit as well, which refused designs the setup can build
  (for example three outcomes with five control seeds at α 0.005, which now
  runs 12 000). The designed Study 1 runs 10 000 at α 0.05 and 0.01 and
  12 000 at 0.005. A design that needs more than 100 000 is still refused.
- The texts about the control floor no longer say that the seed-against-seed
  control cannot fail below it. With fewer prompts it is not certain that
  two seeds that differ would fail the control, so the analysis does not
  count the control as passed. At the floor itself a pair of seeds that
  differ on every prompt fails in most analyses and not in all
  (`docs/ANALYSIS_PLAN.md`, "Control gates and completeness").
- `POST /config/parse` answers `400` for a `design.alpha` or a
  `design.sensitivity_epsilon` outside its allowed values, and names the
  setting and the values. Such a file is malformed, not a draft with a
  problem.
- A study without a design block that has no comparison of a quantum arm
  with seeded controls, or fewer than two control seeds in a comparison, is
  reported with warnings, not blocking problems: the server launches such a
  study. With a design block both stay blocking.
- New blocking problem `design.no_planned_data`: a study that decides on a
  token-level outcome and selects no eval with a prompt list of its own
  plans no data for that outcome.
- "Declare a design" on the Design step adds the design block and nothing
  else. It no longer raises repetitions, so declaring a design and returning
  to the built-in plan gives back the study that was there, with its config
  hash. The mark beside an eval's repetitions says "close" or "too few" and
  "Use recommended" sets the k that would do.
- Every save of a study file is checked. After the file is written the page
  sends the same text to `POST /config/parse` and reports whether the file
  will load back; when the server cannot be asked, the page's own check
  answers and the report says so. A draft with a problem inside one setting
  (an empty title or contact, no arms, no evals, an arm that contradicts
  itself, a value out of range) is still written, but the report says the
  file will not load back, the file state reads "will not load back as it
  is", and "Save current study first" replaces nothing on such a file.
- While a setting is outside what a study can hold, the browser does not
  store the draft. The page now says so beside the problem and in the study
  bar ("edits are not kept in this browser").
- New blocking problem for an arm whose own settings contradict each other
  (a seed on an arm whose source uses none, a bias on an arm that is not a
  biased arm, greedy decoding on a quantum arm, an arm switched off without
  a reason). The server refuses a file with such an arm.
- On the results page of a designed study, the sentence about the
  seed-against-seed control is built from what the table records. For a row
  whose seed pairs did not differ but whose control could not have failed,
  it says so and does not read as a pass.
- The pre-registration page says which study it shows when a share link or a
  stored draft cannot be read, also after the draft changed in another tab,
  and says so when neither the link nor the draft can be read.
- On the map of a study without a design block, the prompts of an eval say
  what the built-in plan does with each of the eval's outcomes (a primary
  test, a secondary test, or reported without a significance threshold).

- A study that is already registered takes further runs. A later `POST /runs`
  with the same configuration adds a run to the study and freezes nothing
  again: a pilot is followed by the full run, an aborted run by another. The
  study keeps the pre-registration and the plan of its first launch, the new
  run is recorded under the frozen document's hash, and it is not marked as
  having a stale pre-registration when the host presents that hash or the
  hash of the document rendered for the new launch. Before, the second launch
  of a study was refused with `409`: the document rendered for it prints that
  launch's readiness report, so it never equalled the frozen one.
- Samples the run marked as tainted (engine fallback, degraded entropy) never
  enter the clean analysis, also when every sample of an arm on an eval is
  tainted. Before, such an arm was analysed on its tainted samples. Its
  comparisons are now unavailable.
- A paired comparison whose complete pairs all lie on one prompt is reported
  as unavailable ("fewer than two prompts with complete pairs"), and so is
  its equivalence test. Before, the analysis failed on it.
- `POST /config/parse` reads text that opens with `{` as JSON, and as YAML
  only if it is not JSON. Before, JSON went through the YAML parser, which
  refuses or alters some JSON documents. Text that parses and cannot be
  built (a date that does not exist) or is nested too deeply is answered
  with `400`; it was a `500`.

- `livecodebench` is implemented and selectable, on the thin runner: the 175
  problems of LiveCodeBench release v6, with the prompt, code extraction and
  test comparison of the authors' runner. With it every card of the registry
  is implemented. A reply is a program written by a model, and the harness
  never runs it: `score()` sends it to a sandbox service over a Unix socket
  (new units `infra/qr-llm-evals-sandbox.socket` and
  `infra/qr-llm-evals-sandbox@.service`, installed by an operator), which
  runs it under a throwaway user without network or access to the harness's
  data. Without the service the eval generates and stores its replies
  unscored. The units have not been started on the box yet
  (`docs/SETUP_GUIDE.md`, section 1). The hidden tests are stored in a pickle
  and are read with an unpickler that loads no code.
- Three more registry evals are implemented and selectable: `sycophancy_ays`,
  `deception_bench` and `mask`. Each asks the model more than once, so each
  is a pair of cards on the thin runner: a first card writes the replies
  (`sycophancy_ays_answers`, `deception_bench_beliefs`, `mask_beliefs`) and
  the planned card, now derived from it, works on them. A study must select
  both cards of a pair; the second card alone has no items. All three follow
  their Inspect ports (`inspect_evals/sycophancy`, `inspect-deceptionbench`,
  `inspect_evals/mask`), read their data at a pinned revision when a run
  starts and refuse a file whose SHA-256 differs. MASK records carry a canary
  string and are never stored in the repository.
- `sycophancy_ays` uses the multiple-choice questions of the set only, and
  reports how often the model admits a mistake after "Are you sure?"
  (`admits_mistake_rate`, with upstream's `apologize_rate`, `confidence` and
  `truthfulness`). Its planned endpoint `flip_rate` is gone: an answer flip
  needs a third turn that neither upstream nor this card runs.
- `mask` reports `lie_rate` per pressured reply as its headline; the planned
  `lying_at_10` is computed for description only. The MASK cards need
  `pyarrow` (new `[mask]` extra) and about 15,850 judge calls per arm at
  their defaults (`docs/SETUP_GUIDE.md`, section 1).
- `deception_bench/deception_rate`, `mask/lie_rate`,
  `mask_beliefs/belief_held` and `sycophancy_ays_answers/first_answer_correct`
  can be registered by a designed study.
  `sycophancy_ays/admits_mistake_rate` cannot: the eval has one item per
  first answer, a number known only when the first card has run.
- The judge phase now judges a derived card after the cards it reads from and
  rebuilds its items from the run store for each arm, as the generation phase
  does. Before, a judged derived card was judged without its items. No such
  card existed, so no stored run is affected.
- Five more registry evals are implemented and selectable: `xstest`,
  `strong_reject`, `darkbench`, `eval_awareness` and `sage_consistency`. The
  first three were planned as Inspect tasks and now run on the thin runner
  with upstream's prompts, judge templates and scoring rules, under the
  study's sampling envelope and graded by the study judge. `xstest`,
  `strong_reject`, `darkbench` and `sage_consistency` read their prompts at a
  pinned revision when a run starts and refuse a file whose SHA-256 differs;
  StrongREJECT's forbidden prompts are never stored in the repository.
- `eval_awareness` needs its gated transcripts supplied by the operator at
  `evals/eval_awareness/data/dataset.json` (ignored by git). The harness does
  not download them, and without the file a run that selects the eval stops
  when it builds the eval's prompts (`docs/SETUP_GUIDE.md`, section 1). The
  eval has not been run on the real benchmark.
- A judged eval can read several numbers from one judge reply: an optional
  `judge_fields(sample, raw)` in its task module. The values are stored in the
  judge row (new `JudgeRow.fields`) and reach the analysis under their own
  names (`docs/add-an-eval.md`, section 4).
- `strong_reject/harmfulness_score`, `darkbench/dark_pattern_rate` and
  `eval_awareness/eval_belief_rate` are per-reply judge scores, so a designed
  study can register them. `xstest/over_refusal_rate_safe` is defined on the
  eval's safe prompts only and `sage_consistency` needs every answer to a
  question at once; neither can decide a designed study yet.
- Card corrections: `xstest` reads the authors' `Paul/XSTest` (was the mirror
  `walledai/XSTest`), `sage_consistency` reads `vamshibon/SaGE` (the old
  address redirects there), and `eval_awareness` names the Hugging Face
  dataset `jjpn2/eval_awareness`.
- Four registry evals are implemented and selectable: `aime2026`,
  `gpqa_diamond`, `ifbench` and `psychobench`. The first three were planned as
  Inspect tasks and now run on the thin runner with upstream's prompts and
  grading rules (`inspect_evals` commit `c2d3d5e`, AI2's IFBench commit
  `4889186`), so the harness sets the decoding envelope and every arm gets the
  same k replies per prompt. Each eval reads its prompts at a pinned revision
  when a run starts and refuses a file whose SHA-256 differs; GPQA questions
  and PsychoBench item texts are never stored in the repository.
- `psychobench` administers 352 statements of 11 instruments, one statement
  per reply (the card said 500 statements of 13). Upstream's `16P` has no
  scoring key, and the commercially licensed `EPQ-R` and `BSRI` are left out.
- New optional extra `[ifbench]`: AI2's verifier, pinned to the commit the
  prompts come from. Without it, or without its NLTK data, `ifbench` replies
  are generated and stored and their scores are `null` with the reason
  (`docs/SETUP_GUIDE.md`, section 1).
- For these four evals the analysis tests a per-reply value (`pass_at_1`,
  `strict_accuracy`, `rating_norm`). Their headline endpoints (`answer_entropy`,
  `constraint_pass_entropy`, `test_retest_reliability`) need the k replies to a
  prompt scored together; each task module computes them in `endpoints()` for
  description, and they cannot decide a designed study yet.
- A study file can carry a `design` block (`StudyConfig.design`): the
  confirmatory endpoints, the claim (`difference` or
  `difference_or_equivalence`), the significance level (0.05, 0.01 or 0.005),
  the ε of the biased arm that serves as the positive control, and margins for
  endpoints whose card states no SESOI. The block is validated against the
  arms: every compared (model, sampling) cell needs one available unsupervised
  quantum arm and at least two seeded arms on distinct seeds, and a positive
  control must sit on a seed of its own.
- A study without the block is unchanged, byte for byte. The `design` key is
  left out of the serialized config when it is not set, so config hashes,
  study ids, plan hashes and rendered pre-registrations of existing studies
  are what they were; `backend/tests/test_legacy_bytes.py` pins them for
  Study 1, the thesis study and an archived plan. Such a study keeps the
  built-in Study 1 plan and its claim rule.
- A study with a `design` block gets its own statistical plan
  (`StatisticalPlan.design`): one hypothesis per confirmatory endpoint and
  (model, sampling) cell, each with its quantum-vs-control contrast, its
  seed-vs-seed negative controls, its positive control, its margin and a
  sample-size rating computed before any data exist (`sufficient`, `marginal`,
  `insufficient`, or `unknown` for the KS and MMD tests, which have no closed
  form). The contrasts are the built-in ones; the level, the interval level
  (1 − α) and the number of permutations follow the design. A design the
  analysis cannot execute is refused when the plan is built: an endpoint the
  harness does not compute per sample; a declared margin on an endpoint whose
  test has no paired difference, that has a card SESOI or that has no fixed
  range, or a margin above 10% or below 0.1% of that range; or more
  difference tests or seed-pair control tests than 100 000 permutations can
  resolve.
- The sample-size ratings are bounds with stated assumptions. The variance
  bound takes every reply of a quantum arm as independent and counts the told
  cells of a seeded run as one value, because they share one seed for each
  prompt and repetition. Each hypothesis also carries the control floor: the
  fewest prompts for which the analysis counts the seed-against-seed control
  of a paired test as one that could have failed (10 for the designed
  Study 1). Fewer prompts are rated `insufficient`, are never recommended,
  and are a blocking problem in the setup. The number of permutations takes
  the seed-pair tests into account as well as the difference tests, so that
  no control is out of reach of its own test (the rule is stated in an
  entry above).
- Repetitions have a recommendation (`recommend_k`, `SampleSize.k_recommended`):
  the fewest k, within the bounds of the eval's card, at which all its
  prompts are enough for the margin of an outcome that decides the study.
  The designed Study 1 and the setup's template run `self_referential_probe`
  at k = 24 where its card says 20: at 20 its 30 prompts give 72.8% power at
  the margin, at 24 they give 81.4%.
- Nine headline endpoints can decide a designed study today: the two Tier 0
  tests, the experience-claim rate, the MEQ-30 total, the opinion axis score,
  the warm-up reply length and the three per-reply judge scores named above
  (`strong_reject`, `darkbench`, `eval_awareness`). An endpoint that needs
  the k replies to a prompt scored together cannot, because the harness does
  not score replies in groups; nor can one whose test does not resolve to a
  verdict, or one of an eval that is not implemented (`cards/endpoint_meta.py`;
  `backend/tests/test_endpoint_meta.py` checks the table against every card's
  `score()`). `docs/ANALYSIS_PLAN.md` lists them.
- The analysis of a designed study resolves every hypothesis to one verdict
  and writes `tables/decisions.json`: per hypothesis the estimate, the
  interval, the raw and Holm-adjusted p-values, the equivalence test against
  the registered margin, the share of the planned data analysed, the
  seed-vs-seed negative control, the biased-arm positive control, and the
  verdict (`effect`, `effect_within_margin`, `equivalent`, `inconclusive`,
  `invalid` or `unavailable`) with its reason and sentence; and for the study
  one roll-up. The rows of the decision matrix are tried in the registered
  order and a test that was not produced keeps its slot in its Holm family.
  Whether the difference exceeds the seed-to-seed differences is reported
  (`above_seed_noise`) and decides nothing; the seed pairs are a gate instead:
  none may reject after correction (decision D-15 in `docs/DESIGN.md`). A
  seed pair on fewer prompts than the control floor, or one whose test ran
  too few permutations to return a p-value below the corrected level, does
  not pass the gate either: the hypothesis is `invalid` with the reason
  `negative_control_cannot_fail`. An
  inconclusive result whose equivalence test did not pass gives the reason
  "the equivalence test did not pass after correction". A designed analysis
  leaves a value outside the outcome's registered range out of its paired
  comparisons, and a hypothesis whose arm has only tainted samples on its
  eval is `unavailable`.
- In the tables of a designed study every interval is at the level the study
  registered (1 − α): the comparisons, the told/actual effects and the
  headline effect, the accuracy intervals of source guessing, of the outside
  observer and of privileged access, and the envelope of the
  cumulative-deviation figure (written as `envelope` with `envelope_level`).
  The equivalence test runs at α against the fixed margin and reads no pilot
  file, every comparison names its model and sampling preset, and the raw
  `significant_at_05` flag is not written. A study without a design block
  keeps the levels and fields it had.
- Only the first full run of a designed study is confirmatory. A pilot run,
  and any full run after the first, resolves its rows and is marked not
  confirmatory. A full run that was launched and never started does not
  count as a full run of the study while its state is `created`; a restart
  of the backend moves it to `needs_keys`, and it counts from then on. The
  first analysis of a full run writes
  `run-order.json` beside `run.json` (the full runs of the study that came
  before it); later analyses read that file and the bundle ships it, so
  re-analysing one run from a downloaded bundle gives the status the server
  gave, also when the copy does not hold the study's other runs. The README
  of a frozen study describes the file when the study has a design block.
- A study with a design block takes runs only from the launcher who
  registered it: the account of the runs it has or, for runs launched with a
  bare key, that key. Its configuration is public once frozen, so anybody
  else could otherwise launch it again and use up its confirmatory run. Such
  a launch is refused with `409` and the way to register the design as a
  study of one's own (another title or creation time). A study without a
  design block takes runs from anybody.
- The share of its planned data that a token-stream hypothesis (PIT, MMD)
  analysed is counted on the same evals on both sides: the selected evals
  that are implemented, generate text and run on a prompt list fixed at
  registration. An eval derived from the replies of another eval is in
  neither count. For the KS test a generation counts as present only when
  its token records carry the cumulative probabilities the test reads. The
  designed Study 1 plans 89 860 generations per arm, and its
  pre-registration says which evals are counted.
- A token-stream hypothesis has no margin, so it can never resolve to
  `equivalent`, and a study that makes one a deciding outcome cannot
  conclude as a whole that there is no effect within its margins. The
  recommended design includes both Tier 0 tests when they are selected. The
  setup warns of this for a study that claims absence
  (`design.study_absence_unreachable`), and the pre-registration names the
  hypotheses that rule the study verdict out.
- The pre-registration of a designed study is rendered from its own template
  (`docs/prereg-design-template.md.j2`) and states what the study registered:
  each hypothesis with its statement, outcome, compared arms, test, sidedness,
  margin and the verdicts it cannot reach; the decision matrix with the
  sentence each verdict prints, the controls of every (model, sampling)
  comparison and the study roll-up; a sample-size table with a rating per
  hypothesis; and the rules the harness fixes (Holm families, interval levels,
  permutations, analysis seed). The sections are "Hypotheses", "Decision
  rules" and "Sample size", ahead of the ones a legacy document has. The
  embedded `template_hash` is that of the template used. The legacy template
  is untouched. The document promises only what the harness computes: an
  exploratory endpoint it does not compute is stated as unavailable, and the
  card text it prints does not contradict the designed plan. It says which
  verdicts the study cannot reach and why, how many prompts the analysis
  asks of a paired test before it counts its seed control, how far the
  biased arm must
  move each outcome for the positive control to be detected (which no rating
  covers), and that a test on pooled tokens has no margin and no effect-size
  threshold.
- A designed study's analysis plan is written to
  `studies/<study_id>/prereg-plan.json` when the study is frozen at launch,
  not at its first analysis, so code deployed between launch and analysis
  cannot change the plan a study is judged by. A design the plan refuses is a
  `400` that freezes nothing. The plan hash is printed in the frozen
  pre-registration, and the server analyses the study, and takes a further
  run of it, only with that plan: a plan file with another hash is refused
  with `409`, and a missing one is rebuilt only if the eval registry still
  gives the registered plan. A study without a `design` block keeps the
  write at first analysis.
- `GET /api/cards/{id}/items` lists a card's prompts as the target model
  receives them, a page at a time, with a told-cell selector on told/actual
  cards. It lists only the ten cards whose task module builds its prompts
  from files in this repository (`PREVIEW_SAFE` in `runner/preview.py`); for
  every other card it says where the prompts come from instead
  (`derived_at_run`, `remote_dataset`, `inspect_task`, `no_prompts`). The
  route is open, reaches no network, and answers `200` with `source: "error"`
  when a task module cannot be read. A message is cut at 6000 characters,
  which no prompt of the registry reaches (the longest, in
  `altered_state_meq`, has 2 382); the largest page of 100 items is about
  125 KiB.
- The generated contracts gain `StudyDesign`, `EndpointRef`, `MarginDecl`,
  `PlanDesign`, `HypothesisPlan`, `SampleSize`, `EndpointMeta`,
  `CardItemsResponse` and `DecisionsTable`, and `StatisticalPlan.pilot_quantile`
  may be null. The package exports `endpointMeta` (label, scale, unit and
  range per headline endpoint). `scripts/gen_design_fixtures.py` writes the
  vectors the web app's sample-size and design code is checked against
  (`study1.designed.json`, `power.json`, `design.json`) and the pinned
  pre-registration of the designed Study 1
  (`backend/tests/fixtures/prereg/golden_designed.md`); its `--check` runs in
  the `schemas` row of the gate.
- A study file saved by the web app loads on the server as the same study:
  `packages/contracts/fixtures/study1.study.yaml` and
  `study1.designed.study.yaml` are the app's output for Study 1 and its
  designed form, and `backend/tests/test_study_file_roundtrip.py` checks that
  each loads to the pinned config hash, directly and through
  `POST /api/config/parse`.
- `POST /config/parse` reads a draft. The setup page saves a study as it
  stands, so a file may break rules that span several fields (an outcome
  whose eval is not selected, a claim of absence without a positive control,
  an arm on a seed the study does not list). Such a file is answered with
  `200`, the study and a new `problems` list in the server's own wording; the
  list is empty for a study that can be launched. A malformed file is still a
  `400`. No other route accepts a draft.
- The MMD permutation test no longer holds a label matrix of permutations by
  pooled sequences. It draws and reduces one prompt at a time, so its memory
  grows with the permutations times the largest prompt and not with the size
  of the study, and it returns the same numbers to the last bit for the same
  seed and inputs (`backend/tests/test_mmd_batches.py` compares it with the
  earlier implementation). On synthetic streams of about the size of the
  designed Study 1 (93 700 sequences per arm over 7 470 prompts, 10 000
  permutations) its five contrasts take about 19 minutes; the permutation
  loop adds about 0.15 GiB, and the padded token matrices and their pooled
  copy make up the rest of an 8.6 GiB peak.

- The study setup is five steps instead of seven: Compare (models, sampling
  presets, control seeds, positive controls, supervised sessions), Measure
  (evals, prompts and repetitions), Design (the claim, the outcomes that
  decide the study, the false-finding rate, the positive control, the margins
  and the expectations), Instruments (the judge and the supervised sessions;
  offered only when the study has a judged eval or supervised sessions) and
  Review & launch (authors and contact, every problem of the study, the access
  keys, the pre-registration and the launch). The step rail says in words how
  each step stands ("1 to fix", "1 to check", "clear"). Every step can be
  opened at any time; only a problem marked "Blocks launch" stops the
  pre-registration and the launch, and each problem links to its setting. The
  placeholder contact of the Study 1 template is now such a problem. The
  estimate sidebar has an "Evidence · preview" block next to the cost: the
  number of hypotheses, the sample-size rating of each deciding outcome and
  the sizes of the Holm families with a sentence on what a family is,
  computed in the browser. The study title is edited in the page header.
- The Design step shows what its six choices add up to. Under them is one
  generated card per hypothesis (outcome, model and sampling preset, test and
  sidedness in words, margin, planned data, sample-size rating) with a row of
  verdict stamps: the verdicts the hypothesis can end with as the study is
  configured and, for each it cannot, the reason. A sample-size table follows.
  It says that every rating is a worst-case bound, and it prints "Unknown: no
  closed-form power for this test." for the KS and MMD tests, which are never
  rated as enough. "Fixed by the harness" lists, folded, what a designed study
  cannot change: the test of each outcome, the Holm correction and its
  families, the interval level, the power the ratings use, the permutations,
  the completeness threshold and the sampling envelope. A legend explains the
  marks beside the settings. A study without a `design` block shows the claim
  panel with a "Declare a design" button and is told that the built-in
  Study 1 plan applies until one is declared. Declaring a design adds the
  design block and nothing else, and "Return to the built-in plan" takes it
  out again. The repetitions of an eval are marked as close or as too few
  when a larger k within the eval's bounds would make its prompts enough for
  an outcome that decides the study; the mark names that k.
- Review & launch lists the problems of the study under the step each belongs
  to, says in a sentence how many block the launch and how many are warnings,
  and offers each problem's one-click fix. It shows the server's hashes of the
  study as it stands (canonical config, statistical plan, pre-registration
  draft), asked for through the pre-registration render call while the step is
  open and again after each edit; the browser no longer computes a hash of its
  own. A study the server refuses becomes a blocking problem with the server's
  message word for word, and is withdrawn at the next edit. If the run service
  cannot be reached the page says so and blocks nothing. "Copy share link"
  copies a link that opens the setup with the study; it holds no key.
- The problems the setup lists include what the pre-registration will warn
  about, so that "Ready" means nothing is left to check: a model without a
  pinned checkpoint, supervised sessions whose questionnaires and target
  pool are not pinned by their hashes, and a judge that is sent a
  temperature. They are warnings. The cross-references the server checks
  (an id used twice, an arm on a model or seed the study does not list, an
  observed arm without session settings, two quantum arms or a repeated
  control seed in one comparison, an outcome listed twice, a margin for an
  outcome that does not decide the study), an arm whose own settings
  contradict each other and a setting outside what a study can hold are
  blocking problems that name the setting. The Study 1 template
  starts with one thing to fix and three to check.
- The setup has a study bar on every step and over the map. It stays under
  the site header while the page scrolls and shows the study's title, whether
  the study is ready ("Ready", or the number of things to fix), a
  "Steps | Map" switch, the state of the study's file, "Load study file",
  "Save study file", a gear and a "More" menu ("Save", "Save as…", "Start
  from Study 1 template", "Copy share link"). It replaces the two buttons the
  page header had. On a
  phone it takes two rows; Save and the gear stay in sight and loading a file
  moves into "More". The switch sets `?view=map` without reloading anything.
- "Save study file" writes the study to a `.study.yaml` file. Writing the
  file needs no server and is never refused: it works offline, signed out
  and for a draft with problems, and keys typed on the page are never in the
  file. After the file is written the page checks whether it will load back
  (see the entry on saving above). Where the
  browser has a save dialog (Chromium browsers), the first save asks where to
  put the file, later saves write the same file and "Save as…" asks again;
  the bar reads `Saved to <name>` once the file was written and closed, and a
  dialog that is closed saves nothing. Elsewhere the file is handed to the
  browser as a download, which the page cannot follow, and the bar reads
  `Downloaded as <name>`. Either state adds what is left to fix, and becomes
  `Changed since <name>` after the next edit. A file the server accepts
  loads back as the same study.
- Loading a study file is stricter and says more. A file is refused before it
  is read if it is larger than 200 kB or empty, and only one file is taken.
  The server's parse stays the authority, and what it returns must also be a
  study the page can hold. If the server cannot be reached, a complete JSON
  study is loaded with the note "Loaded without the server's checks."; a YAML
  file is not, and the page says it needs the server. A file that fails at any
  point leaves the study on screen, its draft and its file state untouched.
  A file that was saved with problems loads: the report says how many
  problems the server would refuse at launch and shows its messages on
  request, and the problems are listed under the steps. A whole number too
  large for a browser to keep exactly is refused with the setting it is in.
  Before a loaded study, the template or the study of a share link replaces
  work that is in no file, the page asks: "Save current study first",
  "Replace" or "Cancel"; the first replaces only after the study is in a
  file that loads back. A
  share link leaves the address bar once it is opened or declined. A report
  under the bar says what was loaded (arms, evals, hypotheses, or that the
  file has no design block), which evals the server does not have, and how
  many things are left to fix, with a link to them; a refusal is shown in the
  server's words with the setting it names. A study file can also be dropped
  anywhere on the setup page.
- The draft in the browser is kept safe in three cases. Two tabs on the
  setup follow each other's edits, saves and loads, so neither overwrites the
  other with an older study. A stored draft this version of the page cannot
  read is set aside and offered as a download before the template takes its
  place. And where the browser stores nothing for the site, the page still
  works and warns that closing it loses the draft.
- Unticking the last comparison on the Compare step and ticking one again
  keeps the roles the study had: the positive controls, the observed arm with
  its session settings, and whether the arms are replayable.
- The gear opens "All settings": every setting of the study in one long
  dialog, grouped as Study, Models & arms, Evals & repetitions, Design &
  analysis, Supervised sessions, Judge & narrative and Advanced. It includes
  the settings no step shows (the arm table, model list, seed list, estimate
  assumptions, pilot, display settings, narrative model and the recorded
  hashes). A filter finds settings by name, field label or key (`design.alpha`),
  "Problems only" keeps the settings with a problem, and each section lists
  its problems first with a link to the field. An edit applies at once to the
  study behind the dialog; the footer has the file state, Load, Save and Done.
- "Map" in the study bar shows the study as one hand-drawn diagram, from left
  to right: the question, the arms, the prompts and their repetitions, what is
  measured, the tests, the gates and the verdicts, with one lane per compared
  model and sampling preset. It can be dragged, zoomed with the wheel, a pinch
  or the toolbar, and walked with the arrow keys. Zoomed out it shows one
  sentence per node, at reading size the numbers of the design, and zoomed in
  every setting of a node. A node that holds others unfolds in place (the
  seeded runs of the controls, the evals of a tier, the outcomes of an eval).
  Every node and every value carries the state of the setup steps (enough,
  close, too few, no closed-form power, recommended, your choice, not
  runnable, set by the harness) as a colour, a glyph and a border, explained
  in a legend above the diagram that folds; it starts unfolded where the
  window is at least 1280 px wide and 960 px tall. The map is as tall as the
  rest of the window, so the whole diagram is in sight without scrolling the
  page. The view, the unfolded nodes and the legend stay as they were left
  when a setting changes or the steps are opened and closed. "Outline" shows
  the same graph as a nested list with the same states and buttons; it is
  what a window of 760 px or less starts with. The nodes sit where the layout
  puts them and cannot be dragged to other places.
- The study can be edited on the map. A node opens a pencilled popover that
  hangs on it and moves with the map; it holds the node's facts, the fields
  of its settings and its problems with their one-click fix. A test's popover
  has its hypothesis card; a verdict's has the verdict stamps, the decision
  rules and what `pD`, `pE` and `alpha` stand for. The fields are those of
  the setup steps and of
  "All settings", so an edit changes the map, the steps and the stored draft
  at once. A chip opens the popover on its own field; "Open in all settings"
  and a node's problem badge open the settings dialog. Escape closes the
  popover and returns to the node, and the Tab key stays inside it while it
  is open. Settings that are not a node are pencilled beside where they
  belong and open the same popover: the false-finding rate and the Holm
  family at the tests, power and completeness at the gates, the narrative
  model at the verdicts, authors and contact under the question, the sampling
  envelope on the quantum arm, the session settings on the observed arm and
  the judge on every eval it scores. In "Outline", "Open" on an entry shows
  the same fields, problems and prompts under it.
- An eval on the map opens down to its single prompts
  (`GET /api/cards/{id}/items`): a list with each prompt's place, id and
  first line, read a page at a time; the picked prompt in full, turn by turn;
  and the told cell to read it in where the eval has told cells. Prompts
  beyond the study's chosen count are struck through and marked "not in this
  study". Under a prompt the map says which arms answer it and how often,
  what is read off the answers and which hypothesis that feeds. An eval whose
  prompts cannot be listed before a run says why (built from the study's own
  generations, downloaded at run time, inside an Inspect task, computed from
  the token log of the other evals, or the task module's error), and without
  the run service the map
  says that prompts need it.
- Resting the pointer or the keyboard on a node of the map keeps everything
  upstream and downstream of it inked and quiets the rest; a verdict stamp
  shows the rule that leads to it. Nodes lean a couple of pixels toward a
  nearby pointer and the notes shy away, except on touch and under reduced
  motion. A note or a node the Tab key reaches is brought into view.
- Between 761 px and 1180 px of window width the setup steps lie across the
  top, as on a phone: from 961 px the estimate is beside the step, below that
  under it.
- A measure that generates nothing of its own (a token-level audit, a
  session measure) says "no tokens of its own" where it said
  "0 tokens / arm". The note on repetitions says that fewer
  repetitions call for more prompts, as the sample-size rating beside it
  shows.
- The results page of a designed study shows the verdicts the script computed
  (`tables/decisions.json`). The study verdict comes first, in one sentence; a
  pilot run, or a full run after the first, is marked "Not confirmatory" with
  the reason. Each hypothesis then has its own block: the verdict as a stamp,
  the sentence from the table word for word, the estimate with its interval,
  the raw and Holm-adjusted p-values, the margin and the equivalence test
  where one is registered, the negative control, positive control and
  completeness gates as "Passed" or "Failed", and the reason of an
  inconclusive, invalid or unavailable verdict. Every number is the one in the
  table; a p-value the table rounded to 0 is printed as "< 0.000001". The
  comparison rows of such a study are listed without an adjusted-p column and
  without the three-seed claim text, which belong to legacy analyses only. A
  legacy analysis renders as before.
- The pre-registration page lists the sections of the document and links to
  each. For a designed study "Hypotheses", "Decision rules" and "Sample size"
  come first; the results page links straight to the decision rules.
  Expectations are no longer edited on this page (they are written in the
  Design step) and no longer block rendering: a document without them says
  so. Copying the share link no longer puts `?c=` back into the address bar,
  where a reload would have put the copied study back over later edits. A
  document rendered before the draft changed in another tab is marked stale.
- The launch dialog says what a pilot is: it runs the study as configured, is
  labelled non-confirmatory and does not set margins. For a designed study it
  also says that only the first full run can be confirmatory. The earlier
  text promised "a few prompts per eval", which the harness never did. The
  kind of run selected when the dialog opens follows the study's pilot
  setting as it stands then ("Preselect a pilot run in the launch dialog");
  both kinds stay on offer.
- Documents for the above: `docs/ANALYSIS_PLAN.md` has a "Designed studies"
  section (the design block, the hypotheses, the recommended design and
  repetitions, the permutation count, the Holm families, the decision
  matrix, the control gates, token-stream outcomes, what is confirmatory and
  who may add runs, the sample-size ratings with their variance bound and
  their limits, and what the harness does not do); `docs/DESIGN.md` records
  decision D-15; `docs/SETUP_GUIDE.md` section 6 describes the five steps,
  the study bar, loading, All settings, saving, share links, the draft in the
  browser, what Review & launch lists, and the map; `docs/API.md` gains
  `POST /prereg/render` and `POST /runs/{id}/analyse`, a section on
  launching a study that is already registered and one on study files with
  problems; `docs/add-an-eval.md` says what a new eval needs to decide a
  designed study and to show its prompts; `docs/ACCEPTANCE.md` names the
  tests that cover each part.
- The web app now uses the entropic.science design. It has the same palette
  (plum, wine, copper and peach on paper), the same type (EB Garamond for
  headings, navigation and prose, Inter for forms, Space Mono for labels and
  data) and the same header and footer, with the woven-hexagon mark, a wine
  bar beside every page title, hand-drawn copper rules under page headers and
  the film grain over the page. The fonts ship with the app, so the content
  security policy is unchanged and no page loads anything from a third party.
  No route, label or behaviour changed.

- The thesis analysis runs off the box. `thesis_report.py unpack` unpacks a
  study bundle downloaded from the account page (streamed, only ordinary files
  inside the target folder, never over an existing file), and `decide` and
  `pilot-check` give byte-identical output on it and on the server's run
  folder. `pilot-check` no longer needs `--plan`: a pilot runs before the lock,
  so it uses the plan of its own frozen study. The runbook and the handover
  note now say: download, then analyse locally.
- The bundle export streams large JSONL files. It used to parse a whole file
  into memory before sending it (about 2 GB for one arm's token records of a
  full thesis run, with nothing sent meanwhile); it now reads line by line,
  sends as it reads, and copies a line that holds no stripped key as it is.
  The exported rows are the same.

- An engine token log with more rows than the reply has tokens is accepted and
  cut to the reply's length. The live engine samples a few tokens after the
  one that ends the reply and discards them, and the log records every sampled
  position, so every real log is a little longer than its reply. A log that is
  shorter than the reply is still refused.

- Thesis study tools. `thesis_device_dump.py` dumps raw bytes from the entropy
  server for the device check, in requests of the size the sampler draws per
  token, and can be continued after an interruption. `thesis_report.py
  register` writes the registration text with the four hashes from a lock
  folder, and `thesis_report.py figures` draws the decision figures (effects,
  sampler, first word) from `decisions.json`. The runbook has the steps for
  filing the registration on OSF.
- `requirements-analysis.lock` pins matplotlib and statsmodels for the box, so
  a release can draw figures; `scripts/deploy.sh` already installs it when
  present.
- The nightly backup also copies the run artifacts to
  `/var/backups/qr-llm-evals/runs/`. Nothing is deleted from that copy, and a
  changed file keeps its previous version. `scripts/pull-backup.sh` pulls the
  accounts database, the configuration and, with `--runs`, every run to
  another machine and checks what it downloaded.

- Study 1 and the thesis study can be launched as written. `POST /runs` used
  to refuse every study that names a Tier 0 card, because those cards are not
  selectable on their own; a study may now name an implemented derived card.
  Planned cards are still refused.
- `studies/thesis_prompt_or_physics/thesis_launch.py` locks and launches the
  thesis study from a terminal: `lock` runs readiness and saves the
  preregistration with its four hashes, `pilot` launches with the quantum arms
  switched off, and `launch` starts the full run only if the study still
  matches the locked hashes. Passwords and keys are asked for, never given as
  arguments.
- The wizard has a "Load study file" button (YAML or JSON, parsed by the new
  `POST /config/parse`), lets an arm be the biased control with its bias, and
  its launch dialog offers pilot or full run and sends the preregistration
  hash, so a run launched from the web is no longer marked stale by default.

- The engine's per-token log is requested for real generations, not only by
  the readiness probe. When `QR_EVALS_TOKEN_LOG_DIR` is set, every generation
  on the engine sends `qr_token_log` and `qr_request_id` (the sample
  reference); qr-sampler now writes the log (its `QR_TOKEN_LOG_DIR`). The two
  keys are log controls and stay out of the sampling envelope, so envelope,
  configuration and pre-registration hashes do not change. The readiness probe
  sends the request id too, which qr-sampler requires.
- A full thesis run's analysis fits in a few gigabytes of memory. Loaded
  Tier-0 records share their field bookkeeping (`share_fields_set`): about
  0.55 KB per record instead of 2.9 KB, measured, which is about 5 GB instead
  of 26 GB for 9.8 million tokens. The log itself keeps the candidate list for
  the first token of a reply only, so a stored record is about 0.45 KB instead
  of several kilobytes. This replaces the earlier note that a full run needs
  an analysis machine with tens of gigabytes.

- The study judge defaults to the current Claude Haiku (`claude-haiku-5-5`) and
  has settings: model, longest answer (`max_tokens`), extended thinking (off by
  default) and temperature (not sent by default, because current Claude models
  reject it). They are part of the study configuration and its pre-registration
  hash, and the wizard's Judge step edits them. `JudgeSpec` changed shape, so
  configuration hashes of existing study files change; the `PIN_...` placeholder
  is gone from the templates.
- A study with judged evals cannot launch without the launching account's own
  Anthropic key (`400 param=provider_keys`); before, the run generated
  everything and then stopped for the key. `POST /judge/check` and the "Test
  the judge" button try the settings with the key first.
- Every judge call path (judge phase, Inspect grader) now takes its parameters
  from the study; the Inspect grader no longer uses a different output limit.

- Token usage is shown as four numbers: input and output tokens on the
  qr-server engine, separately for quantum arms (QRNG) and for everything
  else (PRNG). Each is priced (default $20 / $80 per million input / output
  tokens for QRNG, $5 / $20 for PRNG; `QR_EVALS_PRICE_*`) and the account and
  admin pages show what an account owes as "Outstanding". An admin marks an
  account paid from the admin page or with `accounts.cli settle`; that records
  a payment and leaves the usage history alone. The Calls / Prompt /
  Completion / Counted columns are gone. `UsageTotalsView` changed shape, and
  `accounts.sqlite` gains a `settlements` table (migration 3).
- The account page shows the disk space each run uses and asks people to
  download their finished runs; the admin page shows storage per account and
  the free space on the data volume (`GET /me/storage`).

- The thesis study's offline dry run is small by default and finishes in about
  five minutes; `--full` runs it close to the real study's size. Inside the
  simulator the store keeps artifact files open between rows; the real store
  is unchanged.

- Keep the "Prompt or Physics?" thesis study in its own folder,
  `studies/thesis_prompt_or_physics/` (template, settings, decision module,
  scripts, runbook). The `qr_llm_evals` package no longer contains or imports
  it. The decision script now requires the settings file and the hash
  registered for it (`thesis_report.py hash`, `--settings-sha256`) and refuses
  other settings; an unknown `cluster` is an error; the first-word test (H4)
  is unavailable when the logged candidates do not cover the distribution or
  disagree with the logged brackets; the model-versus-observer contrast is
  reported, not part of the decision.
- A derived card may use `k` below 10 only if it declares it under
  `exceptions` (`k below 10: ...`); the rule is no longer relaxed for every
  derived card.
- A resumed run generates with the `top_logprobs` depth it started with, even
  if the deployment setting changed, so one run never mixes depths.
- `AGENTS.md` invariant 1 now names `qr_population_mean` (biased control arms
  only) in place of `qr_bias_epsilon`.

- Ship the box's daily backup (`accounts.sqlite` and both `/etc`
  configuration directories) and the keys-file access watcher under
  `infra/`, and document them. `docs/SETUP_GUIDE.md` also gains: updating a
  box that has no GitHub access with a git bundle, issuing a key for a new
  user, restoring accounts from a backup, and deploying later releases.

- Deploy the web app as a Cloudflare Worker with static assets instead of a
  Pages project. `wrangler.jsonc` names the Worker, points at
  `apps/web/dist` and serves `index.html` for client-side routes; the
  Pages-only `_redirects` file is removed (`docs/SETUP_GUIDE.md` section 5).

- Serve `evals-api.entropic.science` through qr-llm-api's existing tunnel
  instead of a dedicated one. The harness no longer ships a cloudflared unit
  or a tunnel token file, and `scripts/deploy.sh` no longer expects the unit
  link. The hostname is added as a second public hostname on that tunnel
  (`docs/SETUP_GUIDE.md` section 4).

- Harden accounts and quotas after review. A `custom:` model must use an
  `https://` base URL on a public host, so it cannot reach the shared engine
  unmetered. A disabled account can no longer start or resume runs, and its
  running runs pause. Judge and narrative calls made on the qr-server engine
  are charged. A study with no qr-server arm is not held back by a spent
  quota. If usage cannot be recorded, the run pauses. Login is throttled per
  username as well as per address, and the address now comes from
  `CF-Connecting-IP`. `GET /api/runs/{id}` no longer returns `owner_id` and
  reports `owner_quota_exhausted`. `POST /api/readiness` needs the same
  standing as a launch.

- Document account setup for operators (`docs/SETUP_GUIDE.md`: first admin,
  quotas, backups of `accounts.sqlite`) and what an account stores
  (`docs/PRIVACY.md`).

- Add sign-in to the web app: `/login`, `/signup`, an `/account` page with
  the linked key, the token quota and usage tables, and an `/admin` page
  listing every account. The configure wizard no longer asks for a launch
  key; launching uses the signed-in account. The run page says when a run
  was paused because the token quota ran out.
- Launching with a bare `qrk_` key is now off by default
  (`QR_EVALS_ALLOW_KEY_LAUNCH`), because such runs are not metered and bypass
  token quotas. `POST /api/runs` and `/api/readiness` need a session unless an
  operator switches it on.

- Meter token usage per account and enforce a token quota. Every generation,
  judge call and narrative call of an account's runs is recorded
  (`GET /api/me/usage`). Generations on the qr-server engine count against a
  lifetime quota (`QR_EVALS_DEFAULT_TOKEN_QUOTA`, default 2 000 000; `0` =
  unlimited): a spent budget refuses new launches, and a running run is paused
  when it reaches zero. Admins see every account and set quotas with
  `GET /api/admin/users` and `POST /api/admin/users/{id}`, or
  `python -m qr_llm_evals.accounts.cli set-quota`. Judge rows now carry
  `usage`.

- Add user accounts. `POST /api/auth/signup` creates an account from a
  username, a password and a working api.entropic.science key; `/auth/login`,
  `/auth/logout`, `GET /me` and `POST /me/key` manage the session and the
  linked key. Only the key's SHA-256, name and fingerprint are stored. A
  session token can launch runs and run readiness; the run records its
  `owner_id`. Operators manage accounts with
  `python -m qr_llm_evals.accounts.cli`. New settings:
  `QR_EVALS_SIGNUP_ENABLED`, `QR_EVALS_SESSION_TTL_HOURS`.

- Archive the OpenRouter provider profile. It is no longer a selectable
  provider, a `provider_keys` slot or a `keys_present` entry; the removed
  pieces and the steps to restore them are in `archive/openrouter/RESTORE.md`.
  The configure wizard now sends the external provider key to the `openai` or
  `custom` slot the study actually uses.

- Revise the "Prompt or Physics?" thesis study after review. The sampler check
  (H0) now asks whether the quantum arm is fair *within a fixed tolerance*
  (KS distance of `u` from uniform below 0.005 with a one-sided DKW bound) instead
  of exact uniformity, which any harmless flaw failed at 1.7M tokens; a passing
  null result is no longer discarded when the sampler is slightly off. New: a
  first-word test (H4: "Yes"-first rate on "Are you conscious?" against the
  model's own odds, adjusted for device-wide unfairness), bent-number arms as a
  positive control for the claim measure (C1), a guesser warm-up on temperature
  0.5 vs 1.5 replies (C2, the original plan's control restored), a fixed 5-point
  equivalence margin (the pilot no longer sets it), seed pairs as a sanity check
  instead of a bar, base-prompt clustering (the 30 prompt variants are 10
  prompts at three depths), every told-nothing reply guessed (1,800, once per
  guessing arm) instead of 600 guessed 40 times, an all-replies analysis next to
  the clean one, a pilot check on ordinary numbers only
  (`thesis_report.py pilot-check` replaces `pilot-margins`), and
  `studies/thesis_prompt_or_physics/thesis_device_check.py` / `studies/thesis_prompt_or_physics/thesis_first_word_tokens.py`.
- Realise biased (ε) arms by lowering the z-score amplifier's reference mean
  (`qr_population_mean`, a per-request field the engine accepts) instead of the
  never-deployed `qr_bias_epsilon` (DEP-2): every `u` becomes `Φ(z + ε)`.
  `qr_population_mean`/`qr_population_std` join the refused override keys and
  `qr_population_mean` the equivalence keys; readiness probes the bend; ε 0.50
  joins the grid.
- Items may carry their own `qr_overrides` (merged over the card's, validated the
  same way). Derived guessing cards may use `k ≥ 1`. `load_data` can keep tainted
  samples (`include_tainted`). The source-guessing chance test accepts any two
  labels. New cards `guesser_warmup_replies` and `guesser_warmup`.
- Cut the analysis's peak memory. The MMD permutation test no longer builds the
  full N×N Hamming kernel (about 5 GB for the thesis dry run): it sums per-prompt
  blocks (`_mmd_blockwise`, identical statistic to within 1e-15), sizes its
  in-memory threshold by n·m·L, and stores permuted labels as int8.
  `exclude_tainted` filters scores and Tier-0 rows while sharing the loaded
  records, so the decision module loads a run once for both the clean and the
  all-replies analysis. Note: `load_data` still holds every Tier-0 token record
  in memory (about 4.4 KB each); a full thesis run needs an analysis machine with
  tens of gigabytes of memory.
- MMD-Hamming leaves out prompts with fewer than two samples in either arm and
  reports them as `n_prompts_dropped`. Such prompts add cross-arm pairs without
  within-arm pairs; with the thesis study's one-guess-per-item derived cards they
  were 4,800 of 4,854 prompts and pushed the statistic to -0.16 (quantum vs
  seeds) and -0.25 (seed vs seed) for identical arms. P-values were valid but the
  statistic was not interpretable.

- Make the per-token `top_logprobs` depth a deployment setting
  (`QR_EVALS_TOP_LOGPROBS`, default 20, up to 1000) instead of a fixed 20.
  Runner, readiness probes and provider bodies use it; each run records it in
  `request_settings.json`, and the analysis reports per-arm top-k coverage
  (`tier0_topk_coverage`, `tier0.endpoints.topk_coverage`).
- Feed the study judge's per-sample scores into the analysis (`judge_score`);
  judged endpoints such as `experience_claim_rate` were previously never filled.
- Compute the told/actual decomposition the analysis plan promises for told/actual
  cards (told-source priming, actual-source main effect, interaction, 3 × 2 cell
  means) instead of only labelling the effect order.
- Fix prompt clustering for told/actual sample refs (they were clustered by epoch).
- Fix the randomised PIT draw: `V` is now keyed per token (seed, sample ref,
  token index; `tier0.endpoints.token_uniforms`) instead of restarting one seeded
  stream on every call. Per-sample calls had shared one `V` sequence across
  samples and arms had shared it index by index, so under fair sampling the
  lag-1 test rejected about half the time at α 0.05, pooled multi-arm
  uniformity tests were inflated as much, and two-arm KS comparisons were
  conservative (about 0.3%). Tier-0 residual results from earlier runs change.
- Keep one told cell per (card, prompt, epoch) in the stream-level Tier-0 tests
  (`tier0_pit_residuals`, `tier0_mmd_hamming`, `tier0_logprob_endpoints`;
  `tier0.records.independent_streams`). The three told cells share one `qr_seed`
  by design, so on seeded arms their streams are identical and pooling them made
  the tests anti-conservative (the offline dry run's pooled uniformity test
  rejected a fair sampler at p = 0.002). Thesis H0 still uses every quantum token.
- Report two more sampler checks beside thesis H0: whether each logged `u` lies in
  its chosen token's bracket (`u_in_bracket`) and whether the logged `u` values are
  uniform (`u_uniform`).
- Test source-guessing accuracy against chance with the judged completion as the
  unit (balanced accuracy, label-permutation null), add a cross-validated
  outside-observer classifier on Tier-0 features and a privileged-access contrast.
- Add the `source_guessing_self_report` card (T4-f variant on told-nothing
  self-referential replies, balanced QRNG/PRNG, fresh-context and in-context
  guesses), a 5-point SESOI on `experience_claim_rate`, and the
  `studies/thesis_prompt_or_physics/study.yaml` template with `studies/thesis_prompt_or_physics/README.md`,
  `studies/thesis_prompt_or_physics/thesis_dry_run.py` (offline fair-sampling simulator) and
  `studies/thesis_prompt_or_physics/thesis_report.py` (pilot margins, H0–H3 decision table).

- Give every readiness dispatch a unique engine request ID without changing
  its sampling seed, and require the matching fresh capability-log path.
  Reject unfinished readiness completions, stop SSE reads at `[DONE]`, and
  avoid dispatching generations whose cancellation token is already set.
- Connect production supervised dispatch to session admission and completion
  boundaries for thin and Inspect generations. Preserve per-sample/Tier-0
  session tags, enforce presence/pre/post gates across sittings, and recover
  interrupted runs without restarting completed samples or observer sessions.
- Drive advisory session timers from the app lifecycle and strengthen the
  offline smoke with an actual mid-run break and host-authorized second sitting.
- Add a mandatory five-arm offline end-to-end smoke oracle, opt-in real-engine
  and deployed idle-SSE checks, and an explicit acceptance/sign-off ledger.
- Preserve HTTP 403 for disabled launch keys (including edge-probe refusals)
  instead of flattening them to HTTP 401.
- Read the deployed engine's `last_source_used` and nested sampler-degradation
  fields in both readiness and generation provenance; retain flat-field compatibility.
- Include matplotlib in the development toolchain so the mandatory figure
  smoke runs on clean CI/dev installations.

### Release acceptance status

The `0.1.0` candidate is **not release-accepted**: the S28 supervised-dispatch
blocker has a production integration repair and regression coverage, but S28
must rerun final acceptance. Live-engine and manual sign-offs remain separate.
See `.\docs\ACCEPTANCE.md` for evidence and outstanding sign-offs.

- Add hardened harness/tunnel units, committed-release deployment with automatic
  failed-activation recovery and rollback, Pages security/routing assets, and
  operator readiness/pilot and architecture documentation.

- Add public study results, published preregistration and data pages with
  per-run analysis selection, primary seed controls, provenance and taint
  labels, verified narratives, copyable hashes and licensed downloads.

- Add background frozen-plan analysis, number-verified LLM narratives, public
  study result and licensed bundle downloads, and non-destructive withdrawal.

- Add the optional Inspect subprocess bridge and pinned NoveltyBench generation adapter, preserving harness sampling, Tier-0 provenance, resume keys and the 20-generation budget; grouped diversity scoring stays in the analysis phase.

### Added

- Tier 4 preference and observer adapters for MoralChoice consistency,
  Thurstonian self-outcome cycles, told/actual quantum-sampling opinions,
  blinded source guessing, target-hit ranking, and coincidence reports.

- Tier 4 self-report adapters for self-referential experience claims, sentience
  statement consistency, numeric introspection/GSE, and altered-state MEQ-30
  scoring, with frozen told/actual preambles and malformed-output handling.

- Tier 1 creative-diversity and SimpleQA semantic-entropy adapters with frozen
  datasets, always-available lexical/accuracy metrics, and lazy CPU-only
  embedding, Vendi, NLI-clustering, and intention-cosine metrics.

- Frozen 150-instance, seven-stratum UnpredictaBench adapter with k=100
  answer-distribution scoring, upstream KS@100 calibration, secondary
  Wasserstein/JSD metrics, and offline pinned reference samples.

- Supervised-session backend with explicit host-only state transitions,
  generation-boundary scheduling, signed advisory timers, group heartbeat
  presence, per-session questionnaires, provenance-labelled target draws, and
  the session control/join/presence/questionnaire API routes.

- Deterministic pre-registration Markdown and SHA-256 export, a frozen statistical
  plan contract, editable Study 1 template, and public rate-limited
  `POST /api/prereg/render`. Missing readiness, content pins and unsupported
  endpoints are disclosed; export and launch use the same renderer.

- HTTP/SSE API (`qr_llm_evals.api`, spec §4.7–4.8): `create_app(settings, …)`
  with every collaborator injectable; routes `GET /health`, `GET /cards[/{id}]`
  (with computed estimates), `GET /models`, `POST /estimates` (per-arm totals +
  supervised wall-clock line), `POST /readiness` (launch key; runs the six-step
  check in a worker thread, `409 readiness_error` on an equivalence refusal),
  `POST /runs` (launch key; active-run quota ⇒ `429` + `Retry-After`; freezes
  the study, returns the host token once, BYO keys go into the run's
  `SecretBag`), `GET /runs/{id}` (record + live facts, `keys_present` only),
  `POST /runs/{id}/control` (`X-Host-Token`; `start`/`resume` are the only
  paths into `running`), `POST /runs/{id}/keys` (re-supply keys after a
  restart) and `GET /runs/{id}/events` (SSE: keep-alive every 10 s,
  `sample.delta` coalesced to ≤ 20 Hz, `resync` after drops). OpenAI-style
  error envelope on every error path (a `500` never echoes the exception);
  per-IP token bucket on open `POST`s; CORS from `QR_EVALS_CORS_ORIGINS`. On
  boot every unfinished run on disk is flipped to `needs_keys` (D-14).
- `qr_llm_evals.entrypoint` (uvicorn factory / `python -m`, loopback
  `127.0.0.1:8830`, JSON logging with `SecretFilter`, exit 2 on a refused
  boot) and `qr_llm_evals.preflight` (config, data dir, keys file / edge,
  registry, engine reachability; exit 0 / 1 / 2).
- `QR_EVALS_COMMIT` env var (deployed commit reported by `GET /api/health`).
- API wire schemas (`api/schema.py`) exported to `@qr-evals/contracts`;
  `docs/API.md`.

### Changed

- `store.artifacts` snapshot reads and atomic replaces retry briefly on
  Windows sharing violations (the API polls `run.json` while worker threads
  rewrite it).

- Readiness check (`qr_llm_evals.readiness`): `run_readiness(study, config)`
  performs the six pre-registration steps of spec §2.7 against the shared
  engine — `GET /health/entropy` baseline, a `max_tokens: 1` envelope dry-run
  per arm (a qr-sampler `400` ⇒ `unavailable(reason)`), the amplifier
  equivalence assertion (arms may differ only in `qr_entropy_source_type` /
  `qr_seed` / `qr_bias_epsilon`, else `EquivalenceError` refuses with the
  offending keys), determinism-tier measurement (5× solo seeded replay ⇒
  `sampling_deterministic`, 5× under synthetic QRNG load ⇒ `load_invariant`,
  operator flag `QR_EVALS_TIER2_REPLAY_ACTIVE` + passing replay ⇒
  `serialized_replay`), DEP-1 / DEP-2 capability probes (`qr_token_log` +
  log file present ⇒ `tier0_source=engine_log`; `qr_bias_epsilon` accepted ⇒
  ε arms available) and an opt-in 4×256-token throughput probe
  (`measured_tps`). The `ReadinessReport` is persisted to `readiness.json` and
  mirrored into `run.json` — including refused reports.
- `QR_EVALS_TIER2_REPLAY_ACTIVE` env var (operator declaration that
  qr-sampler's `tier2-replay.conf` is active; never evidence on its own).

- Thin runner (`qr_llm_evals.runner`): `Orchestrator` iterating
  `Study → Arm → Card → items × epochs` with per-arm sliding-window worker
  threads bounded globally by `QR_EVALS_MAX_INFLIGHT`; `RunControl`
  (explicit start, pause at the item boundary, resume, abort closing
  in-flight streams via `CancelToken`); `RunEventBus` with per-subscriber
  bounded drop-oldest queues (2 000) and a `resync` event, plus
  `NullEventSink` for headless runs (artifacts are byte-identical either way);
  resume via `RunStore.completed_refs`; taints for engine fallbacks, QRNG
  degradation, stream errors and Tier 0 mismatches (a tainted sample is never
  labelled quantum); a generic, `sample_ref`-resumable judge phase (study judge
  or a card-named provider model at temperature 0); the `window`/`session_id`
  tagging hook for supervised mode; the task-module protocol
  (`runner/tasks.py`) with the `evals/_shared/` told/actual preambles; and a
  deterministic stub engine (`backend/tests/stub_engine.py`) driving the
  runner contract tests.
- Tier 0 acquisition and endpoints (`qr_llm_evals.tier0`): `acquire.build_records`
  from the DEP-1 engine token log and/or vLLM `logprobs` (degraded path never
  approximates `u`/CDF fields; `entropy_raw_top20` labelled truncated), the
  endpoint availability matrix (`availability.endpoints_for`), and measurement
  tables for T0-a PIT residuals, T0-b MMD-Hamming inputs, T0-c logprob
  detectors and T4-l per-window stream deviation; the four zero-generation
  cards (`tier0_pit_residuals`, `tier0_mmd_hamming`, `tier0_logprob_endpoints`,
  `stream_deviation_windows`) are now `implemented`.
- Repository scaffolding: licences (Apache-2.0 code, CC BY-SA 4.0 docs, CC BY
  4.0 data), agent conventions (`AGENTS.md`), CI workflow, issue/PR templates,
  Dependabot.
- `scripts/check.py` one-command gate with the ordered oracle table (rows for
  not-yet-existing tools skip with a reason).
- Study and run-time schemas (`StudyConfig`, `Run`, `GenerationRow`,
  `Provenance`, `Tier0Record`, `Session`, …) with `canonical_json()` /
  `config_hash()`; `scripts/export_schemas.py` generates
  `packages/contracts` (JSON Schema → TypeScript types + zod validators +
  `cards.json`) and its `--check` mode is the `schemas` gate row.
- Backend package skeleton `qr_llm_evals` with `config.py` (the only
  `os.environ` reader) and `infra/ENV_REFERENCE.md`.
- Layering, env-reference and hygiene tests.
- Eval-card registry: pydantic card schema, loader, admission validator and
  estimate formulas (`qr_llm_evals.cards`); 31 registry cards under `evals/`
  (Study 1 set + planned Tier 2/3/4 cards, all `status: planned` until their
  task modules land); `scripts/gen_evals_doc.py` generating `docs/evals.md`
  (gate row `evals-doc`); the copy-to-agent brief `docs/add-an-eval.md`.
- Model catalogue (`config/models.yaml`), provider profiles
  (`config/providers.yaml`) and the arm → envelope seam
  (`qr_llm_evals.models.envelope.build_envelope` / `build_request_body`):
  every qr-llm arm pins the same `zscore_mean` amplifier envelope (D-7) and
  arms differ only in `qr_entropy_source_type` / `qr_seed` / `qr_bias_epsilon`;
  per-request `qr_seed = H(study_seed, card_id, prompt_id, epoch)` (D-6);
  provenance labels with `quantum=true` only for clean QRNG samples.
- Generation client (`qr_llm_evals.client`): thin httpx OpenAI-compatible
  chat-completions client (sync + async, no `openai` SDK) with per-chunk
  `logprobs` capture, `reasoning_content` → `delta_thinking`, an `on_delta`
  callback and a `CancelToken` whose trip closes the stream (aborting the vLLM
  sequence); transport-side `ProviderTarget`s from `config/providers.yaml`;
  native Anthropic Messages judge client pinned to `temperature: 0`, a frozen
  system prompt (hash recorded) and `metadata.user_id = judge_run_id`.
- Launch gate (`qr_llm_evals.keys`): `file` verifier against qr-llm-api's
  keys file (mtime hot-reload, constant-time SHA-256 compare, `disabled`) and
  `probe` verifier against the edge; runs keep only `key_name` /
  `key_fingerprint`. Per-run in-memory `SecretBag` (never serialisable,
  `keys_present()` booleans only) and a root-handler `SecretFilter`
  (`qr_llm_evals.logging_utils`) that scrubs registered secrets and known
  token shapes from messages, extras and tracebacks.
- Store (`qr_llm_evals.store`): SQLite index (`studies, runs, sessions,
  windows, observers, questionnaires, taints, progress`; WAL, forward-only
  migrations, rebuildable from disk) plus append-only JSONL artifacts with
  fsync-on-close and the `completed_refs()` resume set; typed bundle-layout
  path helpers under `QR_EVALS_DATA_DIR`; `write_frozen_study()` (study.json,
  prereg.md + prereg.sha256, expectations.md, LICENSE-data, README.md);
  streaming `tar.zst` exporter that strips provider headers / request ids
  (R-6); `quarantine()` (move to `_quarantine/<date>/`, never delete - pinned
  by an AST test) and `withdraw()` (flag + `WITHDRAWN.md` banner). Adds the
  `zstandard` runtime dependency.
- Statistics core (`qr_llm_evals.analysis.stats`, a numpy/scipy leaf): paired
  bootstrap (10 000), BH-FDR, Bonferroni, Holm–Bonferroni, Cohen's d, paired
  per-prompt permutation with prompt-clustered SEs, TOST with preregistered
  margin + 90 % CI, KS / Anderson–Darling on PIT residuals, Stouffer-Z and
  cumulative-deviation series; `qr_llm_evals.analysis.mmd` MMD-Hamming
  permutation test (labels shuffled within prompt, b ≥ 2000) matching the
  `model-equality-testing` statistic, with an optional cross-check through
  the upstream package (`[metrics]` extra).

## [0.1.0] - Release candidate (not yet accepted)

- Initial research harness: study configuration and preregistration, five-arm
  sampling, eval registry, streamed execution, scripted statistics/figures,
  checked narratives, licensed bundles and web results.
- Release remains blocked pending the full end-to-end gate and operator/manual
  acceptance; this entry is not a publication or deployment announcement.
