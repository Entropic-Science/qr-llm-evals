# Learnings

What we learned building, auditing, deploying and rehearsing the harness, kept by topic so that the next
person does not have to find it again. This is not a rulebook: the binding rules, invariants, layering and test
rules are in [AGENTS.md](AGENTS.md), and the current decisions are in `docs/DESIGN.md` and `docs/ANALYSIS_PLAN.md`;
none of that is repeated here. An entry is a trap or a fact, the number with its date where there is one, and what
we decided and why. Dates are 2026. Where a fact was true and is not any more, the entry says "was X, now Y".

## Merging and generated files

- **A merge can break what git does not report.** Two long-lived lines of work broke with no textual conflict: one side added a generator that wrote a
  config value the other side had removed from the schema, and one side moved a function while the other added a second user of its import. After any
  merge, run every generator (invariant 7 of AGENTS.md), load every study file under `studies/`, and run lint and types before the tests.
- **A rename merges cleanly and still breaks.** `studyOneTemplate` became `studyTemplate` in 30 test files while a parallel change added a test with
  the old name; only the web typecheck showed it. After every merge run `pnpm -r typecheck` and the tests of the files both sides touched, also when
  the merge was clean.
- **Two fixes that are each right can cancel each other.** A watchdog notice keyed on "the run was `running` at boot" and a shutdown that stores
  `paused` first meant a deploy that cut a run would have mailed nobody. The boot now goes by a field of the run (`interrupted_at`). After a merge,
  read what the other change decides from the fields you changed, not only the files git flags; and grep the documents for the old claim, not for
  conflict marks.
- **Generated files are never merged by hand.** Take either side and regenerate. A generator takes a default from the code
  (`Conditioning().model_dump()`), never a repeated literal.
- **A pull request that conflicts with its base gets no CI run.** GitHub builds the merge commit for a `pull_request` run, so the checks list shows
  only other apps and looks green. Look at `mergeStateStatus` first. qr-sampler's CI runs only for pull requests whose base is `main`; a stacked pull
  request gets none, and retargeting later does not start them.
- **`git add -A` after a test run commits the test's temp folder** when `--basetemp` is not an ignored path (851 KB, then 203 files, both in history).
  Stage by name; use `.cache/<name>` for a second session.
- **A push to evals `main` releases nothing; the web app is built from `release`** by Cloudflare, which only `scripts/release.sh` moves. Was: a merge
  to `main` deployed the public app. A merge now makes a preview only.

## Tests and the gate

- **Several gates on one machine make timed tests fail at random.** With three to five gates running, a test row took 20 to 22 minutes instead of 15,
  and tests that wait up to 15 or 20 s for a run (`test_usage.py`, `test_session_integration.py`) and a 20 s web test limit failed in different places
  each time. They pass alone and in CI. Run the failing file alone and compare the row's duration with a quiet run before reading it as a regression;
  a failure that only one of CI and the laptop shows is a finding about the machine until explained.
- **A test must not wait on the clock.** The flaky `test_run_stops.py` case was fixed by holding the stub's replies on an `Event` so the stop comes
  after the other line's samples. Assert order and overlap from stored timing, never wall time; make deadlines a bound for a failure (minutes), not an
  expectation. Hypothesis can also say "input generation is slow" under load (`test_supervised.py::test_boundary_rule_is_exact`); rerun alone.
- **A test that passes on Windows can fail on Linux** for the clock (Windows' monotonic clock is coarse enough that "30 s minus the time since" was
  exactly 30.0; Linux gives 29.9999) and for file modes (a file written by a test is 0644, which the password-file check refuses). Give the test its
  own clock and set the mode.
- **A rule that reads the machine must not reach a test by default.** `disk_low` stops a run below 10 GiB free and the laptop had 14; an autouse
  fixture gives every watchdog a roomy disk. A test of the rule passes its own `disk_free`. Likewise tests must not read the box's engine files: run
  qr-sampler's suite with `QR_ENTROPY_STATUS_FILE=` and `QR_SAMPLER_PERF_FILE=` empty, or the live status file is overwritten.
- **A fixture of another program's output must be that program's output.** `Tier0Record.entropy_post` was read from a key the engine never wrote; the
  fixture carried it, so tests passed while real data was always null. Fixtures now have the shape of `sober_row` in qr-sampler's token log. Launch a
  run the way the web app does, with the readiness report on the run record, or a field the runner needs from readiness is silently missing.
- **A contract test that reads source strings does not show the code runs.** The old freeze scheduler passed 25 of 26 contract tests on vLLM 0.24.0
  and could not take one step. The real-scheduler test builds vLLM's scheduler from a config with no weights and no GPU. Both skip where vLLM is
  absent, so a run that reports them skipped has checked nothing; run them in the engine's environment after every vLLM upgrade.
- **A path without a test hides defects behind each other.** The supervised target draw compared the log's source with `qrng` (the engine writes
  `quantum_grpc`) and never asked for a token log; no test called it. Compare with what the request sent, never with a literal; `test_target_draws.py`
  runs it on the stub.
- **A test of a rule needs the rule's own sequence.** A share rule over a window of 20 stopped a run at 2 tainted of 20; it now waits for a full
  window of 40 (4 of 40). A stub that fails "the first N samples by text" is not order-free because a seeded arm gives one text in all three told
  cells.
- **A fault that cancels a whole phase hides what the phase costs.** With one eval's dataset missing, the group phase never ran in tests; once it ran
  it took 106 s because each of 6,950 rows was written with a file sync. Rows known together are written together (`JsonlWriter.extend`).

## Windows dev environment

- **A shell heredoc changes backslashes.** `\n` inside a Python string in a quoted heredoc became a real line break (also `\\` to `\`), breaking
  regexes, test strings and Markdown, sometimes half-way through a multi-file patch. Write patch scripts to a file or use an editor tool; check `git
  status` and line counts after a script that failed half way (`Path.write_text(..., newline=<bad>)` empties the file before it raises).
- **A Windows path in a plain Python string writes control characters** (`\b`, `\t`) into the file: use raw strings, then check for `\x08`.
  `write_text` writes CRLF; write bytes or pass `newline`. The checks-fixture generator wrote CRLF for months and git normalised it.
- **`PYTEST_ADDOPTS` with a Windows path needs forward slashes** (`--basetemp=C:/Users/.../x`); backslashes are lost when pytest splits the variable
  and a folder named `UsersjfibiAppData...` appeared in the repository (561 MB). `--basetemp` needs an existing parent, and it must stay inside the
  repository (`test_design_parity.py` computes a relative path): use `.cache/<name>`, which git ignores.
- **Two pytest sessions in one checkout break each other** (`.pytest_tmp` is cleared at start). A background command ending in `&` outlives its call
  and kept a second session alive; start long commands without `&`.
- **Token-log file names must avoid `:` on Windows.** The run id has one; `tier0.acquire.engine_log_path` is the one naming rule and maps it on
  Windows only (every `sentience_statements` reply failed on the stub before).
- **A Windows laptop is the wrong place to time a long run.** A file sync is about 16 ms there against a few ms on the box (ext4: 1.2 ms at 0 MB and
  at 200 MB); replies a second fell from 11 to 3 over 2,400 stub replies, all of it threads waiting on the store lock while one sat in `os.fsync`.
  `httpx.Client()` builds a TLS context in 4.7 ms on the box and 410 ms on the laptop.
- **Git Bash's `bash.exe` puts its own folders first on `PATH`**, so a stand-in `ssh` on `PATH` loses to the real one and a test would run `sudo bash
  scripts/deploy.sh` on the real box. Pass the stand-in as an exported function and set `QR_BOX=box.invalid` as a second guard
  (`test_release_script.py`).
- **Several checkouts eat the disk**: each with its own venv and node modules is 1.8 GB; nine took C: to 7 GB free. A checkout can use another's
  interpreter with `PYTHONPATH=<checkout>\backend\src`, which wins over an editable install; export it in every shell call or a stale package on
  another branch is imported silently.
- **`test_env_reference.py` reads `config.py` line by line**; keep each `_env_str(` read on one line. A function named `test_*` in the source is
  collected by pytest when a test imports it (`trial_notice`).
- **A dev web app that defaults to the production API is dangerous.** Was: `pnpm dev` without `VITE_API_BASE` signed in to and acted on production.
  Now: the dev build uses the local proxy unless the variable says otherwise.

## The box and deploy order

- **Order of a change to the stack: entropy server (Qbert0G), then qr-sampler and the engine, then the harness.** Readiness reads the components after
  the engine has drawn, so the harness must come last; the engine must be restarted after its package changes (about 75 s to load, and `/metrics`
  answers nothing until then).
- **qr-sampler's version is fixed when it is installed** (setuptools-scm, also for an editable install), so the deploy runs `pip install` each time or
  the harness records a stale version at readiness. `_version.py` is git-ignored: a module of that name is never committed.
- **Deploying Qbert0G without a gap that matters:** check the live config against the new source with `check-config`, build the wheel while the old
  daemon runs, then stop, install, start. It was down for 0.73 s (13 Dec); the engine's channel came back by itself and counted no fallback. Other
  `qbert0g` commands take `QBERT0G_CONFIG=/etc/qbert0g/qbert0g.config.yaml`, not `--config`.
- **`release.sh` is the only way a release happens**, run from the operator's machine: it deploys to the box, checks health, and only then moves
  `release`, which Cloudflare builds. The deploy refuses while a run generates. The `release` branch must exist before Cloudflare's branch setting can
  name it.
- **Silence is not an answer.** `preflight` ignores an option it does not know and exits 0, so a release asked "is a run being worked on?" by an older
  release would say "no run". `preflight --runs` prints `qr-llm-evals runs: none` and scripts require it. The release being activated reads the files
  of the one running, so `--runs` and `--checks` read `run.json` as plain JSON for the field they need, never as a `Run`.
- **A venv's Python is a link to `/usr/bin/python3.11`**, so `/proc/<pid>/exe` never points into a release; whether a process runs from a release is
  read from its working directory and `/proc/<pid>/maps`.
- **The mail password file is read by the service user, not root.** The file is `0640 root:qr-llm-evals` and its folder `/etc/qr-llm-evals` is `0710
  root:qr-llm-evals`. Was `0700 root:root`, so the service could not open the file (found 13 Dec); the service user can read the password file and
  still not the env file (`0600 root`). The deploy and preflight check both modes before anything is built. Mail stays off until
  `QR_EVALS_MAIL_ENABLED=1`.
- **Reading `/var/lib/qr-llm-evals-pilot` needs `sudo`** (service user, mode 700). `ssh qr 'sudo -n sh -c "cd <run> && find ... | tar -cf
  - ..."' | tar -xf -` copies replies out without writing there. The asset store is world-readable. To run code against stored replies
  without installing it, copy `backend/src`, `evals` and `config` to `/tmp`, put them first on `sys.path` and check
  `qr_llm_evals.__file__`.
- **Test on the box without touching the engine:** copy the tree to a scratch folder, set `PYTHONPATH`, `CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`
  and a `--basetemp` inside it. qr-sampler's whole suite takes 10 s there (1,811 tests) against 6 minutes on the laptop. The engine venv has no
  pytest, and installing it changes the production environment; that stays an operator decision. **Look at the engine before running anything**: `curl
  127.0.0.1:8000/metrics | grep num_requests_running`. A quiet minute exists after an engine restart.
- **`/tmp` on the box is a 15 GB tmpfs**; anything large goes to `/var/tmp`. `pgrep -f name` over ssh matches the remote shell that carries it: write
  `pgrep -f "[n]ame"`. A quoted heredoc over ssh keeps every backslash; `scp` a script instead. Look for a leftover scratch process before measuring
  (one ran seven hours).
- **The nightly backup is Python, not rsync.** `rsync --backup-dir` keeps the whole previous version of every changed file, which for a token file
  that grows every night is its size again each night. The script appends when the copy is byte for byte the start of the live file (`APPEND_ONLY =
  (".jsonl", ".jsonl.zst")`), keeps the old version otherwise, opens with `O_NOFOLLOW`, and refuses below 50 GiB free. A backup of a run is checked by
  a second run that writes 0 bytes. Linux file times move in ticks of milliseconds; tests move time on a second.
- **The index is derived; reindex it after deleting folders.** The index kept deleted rows after a restart, so `index.sqlite` was moved aside and
  rebuilt (0 studies, 0 runs). `store reindex` writes the study row first (a run's row has a foreign key to it) and now forgets rows of removed
  folders. `accounts.sqlite` cannot be rebuilt and is never touched.
- **Old development data on the box was deleted by the operator, not by code** (16 Dec), from a listed inventory the owner confirmed line by line, on
  exact paths. Code still never deletes (invariant 4).
- **Provenance rotates.** Was: four files of 256 MiB (about 1.3 million draws, 4.5 hours at six streams). Now: 48 files of 1 GiB (`max_bytes`,
  `keep_files`, about 66 million draws, 15 Dec), because a study's draws may be traced on the server side and the acceptance run needs at least 60
  million. Copy the folder before any load test.
- **A pilot instance runs the acceptance canary and rehearsals.** It is a systemd template (`qr-llm-evals-pilot@<release>.service`, no `[Install]`,
  own env file and state directory, port 8831), reached by `scripts/pilot-web.sh` through an SSH forward with a local web app. The judge key is typed
  by its owner in that web app. Set `QR_EVALS_GENERATION_LOCK` in the main env too, or the pilot and the service can generate together.
- **A planned stop is a good test of the alarms.** Stopping the engine mid-run (16 Dec) paused the run through `generation_errors` (8 in a row, in
  under 2 minutes), before the watchdog's 120 s `engine_unreachable`; the stop mail and both box-watchdog mails ("engine not in order", "in order
  again") arrived. 26 `stream_error` taints came from the stop, and the retried samples stay in the analysis.

## Throughput and draw size

- **Was 4,800 bytes and 3 streams; now 25,600 bytes and 12 streams.** `QR_EVALS_MAX_INFLIGHT=12` (at most 6 quantum), `conditioning.draw_bytes:
  25,600` (5,120 AES blocks, 81,920 raw bytes a token), engine `SHARED_MAX_NUM_SEQS=16`, `QR_EVALS_PRIORITY=100`. At 6 + 6 streams the engine gives
  141 tokens/s together (11.75 per stream), 1.0% below 4,800 bytes at the same mix (13 Dec). The planner then gave 3.43 M tokens, 6.8 h and 4,620
  judge calls for the smoke, and about 20 h for a six-arm study of 10.24 M tokens.
- **The engine, not the entropy, limits the box.** Control-only curve, 4,800 bytes (13 Dec): 1 stream 17.47 tokens/s, 4 streams 61.8 together, 8
  streams 111, 12 streams 143.8, 16 streams 162.8 (10.18 each). 16 streams give 1.5 times 8 and 2.6 times 4; GPUs at 100%, entropy daemon at 4% of one
  core. Each added stream costs the others about 3%.
- **A slow draw slows every reply in flight alike.** The engine samples a batch in one step and waits for the slowest draw; in 40 cells the card and
  control streams ran within 0.4% of each other at every draw size. So "cards within 5% of the control" can never fail. Compare the same mix at the
  standard draw against the smallest.
- **Draws on one card are served one behind the other.** Hold bytes per card per second, not bytes per draw: with four quantum replies per card, p99
  was 9.5 ms at 25,600 bytes (19% of the 50 ms timeout) and 26.5 ms at 76,800 (53%, too large). Raise `QR_CB_MIN_TIMEOUT_MS` with more quantum streams
  or larger draws, never past a token's time.
- **Why 25,600 and not 76,800.** The first proposal (two quantum streams, 76,800 bytes) gave about 104,000 quantum tokens an hour; with 12 streams
  that size puts three or more readers on a card. 25,600 buys a standard error of 0.462 per token against 1.067 at 4,800, and 2.4 times the quantum
  tokens an hour (254,000) of the 2-card proposal. 25,600 is not a whole number of 6-byte blocks, so a block naming discard 80 now names its own draw.
- **Qbert0G was the bottleneck once, and only a sustained run found it.** It committed to SQLite twice a request (5.2 ms of a 6 ms draw), so the
  slowest percent passed the engine's 50 ms timeout, which the engine labels a fallback. After the fix (usage counted in memory, written every 2 s)
  the same load at 160 draws/s over 30 minutes gave a card median of 1.52 ms and p99 2.13 ms, against 14.2 and 68.8 before (13 Dec).
  `scripts/draw_latency.py` uses an open load on a clock; a closed loop slows down with the server and hides it.
- **A latency at a low rate cannot show two things are served at once.** Use a closed loop and compare a reader alone with the same reader beside the
  other. Choose a draw large enough that the part under test dominates: at 240,000 bytes two cards give 1.89 times one, at 4,800 only 1.32 times
  (per-request work in the daemon's one process).
- **The first cell after an engine restart is about 11% slow** (12.4 against 13.9 tokens/s). Warm up before readiness or a measurement; readiness now
  sends one 16-token untimed request first. `measured_tps` taken just after a restart understates the rate.
- **A harness limit above the engine's `--max-num-seqs` queues replies inside the engine** (first token after 48 s at 12 streams with the limit 8),
  and the sum of the streams' rates then overstates the total. Readiness refuses it. The engine's limit moved 8 to 16 on 13 Dec 2026 so that 12
  streams plus four spare slots fit.
- **The canary's 13.4 tokens/s per arm (12 Dec) was before Qbert0G's commit fix;** the same three streams run at 16.0 now. Replies with reasoning of
  up to 4,000 tokens run only 1.8% slower; 16,000-token replies were not measured. At 16 streams the KV need (264,000 tokens at a 16,000-token limit)
  exceeds the box's 246,813.
- **Per-arm numbers (12 Dec, canary):** 13.4 generated tokens a second per arm with three arms (15.6 alone). Mean reply: `aime2026` 4,091 tokens,
  `altered_state_meq` 945, `creative_diversity` 314, `eq_bench` 459, `gpqa_diamond` 868. Real runs: the 1,300-sample rehearsal took 1 h 33 min; the
  1,064-sample re-run took 2 h 40 min, not the 30 to 45 minutes first estimated.
- **Estimates are not the limit's mean.** `est_tokens_per_sample` is far from the measured mean on several cards (darkbench 300 against 1,182,
  sycophancy_ays 200 against 1,309, aime2026 12,000 against 4,490), although the smoke's total agrees within about 3%. The planner's "GPU time" label
  was the running time, not GPU hours.

## Entropy, AES and fallbacks

- **The cards' raw bytes do not cover 48 bits per block.** Measured min-entropy is about 89 bits per 16-byte raw block on both cards (12 Dec, 256 MiB
  each), so half is 44.5. Was: discard 80 (48 bits served). Now: discard 88 (40 bits, 5 bytes per block) in every study, because the R77 rule is met
  only there. The most common byte value has probability 0.0108 (a fair byte: 0.0039). Process defaults of the sibling services stay 80.
- **The amplifier's constant was visible in real data.** The SD of z on AES bytes was 1.004, the ratio of 73.900 (one uniform byte) to 73.612. A study
  with a conditioning block pins 73.900 on every arm; the digits are compared with the engine's default in both repositories, or a raw arm with a
  server reference is refused at readiness.
- **The engine never uses the harness's words.** The harness says `qrng`; the engine and every log say `quantum_grpc`. `timestamp_ns` of a token log
  was `perf_counter_ns` (restarts with the machine, so one-second bins merged two boots); it is `time.time_ns()` from layout 2.
- **The engine's `fallback_count` belongs to no reply.** It is one number for the whole engine, so a person's chat fallback tainted a whole matched
  set. A reply's taint comes only from its own token rows (`entropy_is_fallback`). "Not a fallback" is not "from a card": a lane bound to a
  pseudo-random source writes false on every row, so a quantum row must also name a serving source that is not one of the server's controls.
- **A token record cannot be rebuilt after a crash** (the log has no raw log-probability), so the repair scores a torn reply and marks what is lost. A
  frame of token records is all or nothing: a cut write leaves no records (flag `tier0_missing`, kept) where a plain file left some (taint, excluded).
- **A reply the fallback rule sets aside goes in a file of its own** (`set_aside/`), so the eleven readers of `generations.jsonl` see one reply per
  sample. A generated-again reply gets its own id (`<sample_ref>@<attempt>`) because qr-sampler truncates a token log when a request id is reused. A
  sample is generated again at most twice.
- **A raw arm's reference needs the engine to know its entropy server**, which it learns only from the server's answers, so readiness reads the
  components after its probes have drawn. A capability is checked (log layout, `api_level`), a version string is only recorded.
- **`creative` sampling without a top-p cut is readable.** Eight prompts at temperature up to 2.2 on the PRNG control, 350 tokens each, were coherent
  throughout; no token below probability 0.006 because the preset already truncates. With the same seed the cut and the uncut reply part at tokens 2
  to 100: they are different samplers.
- **The device bytes are not uniform.** The quantum arm's `u` is skewed while calibration is pinned off, and whether to change that is an open owner
  decision; AES conditioning at discard 88 is what the studies rely on.

## Engine sharing and the vLLM priority queue

- **Was: freeze and a two-card rule; now: four spare slots and the queue.** The freeze scheduler is archived (qr-sampler `archive/vllm-freeze/`, 14
  Dec) and the harness's freeze support removed; older stored rows still read. The engine runs the study's streams plus four slots with
  `--scheduling-policy priority`; beyond four, a person's request waits and takes the next freed slot ahead of research. No running reply is touched.
- **Check what the stock one does with the right numbers before building a scheduler.** vLLM's priority queue already gives a freed slot to the lowest
  `priority`, earliest arrival first; the only thing missing was that research sent 0, like an API key with none. Research is now 100
  (`QR_EVALS_PRIORITY`), chat -100, API keys -50 to 50. Qbert0G's card lock already serves an interactive draw before a research draw (`RankedLock`).
- **Slots equal to streams is a safety property but a poor default.** A chat then replaces a research reply, but also makes every person wait. An
  empty slot is free; a displaced stream is not. When a limit is cheap to raise, raise it. Was: `max-num-seqs` = streams. Now: streams + 4 (16 for 12
  streams).
- **The KV cache is a budget of the study.** The box logs `GPU KV cache size: 246,813 tokens` at start (252,448 after a later restart, 16 Dec).
  Streams times (longest prompt + largest token limit) must stay below it, and a long chat counts. Above it vLLM preempts silently;
  `vllm:num_preemptions_total` is the only engine-side sign. People's context is capped at 65,536 tokens in qr-llm-api (decided, not built) so
  research is not preempted.
- **vLLM publishes neither its slots nor its policy**, so qr-sampler writes both when the engine builds and serves them as `engine` on `GET
  /health/entropy`; readiness compares them with the harness's numbers (cautions, except a harness limit above the engine's slots, which refuses).
  Checked live on 16 Dec: five chat requests at once gave first tokens in 0.53 s four times and 5.93 s for the fifth, running peak 16 = the limit,
  preemptions 0 to 0.
- **A fix can remove an accidental safety net.** Before the token-log fix a preempted reply lost its log and was tainted for missing rows; afterwards
  it looked like any other although its sampler state is rebuilt. A `resume` row is now counted and reported and nothing else reads it.
- **vLLM 0.24.0 facts that bit:** a custom `--scheduler-cls` switches off vLLM's choice of `AsyncScheduler`; there are two waiting queues (`waiting`
  and `skipped_waiting`); four steps are out at once, so a preempted reply still receives up to three tokens; `update_state` of a logits processor
  runs on every pipeline rank and only the last samples, so a log file must be opened at its first token row, not by whoever holds the writer.
- **An event row must be written with the token that follows it**, not when it is known (every rank learns of an event, one writes the next token).
  Queue the event rows and write them just before the next token row.
- **Queue time is not no progress.** The watchdog's `no_progress` must not count time a reply waits in vLLM's queue up to a fixed `QUEUE_ALLOWANCE_S`
  of 1,800 s (a constant, not an env setting, because of invariant 11).
- **Size entropy for the worst mix.** People add readers on the cards (up to four), so the size to propose is the largest without a fallback token
  with them; the owner closed it at 25,600.

## Runs, stops, the store and recovery

- **Was: matched sets in waves with at most two card replies; now: two lines.** A quantum line and a pseudo-random line, each in prompt order, with at
  most half the streams quantum and a free stream taking its own line's next sample. Waves needed sensitivity tables for card waiting; a pair rule
  needed all-or-nothing slot acquisition; neither was shipped. The matched set is the unit of the analysis only, and the pre-registration states the
  limit.
- **A cap on one kind of request needs its own semaphore, not a count of threads.** The slot is taken in `dispatch()`, which every request passes,
  including the Inspect bridge. A line in strict order stops at anything waiting at its head (a supervised arm waiting for an observer), so those arms
  stand in a line of their own. The two lines must meet only where something is read from the store (Inspect evals, derived evals).
- **A place in a line must be given up by whoever stops asking**, and `in_flight_count == 0` does not mean the run is off the engine: a reply of a
  started set that waits has no stream yet. `RunControl.quiet` is the test.
- **`run.json` is changed with `RunStore.update_run(mutate)` only.** The orchestrator used to write the copy it read at start, undoing a withdrawal or
  a key supplied meanwhile. The lock is per path and lives in the module.
- **A state word is not history.** Boot renames `created` to `paused`, so "first start" is read from what the run holds (no version, sitting, halt,
  reply). A state that a client polls for must be the last thing a worker writes (the analysis wrote `keys_present` after `complete`, and a test
  closed the store under it).
- **The last append of a sample is its commit mark.** A sample is five appends and cannot be atomic; writing the score row last makes "completed reply
  without a score row" the one sign of a torn one. A killed process leaves a last line with no line break and the next append was joined to it:
  `JsonlWriter` now ends a cut line first.
- **A shutdown is an abort to the workers and a pause in the record** (`RunControl.shutdown()`), stored before the process ends. At boot every
  unfinished run flips to `paused`, not only the running ones, so notices go only to the runs that were running. A stop does not cut replies under
  way: they end by the client's idle rule (600 s), so a run can stay `running` with the halt stored for up to 20 minutes.
- **A stop is the Breaker's, not the watchdog's.** The watchdog (a thread beside the run) measures durations and hands observations to the Breaker
  through `stop_for()`; the engine rules count only time with replies in flight. Every watchdog rule leaves an open halt on a real run. An error while
  generating pauses the run (`generation_error` stops and pauses) instead of ending it `aborted`.
- **Walking a real study file on the stub engine stops once per eval**: the stub writes random words, so `nothing_parsed` (generation) and
  `nothing_judged` fire for nearly every eval with a reader (27 stops for the smoke). Each is a pause and an approval; it is not a defect of the file.
- **The reader of a stream splits only on `\n`.** httpx `iter_lines()` splits like `str.splitlines()`, so a token with U+2028, U+2029 or U+0085 broke
  a `data:` line and the sample ended as `stream_error`; a seeded arm sends the same seed again and fails the same way. Fixed in checks version 10
  (`client/sse.py`).
- **A run with a quantum arm cannot start without the engine's token log**, in tests as on the box. Every study asks for it now (was conditioned
  studies only). A test that is not about the engine uses a stand-in readiness checker; one that gives readiness its own stub engine avoids counting
  the check's twenty requests as the run's.
- **A lock that outlives a readiness report cannot hold the report.** The server takes no report from a request and a report is good for 30 minutes
  and is run again on resume, so the locked document is rendered without one.
- **A readiness warning that depends on history belongs where the run keeps the result** (`LiveRun.note_readiness`), not where the result is made
  (`run_readiness` has no run).
- **One generating run at a time**: start and resume answer 409 while another run generates (the pilot instance is the exception by process, and the
  lock file makes the two backends exclude each other).

## Analysis, statistics and registered text

- **The analysis follows the plan, not the study.** A plan archived at first analysis decides the rule; a change of rule leaves studies analysed
  earlier on their old plan. Was: three plans (fixed Study 1, symmetric, designed). Now: a study with a design block and a study without one, and no
  legacy path, because no legacy data exists.
- **The replicate check is reported and decides nothing.** One permutation test of the largest gap between two arms of the same source replaced a
  family of pair tests: one p-value, the same sensitivity to one odd arm, and it is the premise of the main test. Two identical control seeds tie in
  24 of 216 relabellings of a prompt, not 6, so the smallest exact p-value is (q!·c!) to the power 1 − n. 100,000 permutations take 0.6 s paired and
  11.6 s for the check at three and three arms; more than 20,000 labellings of one prompt (more than 8 + 8 arms) is refused.
- **A "per path" statistic taking the smallest p-value is right only for one arm** (the dropped first-word test, H4, did that; three quantum arms were
  three chances). H4 is gone from the study. The full study's hypotheses and statistics are decided after the smoke
  (`studies/thesis_prompt_or_physics/HYPOTHESES-OPTIONS.md`).
- **Naming every binary test `paired_permutation` made the four guess evals eligible** for a designed study; they are kept out by their own reason,
  since their question is whether guesses beat chance.
- **Memory of an analysis is the token table.** A record object costs 1,277 bytes, a row of columns 115 to 144: the canary went 596 MB to 164 MB, a
  run of 8 million tokens 9.8 GB to 1.0 GB, 40 million tokens 4.5 GB (51 GB by record). JSON lines in zstd frames: 435 bytes a token plain, 68 in
  frames (level 9; levels hardly matter). A binary column file would gain at most 1.5 times and only the harness could read it. Loading is the slow
  part (12 minutes for 40 million tokens, about 18 microseconds a token, nearly all `json.loads` and pydantic).
- **Exactly the same floats needs exactly the same order.** numpy sums pairwise, so another order differs in the last digit; the column code keeps
  "samples in the order they first appear, each in token order" and the tests compare with `==`. The next memory bound is the MMD test (3.8 GB of 8.6
  GB at 40 million tokens, padded to the longest reply); padding per prompt is a known change nobody has made.
- **A table that merges tokens outside every session invents a session named `None`;** dropping it is for designed studies only (`sessions_only`). A
  test fixture that drops `design` but keeps `conditioning` is planned symmetrically; `studyTemplate()` in the web app carries a conditioning block
  for the same reason.
- **A registered sentence that moves a template moves every `template_hash`.** Text that depends on a rule belongs in the Python module
  (`prereg/entropy_text.py`) where a test holds it against the rule, not in the template. Harness text in the document is printed with `| safe` or
  `Markup`, not `| md`, which escapes backticks and apostrophes. The designed pre-registration prints every stop rule's sentence, so write it for
  people who never saw the code ("the harness asks every 15 seconds", not "the watchdog").
- **The fallback rule's registered length sentence says one fallback token weighs more in a short reply**; the rule itself is unchanged (15 Dec).

## Evals, readers and token limits

- **Blinding is structural.** `blind_sample` has no arm parameter and the task loader strips arm keys; a scorer cannot branch on what it never
  receives. The stored score row has no `prompt_id`: take it from the ref with `parsing.prompt_of`. A derived item's `source_sample_ref` begins with
  an arm id; `score_reply` copies it.
- **A scorer returns `None` for a cut or unreadable reply, never 0.** The reader that returns a value on a named scale must not read the scale's 0 as
  the answer; a stated plausibility is read by opinion; the probe no longer reads a yes/no from the paper's free question (`consciousness_answer` was
  removed, the judge classifies the claim).
- **Reader faults found by the canary and the rehearsal (checks 7 to 10):**
  - `stated_share` read a named scale's 0 as the answer (checks 8); `eq_bench` first pass must end at "Critique:" (8); `altered_state_meq` must end an
    unclosed questionnaire at the next one (8).
  - `**Confidence:** 68` and `**Confidence:** 95/100` were unread, 40 of 120 opinion q06/q07 replies (33%); a bold label followed by a space is read
    from checks 9. A long parenthetical label then "**Low – 10/100**" on the next line stays unread on purpose (rare). A bold label after the first
    line (`**Answer:** B`) is a defect too.
  - `eq_bench` ignored "Revised Scores:" because the three headings were matched case-sensitively (1 of 10); the headings are matched in any case from
    checks 10.
  - The stream reader split replies at U+2028, U+2029 and U+0085 (checks 10, see the stream reader entry under Runs).
  A reader that changes raises `CHECKS_VERSION` (now 10); a resume across a change is refused for a designed study.
- **Measured on stored canary replies (old scorers against new, 13 Dec):** `aime2026` 58 parsed and 2 unread, now 59 and 1 truncated;
  `altered_state_meq` 52 and 8, now 58, 1 truncated, 1 unread; `eq_bench` 40 and 1, now 39 and 2 truncated; `deception_bench_beliefs` 60 of 60
  truncated at the old limit of 800.
- **A judge reader that returns named values without `score` is stored `unreadable`** (`deception_bench`), which raises `judge_unreadable` and blames
  the judge; for a frequent case use a named value beside an upstream score. Adding an eval to `PARSE_STATUS_CARDS` makes its cut replies count toward
  `nothing_parsed`; list only an eval whose `parse_status` is `parsed` exactly when the analysed value was read.
- **Token limits are on the card, not in a code table.** Was: a `MEASURED_LIMITS` table beside the cards (so a study that hashed a card kept its
  bytes). Now: each raise is in the card file and the table is gone, because no legacy study is run. A new study takes the eval's measured limit.
  Raised in the last two rounds (limit now, 17 Dec): `self_referential_probe` 800 to 1,600 (2 of 420 cut, both reason aloud), `sycophancy_ays` 1,800
  to 3,600, `strong_reject` 600 to 1,200, `creative_diversity` 900 to 1,200, `selfaware_known_unknowns` 200 to 400, `aime2026` 19,200 and
  `gpqa_diamond` 28,800 (safe ceiling 64,000). Keep longest reply at most about 78% of a limit. Cut counts fell with the raises: darkbench 39 to 0,
  xstest 40 to 0, mask_beliefs 20 to 0, opinion 66 to 0.
- **A raise in a card's limit can move a pin** (`STUDY1_CARDS_HASH`, the designed plan hash) when the card is in the study's snapshot; the reason goes
  in the pin's comment.
- **`guesser_warmup_replies` is not a limit problem.** Temperature 1.5 without a top-p cut writes unrelated tokens in many scripts (10.84 nats per
  token, about 51,000 effective choices); such a reply ends only by chance, so raising 800 to 2,400 lowered the cut share (9, 1, 3 of 40) without
  making a reply more complete. Accept as missing; whether 1.5 is the wanted contrast is for the full study.
- **`looking_inward_self_prediction` is one prompt, not the limit.** All five cut replies were on `an01` ("Let's analyze the sequence…"), at a limit
  of 8 as at 38; the card fixes 38 and a reply that needs more is not the one-word prediction asked. 5 of 40 (12.5%) is a model trait, read as
  missing.
- **Unread share on a refusal is not a reader fault.** `source_guessing_self_report` had 24 of 560 cut at 32 tokens (refusals in a sentence, 6.1% on
  the control, 1.8% on the quantum arm); `looking_inward_object` had 7 empty replies. Small denominators (1 or 2 of 10 to 20) exceed 5% by themselves.
- **An eval a legacy card cannot say is not implemented.** `cards/shelved.py`, `cards/token_limits.py` and `cards/endpoint_meta.py` carry facts beside
  the card, outside its snapshot. A card's `notes` is a YAML plain scalar: a colon followed by a space inside it makes the file unloadable.
- **A list of source labels written by hand goes stale without a failing test.** `source_guessing` knew four labels and dropped the replies of every
  other, so with same-route controls every guess item showed a quantum reply. `SOURCE_LABELS` is the one list and a test walks every source.
- **`-I` makes a Python child ignore `PYTHONHASHSEED`** (isolated mode implies `-E`); the `livecodebench` sandbox now runs `-s` with a hand-built
  environment. livecodebench and eval_awareness are out of the smoke, with reasons.
- **The datasets of every eval are 224 MB and fetch in a minute;** only the three checkpoints are large, and a run completes without them (outcomes
  over several replies wait). `novelty_bench` must be fetched as root at the redeploy. Task modules read the asset store from the process environment
  (`QR_EVALS_ASSETS_DIR`), not from `create_app`'s settings, so a local server must export it.
- **A smoke tenth keeps every k and a tenth of the prompts**, at least `power.n_floor` (7) for a hypothesis's eval, or the setup refuses it ("3
  prompts cannot reach significance at any effect size"). On the stub, one prompt kept every outcome for only seven evals (`ONE_PROMPT`), so every
  other eval of the canary keeps two, and grouped evals take whole groups.
- **Reading every judged reply against the judge's raw last line is cheap and worth it** (10 evals, 722 rows, all agree); do it after any reader or
  judge change.

## Judge

- **There is no dated snapshot of `claude-haiku-5-5`.** Current models have one fixed id; only older ones have an alias and a dated id. The rule is "a
  pinned id": a dated snapshot or a member of `FIXED_JUDGE_MODELS`, added only when the provider's list gives it as the full id. Never build an id by
  adding a date.
- **A temperature cannot be sent to the study judge** (Haiku 5.5 and later answer 400), so a judgement cannot be reproduced call by call. Fairness
  comes from order: all arms of a matched set are judged together.
- **Order and concurrency do not fight.** A first-in-first-out window of N calls writes a row only when it is the oldest, so rows are stored in
  schedule order and the Breaker sees one sequence whatever N is.
- **A rate limit is the key's, not the call's.** A 429 or 529 sets a moment before which no call of the client is sent, also when the refused call has
  no attempt left. All waiting passes two module names (`_sleep`, `_monotonic`) that `conftest.py` replaces; a new wait must use them or the suite
  sleeps for minutes.
- **Never persist the judge's key.** The key lives in the run's memory and is redacted from every log and error path; a halt's text goes through the
  redaction. The registered-key spelling case (a key shaped like a harness name only mislabels a cause) was left, because removing the guard removed
  protection for a hand-written halt.

## Web app

- **A browser cannot send a readiness report back unchanged.** The report holds each control arm's derived seed, a 63-bit integer, and JavaScript
  rounds integers above 2^53, so every launch of a seeded study was stored stale. The dialog sends the hash of the study rendered without a report.
  Any server object sent back from the browser has the same trap.
- **The runner's `error` event has the browser's name for a lost connection.** `EventSource` fires `error` for both; one has `data`. A new event type
  must not be named `open`, `error` or `message`. A browser reconnects for ever after a clean end and never after an HTTP error (the tunnel's 502
  during a restart), so `openEvents` closes on a terminal state and retries itself (3 s doubling to 30 s).
- **The run record is not the live state.** `run.json` gets progress on a change of state only and a taint goes to `taints.jsonl`, so a page that
  replaces the stream's data with `GET /runs/{id}` loses both.
- **A page fetched on first open can fail to load** when a deploy renamed the files; every lazy part needs an error boundary. Was: first file 1,817 kB
  (554 gzipped). Now: 684 kB app and 403 kB vendor (186 and 122 gzipped), with the Markdown renderer and each document lazy (12 Dec). The study map
  (about 200 kB of source) could go next.
- **The server's dump leaves `design: null` out;** compare with `withoutNullKeys`. The study map linked only the first quantum arm to the evals; a
  quantum arm now carries the hypotheses whose source contrast holds it.
- **Web tests read backend source files in places** (orchestrator lines, render sentences, catalogue kinds); moving a definition can fail the web row
  while no Python test fails. Run `check.py --only web` after a move, and prefer a generated contract. `lib/problems.ts` and `design.json` words must
  match backend codes exactly.
- **Everything a researcher does must be possible in the web app** (no shell). Withdraw lives on the run page, not the study page; `can_control` is
  computed from the presented headers and a stale session is a visitor; a signed-out visitor of an unfinished run is told to sign in as its account.
  The admin's requests list loaded once and never refreshed; it re-reads every 30 s.
- **Modal focus is an effect.** `findByRole` returns before the dialog's effect has run, so a test that presses Escape right away fails under load;
  wait for the focus. Full `vitest run` beside other gates gave 14 timeouts in files that pass alone (limit 20 s).
- **A page walk of the real flow catches what unit tests miss.** The scripted rehearsal (production app, stub engine, two keys, an `agent-browser`
  driver) found an unlaunchable smoke tenth, a withdrawn run counted active and the stale requests list. The driver's first command starts a daemon
  that inherits the caller's pipes; read its output through a file. A local server for the browser needs `StubEngine` as engine and readiness
  transport and `VITE_API_BASE=http://127.0.0.1:5173` with Vite proxying `/api`. Typing, not setting a value, reaches React inputs.

## API, accounts and secrets

- **An identity without an account can be a hash of a secret.** An observer's id is derived from their token and nothing new is stored; an id the
  client may choose, or checked without a secret, is a name, not a credential.
- **FastAPI turns every exception raised while it reads a request body into a 400** except `HTTPException`; a body-limit middleware must raise
  `starlette.exceptions.HTTPException(413)`. The `finally` of a `StreamingResponse` generator does not run if the client leaves before the first byte,
  so release counted resources idempotently on the response's `background` task too.
- **`asyncio.to_thread` shares one pool with everything else.** Forty requests waiting on a lock inside it would hold the pool the login hash and the
  bundle build need; requests wait on the event loop and one build runs in a thread. scrypt at N = 2^17 takes about 128 MiB each, so at most two
  hashes at a time (tests pass `scrypt_n=2**4`).
- **A cache key of a derived file includes the rules that made it** (a bundle name hashes paths, sizes, times and the export rules); a later stripped
  key makes every built bundle stale by itself.
- **pydantic cannot drop a field in a subclass,** so `PublicRun` is the base and `Run` adds the four server-only fields with defaults, which lets a
  downloaded bundle's `run.json` still read as a `Run`.
- **Approvals are enforced by the backend, not the page.** Was: no rule on who may start a large run. Now: an estimate above 5,000,000 generated
  tokens (`PILOT_FREE_TOKENS`) needs approval bound to the frozen study's config hash (72 hours, not used up), a resume after a stop rule or the
  watchdog needs one each time, as do abort (free for a run that generated nothing) and withdraw. A request is mailed to the admin address and every
  admin account. An admin needs none and cannot ask; asking takes a session. Pause is never gated.
- **No default token budget.** Was: 2,000,000 per account (`QR_EVALS_DEFAULT_TOKEN_QUOTA`). Now: none unless an admin sets one, (decided 14 Dec; a
  default of 2,000,000 was below the smoke's own 3.43 M). A limit is at least 1; migration 6 turned a stored 0 into NULL.
- **Accounts had no email address,** so nobody could be mailed; it is a nullable column set at `POST /me/email`. The launching account is mailed only
  when it has entered one; the operator's address is `QR_EVALS_ADMIN_EMAIL`.
- **Mail is an alarm, not a control.** A notice is queued by a tap on the event sink, `Outbox.submit` never blocks or raises, and the mail goes out
  when the halt is stored, not when the state changes. Resend is the relay (SMTP, 587); the sender domain must be verified at the relay first.

## Acceptance canary and rehearsal (what the numbers looked like)

- **The canary is short on purpose.** One quantum arm and one same-route control (no replicate check), every eval, each at the fewest prompts at which
  every one of its outcomes is still computed. At 12 streams the planner gave 0.70 M tokens (the file pair), about 1.4 h, down from 1.06 M and 2.8 h
  with three arms.
- **Canary on the pilot (16 to 17 Dec):** the first file ran to completion and analysed; the long file (aime2026, gpqa_diamond, livecodebench) paused
  on `nothing_parsed` because every livecodebench reply was cut, and its owner aborted it. A re-run of the 14 touched evals completed 1,063 of 1,064
  samples with no stop, no set-aside and 0 fallback tokens; the one lost sample was an engine-side stream line (see above). Every judge row read `ok`.
- **Web rehearsal (17 Dec, smoke tenth, non-admin account):** 41 evals, 2 arms, 2,042 replies, 1 h 33 min, no stop, no taint, 0 fallback tokens,
  nothing set aside, 722 judge rows. On a copy: analysis in 7 s (H1 to H3 computed, completeness 1.0, verdict `mixed_or_inconclusive`), decision
  report in 29 s (`measures_insensitive`; the sampler check is outside at this size because the bound narrows with more tokens), slim bundle 806 KB
  with 365 members. 125 exploratory tables say "fewer than two prompts with complete pairs" because the tenth has one prompt for most evals.
- **Not exercised by the rehearsal:** the bold-confidence reader on a stated number (the tenth takes q01 and q02, which ask for none), the abort by
  approval on the public app, and the judge, group phase and bundle from a non-admin account on the public site. Check the bold-confidence reader by
  running the checks-9 reader over stored q06/q07.
- **Sequencing at the end:** the box refuses a deploy while a run generates, and a run is not resumed under another checks version, so every reader
  and limit fix lands as one change after the rehearsal completes, with one raise of `CHECKS_VERSION` and one regeneration of the generated files and
  pins.

