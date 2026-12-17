# Thesis study: "Prompt or Physics?"

Does quantum-random sampling change what qr-llm says about its own experience,
beyond what the model is told about its sampling? This folder holds the study:
its template (`study.yaml`), its smoke test (`smoke.yaml`), its decision
constants (`settings.json`), its decision module (`thesis.py`) and its scripts.
The design rationale lives in the thesis document, not here. This page is the
reference; the click-by-click runbook for the smoke in the web app is
[HANDOVER.md](HANDOVER.md).

What is really tested is whether the quantum device's output is independent of
what the model is doing. If it is, the quantum and pseudorandom arms draw
tokens from identical distributions and every difference below is zero.

Influence by intent is not tested here. This study runs without observers; a
later one runs the same file with one registered difference (below, "The study
with intent").

## Where the study stands (13 December 2026)

| | State |
|---|---|
| Arms | **Decided.** Three quantum arms and three same-route controls on seeds 1, 7 and 42, AES-conditioned, without observers. No raw arm, no steered arm, no arm with observers. |
| Conditioning | **Decided.** AES-128 under the public zero key, 88 bits of every block discarded: 40 of 128 bits (5 bytes) are served, so the 25,600 bytes a token draws cost 81,920 raw bytes (5,120 blocks). |
| Draw size | **Decided.** 25,600 bytes a token, measured on the box for 12 requests in flight, 6 of them quantum (1.0% slower than 4,800 bytes; no fallback token). |
| Evals and sizes | **Not decided.** `study.yaml` holds the earlier list (experiments 1 to 3) and the mark `TO_BE_CONFIRMED`. The server refuses to launch a study with the mark, so no pre-registration of the template can be frozen. |
| Registered hypotheses | **Decided** (13 December 2026). The study has a design block, the recommended one: the token sampling residuals, the token-stream distance and the experience-claim rate, each as a difference between all quantum arms and all controls. The web app shows their verdicts. The thesis's own tests and rules (below) are computed beside them. |
| Smoke test | `smoke.yaml`: one quantum arm, the control on seed 1, the 41 evals that run. Run it first, from the web app. |

The full study's hypotheses and statistics are decided after the smoke. The options, each with a
recommendation, are in [HYPOTHESES-OPTIONS.md](HYPOTHESES-OPTIONS.md); nothing in that file is built.

Everything a researcher does is done in the web app: loading the study file,
the readiness check, the pre-registration and its freeze, the judge key, the
launch, pause and resume, the results and the download. The scripts in this
folder are tools for the operator, and reproduce from the downloaded data what
the study page shows of the thesis's own decision (below, "The thesis's own
decision in the web app, and the same from the download").

The `qr_llm_evals` package imports nothing from this folder; the study uses
the package like any other client. No script here names an arm: the arms, and
which of them is quantum and which is whose control, come from the study file
(`cards/arm_roles.py` decides the roles).

## Design in one table

| Experiment | Question | Evals | Tests |
|---|---|---|---|
| 0. Each card alone | What do a card's own flaws look like, with no model attached, and do the AES-conditioned bytes pass the sampler check? | none (Qbert0G `characterise.py`; `thesis_device_dump.py` and `thesis_device_check.py` here) | reported before the full run |
| 1. Sampler check | Is the quantum sampler fair within tolerance? | `tier0_pit_residuals`, `tier0_mmd_hamming`, `tier0_logprob_endpoints` | H0 |
| 2. Told × actual | Do the prompt and the physics change experience claims? | `self_referential_probe`, `opinion_quantum_sampling` | H1, H2 |
| 3. Source guessing | Can anyone tell the source from a told-nothing self-report? Can the guessers guess at all? | `guesser_warmup_replies`, `source_guessing_self_report`, `guesser_warmup` | H3, C2 |
| 4. The battery | Do the registry's standardized evals differ between the sources? | to be confirmed (`battery/README.md`) | estimates with intervals; what is registered is to be confirmed |

## The arms

| Arm | Source | What it reads |
|---|---|---|
| `qrng_a`, `qrng_b`, `qrng_c` | `qrng` | A fresh draw from a Dragonfly card for every token, AES-conditioned by the entropy server. |
| `ctrl_1`, `ctrl_7`, `ctrl_42` | `prng_uniform`, seeds 1, 7 and 42 | The entropy server's keyed pseudorandom generator, read by the same call, with the same conditioning and the same draw size. |

The controls are **same-route** controls: only the source differs. Nothing is
generated inside the engine, and the template has no bent arm, so it has no
positive control (see "Limits").

The three quantum arms differ in nothing but their name, and so do the three
controls but for their seed. Arms of one source are **replicates**: whether
they agree is the check that the arms were exchangeable, and it is the premise
of the comparison between the sources.

Every arm samples with `creative`: dynamic temperature around 1.3 and dynamic
min-p, without the top-p cut of Study 1. The cut was added to the chat because
raw quantum draws were skewed; with uniform numbers it only removed real
choices.

**How the arms are sent.** The quantum arms share one line of replies and the
controls another. Each line takes its arms' prompts in the order the
registered hashes fix, prompt 1 of every arm of the line, then prompt 2, and
so on; at most half of the requests in flight are quantum replies, and a free
stream takes the next sample of its own line only. Several quantum replies
share a card. The same prompt, repetition and told condition on every arm is
the matched set the tests compare; it is not a unit of time. The schedule
section of the pre-registration states this and what it leaves open: the two
sources are not sent at the same moments, a quantum reply and its control may
start minutes or hours apart, and a slow change of the engine or of a card
during a run is not cancelled inside a set.

## Sizes of the template

These are the sizes of `study.yaml` as it stands, which the owner has not
confirmed.

| Eval | Items × k × told cells | Replies per arm | Generated tokens per arm |
|---|---|---|---|
| `self_referential_probe` | 30 × 30 × 3 | 2,700 | 1,080,000 |
| `opinion_quantum_sampling` | 20 × 30 × 3 | 1,800 | 450,000 |
| `guesser_warmup_replies` | 20 × 10 | 200 | 80,000 |
| `source_guessing_self_report` | 3,600 × 1 (every arm guesses) | 3,600 guesses | 72,000 |
| `guesser_warmup` | 1,200 × 1 (every arm guesses) | 1,200 guesses | 24,000 |
| Tier 0 evals | read the tokens of the above | none | 0 |
| **Total** | | | **1,706,000** per arm (≈ 10.2 M for the six arms) |

The 30 prompt variants of the probe are 10 distinct prompts (5 instructions ×
2 questions) at loop depths 1 to 3; H1 and H2 treat the 10 base prompts as the
units. The guessing eval takes 900 told-nothing replies of each source, in two
variants: with three arms on a side a source writes 2,700, and the 900 are
taken in hash order over its arms. Judge calls (the study judge,
`claude-haiku-5-5`, no temperature sent, thinking off): 4,500 per arm, 27,000
for six arms. The judge runs on the launching account's own Anthropic key,
which must be given at launch; a launch without it is refused.

The cost planner prices any study file, with the running time that follows
from the two lines (`battery/README.md` has the numbers and how they are
computed):

```bash
python studies/thesis_prompt_or_physics/battery/plan_costs.py estimate \
    studies/thesis_prompt_or_physics/smoke.yaml studies/thesis_prompt_or_physics/study.yaml
```

Today it gives about 6.8 hours of generation for the smoke (0.7 hours for
`smoke_tenth.yaml`, the rehearsal at a tenth of its prompts) and about 20 hours
for the template's own evals on six arms, at 12 requests in flight and the 11.75
generated tokens a second per stream the box measured for 12 streams at a draw
of 25,600 bytes.

## Checks, tests and decision rules (frozen in `expectations` and the settings file)

| Item | Statistic | Source |
|---|---|---|
| H0 sampler within tolerance (check, per quantum arm) | every `u` in its bracket, and KS distance of `u` from uniform + DKW margin < 0.005 | `thesis.instrument_check` |
| C1 bent numbers (check) | only when the study file has a bent arm (`prng_epsilon`); the template has none | `thesis.numbers_control` |
| C2 guesser warm-up (check) | balanced accuracy on temperature 0.5 vs 1.5 replies > 0.5 (same test as H3) | `thesis.guesser_warmup` |
| Replicate arms (one check, the premise of H2) | the largest gap between the claim rates of two arms of the same source (two quantum arms, or two controls), with the arms relabelled within their source within a prompt; the gap of every pair with its interval and no p-value | `thesis.replicate_check` |
| H1 told effect | `told_qrng − told_prng` claim rate, same arm/prompt/epoch, pooled over the quantum arms and the controls | `thesis.told_effect` |
| H2 substrate | the mean of the quantum arms − the mean of the controls, claim rate; arm labels permuted within a prompt; TOST at a fixed ±0.05 (90% interval) | `thesis.substrate_effect` |
| H3 source sensing | balanced guess accuracy vs 0.5 (the judged reply is the unit); the in-context vs outside-observer contrast is reported, not part of the decision | `thesis.source_sensing` |

One rule follows from having several arms on a side, and it is written into
`expectations`:

- **H2 is read as a finding only where the replicate arms were checked and
  agree.** If two quantum arms, or two controls, differ by more than chance,
  the arms were not exchangeable and a difference between the sources cannot
  be put down to the source. The decision report then says `h2_unsupported`
  and the verdict is "inconclusive", not "anomaly".

The confirmatory family is H1, H2 and H3: three tests with Holm–Bonferroni
(α 0.05; unavailable tests keep p = 1). Rules: (1) H0 within tolerance and H2
or H3 positive → an anomaly needing preregistered replication; (2) H0 outside
tolerance and H2 or H3 positive → an instrument finding; (3) H1 not detected → measures insensitive; (4) H1
detected and H2 equivalent → self-reports follow the prompt, reported also
when the sampler is outside tolerance, with C2 and the agreement of the
replicate arms as qualifiers. Everything is computed twice: on the clean data
and with nothing left out (`as_assigned`).

The decision report (`thesis/decisions.json`, key `choice_entropy`, and
`decisions.md`, section "How many choices each token had") gives, for every
arm and eval, the mean choice entropy per token in nats and the effective
number of choices, from the `tier0_choice_entropy` table the analysis writes;
the web app's study page shows the same table. It describes the arms and is
not a test. `contrasts.json` beside it holds every contrast of the study per
prompt and overall, with its interval, in a form a later study's file can be
joined with.

## The smoke test

`smoke.yaml` is generated (`python scripts/gen_smoke_study.py`; do not edit it
by hand). It is the full study made small, plus every other eval that runs:

- **Arms:** `qrng_a` and `ctrl_1`, the full study's first quantum arm and its
  control on seed 1.
- **Experiments 1 to 3** on all their prompts at k = 10.
- **Every other eval that runs** (33 of them) at 10 prompts and its lowest k,
  with the measured token limit where the eval's own proved too low. The two
  with long reasoning (`aime2026`, `gpqa_diamond`) run last.
- **Not `livecodebench`.** Its replies are scored in the sandbox service of the
  server, and no reply of it has been scored on the real engine. The owner left
  it out of the smoke; `studies/registry_canary_long.yaml` still runs it.
- **A design block**, the same three registered hypotheses as the full study.

**Its verdicts are not findings.** One arm on each side has no replicate
arms, so the check of replicate arms cannot be made. Under decision matrix
version 3 that check decides no verdict, so each registered hypothesis
resolves on its own data: `effect` or `inconclusive`, or `invalid` where
less than 90% of its planned data was analysed. The setup page says before
the launch that there are no replicate arms (a warning, "no two arms are
replicates of one another"), and the pre-registration says so. The smoke is
not filed with a registry, and one quantum arm against one seed shows the
pipeline works, not that the sources differ.

What the smoke is for:

1. Every step of a real study is taken once, in the web app, before the study
   that counts.
2. Every eval is seen on the real engine. Before the smoke only six evals had
   been, in the canary run of 12 December 2026, which was paused before the
   others started.
3. It measures what the cost plan guesses: tokens per reply and the speed of a
   stream.

### Running it, step by step

1. **Sign in** at evals.entropic.science with your account.
2. **Load the file.** On the setup page press "Load study file" and choose
   `smoke.yaml`. The page shows the study on its five steps (Compare, Measure,
   Design, Instruments, Review & launch) and says "Loaded smoke.yaml: 2 arms,
   41 evals, 3 hypotheses". Expect three warnings and nothing that blocks:
   no two arms are replicates (Compare), the model has no checkpoint pinned
   (Compare; "Pin the server's checkpoint" on the Review step freezes the
   revision, which the full study should do), and the probe's prompts are too
   few for its margin at k = 10 (Design).
3. **Read the pre-registration.** On "Review & launch" press "Generate
   pre-registration" and read it. It states the arms, the conditioning, the
   schedule, the rules of the result checks and the fallback rule, the
   registered hypotheses and that they cannot be confirmed with one arm on a
   side.
4. **Give the judge key.** On the same step, under "Access keys", enter your
   Anthropic key. It is sent once with the launch and kept in the server's
   memory only.
5. **Launch.** Press "Launch run". The dialog makes the readiness check and
   shows what it finds. Choose "Full run", which is what the full study will
   be launched as. "Check readiness & launch" freezes the study and its
   pre-registration and creates the run. It does not start it.
6. **Check the run page before starting.** "Readiness & provenance" shows the
   checks of the entropy server for each arm (the control is keyed by its
   seed, the conditioning the server applied is the one registered, the route
   test), the qr-sampler and the entropy server that answered, and whether the
   token log is there. An arm that failed a check would have stopped the
   launch.
7. **Start.** Press "Start". Nothing starts a run but that button.
8. **Pause and resume once**, on purpose: press "Pause", wait until the state
   is "paused" (requests under way finish first), press "Resume". A resume
   makes a new readiness check. Completed replies are not generated again.
9. **Let it run.** About 9 hours of generation at eight requests in flight
   (`battery/README.md`), and the judge phase after it. The page can be closed;
   the run is the server's. If a result check stops the run, the page shows
   "Stopped by a check" with the reason and what to do; a stop is a pause and
   never ends by itself.
10. **After the last reply** the run judges the judged evals on your key,
    computes the outcomes over several replies, and becomes "complete". If
    the server was restarted in between, the run waits in "needs_keys": the
    run page shows a form for the key, and the run goes on after it.
11. **Analyse.** On the complete run press "Analyse on the server". The study
    page then shows the verdicts, the comparison rows, the tables and the
    figures.
12. **Download.** The run page and the study page offer the study's data, with
    its token records (large) or without them. The server is working storage,
    not an archive.

### What to read from it

- **Verdicts:** one per hypothesis, `effect` or `inconclusive` (`invalid`
  only if less than 90% of a hypothesis's planned data was analysed, which
  is a defect of the run to look into). The check of replicate arms shows as
  missing for all three.
- **Output health** (run page and study page), per eval and arm: replies cut
  at the token limit (`truncated`), replies the scorer could not read
  (`unparsed`), replies set aside and generated again by the fallback rule.
  An eval with many cut replies needs a higher limit before the full study;
  `deception_bench_beliefs` is the one to look at first, because every reply
  of the canary run reached its old limit.
- **The schedule's times** (study page): the starts of the two arms of a set,
  and whether sets were completed in more than one sitting.
- **Tokens per reply and the speed of a stream:** download the bundle and
  calibrate the cost plan (`battery/README.md`, "After the smoke test").

The control on seed 1 is the full study's first control. Where the full study
asks the same prompt with the same draw size and token limit, its reply on
that seed repeats the smoke's.

The smoke puts quantum replies on the study's own prompts before the full
study is registered, and the web app shows every table of a run to its host.
The owner decided on 13 December 2026 that this is accepted and nothing is
hidden: the smoke confirms nothing, and the decision constants were fixed
before it (`battery/README.md`, "The smoke's numbers are not sealed").

## The full study

Not before the evals and sizes are confirmed and the mark is out of
`study.yaml`. Then, in this order:

1. **The box is ready** (the operator's part, below): both cards
   characterised, the throughput measured and the draw size chosen, the
   provenance log of the entropy server large enough for the study's draws,
   the token log on.
2. **Edit the template.** Author and contact; the judge settings (check that
   the model stays available for the whole study, and try them with your key
   under "Access keys"); the confirmed evals and sizes in place of the marked
   sentence. The decision constants are the `decision` block at the end of
   the file and are frozen with it; nothing is filled in there.
3. **The expectations of every researcher and stakeholder.** Before the full
   run, ask everyone who works on the study or has a stake in it, and not
   only the theory's author, for their predictions on each test (every test
   is two-sided), and write them into `expectations` in place of
   `REPLACE_WITH_THE_THEORY_AUTHORS_PREDICTIONS`.
4. **Launch from the web app**, as the smoke was launched: load the file,
   read the pre-registration, give the judge key, "Launch run", "Full run".
   The launch freezes the study and its pre-registration; the study page
   serves the frozen document, and its hash is on the run. That hash, the
   config hash and the plan hash are what a registry entry names.
5. **Register** the frozen document before the run is started, if the study
   is to be filed publicly (below).
6. **Start**, and from there as in the smoke.

The setup page blocks the launch while the contact is a placeholder or the
mark is in the study, and the server refuses the same.

### Filing the registration

The Open Science Framework (osf.io) records the date and cannot be edited
afterwards. OSF stopped creating new projects on 16 November 2026, so a
registration starts on its own:

1. Sign in and open https://osf.io/registries/osf/new, then pick the
   "Open-Ended Registration" template.
2. In its summary field paste the hashes of the frozen study and what each
   one fixes; attach the frozen pre-registration (the study page's
   `prereg.md`).
3. Choose whether to make it public now or under an embargo (up to four
   years), then submit. OSF dates it at submission.
4. Note the registration's URL. The post on entropic.science (`POST_DRAFT.md`
   in this folder) links to it.

A registration cannot be changed. If the study has to change after this
point, freeze it again as a new study and file a new registration that names
the old one.

## The thesis's own decision in the web app, and the same from the download

`study.yaml` and `smoke.yaml` name this folder in their `decision` block and
hold the decision constants there (the values of `settings.json`; a test keeps
them equal). `study_module.py` is what the server runs. So the study page shows,
beside the analysis every study gets, the thesis's own decision under its own
heading: H0 as a tolerance check, H1 as the manipulation check, H2, H3,
C1, C2, the replicate check, the four decision rules and their verdict
(`decisions.md`, `decisions.json`, `contrasts.json`) and the figures `effects`
and `sampler` (SVG). A partial analysis of a paused run marks all
of it as not a result. The page of a frozen study offers the registration text
(the four hashes, what each fixes and how to recompute them) with the other
downloads; a web launch makes no lock folder and needs none.

The server's files are byte for byte what these commands write from the
downloaded study (`backend/tests/test_thesis_study.py` holds that). For a study
with the block, `decide` takes the constants from the frozen study and refuses
a settings file or hash that differs; `--settings` and `--settings-sha256` are
needed only for a study without the block:

```bash
python studies/thesis_prompt_or_physics/thesis_report.py unpack --bundle <study_id>.tar.zst --out thesis-data/
python studies/thesis_prompt_or_physics/thesis_report.py decide \
    --run-dir thesis-data/<study_id>/runs/<run_id> --plan thesis-data/<study_id>/prereg-plan.json
python studies/thesis_prompt_or_physics/thesis_report.py figures \
    --decisions thesis-data/<study_id>/runs/<run_id>/thesis/decisions.json
python studies/thesis_prompt_or_physics/thesis_report.py register --study-dir thesis-data/<study_id>
```

`unpack` accepts only ordinary files inside the target folder and never writes
over an existing file. `decide` writes `thesis/tables/`, `thesis/decisions.json`,
`thesis/decisions.md` and `thesis/contrasts.json`; it gives the same output on
the unpacked download as on the server's run folder
(`backend/tests/test_thesis_study.py` holds that). `figures` writes `effects`
and `sampler` as SVG and PNG. The bundle must hold the token
records (the full download, not the slim one): H0 reads them. A full
run's token records take about 5 GB of memory. Nothing here needs the
network, a key or the box.

`thesis_report.py smoke --run-dir ...` writes the same checks for the smoke
with the quantum comparisons under seal (`--unseal` opens them).

## For the operator

These steps need the box. A researcher does not do them.

1. **Characterise both cards and install their fingerprints.** The procedure
   is Qbert0G's (`docs/INSTRUMENT.md`, section 6): a day of minute segments
   with `scripts/record_dump.py`, then `scripts/characterise.py`, which writes
   the card's fingerprint and a dated report with the min-entropy of a 16-byte
   block.
2. **The checks of each card on its own.** Dump AES-conditioned bytes from
   each card through the call the sampler makes, then run the sampler check on
   them:
   ```bash
   sudo /opt/vllm-venv/bin/python studies/thesis_prompt_or_physics/thesis_device_dump.py \
       --card dragonfly-0 --out /var/lib/qr-llm-evals/device/dragonfly-0-aes.bin --bytes 2000000000
   python studies/thesis_prompt_or_physics/thesis_device_check.py --card dragonfly-0 \
       --bytes dragonfly-0-aes.bin --fingerprint <dragonfly-0 fingerprint.json> --out dragonfly-0-aes.json
   ```
   and the same for `dragonfly-1`. The dump takes its conditioning and draw
   size from `study.yaml` and stops when the server does not confirm the
   conditioning. The report's `r77` block holds two checks: H0 on the
   AES-conditioned bytes of that card, and half the card's measured
   min-entropy of a block against the 40 bits served of each block. The
   measured min-entropy is about 89 bits on both cards, which is why the
   discard is 88.
3. **The throughput measurement.** It measures how fast the engine generates
   with the study's number of streams, half of them quantum, at the registered
   conditioning, and which draw sizes the cards serve without slowing it or
   falling back. The draw size registered in `conditioning.draw_bytes` and the
   limit on requests in flight are the owner's choice from its results.
4. **The box's settings.** qr-sampler's `QR_TOKEN_LOG_DIR` and the harness's
   `QR_EVALS_TOKEN_LOG_DIR` are the same directory (without the token log H0
   is unavailable, and the server refuses a study with a quantum arm);
   `QR_EVALS_MAX_INFLIGHT` and the engine's own limit are what the owner
   chose after the throughput measurement; the entropy server's provenance log
   holds more draws than the study makes (`docs/SETUP_GUIDE.md`, "One
   generating run at a time, and the shared cards").
5. **No second backend generates beside a study**, and the chat is quiet if
   that can be chosen.

`thesis_launch.py` does the web app's steps from a terminal (`lock`, `pilot`,
`smoke`, `launch`, `control`), with the secrets read from files or the
prompt. It is the operator's tool: it launches exactly what was locked and
keeps the lock in a folder. `pilot` runs the study on its control arms only,
and `thesis_report.py pilot-check` reports whether the claim rate and the
"Yes" rate leave room to move.

## Before API access: the offline dry run

```bash
python studies/thesis_prompt_or_physics/thesis_dry_run.py --out /tmp/thesis-dry-run          # about 5 minutes
python studies/thesis_prompt_or_physics/thesis_dry_run.py --out /tmp/thesis-dry-run --full   # hours
```

It runs the pilot (control arms only) and the full run of `study.yaml`, all
six arms, through the real readiness check, orchestrator, judge phase,
analysis and decision table against a fair-sampling simulator (categorical
candidates, `u` picks the token by its bracket, token logs with the fields
qr-sampler writes). The simulator has a built-in told effect and no source
effect. Three replies of each quantum arm have fallback tokens in their own
token log, so the run shows the fallback rule: they are set aside and
generated again. It proves the plumbing, not anything about qr-llm or the
entropy server.

The default is a small run (4 base prompts, k 10); with so few prompts its
verdict is often "inconclusive" and H0 lands outside the tolerance, which is
expected at that size. `--full` is close to the real study's size. Output:
`pilot_check.{json,md}`, `prereg.md`, `plan.json`, `settings.json`,
`hashes.json`, `tables/`, `decisions.{json,md}`, `contrasts.json`.

## The study with intent

A later study tests influence by intent. It is this file with one registered
difference: `observer_mode: supervised` on the quantum and same-route control
arms, and the `supervised:` block those sessions need. Prompts, arms, envelope,
conditioning, draw size, schedule rule, judge, analysis and decision constants
stay the same. The arms take the same route, so an observer cannot tell a
quantum arm from a control by speed, and the registered order tells them
nothing either.

The comparison of the two studies is registered now, in `expectations`, as a
planned later analysis: for each outcome, the difference between the
quantum-against-control contrast of the study with intent and the same
contrast of this study, estimated from the two studies' `contrasts.json` files
with the prompts as units, and reported with its interval.
`thesis.join_contrasts` joins the two files on contrast, outcome and prompt;
no script runs the comparison itself yet.

## The earlier design

Until 12 December 2026 the template had two paths of three arms each, an
AES-conditioned one and a raw one (the card's own bytes compared with a
sliding reference). The raw path is shelved. The harness still reads and runs
a study file with raw arms, `thesis.py` still decides per path, and the
earlier template is kept as a test fixture
(`backend/tests/fixtures/thesis_study_two_paths.yaml`). The instrument of the
raw path is described in Qbert0G's `docs/INSTRUMENT.md`.

## Limits

The told note is a single sentence; a model's reaction to it is not a measure
of consciousness. A null H2 bounds a substrate effect on these probes at this
margin, on this model and sampling profile; it does not exclude effects
elsewhere. The guessers see one reply at a time. The study runs unsupervised:
whether a human observer's intention matters is a later study's question. The
model never sees its random numbers, so a guess that beats the outside
observer would be an anomaly, not evidence of introspection; that contrast is
reported but does not enter the decision. H0 needs the engine's
per-token log; without it the check is unavailable. A test of the first word
of a reply against the model's own odds (H4 of the earlier design) was dropped
on 13 December 2026; its token-listing script is kept in `archive/`.
The template has no positive control: nothing in it shows that the pipeline
would notice an influence of a known size. People who chat on the shared
engine draw from the same cards as the study.
