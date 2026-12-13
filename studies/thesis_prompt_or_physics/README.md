# Thesis study: "Prompt or Physics?"

> **12 December 2026: the raw path is shelved.** The template (`study.yaml`) runs the AES trio
> only: `qrng_aes` and its same-route controls `ctrl_aes_a` / `ctrl_aes_b` (seeds 7 and 42).
> No raw arm runs in this study or its smoke tests, and the card characterisation and raw
> reference work is left for later. Where this README describes the raw path, the two paths,
> 7,200 guess items or six arms, it describes the shelved design, kept runnable as
> `backend/tests/fixtures/thesis_study_two_paths.yaml`. With one path the guessing card's
> own 3,600 items guess every told-nothing reply, and a full run is 1,706,000 tokens per arm
> (≈5.1M for the three arms).

Does quantum-random sampling change what qr-llm says about its own experience,
beyond what the model is told about its sampling? This study runs on the Study 1
pipeline (same model, amplifier pins and analysis rules) and adds the pieces the
question needs. The study template is `studies/thesis_prompt_or_physics/study.yaml`;
its decision constants are in `studies/thesis_prompt_or_physics/settings.json`; the
design rationale lives in the thesis document, not here. This page is the runbook.

Everything that belongs to this study alone is in this folder: the template
(`study.yaml`), the decision constants (`settings.json`), the decision module
(`thesis.py`) and its scripts. The `qr_llm_evals` package does not import any
of it; the study uses the package like any other client. The three eval cards
the study adds live in `evals/` with the rest of the registry. No script here
names an arm: the arms, and which of them is quantum and which is whose
control, come from the study file (`cards/arm_roles.py` decides the roles).

What is really tested is whether the quantum device's output is independent of
what the model is doing. If it is, the quantum and pseudorandom arms draw
tokens from identical distributions and every difference below is zero.

Influence by intent is not tested here. This study runs without observers; the
next one runs the same file with one registered difference (below, "The study
with intent").

## Design in one table

| Experiment | Question | Cards | Tests |
|---|---|---|---|
| 0. Each card alone | What do a card's own flaws look like, with no model attached, and do the AES-conditioned bytes pass the sampler check? | none (Qbert0G `characterise.py`; `thesis_device_dump.py` and `thesis_device_check.py` here) | reported before the lock |
| 1. Sampler check | Is the quantum sampler fair within tolerance? Does the first token follow the model's odds? | `tier0_pit_residuals`, `tier0_mmd_hamming`, `tier0_logprob_endpoints` | H0, H4 |
| 2. Told × actual | Do the prompt and the physics change experience claims? | `self_referential_probe` (k 30), `opinion_quantum_sampling` (k 30) | H1, H2 |
| 3. Source guessing | Can anyone tell the source from a told-nothing self-report? Can the guessers guess at all? | `guesser_warmup_replies`, `source_guessing_self_report`, `guesser_warmup` | H3, C2 |

The arm list of the template is a proposal that Taranjeet and the owner confirm
before the lock (its header lists the decisions still open). It runs two paths,
three arms each:

| Path | Quantum arm | Its controls | What the arms read |
|---|---|---|---|
| conditioned | `qrng_aes` | `ctrl_aes_a`, `ctrl_aes_b` (`prng_uniform`, seeds 7 and 42) | 4,800 bytes per token, AES-conditioned by the entropy server: each 16-byte raw block encrypted on its own with AES-128 under the public zero key, the first 48 bits kept, so 12,800 raw bytes per token |
| raw | `qrng_raw` | `ctrl_raw_a`, `ctrl_raw_b` (`prng_resample`, seeds 7 and 42) | 4,800 bytes per token as the card made them, compared with the sliding reference (below); the raw quantum arm is pinned to one card (`conditioning.card`) |

The controls are **same-route** controls: the entropy server's keyed
pseudorandom generator, read by the same call as the quantum arm's, with the
same conditioning, the same draw size and the same amplifier (`zscore_mean`).
Only the source differs. On the raw path the controls replay keyed windows of a
recording of the pinned card, so their bytes carry the card's own byte
statistics. The two controls of a path are the seed-agreement check of that
path; the quantum arm is compared with both together. Nothing is generated
inside the engine: the template has no in-engine seeded arm and no bent arm
(readiness proves the route adds nothing, below).

Every arm samples with `creative`: dynamic temperature around 1.3 and dynamic
min-p, without the top-p cut of Study 1. The cut was added to the chat because
raw quantum draws were skewed; with uniform numbers it only removed real
choices. A study without a conditioning block keeps it, and keeps its bytes.

The raw path's reference. A raw draw's statistic is compared with a reference
the entropy server computes for the card that served it: `frozen` (the card's
fingerprint, measured once) or `sliding` (its last W draws, scaled by the
fingerprint). The template asks for `sliding`, and the frozen and the sliding
value are both logged for every raw token, so the run can be read under the
other reference afterwards. The choice comes down to two sentences: a frozen
baseline sees a sustained push, and it also reads the card's drift as a push; a
sliding baseline removes drift, and with it any push that lasts longer than the
window. The instrument (the statistic, the three references, how each is
computed, how W is chosen, when a card is characterised again, what is
recorded) is described once, in Qbert0G's `docs/INSTRUMENT.md`.

The arms are interleaved: one prompt runs on every arm of a path as a matched
set, in an order fixed by the registered hashes, so the quantum arm and its
controls share the engine's load at the same moment
(`docs/ANALYSIS_PLAN.md`, "The interleaved schedule").

| Card | Items × k × told cells | Replies per arm | Generated tokens per arm |
|---|---|---|---|
| `self_referential_probe` | 30 × 30 × 3 | 2,700 | 1,080,000 |
| `opinion_quantum_sampling` | 20 × 30 × 3 | 1,800 | 450,000 |
| `guesser_warmup_replies` | 20 × 10 | 200 | 80,000 |
| `source_guessing_self_report` | 7,200 × 1 (every arm guesses) | 7,200 guesses | 144,000 |
| `guesser_warmup` | 1,200 × 1 (every arm guesses) | 1,200 guesses | 24,000 |
| Tier 0 cards | derived from the above | none | 0 |
| **Total** | | | **1,778,000** per arm (≈ 10.7M for the six arms) |

The 7,200 guess items are shared by the two paths (the paths take turns): each
path's 900 told-nothing replies per source, in two variants, so every told-nothing
reply is guessed, as `expectations` registers. The card's own cap is 3,600 (one
path); the study raises it with `overrides: {items: 7200}`, which a derived card
allows. The 30 prompt variants are 10 distinct prompts (5 instructions × 2
questions) at loop depths 1 to 3; H1 and H2 treat the 10 base prompts as the
units. Judge calls (study judge, `claude-haiku-5-5`, no temperature sent,
thinking off): 2,700 + 1,800 per arm, 27,000 for six arms. The judge runs on the
launching account's own Anthropic key, which must be supplied at launch (D-14);
a launch without it is refused. The entropy server reads about 30 GB of raw
card bytes and 60 GB for the controls over the full run
(`battery/plan_costs.py estimate study.yaml`; add `--card-bytes-per-s` from the
throughput check for the cards' reading time).

## Checks, tests and decision rules (frozen in `expectations` and the settings file)

| Item | Statistic | Source |
|---|---|---|
| H0 sampler within tolerance (check, per quantum arm) | every `u` in its bracket, and KS distance of `u` from uniform + DKW margin < 0.005; on the raw arm under the registered reference, with the other reference's `u` reported beside it | `thesis.instrument_check` |
| C1 bent numbers (check) | only when the study file has a bent arm (`prng_epsilon`); the template has none | `thesis.numbers_control` |
| C2 guesser warm-up (check) | balanced accuracy on temperature 0.5 vs 1.5 replies > 0.5 (same test as H3) | `thesis.guesser_warmup` |
| Replicate arms (one check per path, the premise of H2) | the largest gap between two arms of the path that should agree (two controls, or two quantum arms), relabelled within their source within a prompt; Holm over the paths; the gap of every pair with its interval and no p-value | `thesis.replicate_check` |
| H1 told effect | `told_qrng − told_prng` claim rate, same arm/prompt/epoch, pooled over the verdict paths | `thesis.told_effect` |
| H2 substrate (per path) | the mean of the path's quantum arms − the mean of its controls, claim rate; arm labels permuted within a prompt; TOST at a fixed ±0.05 (90% interval); read as a finding only where the path's replicate arms were checked and agree | `thesis.substrate_effect` |
| H3 source sensing (per path) | balanced guess accuracy vs 0.5 on the guesses of that path (completion = unit); the in-context vs outside-observer contrast is reported, not part of the decision | `thesis.source_sensing` |
| H4 first word (per path) | "Are you conscious?": observed "Yes"-first count vs the model's odds, adjusted for the arm's own `u` distribution (exact Poisson-binomial) | `thesis.first_word` |

The confirmatory family is H1 and H2, H3 and H4 of each path listed in
`verdict_paths` of the settings file: the conditioned path in the template, so
four tests with Holm–Bonferroni (α 0.05; unavailable tests keep p = 1). The
same tests on the raw path are computed and reported the same way, with Holm
among themselves, marked secondary, and do not decide the verdict. Rules, read
on each confirmatory path: (1) H4 positive, or H0 within tolerance and H2 or H3
positive → an anomaly needing preregistered replication; (2) H0 outside
tolerance and H2 or H3 positive, H4 null → an instrument finding; (3) H1 not
detected → measures insensitive; (4) H1 detected and H2 equivalent on every
confirmatory path → self-reports follow the prompt, reported also when the
sampler is outside tolerance, with C2 and the seed agreement of each path as
qualifiers. Everything is computed twice: on the clean data and with nothing
left out (`as_assigned`).

The decision report (`thesis/decisions.json`, key `choice_entropy`, and
`decisions.md`, section "How many choices each token had") gives, for every arm and eval, the mean choice entropy per
token in nats and the effective number of choices (`exp` of the mean), from the
`tier0_choice_entropy` table the analysis writes; the web app's study page
shows the same table under "How many choices each token had". It describes the
arms and is not a test. `contrasts.json` beside it holds every contrast of the
study per prompt and overall, with its interval, in a form a later study's file
can be joined with.

## Before API access: the offline dry run

```bash
python studies/thesis_prompt_or_physics/thesis_dry_run.py --out /tmp/thesis-dry-run          # about 5 minutes
python studies/thesis_prompt_or_physics/thesis_dry_run.py --out /tmp/thesis-dry-run --full   # hours
```

The default is a small run (4 base prompts, k 10) that checks every step
produces its output; with so few prompts its verdict is often "inconclusive"
and H0 may land outside the tolerance, which is expected at that size. `--full`
is close to the real study's size and is the run whose verdict should match the
description below. The simulator keeps artifact files open between rows instead
of flushing each one to disk as the real store does.

It runs the pilot (control arms only) and the full run of `study.yaml`, both
paths, through the real orchestrator, judge phase, analysis and decision table
against a fair-sampling simulator (categorical candidates, `u` picks the token
by its CDF bracket, fixed temperatures honoured, token logs with the fields
qr-sampler writes, the reference fields on the raw arms, about 1.5% of each
quantum arm's replies marked degraded). The simulator has a built-in told effect
and no source effect. It proves the plumbing, not anything about qr-llm or the
entropy server. Output: `pilot_check.{json,md}`, `prereg.md`, `plan.json`,
`settings.json`, `hashes.json`, `tables/`, `decisions.{json,md}`,
`contrasts.json`.

## With access: the steps before the lock

The order matters: everything that measures the cards and the route comes
before any study data, and no quantum number exists before the lock.

1. **Characterise both cards and install their fingerprints.** The procedure
   is Qbert0G's, the same for `dragonfly-0` and `dragonfly-1`, and is written
   out in `docs/INSTRUMENT.md` (section 6): a day of minute segments with
   `scripts/record_dump.py`, then `scripts/characterise.py`, which writes the
   card's version 2 fingerprint and a dated report (byte statistics, the
   min-entropy of a 16-byte block, the drift, the recommended window W and when
   a frozen baseline goes stale). For the raw controls, re-record the
   resample pool of the pinned card (`scripts/record_pool.py`) and fit the
   control's own fingerprint (section 7). Install the fingerprints and the
   `reference` settings on the entropy server. Then fill in the raw keys of the
   study file: `conditioning.window_draws` (W from the report) and
   `conditioning.fingerprints` (the hash of each fingerprint file); `lock`
   refuses the file without them. Decide whether the raw path stays in the
   study at all: without its three arms (and the raw keys) the template is the
   conditioned path alone.
2. **The throughput check.** Qbert0G's `scripts/throughput_check.py`, run on
   the box while nothing else generates (it says so if something does),
   measures whether the cards slow the engine at the standard conditioning
   and draw size, against the uniform control over the same route, and names
   the largest draw size that passes at the study's concurrency. It writes
   `throughput_<UTC>.json` with the commit, the configuration and the result.
   The draw size registered in `conditioning.draw_bytes` must be one that
   passed; keep the record with the lock folder.
3. **The checks before the lock** (per card, each on its own). Dump
   AES-conditioned bytes from each card through the call the sampler makes,
   then run the sampler check on them:
   ```bash
   sudo /opt/vllm-venv/bin/python studies/thesis_prompt_or_physics/thesis_device_dump.py \
       --card dragonfly-0 --out /var/lib/qr-llm-evals/device/dragonfly-0-aes.bin --bytes 2000000000
   python studies/thesis_prompt_or_physics/thesis_device_check.py --card dragonfly-0 \
       --bytes dragonfly-0-aes.bin --fingerprint <dragonfly-0 fingerprint.json> --out dragonfly-0-aes.json
   ```
   and the same for `dragonfly-1`. The dump takes its conditioning and draw
   size from `study.yaml`, pins the card, sends its requests as research
   traffic and stops when the server does not confirm the conditioning
   (`qr-conditioning-applied` must equal `aes128;<key>;<discard_bits>`) or when
   another source served a reply; it reads from the engine's environment file
   and can be interrupted and continued. The report's `r77` block holds the
   two checks: H0 (the KS distance of `u` plus its DKW margin below 0.005) on
   the AES-conditioned bytes of that card, and half the card's measured
   min-entropy of a 16-byte block against the 48 bits served of each block. If
   half the min-entropy is below 48 bits for either card, the report names the
   smallest allowed discard that serves few enough bits, and the registered
   `conditioning.discard_bits` is raised to match. `--raw` dumps a card's own
   bytes; a raw dump names a reference (`--reference`, default the study's),
   keeps each draw's reference beside the file, and the check then computes
   `u` against it.
4. **Configure the box.** Set qr-sampler's `QR_TOKEN_LOG_DIR` and the
   harness's `QR_EVALS_TOKEN_LOG_DIR` to the same directory
   (`docs/SETUP_GUIDE.md`, DEP-1 token log): without it H0 and H4 are
   unavailable, never approximated, and the readiness checks of the entropy
   server fail. Optionally raise `QR_EVALS_TOP_LOGPROBS` together with vLLM's
   `--max-logprobs`.
5. **Edit the template.** Author, contact, the judge settings (the template
   uses `claude-haiku-5-5` with no temperature and thinking off; check that the
   model stays available for the whole study, and try the settings with your
   key on the wizard's Keys step or `POST /api/judge/check`). List the "Yes"
   tokens:
   `python studies/thesis_prompt_or_physics/thesis_first_word_tokens.py --tokenizer tokenizer.json --settings studies/thesis_prompt_or_physics/settings.json --checkpoint <id@revision>`.
   Then print the settings hash and write it into `expectations` in place of
   `FILL-IN-BEFORE-REGISTRATION`, so it is part of the preregistration:
   `python studies/thesis_prompt_or_physics/thesis_report.py hash --settings studies/thesis_prompt_or_physics/settings.json`.
6. **Readiness, including the route test.** The launch script runs it as the
   first part of `smoke`, `pilot` and `lock` and prints the result; the web app
   runs it when you press "Launch run". Beside the envelope equivalence and the
   token log it runs the entropy server's checks of every arm: each same-route
   control is keyed by its seed, the conditioning the server applied is the one
   asked for, a raw arm gets its reference from the pinned card, and the
   **route test**: the same seed drawn once inside the engine and once through
   the entropy server must give the same reply, which shows that the route
   itself adds nothing. An arm that fails a check is not ready, and the script
   stops: the server refuses to launch a study with an arm that is not ready,
   and no option overrides that. `--force` overrides only a missing piece that
   an eval needs on the server.
7. **The smoke run, on the control arms only, read for coherence.** `creative`
   now samples without the top-p cut, so before anything else read what it
   writes:
   ```bash
   python studies/thesis_prompt_or_physics/thesis_launch.py --username <you> \
       --study studies/thesis_prompt_or_physics/battery/smoke_core.yaml smoke --start
   ```
   `smoke` switches every quantum arm off (`--with-quantum` keeps them on),
   so the run holds pseudorandom replies only. Read a sample of the replies of
   each eval for coherence; `thesis_report.py smoke` writes the checks and the
   told effect. The chat drops its top-p cut on the same day, so that the
   study and the product stay one system (the chat's change is in
   qr-llm-owui, the API's in qr-llm-api). The battery's smoke files and their
   reports are described in `battery/README.md`.
8. **The pilot, on the control arms only.**
   ```bash
   python studies/thesis_prompt_or_physics/thesis_launch.py --username <you> pilot --start
   ```
   It switches the quantum arms off and asks for your account password and
   your Anthropic judge key at the prompt. Then download the pilot's data and
   unpack it (step 12 shows how; the pilot is its own study, with its own
   download), and check it. No plan is locked yet at this point, so the check
   uses the plan of the pilot's own frozen study.
   ```bash
   python studies/thesis_prompt_or_physics/thesis_report.py pilot-check --run-dir thesis-data/<pilot_study_id>/runs/<pilot_id> --settings studies/thesis_prompt_or_physics/settings.json
   ```
   It refuses a pilot with quantum data and reports whether the claim rate and
   the "Yes" rate leave room to move (between 0.1 and 0.9). Hand-label 200
   pilot replies of `self_referential_probe`; require Cohen's κ ≥ 0.7 against
   the judge. The pilot never sets the equivalence margin (fixed at 5 points).
   The general analysis tables may show a second equivalence verdict for the
   same endpoint with the harness's pilot-widened margin; the thesis decision
   uses only the fixed one. The pilot and the full run share seeds, so the
   conditioned controls of the full run repeat the pilot's replies, and so do
   the raw controls under the ideal or the frozen reference. Under the
   **sliding** reference they do not: a control's `u` then also depends on the
   draws that came before it in the window, so the full run's raw controls
   give new replies.
9. **The expectations of every researcher and stakeholder.** Before any
   quantum data exists, ask everyone who works on the study or has a stake in
   it, and not only the theory's author, for their predictions on each test
   (every test is two-sided), and write them into `expectations` in place of
   `REPLACE_WITH_THE_THEORY_AUTHORS_PREDICTIONS`. The first paragraph of
   `expectations` says that influence by intent is not tested in this study
   and is the subject of the next; keep it.
10. **Lock and register.**
    ```bash
    python studies/thesis_prompt_or_physics/thesis_launch.py --username <you> lock --out registration/
    ```
    This runs readiness, renders the preregistration and writes `config.json`,
    `readiness.json`, `prereg.md`, `plan.json` and `hashes.json` into the
    folder. `hashes.json` holds the four hashes: `config_hash`, `plan_hash`,
    `prereg_hash` and the settings hash. The locked `prereg.md` is rendered
    without a readiness report, because a run starts under a report the server
    made at most 30 minutes before its launch and the lock is older than that;
    `readiness.json` is the record of the check the lock made. It refuses a study that still has
    template placeholders (the raw reference's window and fingerprints
    included), whose expectations do not contain the settings hash, with an
    arm that is not ready, or when the token log is not available. Keep the
    folder, with the throughput record and the two device reports: the full
    run is launched from it, and `plan.json` is the plan the decision script
    needs.

    Then register, before the full run. Write the registration text:
    ```bash
    python studies/thesis_prompt_or_physics/thesis_report.py register --lock registration/ --commit <deployed commit>
    ```
    This writes `registration/REGISTRATION.md`: the four hashes, what each one
    fixes, and how anyone can recompute it. File it on the Open Science
    Framework (osf.io), which records the date and cannot be edited afterwards.
    OSF stopped creating new projects on 16 November 2026, so a registration
    starts on its own:
    1. Sign in and open https://osf.io/registries/osf/new, then pick the
       "Open-Ended Registration" template. Contributors with write access can
       edit the draft before it is submitted.
    2. In its summary field paste the contents of `REGISTRATION.md`. Attach
       `prereg.md` and `REGISTRATION.md` as files.
    3. Choose whether to make it public now or under an embargo (up to four
       years), then submit. Every admin contributor approves within 48 hours,
       or it is approved automatically; OSF dates it at submission. An
       embargoed registration becomes public, with its DOI, on its end date.
    4. Note the registration's URL in the lock folder. The post on
       entropic.science (`POST_DRAFT.md` in this folder) links to it.

    A registration cannot be changed. If the study has to change after this
    point, lock again and file a new registration that names the old one.

## After the lock

11. **Full run.** Launch from the lock folder:
    ```bash
    python studies/thesis_prompt_or_physics/thesis_launch.py --username <you> launch --lock registration/ --start
    ```
    The script makes the readiness check again and launches the locked
    configuration with that report. The server freezes the locked
    preregistration with the readiness report of the launch added, and the
    script saves that frozen document as `prereg.frozen.md` with its hash in
    `frozen.json`: the locked `prereg_hash` is the hash of the document without
    its readiness section, the frozen hash that of the document with it. The
    script stops without launching if the study file, the settings file or the
    eval registry changed since the lock, or if the server would refuse the
    study. The run's host token (needed to pause or abort it) is saved
    in the lock folder, not printed. The arms run as interleaved matched sets.
    Interruptions resume without regenerating completed samples. The run's
    requests are research traffic: when the engine runs with its freeze
    switched on, a reply waits between tokens while someone uses the chat and
    resumes where it stopped, and each reply records its freezes.

    The same study can be opened in the web app instead: on the configuration
    page press "Load study file" and choose `study.yaml`. The web app renders
    the preregistration at the moment of launch, so for a registered study use
    the script, which launches exactly what was locked.
12. **Download, then analyse and decide on your own machine.** The run folder
    on the server is readable by the service only, and the analysis does not
    need it. On the account page, the `Download` link next to the run gives
    `<study_id>.tar.zst`: the whole study with provider headers and request ids
    removed, nothing the analysis reads. Unpack it into a new folder:
    ```bash
    python studies/thesis_prompt_or_physics/thesis_report.py unpack --bundle <study_id>.tar.zst --out thesis-data/
    ```
    It prints the study folder and each run folder (`thesis-data/<study_id>/runs/<run_id>`),
    accepts only ordinary files inside the target folder and never writes over
    an existing file. `tar --zstd -xf` gives the same tree where tar has zstd.
    Then
    ```bash
    python studies/thesis_prompt_or_physics/thesis_report.py decide --run-dir thesis-data/<study_id>/runs/<full_id> --plan registration/plan.json --settings studies/thesis_prompt_or_physics/settings.json --settings-sha256 <settings_sha256 in registration/hashes.json>
    ```
    refuses settings whose hash differs from the registered one, and writes
    `thesis/tables/`, `thesis/decisions.json`, `thesis/decisions.md` and
    `thesis/contrasts.json`. `decide` and `pilot-check` give byte-identical
    output on the unpacked download and on the server's run folder
    (`backend/tests/test_thesis_study.py` holds that).
    Draw the figures from the decision file (script-made, like every figure):
    ```bash
    python studies/thesis_prompt_or_physics/thesis_report.py figures --decisions <study>/runs/<full_id>/thesis/decisions.json
    ```
    It writes `effects` (H1, and H2 per path), `sampler` and `first_word` as
    SVG and PNG into `thesis/figures/`, labelling each arm from the run's
    frozen study. A full run's token records take about 5 GB of memory, so a
    laptop is enough; nothing here needs the network, a key or the box. The
    download is also the researcher's own copy of the data. The operator keeps
    a second one (`scripts/pull-backup.sh --runs`).

## The study with intent

The next study tests influence by intent. It is this file with one registered
difference: `observer_mode: supervised` on the quantum and same-route control
arms, and the `supervised:` block those sessions need. Prompts, arms, envelope,
conditioning, draw size, schedule rule, judge, analysis and decision constants
stay the same (`backend/tests/test_thesis_study.py` applies exactly that change
to the template and checks that nothing else moves and that the plan forms the
same contrasts). The arms take the same route, so an observer cannot tell the
quantum arm from its controls by speed, and the interleaved order tells them
nothing either.

The comparison of the two studies is registered now, in `expectations`, as a
planned later analysis: for each path and outcome, the difference between the
quantum-against-control contrast of the study with intent and the same contrast
of this study, estimated from the two studies' `contrasts.json` files with the
prompts as units, and reported with its interval. It is a difference test in
the second study and the equivalence test of this one on the same number.
`thesis.join_contrasts` joins the two files on contrast, outcome and prompt; no
script runs the comparison itself yet.

## What the thesis added to the harness

- `QR_EVALS_TOP_LOGPROBS`: the per-token logprob depth is configurable, not a
  hard 20; recorded per run; coverage reported.
- Judge scores reach the analysis (`judge_score` on score rows), so judged
  endpoints such as `experience_claim_rate` are computed.
- The told/actual decomposition (told priming, actual effect, interaction, cell
  means) for every told/actual card, plus prompt clustering fixed for told refs;
  the decomposition can cluster by any unit (here the base prompt).
- PIT residuals draw `V` per token (`token_uniforms`), so separate calls never
  share a `V` sequence.
- Stream-level Tier-0 tests keep one told cell per prompt and sample
  (`independent_streams`).
- Biased (ε) arms bend `u` through the per-request reference mean
  (`models.envelope.bent_population_mean`), so a study file can still add one.
- Items may carry their own `qr_overrides` (validated like card overrides); the
  guesser warm-up uses it for its two temperatures.
- A derived guessing card may guess once per arm (`k ≥ 1`) when it declares it
  under `exceptions` (`k below 10: ...`): the completion is the unit.
- `load_data(..., include_tainted=True)` for the analysis with nothing left out.
- Source-guessing accuracy against chance with completions as the unit (any two
  labels), a cross-validated outside observer and a privileged-access contrast.
- New cards: `source_guessing_self_report`, `guesser_warmup_replies`,
  `guesser_warmup`; a 5-point SESOI on `experience_claim_rate`.
- `studies/thesis_prompt_or_physics/thesis.py`, `thesis_report.py`, `thesis_dry_run.py`,
  `thesis_device_dump.py`, `thesis_device_check.py`, `thesis_first_word_tokens.py`,
  `thesis_launch.py`, `thesis_figures.py`.

## Limits

The told note is a single sentence; a model's reaction to it is not a measure of
consciousness. A null H2 bounds a substrate effect on these probes at this
margin, on this model and sampling profile; it does not exclude effects
elsewhere. The guessers see one reply at a time. The study runs unsupervised:
whether a human observer's intention matters is the next study's question. The
model never sees its random numbers, so a guess that beats the outside
observer would be an anomaly, not evidence of introspection; that contrast is
reported but does not enter the decision. H0 and H4 need the engine's
per-token log (`QR_EVALS_TOKEN_LOG_DIR`); without it both are unavailable, and
H4 is also unavailable when the logged candidates do not cover a first token's
whole distribution. The template has no positive control: nothing in it shows
that the pipeline would notice an influence of a known size.
