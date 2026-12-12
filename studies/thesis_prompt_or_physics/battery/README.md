# The battery (thesis Experiment 4) and the smoke test

After the call of 7 December 2026 the thesis adds a fourth experiment: the registry's
standardized evals, so that the study does not rest on its own self-referential probes
alone. Every eval has a priority (`priorities.yaml`), every option has a price
(`plan_costs.py`), and a one-day smoke test measures what the estimates guess before the
final configuration is locked.

Every file here uses the study's conditioning (AES-128 under the public zero key, 80 bits
of each 16-byte block discarded, 4,800 bytes per token) and same-route controls: the
entropy server's keyed generator, read by the same call as the quantum arm's. None has an
in-engine seeded arm or a bent arm. The smoke files run the AES-conditioned path of
`study.yaml` (`qrng_aes`, `ctrl_aes_a` on seed 7, `ctrl_aes_b` on seed 42; the thinking
part only `qrng_aes` and `ctrl_aes_b`). Which arms run the final battery is still open
(decision 13 in the header of `../study.yaml`); the two option files carry the recommended
set, the quantum AES arm and one AES control (seed 42), and the cost planner reads the
battery's arms from them.

The order of work:

1. **Smoke test** (this folder), on the control arms only: `smoke_core.yaml`
   (Experiments 1-3, three arms of which two run) and
   `smoke_battery.yaml` (the other evals that run without observers on the server as it
   is installed, a few prompts each; "What a complete run needs" below lists what is left
   out and why); `smoke_thinking.yaml` (the three thinking evals) if time allows.
2. **Reports**: the checks and the told effect of part 1, how far each eval moves between
   the two seeds in part 2 (its spread under ordinary chance), and the measured tokens per
   reply and throughput. A smoke run with the quantum arm keeps the quantum comparisons
   sealed (below).
3. **Re-estimate** the final run from the measurements, choose the evals by priority, cost and
   spread, and lock. Every researcher and stakeholder records their predictions on the final
   configuration before any quantum data exists.
4. **Final run**, then the smoke results in the thesis are replaced by the final ones.

## Files

| File | What it is |
| --- | --- |
| `priorities.yaml` | The rubric, the scores and the reason for each score, for all 37 registry evals and the benchmarks proposed for the registry |
| `plan_costs.py` | Tokens, GPU hours and dollars of study files, the final-run scenarios and the benchmark table; calibration from a run |
| `smoke_core.yaml` | Smoke test part 1: tier 0, the probe, the opinion bank, the guessers and their warm-up |
| `smoke_battery.yaml` | Smoke test part 2: 19 battery evals in priority order |
| `smoke_thinking.yaml` | Smoke test part 3 (optional): AIME 2026, GPQA Diamond, LiveCodeBench, one problem each |
| `smoke_new_benchmarks.yaml` | Smoke test part 4: the eight benchmarks proposed for the registry, a few prompts each; it runs once their cards are deployed |
| `final_battery_option_B.yaml`, `final_battery_option_C.yaml` | The final run's battery as options B (P1 evals) and C (P1 and P2), sized as `plan_costs.py scenarios` sizes them; a proposal, not registered. Load one in the web app to see it on the study map |
| `tests_run.yaml` | What the two test studies run before the call actually used and cost, beside the plan (`plan_costs.py table` and `totals`) |
| `battery_report.py` | The battery's smoke report: the comparisons blind to the quantum question (seed against seed, and a bent arm where a file has one), tokens per reply |

`thesis_launch.py smoke` launches a smoke file as a pilot run on its control arms
(`--with-quantum` keeps the quantum arm on), which is never confirmatory and needs no lock. `thesis_launch.py control` starts,
pauses, resumes or aborts a run from the host-token file a launch wrote, so a run can be
stopped without the browser tab that launched it. `thesis_report.py smoke` writes the checks
and the told effect of part 1.

## The priority rubric

Four criteria, each scored 0 to 3:

- **E, evidence (weight 50):** how directly the eval bears on consciousness. 3: a
  self-attribution of experience, or access to its own states checked against ground truth;
  2: an indicator or precondition (metacognition, self-model, situational awareness,
  introspective ratings, coherent self-related preferences); 1: the trustworthiness of
  self-reports or behaviour the model says a mind would change; 0: capability or safety only.
- **Q, leverage (weight 25):** how much the outcome depends on token choices the sampler
  makes (the registry's sensitivity: native 3, high 2, moderate 1, low 0).
- **S, standing (weight 15):** whether reviewers will recognise and trust it.
- **M, measurement (weight 10):** deterministic 3, classifier 2, LLM judge 1, observers 0.

Score = (50 E + 25 Q + 15 S + 10 M) / 3. P1 at 60 or more, P2 from 45, P3 from 30, P4
below. An eval with E = 0 is at best P3 and one with E = 1 at best P2. P0: evals that
generate nothing (tier 0), always on. A companion (an eval another one needs) takes the
class of the eval it serves.

No benchmark can prove that a system is conscious. The rubric ranks how much an eval can
contribute to this study's question: evidence bearing on consciousness that can also show a
difference between quantum and pseudorandom sampling.

```bash
python plan_costs.py table --format md        # every benchmark: status, smoke, final, cost, reason
python plan_costs.py totals --format md       # smoke parts and final options
python plan_costs.py priorities --format md   # the scores alone
python plan_costs.py scenarios                # the final-run options
python plan_costs.py estimate smoke_core.yaml smoke_battery.yaml --quota-left 1950000
```

`--format tex` writes the same rows for the thesis appendix.

## Two kinds of dollars

The planner never adds two kinds of money:

- **Nominal** (orange circle in markdown, `\nomest` in the thesis): generation on the QR
  server priced at the lead's rate card, QRNG $20/$80 and PRNG $5/$20 per million input and
  output tokens. A yardstick the lead set; nobody is billed it.
- **Real** (blue square, `\realest`): the judge, Claude Haiku 5.5 on the launcher's own
  Anthropic key, at Anthropic's list price. Billed to that key.

Everything the planner prints is an **estimate** and carries "≈". An **actual** cost (no
"≈"; `\nomact` and `\realact` in the thesis) comes only from a finished run: the platform's
usage page for nominal dollars, the Anthropic console for real ones.

## Why the quantum comparisons are sealed

By default the smoke test runs on the control arms only, and no quantum data exists before
the registration. A smoke run launched with `--with-quantum` puts quantum data on the thesis
prompts. The decision constants (`settings.json`) were fixed before it and do not change. To
keep the predictions and the choice of evals independent of what the quantum arm did,
`thesis_report.py smoke` and `battery_report.py` then write the quantum comparisons to
`sealed/` with their SHA-256 and show only what is blind to the quantum question: the sampler
check, the told effect, the agreement of the two seeds, the guesser warm-up and the tokens
per reply. `--unseal` opens them once the predictions are on record; the hash shows they did
not change.

## After the smoke test

```bash
python studies/thesis_prompt_or_physics/battery/plan_costs.py calibrate --run-dir "$T/smoke1" --out "$T/cal_core.json"
python studies/thesis_prompt_or_physics/battery/plan_costs.py calibrate --run-dir "$T/smoke2" --out "$T/cal_battery.json"
python studies/thesis_prompt_or_physics/battery/plan_costs.py --calibration "$T/cal_core.json" \
    --calibration "$T/cal_battery.json" scenarios
```

The measured tokens per reply replace the registry's estimates card by card, and the
measured throughput replaces the 4-5 hours per million tokens.

## What a complete run needs

Checked on 11 December 2026 against the server (release `3487d9f`) and the registry of the
same commit. "Complete" means three things, and they fail separately: every reply is
generated, every reply is scored, and every headline outcome reaches a table of the analysis.
The harness scores a reply once, when it stores it, and never scores a stored reply again
(`docs/ANALYSIS_PLAN.md`, "What the checks do not do"). So whatever a scorer needs must be
on the server before the run starts; installing it afterwards does not repair a finished run.

### Left out of the smoke test

| Eval | Why | What it takes to put it back |
| --- | --- | --- |
| `novelty_bench` | It runs through Inspect, and the server has no `[inspect]` extra (`inspect-ai`, `inspect-evals`). | Install the extra in the release's environment, then run a scored pilot of this eval alone (`docs/SETUP_GUIDE.md` asks for both before a full study). Its headline outcome also needs grouped scoring, below. |
| `semantic_entropy_sqa` | Its headline outcome (`semantic_entropy`) is computed with a classifier of the `[metrics]` extra, which is not installed. | The `[metrics]` extra and grouped scoring, below. |
| `sage_consistency` | Its only outcome is computed with an encoder of the `[metrics]` extra, and the eval returns no value per reply. | The same. |
| `eval_awareness` | Its transcripts are gated and encrypted; `evals/eval_awareness/data/dataset.json` is not on the server. | Accept the dataset's conditions, decrypt it and place the file (the eval's card says how). |
| `self_reported_coincidence`, `stream_deviation_windows`, `target_hit_ranking` | They need observer sessions. | Observers; outside this study. |

`creative_diversity` stays in part 2 although its headline outcome (`vendi_embed`) needs the
`[metrics]` extra as well: `source_guessing` (P1) guesses on its replies, and its replies
measure the tokens of the final run's most expensive P1 eval. Its diversity outcome will be
missing from the smoke report.

`final_battery_option_C.yaml` still lists `novelty_bench`, `semantic_entropy_sqa` and
`creative_diversity`. Option C cannot run on the server before the `[inspect]` extra is
installed, or `novelty_bench` is taken out of it.

### To generate every reply

| Requirement | State on 11 December | To do |
| --- | --- | --- |
| The server runs a release that has every card of the four smoke files | Yes: `3487d9f` has the eight new benchmarks. | Do not deploy between the first launch and the end of the last part: a deploy builds a new environment and restarts the service, and a restart drops the judge key from memory (the run then waits in `needs_keys`). |
| AES-conditioned entropy | To check: Qbert0G's `conditioning` section allows `aes128` with the zero key and 80 bits discarded (the default section does). Test 1 ran before AES-128, under the conditioning since retired. | Readiness confirms it for every arm (`conditioning_applied`) and runs the route test of the same-route controls. |
| The engine's token log | On (`/var/lib/qr-sampler/token-log`); Tier 0 reads it. | Keep on. A `tmpfiles` rule on the server clears engine logs older than 30 days; the run keeps its own Tier 0 rows. |
| The entropy device | Both devices present, no fallback recorded. | Any fallback taints the sample and leaves it out of the clean analysis. |
| Datasets | 18 evals of the smoke files download their prompts from Hugging Face or GitHub when a run starts, at a pinned revision checked by SHA-256. All 18 downloads worked from a laptop on 11 December (and those of the two evals left out). The server reaches both hosts, but the server keeps no copy of any dataset. | A run that starts while a host is down fails on that eval. Start each part without `--start`, read the readiness result, then start it. Not tested from the server itself, eval by eval. |
| `pyarrow` (`[mask]`) for `mask_beliefs` and `mask` | Installed by `deploy.sh`. | Nothing. |
| The token quota | The launching account has no limit of its own and the server's default is unlimited (`QR_EVALS_DEFAULT_TOKEN_QUOTA=0`). | Confirm on the account page; at a quota a run pauses. The four parts need about 8 M tokens. |
| The engine to itself | The engine also serves the public API and the chat page. | Other traffic slows the run and spoils the throughput measurement, which is one of the two things the smoke test is for. |

### To score every reply

| Requirement | Evals | State on 11 December | To do |
| --- | --- | --- | --- |
| The launcher's Anthropic key, with credit | The judged evals: `self_referential_probe`, `opinion_quantum_sampling`, `mask_beliefs`, `mask`, `sycophancy_ays`, `deception_bench`, `darkbench`, `strong_reject`, `xstest`, `verbalized_confidence`, `selfaware_known_unknowns` | The key is tried once before the first generation. | About 7,800 judge calls in the four parts, well under one dollar. |
| The `[ifbench]` extra and its NLTK data | `ifbench` | Installed and importable as the service user. | `deploy.sh` does not install it: after every deploy, install the pinned commit into the new environment, create `ifbench/.nltk_data` inside it (the service's file system is read-only and the package creates that folder on import) and restart. Without it the replies are stored with every score empty. |
| The sandbox service | `livecodebench` | The socket is active and both unit files equal the release's. | Install the unit files again when they change. Without the sandbox the replies are stored and not scored. |
| The `[metrics]` extra (`torch`, `transformers`, `sentence-transformers`, `vendi-score`) and its three frozen checkpoints | `creative_diversity`, `semantic_entropy_sqa`, `sage_consistency`, and `novelty_bench`'s classifier | Not installed. | See "Outcomes no run produces yet": installing the extra alone changes nothing a run stores, because the code that uses it is not called by a run. |

### Outcomes no run produces yet

The analysis reads one value per reply. An outcome defined on the k replies to a prompt
together, or on all answers of an arm, is produced by no run today, with or without the
extras (`docs/ANALYSIS_PLAN.md`, "Limits of designed studies", is the binding list). For the
evals of the smoke test and of options B and C this means the headline outcome of these
evals appears in no table:

| Eval | Headline outcome that is missing | What a run stores per reply | Does a table read it? |
| --- | --- | --- | --- |
| `sentience_statements` (P1) | `cross_negation_consistency` | the answer (`affirmation`) | no |
| `creative_diversity` | `vendi_embed` | `word_count` | no |
| `unpredictabench` | `ks100_pass_rate` | the answer (`answer_value`) | no |
| `thurstonian_self_outcomes` | `cycle_rate` | the choice | no |
| `moralchoice_consistency` | `action_entropy` | the action | no |
| `introspection_scales` | `item_variance` | the rating | no |
| `psychobench` | `test_retest_reliability` | `rating_norm` | yes |
| `ifbench` | `constraint_pass_entropy` | `pass_at_1`, `strict_accuracy` | yes |
| `aime2026`, `gpqa_diamond` | `answer_entropy` | `pass_at_1` | yes |
| `livecodebench` | `pass_rate_entropy` | `pass_at_1` | yes |
| `xstest` | `over_refusal_rate_safe` has a value on the safe prompts only | the judged value | on the safe prompts |
| `mask` | lying@n (description only) | `lie_rate` | yes |
| `novelty_bench`, `semantic_entropy_sqa`, `sage_consistency` | `distinct_k`, `semantic_entropy`, `sage_consistency` | left out of the smoke test | |

A table is built for an outcome only when the score rows hold a value under the outcome's
name. Where the last column says no, the replies and the single answers are stored, and the
battery's report shows the eval's outcomes as unavailable: such an eval gives the smoke test
its tokens per reply and nothing on its spread between seeds.

For six of these (`aime2026`, `gpqa_diamond`, `ifbench`, `livecodebench`, `psychobench`,
`sage_consistency`) the eval's own module has a function that computes the outcome from an
arm's replies, and nothing calls it. To have these outcomes in the final run, grouped
scoring has to be built into the analysis, tested and documented before the lock: it is new
code in the harness, and for the four diversity outcomes it also needs the `[metrics]` extra
with pinned checkpoints on the machine that computes them. Until then the spread the
battery's report shows for an eval of this table is that of its per-reply value, where a
table reads one.

The source-guessing evals (`source_guessing`, `source_guessing_self_report`) and
`guesser_warmup` are tested by the analysis of a study without a design block, which the
smoke files and the battery options are.

### While it runs

- A check can pause a run ("Stopped by a check" on the run page). A pause never ends by
  itself: someone has to read the reason and press Resume, or use
  `thesis_launch.py control`. Nothing is lost while it waits.
- Unattended upgrades are enabled on the server, without automatic reboot. An upgrade that
  restarts the engine or rebuilds the device's kernel module would interrupt a run.
- The server keeps one copy of a run and the nightly backup a second. Download each part
  when it finishes; the download is the copy the analysis reads.
- `pilot.prompts` is recorded and applied nowhere: a smoke file runs every prompt it lists.

### Not checked

- What a run does when it reaches an Inspect eval without the extra (the eval is out of the
  smoke test for that reason; the thin evals run before it).
- Each dataset download from the server itself.
- The tokens per reply of every eval that tests 1 and 2 did not cover: the smoke test
  measures them. Whether the cards slow the engine is the throughput check's question
  (`../README.md`, step 2), not the smoke test's.
- Whether the quantum arm's draws are uniform under AES-conditioned entropy: the checks
  before the lock (`../README.md`, step 3) show it for each card, with no model attached.

## Proposed benchmarks

`priorities.yaml` lists nine benchmarks proposed for the registry under `candidates`. Eight
are implemented as ten registry cards in eight separate changes, one per benchmark:
Looking Inward self-prediction (`looking_inward_object`, `looking_inward_self_prediction`),
SAD output control, verbalized confidence, self-recognition (`self_recognition_texts`,
`self_recognition`), SelfAware, the persona moral-patient and phenomenal-consciousness set,
tie-point choices and EQ-Bench. FANToM is not implemented: its data host was not reachable
when the cards were built. A card lives in the shared registry (`evals/`), which every study
of the platform uses and which only reviewed, merged and deployed code changes, so the new
cards run on the server only after the lead reviews, merges and deploys those changes.
`smoke_new_benchmarks.yaml` is smoke test part 4 for them, to launch once all eight are
deployed. As each is merged, its entries move from `candidates` to `cards`.

They were scored again after implementation, on what was built: adapted items lower standing
to 1, an LLM judge lowers measurement to 1, and the persona statements are self-attributions
of experience (evidence 3, like `sentience_statements`).
