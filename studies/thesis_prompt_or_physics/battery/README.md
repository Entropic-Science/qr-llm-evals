# The battery (thesis Experiment 4): priorities and costs

After the call of 7 December 2026 the thesis adds a fourth experiment: the registry's
standardized evals, so that the study does not rest on its own self-referential probes
alone. This folder ranks every eval (`priorities.yaml`) and prices study files and options
(`plan_costs.py`). It holds no study file of its own any more.

**What changed on 13 December 2026.** The owner decided the arms of the full study: three
quantum arms and three same-route controls on seeds 1, 7 and 42, AES-conditioned at a
discard of 88 bits. The battery runs on those same six arms, in the same study file
(`../study.yaml`). Which evals it holds, and at what sizes, is not decided: the template
carries a mark for that, and the server refuses to launch it while the mark is there. The
smoke test is one file, `../smoke.yaml`. The four smoke files and the two battery options
that used to be here are removed: nobody runs them, and their arms (one quantum arm and
two controls on seeds 7 and 42) are not the study's.

The order of work:

1. **Smoke test** (`../smoke.yaml`, from the web app): every functional eval on one quantum
   arm and the control on seed 1. It measures what the estimates guess (tokens per reply,
   the speed of a stream, replies cut at the token limit, replies the scorer could not
   read) and tests every step of a real study. `../README.md` is the runbook.
2. **Re-estimate** the full study from the smoke's measurements (below), choose the evals by
   priority, cost and what the smoke showed, and write them into `../study.yaml`.
3. **Confirm**: the owner confirms the evals and sizes, the mark is removed, and every
   researcher and stakeholder records their predictions before the full run.
4. **Full run**.

## Files

| File | What it is |
| --- | --- |
| `priorities.yaml` | The rubric, the scores and the reason for each score, for every eval of the registry and the one proposed benchmark that is not in it; the planning numbers (rates, the speed of a stream, measured reply lengths) |
| `plan_costs.py` | Tokens, GPU hours, dollars, raw bytes and draws of study files, the final-run options and the benchmark table; calibration from a run |
| `tests_run.yaml` | What the two test studies run before the call actually used and cost, beside the plan (`plan_costs.py table` and `totals`) |
| `battery_report.py` | A run's report of the comparisons that are blind to the quantum question (seed against seed, and a bent arm where a file has one) and its tokens per reply, with the quantum comparisons under seal |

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

The ten cards of the eight benchmarks that were proposed for this study are in the registry
now and are listed with the other evals. One proposal is not implemented (FANToM: its data
host was not reachable when the cards were built) and stays under `candidates`.

## The planner

```bash
python plan_costs.py estimate ../smoke.yaml ../study.yaml   # tokens, hours, dollars, bytes, draws
python plan_costs.py scenarios                              # the final-run options A to E on the study's arms
python plan_costs.py table --format md                      # every benchmark: status, smoke, final, cost, reason
python plan_costs.py totals --format md                     # the smoke and the final options
python plan_costs.py priorities --format md                 # the scores alone
```

`--format tex` writes the same rows for the thesis appendix. The options A to E are the
study's own evals (A), then the battery by priority class on the same arms (B: P1; C: P1
and P2; D: P1 to P3; E: every runnable eval at registry size). They are a way to see what
a choice costs, not a list anybody registered.

### How the running time is computed

A reply is a stream. The box measured 13.4 generated tokens a second for each of three
streams side by side (the canary run of 12 December 2026; readiness measures 15.6 for one
stream alone). How many streams a study keeps in flight follows from the runner's own
rule, which the planner reads from `cards/schedule.py`:

- The arms run side by side, and every arm has the same number of streams: the limit on
  requests in flight divided by the number of arms, rounded down. A stream takes its arm's
  next reply when its last one has ended. No reply waits for another arm or for a card; the
  quantum replies share the entropy server's two cards.
- **One quantum arm and one control (the smoke):** under a limit of 6, three streams each,
  six in flight; under 16, eight each.
- **Three quantum arms and three controls (the full study):** under a limit of 6, one
  stream each; under 12, two each. The study needs a limit of 6 or more.

The limit is `max_inflight` in `priorities.yaml` (`QR_EVALS_MAX_INFLIGHT` on the box;
`--max-inflight` on the command line). A study with more arms than the limit carries is
refused by the planner with the sentence the runner uses. The speed of one stream falls as
more streams share the engine, so the rate in `priorities.yaml` has to be the one measured
at the number of streams the study will have; the throughput measurement on the box gives
it, and until it is entered the running times below are too short.

### The numbers today

With the planning numbers of `priorities.yaml` (13.4 tokens a second per stream, a limit of
6 requests in flight, a draw of 4,800 bytes at a discard of 88 bits, the registry's
estimate of a reply's length except for the five evals the canary measured):

| File | Arms | Generated | Read | GPU time | Judge calls | Raw bytes read | Draws |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `../smoke.yaml` | 1 + 1 | 4.23 M | 3.56 M | 14.6 h | 4,620 | 65 GB | 4.23 M |
| `../study.yaml` as the template stands (experiments 1 to 3) | 3 + 3 | 10.24 M | 16.13 M | 35.4 h | 27,000 | 157 GB | 10.24 M |

Every number is an estimate. The two running times are six streams (three for each arm of
the smoke, one for each arm of the study) at the speed measured for three streams, so they
are too short until the speed at six streams is entered. Three evals with long reasoning (`aime2026`, `gpqa_diamond`,
`livecodebench`) are 0.9 M of the smoke's 2.1 M generated tokens per arm; they run last.
A draw is one request to the entropy server, one for every generated token of an arm that
draws there. The entropy server writes a provenance line for every draw and keeps a fixed
number of lines, so a study must make fewer draws than its log holds
(`docs/SETUP_GUIDE.md`).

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

## After the smoke test

Download the smoke's bundle from the web app (the run page or the study page; the bundle
without token records is enough here), unpack it and measure:

```bash
python studies/thesis_prompt_or_physics/thesis_report.py unpack --bundle <study_id>.tar.zst --out "$T"
python studies/thesis_prompt_or_physics/battery/plan_costs.py calibrate --run-dir "$T" --out "$T/cal.json"
python studies/thesis_prompt_or_physics/battery/plan_costs.py --calibration "$T/cal.json" scenarios
python studies/thesis_prompt_or_physics/battery/plan_costs.py --calibration "$T/cal.json" estimate studies/thesis_prompt_or_physics/study.yaml
```

The measured tokens per reply replace the planning numbers eval by eval (for an eval with
at least five replies), and the measured speed of one stream replaces the box's 13.4. The
speed is taken from the replies themselves (their tokens over their own durations), so a
smoke that ran four streams prices a study that runs three without a correction.

## What the smoke leaves out

`../smoke.yaml` names each eval it leaves out, with the reason. Today:

| Eval | Why |
| --- | --- |
| `eval_awareness` | Its dataset is gated and encrypted, and the file the operator would place is not on the server. |
| `novelty_bench` | It runs through Inspect, which fetches its dataset while the run is under way, and the server runs offline; its group outcome is not built. |
| `self_reported_coincidence`, `stream_deviation_windows` | They need a supervised session, and the smoke and the study run without observers. |
| `target_hit_ranking` | Shelved: no run can produce its outcomes (`cards/shelved.py`). |

`livecodebench` is in the smoke with a condition: its replies are scored in the sandbox
service of the server, which must be running with the current worker. If it is not, the
replies are stored without a score, the run pauses after enough of them, and a resume
scores them. It is the last eval of the file, so nothing waits behind it.

What every eval needs on the server (its dataset, packages, checkpoints, services) and what
a run produces for each of its outcomes is in `docs/EVAL_REQUIREMENTS.md`.

## Why the quantum comparisons were sealed, and what the smoke changes

The earlier plan ran every smoke on the control arms only, so that no quantum data on the
thesis prompts existed before the registration, and the two report scripts
(`thesis_report.py smoke`, `battery_report.py`) keep the quantum comparisons in `sealed/`
until the predictions of every researcher and stakeholder are on record.

The smoke now has a quantum arm, by the owner's decision, because it has to test the path a
real study takes. Two things follow, and both are written into the study's expectations:

- The smoke confirms nothing. One arm on each side has no replicate arms, so every
  registered hypothesis resolves to `invalid`, whatever the numbers are.
- The web app shows every table of a run to its host, the quantum comparisons included.
  Nothing there is sealed. Whoever wants the predictions to be independent of the smoke's
  numbers records them before the smoke's results are opened, or reads the smoke through
  the two report scripts, which seal.

The decision constants (`../settings.json`) were fixed before the smoke and are not changed
by it.
