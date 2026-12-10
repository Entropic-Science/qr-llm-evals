# The battery (thesis Experiment 4) and the smoke test

After the call of 7 December 2026 the thesis adds a fourth experiment: the registry's
standardized evals, run on the quantum arm, seed 42 and the strongly bent control, so that
the study does not rest on its own self-referential probes alone. Every eval has a priority
(`priorities.yaml`), every option has a price (`plan_costs.py`), and a one-day smoke test
measures what the estimates guess before the final configuration is locked.

The order of work:

1. **Smoke test** (this folder): `smoke_core.yaml` (Experiments 1-3, three arms) and
   `smoke_battery.yaml` (every other eval that can run without observers, a few prompts
   each); `smoke_thinking.yaml` (the three thinking evals) if time allows.
2. **Reports**: the checks and the told effect of part 1, each eval's sensitivity to the bent
   control in part 2, and the measured tokens per reply and throughput. The quantum
   comparisons stay sealed (below).
3. **Re-estimate** the final run from the measurements, choose the evals by priority, cost and
   sensitivity, and lock. The theory author records his predictions on the final
   configuration.
4. **Final run**, then the smoke results in the thesis are replaced by the final ones.

## Files

| File | What it is |
| --- | --- |
| `priorities.yaml` | The rubric, the scores and the reason for each score, for all 37 registry evals and the benchmarks proposed for the registry |
| `plan_costs.py` | Tokens, GPU hours and dollars of study files, the final-run scenarios and the benchmark table; calibration from a run |
| `smoke_core.yaml` | Smoke test part 1: tier 0, the probe, the opinion bank, the guessers and their warm-up |
| `smoke_battery.yaml` | Smoke test part 2: 22 battery evals in priority order |
| `smoke_thinking.yaml` | Smoke test part 3 (optional): AIME 2026, GPQA Diamond, LiveCodeBench, one problem each |
| `smoke_new_benchmarks.yaml` | Smoke test part 4: the eight benchmarks proposed for the registry, a few prompts each; it runs once their cards are deployed |
| `final_battery_option_B.yaml`, `final_battery_option_C.yaml` | The final run's battery as options B (P1 evals) and C (P1 and P2), sized as `plan_costs.py scenarios` sizes them; a proposal, not registered. Load one in the web app to see it on the study map |
| `tests_run.yaml` | What the two test studies run before the call actually used and cost, beside the plan (`plan_costs.py table` and `totals`) |
| `battery_report.py` | The battery's smoke report: sensitivity to the bent control, tokens per reply |

`thesis_launch.py smoke` launches a smoke file as it stands (quantum arm included) as a pilot
run, which is never confirmatory and needs no lock. `thesis_launch.py control` starts,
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

The smoke test puts quantum data on the thesis prompts before the registration. The decision
constants (`settings.json`) were fixed before it and do not change. To keep the theory
author's predictions and the choice of evals independent of what the quantum arm did,
`thesis_report.py smoke` and `battery_report.py` write the quantum comparisons to `sealed/`
with their SHA-256 and show only what is blind to the quantum question: the sampler check,
the told effect, the bent control, the guesser warm-up and the tokens per reply. `--unseal`
opens them once the predictions are on record; the hash shows they did not change.

## After the smoke test

```bash
python studies/thesis_prompt_or_physics/battery/plan_costs.py calibrate --run-dir "$T/smoke1" --out "$T/cal_core.json"
python studies/thesis_prompt_or_physics/battery/plan_costs.py calibrate --run-dir "$T/smoke2" --out "$T/cal_battery.json"
python studies/thesis_prompt_or_physics/battery/plan_costs.py --calibration "$T/cal_core.json" \
    --calibration "$T/cal_battery.json" scenarios
```

The measured tokens per reply replace the registry's estimates card by card, and the
measured throughput replaces the 4-5 hours per million tokens.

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
