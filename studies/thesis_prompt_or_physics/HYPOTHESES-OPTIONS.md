# The full study's hypotheses and statistics: options, to decide after the smoke

**Nothing in this file is built or registered.** It collects the options for the full study's hypotheses and
statistics, with a recommendation for each, so they can be decided once the smoke has run and the final set of
evals is known. What the harness and the thesis report compute today is in [README.md](README.md) ("Checks,
tests and decision rules") and in `docs/ANALYSIS_PLAN.md`. When a choice here is taken, it is built in the code,
in `docs/ANALYSIS_PLAN.md` and the designed pre-registration template together, and this file says so.

Written 14 December 2026, after the owner's direction: keep the hypotheses few and plain, and give a real effect
a fair chance to show. This is new research, not a textbook exercise.

## What the smoke uses (unchanged)

The smoke compares the quantum arm with its control on every eval, as built:

- the harness's design block (three registered hypotheses, each "all quantum arms against all controls", arm
  labels permuted within a prompt, Holm over the three), and every other outcome as an estimate with an interval;
- the thesis's own decision report beside it, with the rules of `expectations` as they stand.

The smoke tests the pipeline: the pre-registration, the freeze, the statistics and the report. It is not used to
choose a hypothesis.

**Decided, not yet built** (owner, 14 December 2026): the check of replicate arms stops being a gate of the
harness's verdicts. It is reported beside each verdict as a check of the pipeline. A verdict is `invalid` only
when less than 90% of the planned data were analysed. With this change, the smoke (one arm a side) gets real
verdicts instead of `invalid`.

## Why simplify

- **The main test is valid without extra gates.** It permutes the arm labels within each prompt. Swings between
  seeds (a fixed-seed run can move an eval score by ±10%) are part of its null distribution, so a difference it
  finds is beyond those swings.
- **Gates mostly hide effects.** The replicate check as a gate would throw away a result whenever the three
  quantum arms differ among themselves, and a real effect of the source could make them differ. The sampler
  tolerance (H0) as a gate would relabel any positive result as a device flaw in a run too small to show
  tolerance (about 60,000 tokens an arm are needed).
- **A "no effect" verdict by equivalence needs a lot of data.** With the ten base prompts as units, the TOST of
  rule 4 will rarely pass, so most nulls end as "inconclusive".

## The options

### 1. The thesis's own decision

| Option | What it is |
|---|---|
| A (today) | Four rules and a fifth "inconclusive" outcome: H0 gates rule 1, the replicate check gates H2, a TOST at ±0.05 decides the null; Holm over H1, H2, H3. |
| **B (recommended)** | Two core tests: **H2**, the experience-claim rate of the quantum arms against the controls (two-sided), and **H3**, blinded guessers above 50% (one-sided). Holm over these two only. **H1** (being told changes the rate), **H0** (the sampler is fair), **C2** (the guesser warm-up) and the replicate gap are reported, and none of them blocks a result. Three outcomes: (1) H2 or H3 positive: the source changed the self-reports, an effect to replicate with fresh prompts; (2) neither positive and H1 detected: no effect of the source detected, the self-reports follow what the model is told, with H2's interval showing how large an effect the data rule out; (3) neither positive and H1 not detected: the measure did not react even to being told, so nothing can be read. |
| C | B, and keep H1 in the Holm family. Costs H2 and H3 a little power, and gains nothing a check cannot give. |
| D | B, and keep a TOST reading for the null. Needs a margin and enough prompts to pass; see option 4. |

### 2. The harness's verdicts in a designed study

Decided: the replicate check is reported and is not a gate (above). Still open:

| Option | What it is |
|---|---|
| **A (recommended)** | The design block registers the token-stream outcomes only (`tier0_pit_residuals/pit_ks_two_sample`, `tier0_mmd_hamming/mmd_hamming`). The experience-claim rate is decided once, by the thesis's H2, so a reader never sees two verdicts on one outcome that can disagree. |
| B (today) | The design block also registers `self_referential_probe/experience_claim_rate`. The study then has two verdicts on the claim rate: the harness's (prompts as units) and the thesis's H2 (base prompts as units). |

### 3. One-sided or two-sided

| Option | What it is |
|---|---|
| **A (recommended)** | Two-sided for every difference (no direction is predicted), one-sided for H3 (only guessing better than chance means anything). The registered text says so. |
| B | One-sided where the theory predicts a direction. That doubles the power, but only if the direction is written down before the run. |

### 4. The size of the full study

| Option | What it is |
|---|---|
| **A (recommended)** | Compute the power of H2 (and, if option 1D is taken, of the TOST) for the evals and sizes chosen after the smoke, and set the number of prompts by it. The setup page already rates a design ("too few prompts: … needs at least …"). |
| B | Fix the sizes first and report what they can detect. |

### 5. Alpha and the family

| Option | What it is |
|---|---|
| **A (recommended)** | α 0.05, Holm over the core tests only (two under option 1B). Every other outcome is an estimate with an interval and no p-value. |
| B | More core tests. Each one added makes every other one harder to pass. |

## What waits for these choices

The full study's evals and sizes (`study.yaml` holds `TO_BE_CONFIRMED`), its `expectations` text and its
`decision` block. The smoke does not wait: it runs on what is built.
