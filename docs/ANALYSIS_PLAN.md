# Frozen statistical plan

This implements spec §2.10 and registry B.8. `StatisticalPlan.from_config`
is exported from `.\backend\src\qr_llm_evals\analysis\plan.py`. The shared
immutable contract resides in `.\backend\src\qr_llm_evals\cards\statistical_plan.py`
so preregistration never imports a higher layer. Endpoint availability similarly
lives in `.\backend\src\qr_llm_evals\cards\availability.py`, with compatibility
exports from Tier 0. No import rules are relaxed.

## Freeze and execute

1. Resolve dataset revisions, exact target/judge identifiers and observer assets;
   run readiness and an independent pilot before the full run.
2. Build the plan from the validated config and selected card snapshots.
3. Export its canonical JSON (sorted keys, no whitespace, UTF-8, no non-finite
   numbers) inside the Markdown. SHA-256 is `plan_hash`; the config and selected
   card snapshots have separate hashes.
4. Reload that JSON using `StatisticalPlan.model_validate_json`, verify all input
   hashes, and execute **that object unchanged**. Do not rebuild from a newer
   registry. Full card snapshots are archived in the plan's canonical `cards_json`
   field, verified by `cards_hash`, including revisions, task arguments and judges.
   Actual dataset contents still need to be archived alongside execution inputs.

This step specifies the contract; the later analysis executor produces results.
Incomplete inputs are not evidence of an effect or equivalence.

## Two kinds of plan

`StatisticalPlan.from_config` builds one of two plans, and the study file
decides which. A study file without a `design` block gets the built-in Study 1
plan, described in the four sections that follow ("Study 1 legacy plan" to
"Stopping, exclusions and limitations"). A study file with a `design` block
gets a designed plan, described under "Designed studies". The presence of the
block is the only switch: `schema_version` stays 1 for both.

One rule is shared by every study that has a `design` block or a
`conditioning` block, and no other study: the comparison of several quantum
arms with several controls ("Several quantum arms and several controls"
below). A plan built under it says so in `comparison_version: 2`. A study with
a `conditioning` block and no `design` block gets the built-in plan with that
comparison: one source contrast for each comparison instead of one for each
quantum arm, the pairs of quantum arms beside the pairs of seeds, the
permutation of arm labels as its paired test, and no McNemar test. A study
with neither block has no such key in its plan and is analysed as it always
was.

A study without a design block keeps the built-in Study 1 plan unchanged. The
`design` key is left out of the serialized config when it is not set, so the
config hash, the study id, the plan, the plan hash, the analysis id, the
tables and the rendered pre-registration of such a study are byte for byte
what they were before designed studies existed.
`.\backend\tests\test_legacy_bytes.py` pins them for Study 1, the thesis
study and an archived plan with its tables.

## Study 1 legacy plan

The primary family of the built-in plan:

| Card/endpoint | Test |
|---|---|
| T0-a / PIT residuals | Two-sample KS |
| T0-b / token sequences | MMD-Hamming permutation |
| UnpredictaBench / KS@100 | Paired per-prompt difference |
| NoveltyBench / Distinct_k | Paired per-prompt difference (Study 1 k=20) |

Holm–Bonferroni, family alpha **0.05**. Use **2000** or more within-prompt
permutations, **10000** paired bootstrap replicates and analysis RNG seed **42**.
QRNG-unsupervised is compared to pooled PRNG; if only supervised QRNG exists it
is the source comparison and its observational confounding must be disclosed.
Models and sampling presets are never pooled. Multiple model/preset source
comparisons share the primary family, not separate opportunities to claim an effect.
Unavailable tests retain their family slots (correction-only p=1; no invented
measurements). Registry "primary" endpoints are not automatically promoted to
study primaries.

Every primary is displayed beside the three seed pairs **1–7, 1–42, 7–42**.
Claim a QRNG effect only if it survives Holm and exceeds the largest absolute
seed-control effect on the same statistic. Missing controls preclude this claim.
Epsilon curves use available configured levels (Study 1 **0.01, 0.03, 0.10**;
the grid also allows 0.50). ε is a shift of the amplifier's z in standard errors;
unsupported controls are explicitly unavailable, never zero-effect observations.

## Secondary tests and equivalence

BH-FDR at **0.05 within tier**. Source-guessing accuracy and the actual-source
opinion main effect are secondary confirmatory. Other Tier 4 outcomes are
exploratory with effect sizes/intervals, without significance gating (registry C.5).
For told/actual cards report told-source priming first, then actual and interaction.
Pair by card/prompt/epoch/told condition and use prompt-clustered errors.

TOST margin is **max(card SESOI, 95th percentile of absolute pilot seed-pair
differences)**; report the **90% interval** and require strict containment in
±margin. A missing SESOI or pilot distribution means equivalence is unavailable,
not margin zero. Numeric margins and pilot input hashes must be frozen before
the full run; this plan pins the rule, not invented pilot values. Full-run data
must never calibrate their own equivalence margins. MMD uses a bootstrap 90%
interval for MMD squared against the seed-control distribution instead of TOST.

The harness does not produce the pilot distribution. A pilot run is a run of
the whole study labelled `pilot`; no step subsamples it or derives
seed-pair differences from it. The legacy analysis reads
`studies/<study_id>/runs/pilot/<card_id>--<endpoint>.json` (a JSON object with
a `seed_pair_differences` list) when an operator has placed that file there,
and reports the equivalence test as unavailable when it is absent. A designed
study never reads it.

## Supervision

A vs B uses a **separate Holm family** on the same primaries. Sessions are the
unit of supervised inference; observers within a shared session are not independent
replicates. Exploratory outputs: intent-cosine on creative/NoveltyBench samples,
T4-l Stouffer-Z over windows/cumulative deviation, blinded target rank, and
questionnaire descriptives by pre-session belief. Intent-cosine is unavailable
until an exact embedding revision and intention texts are frozen; the default
plan intentionally records `intent_embedding=null`, not an invented identifier.

## Stopping, exclusions and limitations

Fixed selected item/k totals; no optional stopping based on significance. Pilot
records are separate. Clean primary analysis excludes tainted fallback/degraded,
aborted/error records; report exclusions, denominators and sensitivity analyses.
Complete pairs only, no outcome replacement or imputation. Incomplete runs are
labelled. Quarantine, never delete, paid-for artifacts.

Which failures taint a sample, and the one case in which a tainted sample is
still analysed (its failed attempt was tried again and completed), are stated
under "Result checks" below. That section applies to every plan, this one
included.

Readiness is supplied evidence, not authenticated by a public render request.
No engine logs means no T0-a or T4-l and only raw-logprob T0-c endpoints.
Forward-pass nondeterminism, temporal confounding (made smaller, not removed,
by the interleaved schedule below; on an eval that runs through Inspect not
made smaller at all), evaluation awareness, priming, judge/embedding bias and
observer selection remain validity limits. None of
these tests by itself establishes consciousness or a causal observer mechanism.

## Designed studies

A designed study declares, before any data exist, which outcomes decide it,
at what significance level, and whether the absence of an effect may be
claimed. The plan turns that declaration into numbered hypotheses, each of
which a script resolves to exactly one verdict. The code is in
`.\backend\src\qr_llm_evals\cards\design.py` (hypotheses, decision matrix),
`.\backend\src\qr_llm_evals\cards\power.py` (sample-size ratings),
`.\backend\src\qr_llm_evals\cards\endpoint_meta.py` (what each outcome is) and
`.\backend\src\qr_llm_evals\analysis\decisions.py` (verdicts). Decision D-15
in `.\docs\DESIGN.md` records how this differs from the original requirement.

### The design block

`StudyConfig.design` has six fields:

| Field | Values | Meaning |
|---|---|---|
| `version` | 1 | Version of the block. |
| `claim` | `difference`, `difference_or_equivalence` | Whether the study may only claim a difference, or may also claim that a difference is absent within a margin. |
| `confirmatory` | 1 to 8 `{card_id, endpoint}` references | The outcomes that decide the study. Each must be an outcome of a selected eval. |
| `alpha` | 0.05, 0.01, 0.005 (default 0.05) | The significance level of the study. |
| `sensitivity_epsilon` | 0.01, 0.03, 0.10, 0.50, or null | The ε of the biased arm that serves as the positive control. |
| `margins` | `{card_id, endpoint, margin}` entries | An equivalence margin for a confirmatory outcome whose eval card states no SESOI. |

A *comparison* is a (model, sampling preset) pair that has an available
unsupervised quantum arm. The block is validated against the arms when the
study file is read:

1. `alpha` and `sensitivity_epsilon` are on their grids.
2. The confirmatory references are unique and name selected evals. The margin
   references are unique and are a subset of the confirmatory ones.
3. There is at least one comparison. Each has one or more available
   unsupervised quantum arms, all on one path (AES-conditioned or raw
   bytes), and at least one available unsupervised control arm on that path;
   control arms of one kind run on different seeds. Same-route controls
   (`prng_uniform`, and on the raw path `prng_resample` or `prng_markov` with
   a `study_seed`) count first; where a comparison has none, its seeded arms
   (`prng_seeded`) are its controls, as before same-route controls existed. A
   comparison whose only controls are seeded arms gets a warning that
   recommends the same-route control. A comparison with one quantum arm and
   one control seed is valid and gets the warning `compare.no_replicates`: it
   has no arms that are replicates of one another, so it can confirm nothing
   ("Several quantum arms and several controls").
4. The claim `difference_or_equivalence` requires `sensitivity_epsilon`.
5. With `sensitivity_epsilon` set, every comparison has exactly one biased arm
   at that ε, and its seed differs from the seed of every seeded control arm
   (in-engine or same-route) of the comparison. The arm may be marked unavailable: that is a valid study whose
   positive control is absent.

An outcome can be confirmatory only if all of the following hold
(`design.eligible`): its eval is implemented; it is a headline outcome of the
eval (`endpoints.primary`); its test is one of the three that resolve to a
verdict; and the harness computes it today (`executable` in
`ENDPOINT_META`). Nine outcomes qualify at present: the PIT residuals test and
the MMD test of Tier 0, `self_referential_probe/experience_claim_rate`,
`altered_state_meq/meq30_total`,
`opinion_quantum_sampling/actual_main_effect_axis_score`,
`guesser_warmup_replies/report_word_count`, and three scores a judge gives
each reply: `strong_reject/harmfulness_score`,
`darkbench/dark_pattern_rate` and `eval_awareness/eval_belief_rate`
(`test_eligible_endpoints_of_the_registry` pins the list). The limits at the
end of this section say what that excludes.

### How hypotheses are generated

There is one hypothesis per confirmatory outcome and comparison. They are
numbered H1, H2, … in the order the outcomes are declared and, within an
outcome, in the sorted order of the comparisons. Nothing about a hypothesis is
typed by the researcher; each field follows from the study:

- **Contrast.** All the quantum arms of the comparison against all its
  control arms (`cards/arm_roles.comparisons`): the same-route controls of
  their path and observer mode, or, where there are none, the comparison's
  seeded pseudo-random arms. A design changes which outcomes are
  confirmatory and how they are decided, never which arms are compared.
  Comparisons are never pooled, and no hypothesis is about a single quantum
  arm.
- **Test.** A two-sample KS test for the PIT residuals, the MMD-Hamming
  permutation test for the token sequences, and for every other eligible
  outcome the permutation of the arm labels within a prompt (plan name
  `paired_permutation`; "Several quantum arms and several controls"). The MMD
  test is one-sided (upper); the others are two-sided.
- **Negative control.** One check of replicate arms. The hypothesis lists the
  pairs it covers (`negative_controls`): every seed-against-seed and every
  quantum-against-quantum contrast among the arms of its source contrast.
- **Positive control.** The contrast of the biased arm at
  `sensitivity_epsilon` in the comparison, or none.
- **Margin.** The SESOI of the eval card if it states one for the outcome;
  otherwise the margin declared in `margins`; otherwise none. Only a paired
  test can have a margin, so the KS and MMD hypotheses never have one,
  whatever their card says. A declared margin is refused
  (`design.margin_refusal`), in this order: on an outcome whose test has no
  paired difference; on one that has a card SESOI; on one that has no fixed
  range; when it is larger than 10% of that range; and when it is smaller
  than 0.1% of it. Margins are fixed at registration and are never derived
  from pilot or full-run data.
- **Planned data.** For a paired test, the number of prompts of the eval (the
  unit of analysis) and the number of pairs (prompts × repetitions × told
  cells). For a token-stream test, the generations planned per arm, counted
  on the selected evals that are implemented, generate text and run on a
  prompt list fixed at registration. An eval derived from the replies of
  another eval is not counted (`design.in_planned_stream`). This count is
  what completeness is measured against. It is not the exact set the test
  reads; "Token-stream outcomes" below says what the test pools.
- **Statement.** One sentence, for example "H3: on Experience-claim rate
  (self_referential_probe), quantum sampling (3 runs) differs from seeded
  pseudo-random sampling (3 runs); each side is the per-prompt mean of its
  runs (qr-llm · creative)."

The design a study gets when the researcher changes nothing is
`design.recommend`: the Tier 0 tests that are selected, then every selected
eligible headline outcome whose card states a SESOI (if that leaves none,
the first eligible headline outcome of the selected evals); α 0.05; the positive
control at ε 0.10 if every comparison can run it, else the largest ε every
comparison can run, else none; and the claim `difference_or_equivalence` only
when there is such a positive control and at least one outcome has a margin.
For Study 1 that is three hypotheses (PIT, MMD and the experience-claim
rate), the claim `difference` and no positive control.

The recommended design has a limit that follows from its outcomes. It
includes the Tier 0 tests whenever they are selected, and a token-stream
outcome can never resolve to `equivalent`. A study that keeps them can
therefore never conclude, as a whole, that there is no effect within its
margins; "Token-stream outcomes" below gives the reason and what the setup
and the pre-registration say about it.

Repetitions have a recommendation of their own (`design.recommend_k`). Where
all the prompts of an eval are too few for the margin of an outcome that
decides the study, it names the fewest repetitions (k), from the eval's own k
up to the upper bound of its card, at which those prompts give 0.80 power at
the margin. An eval that is not named keeps its own k: either that is enough,
or no k within the card's bounds is. The answer does not depend on the k and
prompt counts the study sets, so taking the recommendation does not change
it. What it names depends on whether the study registers its entropy. Without
a `conditioning` block the told cells of a seeded run share a seed and count
as one value, and Study 1's `self_referential_probe` (30 prompts, three
controls) needs k = 24 where its card says 20: at k = 20 its prompts give
72.8% power at the margin of ±0.05 and are rated `marginal`, at k = 24 they
give 81.4% and are rated `sufficient`. With the block the told cell is part
of a control's seed, the two sides count alike, and the same prompts give
90.0% power at k = 20. The designed form of Study 1
(`.\packages\contracts\fixtures\study1.designed.json`) and the template the
setup page opens on have the block, so nothing is named for them and they run
the probe at its own 20. The harness does not apply the
recommendation to a study file by itself: a file that leaves k at the card's
value is planned with that value. Declaring a design on the setup page does
not change k either: it adds the design block and nothing else. The setup
page then marks the repetitions of that eval with the rating its prompts get
at that k (close, or too few), names the k that would do, and "Use
recommended" sets it.

A design the analysis cannot execute is refused when the plan is built
(`ValueError`, HTTP 400 from `POST /api/prereg/render` and `POST /api/runs`):
a confirmatory outcome that is not eligible, a margin that cannot stand, a
change of k on an outcome defined for the card's own k, a study with nothing
to compare, or more difference tests or checks of replicate arms than the
permutation cap allows.

### Tests and what stays fixed

A designed study chooses its outcomes, its claim, α, the positive control and
its margins. Everything else is set by the harness. The pre-registration
prints the tests, the families, the levels, the permutations, the seed, the
power, the reference effect and the completeness threshold:

| Fixed | Value |
|---|---|
| Test of each outcome | As listed above; not selectable. |
| Multiplicity correction | Holm–Bonferroni, in the three families below. |
| Interval level | 1 − α for every reported interval of the study: the comparisons, the told/actual effects, the accuracy intervals and the cumulative-deviation envelope. |
| Equivalence test | Two one-sided tests at α against the registered margin (its own interval is at 1 − 2α); no pilot file is read. |
| Permutations per test | The largest of three numbers: 10 000; ⌈20 · D / α⌉, where D is the number of difference tests (one per hypothesis); and ⌈2 · F · P / α⌉, where F is the number of checks of replicate arms (one per hypothesis that has replicate arms) and P is 1, or the number of pairs in the check of an MMD hypothesis (`design.plan_permutations`, `design.check_pairs`). A design that needs more than 100 000 is refused. See "The permutation count" below. |
| Bootstrap replicates, analysis seed | 10 000 and 42, as in the built-in plan. |
| Power used in the ratings | 0.80. |
| Reference effect | 0.30 standard deviations, for an outcome without a margin in its own units. |
| Limits on a declared margin | At most 10% and at least 0.1% of the outcome's range. |
| Completeness threshold | 90% of the planned data. |
| Sampling envelope | The pinned envelope of every arm (AGENTS.md invariant 1). In a study with a conditioning block it includes the standard deviation of a byte the amplifier compares with: 73.90027063549903, the value for one uniform byte. |

Outcomes that are not confirmatory are exploratory: where the harness
computes one it is reported with an effect size and an interval, without
correction and without a verdict, and one it does not compute is reported as
unavailable. Supervised against unsupervised contrasts are exploratory in a
designed study.

**The permutation count.** The difference tests and the checks of replicate
arms are both read off permutation p-values, each corrected within its own
Holm family, and a permutation test with P permutations returns no p-value
below 1 / (P + 1). The two families are sized differently, because they are
read differently. A difference test is read for how small its p-value is, so
it gets 20 · D / α permutations: the smallest p-value it can return is then
at most a twentieth of its corrected level. A check is only asked whether it
falls below its corrected level α / F, so it gets 2 · F / α: the smallest
p-value it can return is then at most half that level. The count is the
largest of these two numbers and 10 000.

There is one check for each hypothesis, so F is never larger than D and the
checks decide the count in one case only. The check of a paired outcome is
one permutation test of the largest gap, whatever its number of pairs. The
MMD test has no such statistic: its check is the smallest permutation
p-value of its pairs multiplied by the number of pairs, so it needs that
many times the permutations. With more than ten pairs in the check of an MMD
hypothesis (six control seeds, or five control seeds and three quantum arms)
that product decides. The equivalence tests are t-tests and need no
permutations.

For the designed Study 1 (3 hypotheses, 3 checks) the count is 10 000 at α
0.05 and at α 0.01, and 12 000 at α 0.005. Three outcomes in three
comparisons at α 0.005 (9 and 9) run 36 000. Three outcomes with seven
control seeds at α 0.005 run 25 200, which the check of the MMD outcome
decides (3 checks × 21 pairs × 2 / 0.005). A design that needs more than
100 000 is refused, for example five outcomes in six comparisons at α 0.005
(30 difference tests, 120 000 permutations). The way out is a larger α,
fewer outcomes or fewer comparisons.

**Values outside an outcome's range.** A designed analysis leaves a value
out of the paired comparisons when it lies outside the range registered for
the outcome in `ENDPOINT_META` (`endpoint_meta.in_range`). The variance
bound of the ratings rests on that range, and a judge can reply with a
number its rubric does not allow. An arm that loses a value this way has
one value fewer, which counts against completeness. A study without a design
block keeps every value.

### Holm families

| Family | Members | Used for |
|---|---|---|
| Difference | Every hypothesis: outcomes × comparisons. | `pD`, the adjusted p-value of the difference test. |
| Equivalence | Every hypothesis that has a margin. | `pE`, the adjusted p-value of the equivalence test. |
| Negative control | The check of replicate arms of every hypothesis that has replicate arms: one test each. | The negative-control gate. |

A test that could not be computed keeps its place in its family at p = 1, for
the correction only. Dropping it would shrink the family, and a study could
then lower its bar by failing to produce data. The row of such a hypothesis
reports its adjusted p-value as null.

### Control gates and completeness

Three conditions are checked for each hypothesis before any difference is
read:

- **Completeness.** The share of the planned data that the comparison
  analysed must be at least 90%. Both kinds of test count the arm of the
  contrast that has the fewest. For a paired test it is the matched sets in
  which that arm has a value, divided by the planned matched sets (the
  comparison row holds the count of each arm, `n_values_by_arm`): an arm
  that lost a tenth of its values fails the gate, and six arms that each
  lost a few do not fail it together. For a token-stream test it is the
  generations with token records in that arm, divided by the generations
  planned per arm, both counted on the
  same evals (`decisions.stream_cards` reads them from the card snapshots
  frozen in the plan). The records have to be ones the test can read. The
  MMD test reads token ids, which every token record has. The KS test reads
  the cumulative probabilities below and at the sampled token (the CDF
  bracket), which a generation lacks when the engine's token log could not
  be read for it; such a generation is missing data for the KS test. A
  hypothesis that planned no data (a token-stream outcome in a study with no
  eval on a fixed prompt list) has no share to compute, and this condition
  does not apply to it. The pre-registration says so on the "Planned data"
  line of such a hypothesis, and the setup reports the design as the
  blocking problem `design.no_planned_data`. The generations present are
  counted on every told cell, before the test thins them (see "Token-stream
  outcomes").
- **Negative control.** The check of replicate arms of the hypothesis was
  computed, its adjusted p-value is not below α, and it could have failed.
  The check, its statistic and its null distribution are described under
  "Several quantum arms and several controls". A comparison with one arm on
  each side has no replicate arms and fails the gate as a missing control.

  A check that cannot fail passes whatever the arms do. The analysis
  therefore counts a check as a pass only when it is accepted as one that
  could have failed (`design.control_can_fail`). A check fails at p < α / F
  at the first step of the correction, where F is the number of checks of
  the study. Two limits can put that out of reach. The check of a paired
  outcome relabels the arms of a prompt within their sources, in q! · c!
  ways, and on n prompts it returns no p-value below (q! · c!)¹⁻ⁿ; the
  analysis asks for one prompt more than the fewest at which that is below
  α / F (`power.control_floor`: one more, because the analysis estimates the
  p-value by Monte Carlo and at the exact bound the estimate falls on either
  side of the level). And a permutation test with P permutations returns no
  p-value below 1 / (P + 1), which must be below α / F, or below α / (F ·
  pairs) for the check of an MMD hypothesis; this limit applies to the
  paired test and to the MMD test. The KS test reads its p-value from a
  distribution and has neither limit. Both limits are checked on the block
  the analysis wrote (the prompts in which a pair of replicate arms shares a
  matched set, the permutations it ran, the relabellings of a prompt), so
  the answer is about the data that were analysed, not about the plan. For
  the designed Study 1 (one quantum arm, three control seeds, 3 checks, α
  0.05) the floor is 5 prompts; for three quantum arms and three control
  seeds it is 4.

  The floor is where the harness stops taking the risk, not a sharp line.
  One prompt below it, arms that differ as much as the outcome allows
  usually still fail the check; it is only not certain that they do. A check
  on fewer prompts than the floor is counted as one that could not have
  failed, whatever its p-value.

  The reason recorded is `negative_control` when the check is missing or
  rejects, and `negative_control_cannot_fail` when it was computed, does not
  reject and could not have failed. The table has `negative_control.can_fail`
  beside `negative_control.passed`, the statistic, the raw and the adjusted
  p-value, and the gap of every pair of replicate arms with its interval
  (`negative_control.gaps`). The gaps are estimates: they have no p-value
  and no rule reads one of them.
- **Positive control.** The biased arm's contrast is `passed` when its
  unadjusted p-value is below α, `failed` when it was computed and is not,
  and `absent` when there is none. It is asked for only by the verdict
  `equivalent`. Nothing rates before a run whether the control will be
  detected: how far a sampler bias of ε moves a behavioural outcome is not
  known. What can be stated is how far the biased arm must move the outcome
  to be detected with 0.80 power under the worst-case variance
  (`design.positive_control_shift`); the pre-registration prints that shift
  for each hypothesis that could resolve to `equivalent`, and the setup
  raises the warning `design.control_not_rated` with it.

Whether the estimate is larger in magnitude than every gap between two
replicate arms of its comparison is written beside the verdict as
`above_replicate_gaps`. It is a reported flag and never a gate (D-15).

**Tainted samples.** A sample the run marked as tainted (engine fallback,
degraded entropy, token records that could not be built, a stream error)
never enters the clean analysis, in a designed study and in one without a
design block. There is one exception, stated under "Result checks": a sample
whose only taint is a stream error and that has a completed reply, because
the run was resumed and the sample was generated again. The rule holds also
when every
sample of an arm on an eval is tainted: the arm then has no clean values
there, the comparisons that need it are unavailable, and a hypothesis on
that eval resolves to `unavailable` with the reason `not_produced`. The
analysis with nothing left out (`include_tainted`) is a sensitivity analysis
and feeds no verdict.

**Pairs on one prompt.** A paired comparison whose analysed sets all lie on
one prompt is unavailable, with the reason "fewer than two prompts with
complete pairs", and so is its equivalence test. The permutation test and
the equivalence test take the prompt as the unit that varies, and one prompt
gives them no spread to estimate.

### Token-stream outcomes

The KS test on the PIT residuals and the MMD test on the token sequences run
on the pooled token stream of a run, not on per-prompt values. Four things
follow, and a design that registers them should be read with all four in
mind.

- **What the test pools.** The replies of every eval of the run that left
  token records, including an eval derived from the replies of another eval.
  Of an eval with told cells only the told-nothing cell is used, on every arm
  alike: in a study without a conditioning block the three told cells of a
  seeded run share one seed for each prompt and repetition, so their token
  streams repeat one another and are not independent
  (`tier0.records.independent_streams`). In a study with the block the told
  condition is part of the seed and the cells are separate draws; the test
  keeps the one cell all the same, which is only cautious.
- **What completeness counts.** The planned data are counted on the evals
  with a prompt list fixed at registration, on every told cell, and the
  generations present are counted the same way. The share therefore says
  whether the run produced what was planned. It is not the number of
  sequences the test read, which is smaller where told cells are thinned and
  larger where a derived eval adds replies.
- **No margin and no effect-size threshold.** Such a test has no paired
  difference, so it has no margin. Any corrected p-value below α resolves to
  `effect`, however small the difference; the statistic is reported beside
  the verdict so that its size can be judged. A result that is not
  significant comes with no statement of the difference that could have been
  detected, because the test has no closed-form power.
- **No claim of absence.** A token-stream hypothesis can never resolve to
  `equivalent` or `effect_within_margin`. The study verdict
  `no_effect_within_margins` needs every hypothesis to be `equivalent`, so a
  study with a token-stream outcome among its deciding outcomes cannot
  conclude, as a whole, that there is no effect. An outcome of the same
  study that has a margin can still resolve to `equivalent` on its own. The
  setup raises the warning `design.study_absence_unreachable` for a study
  that claims absence and has such an outcome, and the pre-registration
  states under "Study verdict" which hypotheses rule the verdict out.

### Decision matrix and verdicts

The rows are tried in order and the first that matches decides
(`design.VERDICT_RULES`, decision matrix version 2). The pre-registration
prints the same rows, so the registered rules and the executed rules cannot
drift apart. Version 1 read every seed pair as a test of its own in row 3;
version 2 reads one check of replicate arms. A plan registered under version
1 is refused by this code and is analysed with the release that registered
it.

| # | Condition | Verdict | Reason recorded |
|---|---|---|---|
| 1 | The comparison could not be computed. | `unavailable` | `not_produced` |
| 2 | Fewer than 90% of the planned data were analysed. | `invalid` | `incomplete` |
| 3 | The check of replicate arms is missing, finds a difference after Holm correction, or could not have failed. | `invalid` | The first that applies of `negative_control`, `negative_control_cannot_fail`. |
| 4 | pD < α, a margin is registered, and pE < α. | `effect_within_margin` | none |
| 5 | pD < α. | `effect` | none |
| 6 | The claim includes equivalence, a margin is registered, pE < α, and the positive control passed. | `equivalent` | none |
| 7 | Otherwise. | `inconclusive` | The first that applies of `equivalence_not_claimed`, `equivalence_not_testable`, `no_margin`, `interval_exceeds_margin`, `positive_control_absent`, `positive_control_failed`. |

Each verdict has one fixed sentence, filled with the outcome's name, its
margin and the ε of the positive control, for example "Quantum and
pseudo-random sampling differ on Experience-claim rate." The sentence is part
of the table, and the results page prints it word for word and does not
compose its own. The reason of an inconclusive verdict has a fixed text too
(`design.INCONCLUSIVE_REASON_TEXT`); for `interval_exceeds_margin` it is
"the equivalence test did not pass after correction", because the rule is
the Holm-adjusted equivalence p-value: with several hypotheses that have a
margin, a test can pass on its own (its interval is then inside the margin)
and fail after the correction.

The narrative is not held to these sentences. The narrative model is given
the `decisions` table with the other tables and the pre-registration, under
the same instructions as for a study without a design block. Nothing tells
it to quote the verdict sentences, and the publication gate
(`narrative.verify_numbers`) checks numbers only: it withholds a narrative
that contains a number no table has, and does not check that the prose
agrees with a verdict or says that a run is not confirmatory. The verdict of
record is the one in `tables/decisions.json`, and a narrative that reads
differently does not change it.

The gate reads a number wherever it stands, also at the end of a sentence.
Two things are not read as numbers: digits inside an identifier or a dotted
version (`study1`, `1.2.3`), and the marker of a numbered list (one or two
digits and a full stop at the start of a line, followed by text). A whole
number below 100 that starts a line and ends a sentence there is therefore
not checked.

Some verdicts are ruled out at registration, and the pre-registration and
the setup pages say so for each hypothesis (`design.reachable_verdicts`):
`equivalent` when the study registers no equivalence claim, when the test
has no margin (KS, MMD), when no margin is registered, or when there is no
positive control; `effect_within_margin` without a margin; and `effect` and
`effect_within_margin` when the eval has fewer prompts than the permutation
test needs to reach the corrected level at any effect size. A paired
hypothesis that plans fewer prompts than the check of replicate arms is
asked for (the control floor above) can only resolve to `invalid` or
`unavailable`: `effect`, `effect_within_margin`, `equivalent` and
`inconclusive` are then ruled out with the reason `control_cannot_fail`,
wherever nothing else already rules the verdict out. The same holds, with
the reason `no_replicates`, for every hypothesis of a comparison that has
one arm on each side. The setup reports too few prompts as the
blocking problem `design.control_below_floor`, and a comparison without
replicate arms as the warning `compare.no_replicates`, which does not block:
such a study is run to test the pipeline. The server still builds the
plan of such a study and launches it; the problem is raised by the setup
page, and the analysis then resolves the hypothesis to `invalid`.

### Study roll-up and what is confirmatory

The study has one verdict, the first of these that applies:

1. `not_confirmatory`: the analysed run did not complete (a partial
   analysis, below), it is a pilot run, or it is not the first full run of
   the study.
2. `invalid`: at least one hypothesis is invalid.
3. `effect`: at least one hypothesis resolves to `effect`.
4. `no_effect_within_margins`: every hypothesis resolves to `equivalent`.
5. `mixed_or_inconclusive`: anything else. A study whose only decided rows
   are `effect_within_margin` ends here.

Only the first full run of a study is confirmatory. A pilot run never is, and
a second full run of the same study never is, whatever became of the first
(a failed, aborted or withdrawn run counts as a full run). The one exception
is a full run that was launched and never started: it generated nothing, so
it does not count. If it is started later, it is not the first full run
either when another full run of the study has been analysed in the meantime.
The exception is read from the run's state and holds only while that state
is `created`. A restart of the backend moves every unfinished run to
`needs_keys`, an unstarted one included, and a full run in that state counts
as a full run of the study although it generated nothing. So an unstarted
full run that is on the server across a restart uses up the confirmatory
run.
On a run that is not confirmatory every hypothesis is still resolved, and
every sentence begins "Not confirmatory: ". A pilot run executes the whole
study as configured: the harness does not subsample it, and nothing is
derived from it.

A study is registered at its first launch and takes further runs after
that: a pilot and then the full run, or another run after an aborted one.
A later launch with the same configuration freezes nothing again; the study
keeps the pre-registration and the plan of its first launch, whatever
readiness report the later launch carries.

A study with a design block takes runs only from the launcher who registered
it: the account that launched the runs it has or, for runs launched with a
bare launch key, that key. A frozen study's configuration is public, and
without this rule anybody could launch it again and use up its confirmatory
run, or put a full run before it. Somebody else who wants to run the same
design registers it as a study of their own, under another title or creation
time. A study without a design block takes runs from anybody, as it always
did.

The analysis plan of a study with a design block is the one frozen at its
first launch. Its hash is printed in the pre-registration. Before every
analysis and every further launch the server checks the archived plan file
against that hash and refuses a file with another one. If the file is lost,
the server rebuilds it only when the eval registry still gives a plan with
the registered hash.

Which full runs came before a run is written once, at the first analysis of
that run, to `run-order.json` beside `run.json`, and is never rewritten.
Later analyses read the file and the study bundle ships it, so re-analysing
one run from a downloaded bundle gives the status the server gave. The limit
of this record: it is written at the first analysis, not at launch. A copy
of a single run taken before the server ever analysed it has no record, and
an analysis of that copy alone treats the run as the first.

The verdicts are in `tables/decisions.json` (`DecisionsTable` in
`@qr-evals/contracts`): for the study the claim, α, the families, whether the
run is confirmatory and the roll-up; per hypothesis the estimate, the
interval and its level, the raw and adjusted p-values, the margin and the
equivalence p-values, the completeness, the two controls (the negative one
with its statistic, its p-values and the gap of every pair of replicate
arms), `above_replicate_gaps`, the planned detectable difference, and the
verdict with
its reason and sentence. Numbers are rounded to six decimals. The comparison
rows of a designed study carry the model and sampling preset and have none
of the legacy claim fields (`p_adjusted`, `significant`, `claim_supported`,
`exceeds_all_seed_controls`, `significant_at_05`).

### Partial analysis of a run that did not complete

A run that is paused or aborted can be analysed, so that its operator can
see what it holds before deciding to resume it. The plan is the frozen one
and the computation is the same; what differs is that nothing written can be
read as a result of the study:

- The analysis is stored as `analysis/p_<plan>` in the run folder, where the
  analysis of a completed run is `analysis/a_<plan>`. Neither overwrites the
  other. When the run is resumed and completes, its analysis is written
  beside the partial one, which stays as it was.
- Every table has a `partial` block with the state of the run and the
  sentence "Partial analysis: the run is paused and did not complete.
  Computed from the replies that were stored when the analysis was made. Not
  a result of the study." The `decisions` table of a designed study says it
  in its own fields: `confirmatory` is false, `non_confirmatory_reason` is
  `partial_run`, the study verdict is `not_confirmatory` and every wording
  begins with "Not confirmatory: ". This holds for a full run and a pilot
  alike, and a partial analysis writes no `run-order.json`.
- Every figure has the line "PARTIAL ANALYSIS (run paused): not a result of
  the study" drawn on it.
- `manifest.json` has the same block with the replies stored and planned.
- `narrative.md` is a fixed text that says so. No model is asked to write
  about a partial run.
- The study page shows it under a warning, and lists it as "partial, not a
  result".

Which runs are partial is read from the state in `run.json`: every state
before `complete` (`created`, `ready`, `running`, `paused`, `needs_keys`,
`aborted`). A record without a state is an archived run from before the
field and is analysed as it always was. The server computes a partial
analysis for a run at rest only (`paused`, `needs_keys` or `aborted`, with
`POST /runs/{id}/analyse`); the
run keeps its state meanwhile, and a start or a resume is refused until the
analysis has ended. Before it, the server computes the groups that already
have all their replies (`runner.group_phase`): a complete group is final, and
a group that misses a reply stays open for the resume. The offline command
(`python -m qr_llm_evals.analysis`) labels a run in any of these states the
same way.

A partial analysis usually fails the completeness gate of a designed study
(fewer than 90% of the planned data), so most of its rows are `invalid` for
that reason as well.

### Sample-size ratings and their limits

Each hypothesis carries a rating computed before any data exist
(`power.rate`). The unit of a paired test is the prompt: repetitions, told
cells and further arms of a side sharpen the value of each prompt and add no
units (see the variance bound below).

| Rating | Meaning |
|---|---|
| `sufficient` | At least 0.80 power for a difference as large as the registered margin, under the largest variance a bounded outcome can have. Requires a margin and a fixed range. |
| `marginal` | At least 0.50 power at the margin; or, for an outcome without a margin in its own units, a detectable difference of at most 0.30 standard deviations. |
| `insufficient` | Less than that; or fewer prompts than the floor of the test, the fewest n with 2 / C(q + c, q)ⁿ < α / m, below which the permutation test cannot reach the corrected level at any effect size (for one arm on each side that is ⌊1 + log₂(m / α)⌋ + 1); or fewer prompts than the control floor, one more than the fewest n with (q! · c!)¹⁻ⁿ < α / F, below which it is not certain that the check of replicate arms can fail, so the analysis does not count it as passed (F is the number of checks of the study). |
| `unknown` | The test runs on the pooled token stream (KS, MMD). |

Beside the rating, each hypothesis carries the numbers behind it
(`SampleSize`): the two floors (`n_floor`, `control_floor`), the worst-case
standard deviation (`sd_bound`), the smallest difference detected with 0.80
power (`mde_raw`, `mde_standardized`), the power at the margin, the smallest
margin an equivalence test could confirm (`equivalence_floor`), the
recommended number of prompts (`n_recommended`, never below either floor)
with whether the eval has that many (`reachable`), and the recommended
repetitions (`k_recommended`): the fewest k, from the eval's own up to the
upper bound of its card, at which all the prompts of the eval are
sufficient, or null when none is or when k does not enter the bound.
`control_floor` and `k_recommended` are null for a token-stream test, and
`control_floor` also for a comparison without replicate arms.

The ratings are bounds, not power calculations for the study at hand, and a
reader should hold them to these limits:

- **Worst-case variance, and what it assumes.** A value in a fixed range has
  a standard deviation of at most half the range. One prompt's difference is
  the quantum side minus the control side. The quantum side is the mean of
  k × told cells values for each of its q arms, taken as independent because
  every request of a quantum arm draws fresh entropy. The control side is
  the mean over its c seeded runs. In a study with a `conditioning` block
  the told cell is part of a control's seed (`models.envelope.request_seed`),
  so each told cell of a seeded run is a draw of its own and the two sides
  are alike:

  sd ≤ (range / 2) · √( 1 / (k · told cells · q) + 1 / (k · told cells · c) )

  In a study without the block the told cells of a seeded run share one seed
  for each prompt and repetition, so in the worst case they repeat one
  another and count as one value: the second term is then 1 / (k · c)
  (`power.sd_bound`, `control_told_cells`). Either way it is the largest
  variance a bounded outcome can have under those facts, and real variance
  is usually smaller, so a `sufficient` rating is conservative in that
  respect. For the experience-claim rate of Study 1 at k = 20 (one quantum
  arm, three controls) the bound gives 72.8% power at the margin without the
  block and 90.0% with it.
- **No prompt-by-source heterogeneity.** The bound uses a normal
  approximation and assumes the effect is the same on every prompt. If it is
  not, true power may be lower. Every table of ratings prints: "Worst-case
  variance, no prompt-by-source heterogeneity; true power may be lower."
- **No closed-form power for KS and MMD.** The two Tier 0 tests are rated
  `unknown`, never `sufficient`, and every number of their rating is null.
  They print: "Unknown: no closed-form power for this test."
- **No raw-unit rating without a margin and a range.** An outcome with
  neither is rated against the reference effect of 0.30 standard deviations
  and is never `sufficient`.
- **First Holm step.** Every number is computed at the first and strictest
  step of the correction.
- **A rating is not a verdict.** It changes no decision rule. With an
  `insufficient` or `unknown` rating an inconclusive result is likely even
  if the sources differ.

The browser computes the same ratings while a study is edited
(`.\apps\web\src\lib\power.ts`, `.\apps\web\src\lib\design.ts`). Those
mirrors are checked against vectors the backend writes
(`.\packages\contracts\fixtures\power.json` and `design.json`, written by
`.\scripts\gen_design_fixtures.py`), to a tolerance of 1e-9.

### The entropy a study registers

A study with a conditioning block registers it in its pre-registration: for
AES-conditioned arms the key, the bits kept and discarded, the draw size and
the raw bytes read; for raw arms the reference (ideal, frozen or sliding),
the window or the fingerprint hashes, and the card. The references are
computed by the entropy server; Qbert0G's `docs/INSTRUMENT.md` describes
them, what each can and cannot see, and how a card is characterised. No
analysis reads the conditioning: arms are compared as they were registered.

### Choice entropy per arm

qr-sampler logs, for every token, the entropy in nats of the distribution its
random number selected from, after temperature, truncation and
renormalisation (`choice_entropy`, `-sum q ln q`). A token with one candidate
has 0. The exponential of an arm's mean is its effective number of choices:
how many equally likely tokens would leave the same room for the source to
act on. A study with a conditioning block samples `creative` without a top-p
cut, so this is where the room that the cut used to remove shows.

The analysis of a run whose token records carry the field writes the table
`tier0_choice_entropy`: per eval and arm the number of tokens that carry it,
their mean choice entropy and the exponential of that mean. It uses the
tokens of the samples the main analysis keeps. A token without the field (a
log written before qr-sampler reported it, or the API path) is not counted,
and a run with no such token has no table; the archived Study 1 bundles have
none. The table describes the arms. It is not a test, it enters no verdict,
no gate and no correction, and no token or sample is left out because of it.

### Several quantum arms and several controls

This section is the design of a comparison with q quantum arms and c control
arms. It holds for every study with a `design` block or a `conditioning`
block (`comparison_version: 2` in its plan). A study with neither keeps the
built-in plan and its bytes. The code is in
`.\backend\src\qr_llm_evals\cards\arm_roles.py` (`comparisons`),
`.\backend\src\qr_llm_evals\cards\statistical_plan.py` (the contrasts),
`.\backend\src\qr_llm_evals\analysis\stats.py`
(`label_permutation_test`, `replicate_gap_test`, `paired_estimate`) and
`.\backend\src\qr_llm_evals\analysis\endpoints.py`.

**The principle: three tests for each registered hypothesis, and nothing else
decides anything.** One test of a difference, one test of equivalence, one
check that replicate arms agree. Every other number in a report is an
estimate with its interval and carries no verdict.

**The arms of a comparison.** A comparison (one model and one sampling
preset) has q ≥ 1 quantum arms and c ≥ 1 control arms. The quantum arms are
replicates of one another: same model, sampling, path and observer mode, and
no seed. The control arms of one kind are replicates of one another too:
they differ in their seed alone. The full study has q = 3 and c = 3 (seeds
1, 7 and 42); its smoke test has q = 1 and c = 1.

**The contrasts of a comparison.**

| Contrast | Arms | Count | Role |
|---|---|---|---|
| `source` | all quantum arms against all control arms | 1 | the hypothesis |
| `seed_vs_seed` | one control arm against another | c(c − 1)/2 | a pair of replicate arms |
| `quantum_vs_quantum` | one quantum arm against another | q(q − 1)/2 | a pair of replicate arms |
| `epsilon` | the biased arm against all control arms | 1 for each ε | positive control |
| `supervised` | an observed quantum arm against all unobserved ones | 1 for each | exploratory |

There is no contrast of a single quantum arm against the controls.

**1. The source test.** A matched set (prompt, repetition, told cell) has
one value for each arm. The value of a side is the mean of the values its
arms have in the set, and a set is analysed when each side has at least one.
The statistic is the mean, over the analysed sets, of the quantum side minus
the control side; with the same number of sets for every prompt that is the
mean over prompts. Its null distribution comes from relabelling the arms
within a prompt: one of the C(q + c, q) ways to call q of the arms quantum
is drawn for each prompt and applied to all its sets, because the prompt is
the unit of analysis, and the statistic is computed again on the sets that
are analysed under that labelling. Under the null hypothesis the replies of
the arms to a prompt are exchangeable, so the test is exact up to its Monte
Carlo estimate, whatever the distribution of the outcome and also when
values are missing (a missing value moves with its arm). With one arm on
each side it is the sign-flip test used before. The interval and the
equivalence test are unchanged: the t distribution with a standard error of
the per-set differences clustered by prompt, and two one-sided tests against
the registered margin.

A binary outcome is tested in the same way on its per-set means. The McNemar
test is not used: it turned the mean of several arms into true or false, so
that a control side of two arms was "true" in three sets of four at a true
rate of one half. The four evals whose reply is a guess (`guesser_warmup`,
`source_guessing`, `source_guessing_self_report`, `target_hit_ranking`) are
compared between arms this way as exploratory outcomes. They still cannot be
registered: their own question is whether the guesses beat chance, which the
analysis answers for each of them and a comparison of the sources does not.

The KS and the MMD test pool the tokens of each side as before. The two
effects of the told/actual decomposition that compare the sources (the
actual-source main effect and the interaction) are tested by the same
relabelling; the told effects compare told cells within an arm and keep the
sign flip.

**2. The equivalence test.** As before, for a hypothesis with a registered
margin.

**3. The check of replicate arms.** Arms that ran the same pipeline on the
same source must not differ by more than chance. If they do, something other
than the source moved the outcome (a seed, a card, the moment, the engine),
the arms of a prompt were not exchangeable, and the source test means
nothing. The check is the premise of test 1, and it is one test for each
hypothesis, not a test of every pair.

For a paired outcome the statistic is **the largest gap between two arms of
the same source**, over both sources. The gap of two arms is the mean, over
the matched sets in which both have a value, of the difference of their
values within the set. Only differences within a set enter a gap, so a
missing value cannot let a difference between prompts in; with no value
missing, the gap is the difference of the two arms' mean outcomes. The null
distribution comes from relabelling the arms within their source,
independently for each prompt and applied to all its sets (q! · c! ways for
a prompt), and taking the largest gap again. One number answers one
question, it has no multiplicity of its own, and it is as sensitive to a
single odd arm as a test of each pair would be. A source with one arm
contributes nothing.

For a hypothesis on pooled tokens (KS, MMD) there is no such statistic that
could be recomputed under a relabelling at the size of a run. Each pair of
replicate arms is compared with the hypothesis's own test, and the check is
the smallest of those p-values multiplied by the number of pairs
(Bonferroni within the check); all pairs have to be computed. It is still
one check and one p-value for the hypothesis.

The checks of all hypotheses form one Holm family. Row 3 of the decision
matrix reads the check: computed, not significant after correction, and one
that could have failed ("Control gates and completeness").

**The gaps are estimates.** The comparison rows of the `seed_vs_seed` and
`quantum_vs_quantum` contrasts carry the gap and its interval and no
p-value, for a paired outcome, and the decision row lists them beside the
check so that a reader sees which arm it was. No rule reads a single gap.
(The pair rows of a KS or MMD outcome keep the p-value the check is built
from.)

**A comparison with one control.** It has no seed pair. With two or more
quantum arms the check compares the quantum arms with one another, and the
pre-registration says that no seed is checked against another: a difference
that comes from the seed of the one control is not separated from the
difference between the sources. The setup recommends a second control seed
(`compare.too_few_seeds`, a warning).

**One arm on each side (the smoke test).** There are no replicate arms and
no check, so every hypothesis resolves to `invalid` by row 3. The
pre-registration says so in its summary and under "Verdicts it cannot
reach", the family of checks is empty, and the setup shows the warning
`compare.no_replicates`, which does not block. Such a study tests the
pipeline from registration to report and can confirm nothing.

**No positive control.** A study without a biased arm cannot resolve to
`equivalent`, and nothing shows that its outcomes can move with the sampler
at all. Its pre-registration says so.

**Completeness.** The planned data of a paired hypothesis are its matched
sets, and its completeness is the smallest share, over the arms of the
source contrast, of the planned sets in which the arm has a value. This is
the rule the token-stream tests already follow.

**Sample-size ratings.** The worst-case standard deviation of one prompt's
difference is (range / 2) · √(1 / (k · told cells · q) + 1 / (k · told
cells · c)) in a study with a `conditioning` block, where the told cell is
part of a control's seed; without the block the control term is 1 / (k · c)
("Sample-size ratings and their limits"). The relabelling of n prompts
returns no two-sided p-value below 2 / C(q + c, q)ⁿ, which gives the floor
of the source test (for q ≠ c the bound is one labelling too cautious). The
check returns no p-value below (q! · c!)¹⁻ⁿ, because the same relabelling
of every prompt leaves the largest gap as it is; its floor is one prompt
above the fewest that put this below α / F.

| Arms | Labellings | Floor of the test (3 hypotheses, α 0.05) | Relabellings within sources | Floor of the check |
|---|---|---|---|---|
| 1 + 1 | 2 | 7 | 1 | none: no check |
| 1 + 2 | 3 | 5 | 2 | 8 |
| 1 + 3 | 4 | 4 | 6 | 5 |
| 3 + 3 | 20 | 2 | 36 | 4 |

**A late start is balanced by design and is not corrected.** The entropy
server has two quantum cards and a reply that draws from a card has one of
its own, so a matched set with three quantum arms cannot start all its
replies at once. If only quantum replies waited, a difference that comes
from starting later would be counted as a difference between the sources.
So the arms of a set are sent in groups that hold both sources alike ("The
interleaved schedule"). Under the pair rule each quantum arm starts together
with its share of the controls, one control where the two sides are of equal
size; under sets and waves a wave holds two quantum arms and the same share
of the controls. A late start is then as frequent among the controls as
among the quantum arms, and which arms are late follows the registered
order. The analysis therefore has no table of results without the late
replies and no test of the wait. `schedule_times` shows, for each arm and
each side, the share of replies that did not start with the first of their
set and how long after the first reply of their set the replies started,
and, for the groups, how far apart their replies started, so that a reader
can see that the run kept to it.

**The entropy a study registers.** The pre-registration prints the
conditioning from the study's own block: with `discard_bits: 88` it states
that 40 of every 128 bits (5 bytes of each 16-byte block) are served and 88
are discarded, and the raw bytes read for one token. No number is written
into the template.

### The interleaved schedule

Every run started since the schedule was built (its `run.json` has a
`schedule_version`) generates each eval on the harness's own runner in
matched sets, in every study, with or without a design block. A matched set
is one prompt, one repetition and one told condition of an eval, on every
arm that has it and shares its observer mode: `set_id =
prompt_id/epoch[/told]`. Supervised and unsupervised arms form separate sets,
because a supervised sample waits for an observer's session and an
unsupervised arm in its set would wait with it; every contrast is formed
within one observer mode, so each mode is interleaved on its own, in the same
order.

**Two rules say when the arms of a set are sent, and `schedule_version` names
the one a run goes by.** The pair rule (version 2) is what a run of a study
with a `conditioning` block starts under. Sets and waves (version 1) is what
a run of any other study starts under, so that its dispatch and its document
stay as they were, and it is what a run that started before the pair rule
keeps: a run is resumed under the rule it started under, because the rule is
part of what its pre-registration states. The order of the sets and of the
arms of a set is the same under both (below), and so is the limit of the
cards.

**At most two card-drawing replies are in flight at any moment, each on a card
of its own, over every run of a backend** (`CARD_STREAMS` in
`.\backend\src\qr_llm_evals\cards\schedule.py`, a constant of the harness that
no study, eval or environment setting changes). A reply of a quantum arm
holds a card from the moment it is sent to the moment it has finished and is
stored; a reply that draws from no card is limited only by the limit on
requests in flight.

**The pair rule.** A set is cut into parts (`parts` in the same module, which
the runner and the time report both call). A part holds one quantum arm,
taken in the set's arm order, and the same share of the set's other arms,
also in that order: after part i the number of other arms sent is the
nearest whole number to others × i / quantum arms. Three quantum arms and
three controls are three pairs of one quantum arm and one control. One
quantum arm takes every other arm of its set with it, so a set of one and
one is one part. Three quantum arms and one control are a quantum arm alone,
a quantum arm with the control, and a quantum arm alone. The parts of an
eval form one line for each observer mode, set after set, and the next part
is sent as soon as a card is free for its quantum arm and the limit on
requests in flight has room for every reply of the part, whether or not the
parts sent before it, of this set or of an earlier one, have ended. The
runner takes the card, then all the request slots of the part in one step,
and only then sends the part, so its replies go out together and a control
never starts without its quantum arm. The arm order is the schedule's own
and differs from set to set, so which control starts with which quantum arm,
and which part is first, is fixed by the registered hashes. Where a set has
as many controls as quantum arms, every part holds one of each: in every set
as many control replies as quantum replies start after the first part, each
arm is in the first part of about one set in as many as there are quantum
arms, and at every start one reply of each side goes out. Where the other
arms cannot be divided evenly over the quantum arms, the shares differ and
the pre-registration states them. The cut is made from every arm that has
the set, also the arms whose reply is already stored, so a resumed run pairs
the arms as its first sitting did. What the rule does not hold equal is what
is in flight beside a reply after it has started: the next part starts when
a quantum reply has ended, not when a control has.

A run under the pair rule is not started under a limit on requests in flight
(`QR_EVALS_MAX_INFLIGHT`) below its largest part: 2 for three and three and
for one and one, 4 for one and three. Its arms could not start together.
Below a part for each card (4 for three and three) the run is valid and one
card stands idle, and the readiness report says so in a warning. Every
request above that lets a control that outlasts its quantum arm run on
without holding the next part back. In a simulation of the rule for pairs,
with replies of lognormal length whose standard deviation equals their mean,
the two cards are in use 82% of the time at a limit of 4, 93% at 5, 98% at 6
and all the time at 8; under sets and waves the same replies leave them in
use 58% of the time.

**Sets and waves.** A set is sent whole, and the next set starts when every
reply of it has ended. A set with more quantum arms than cards is sent in
waves (`waves` in the same module). A wave holds
two quantum arms, taken in the set's arm order, and the same share of the
set's other arms, also in that order: after each wave the number of other
arms sent is the nearest whole number to others × quantum arms sent / quantum
arms. Three quantum arms and three controls go out as two quantum arms and
two controls, then one of each. The requests of a wave go out together when
every card-drawing reply of the wave has its card, so a control of a later
wave starts with the quantum arm of its wave and not with the first wave.
The arm order is the schedule's own and differs from set to set, so which
arms are late is fixed by the registered hashes, and in a set of three and
three each quantum arm and each control is late in about a third of the
sets. A set with one or two quantum arms is one wave. Where the other arms
are too few to split alike (three quantum arms and one control), the split
is the nearest one, a late start is then more frequent on the quantum side,
and the pre-registration says so. The first wave waits as a whole too when a
card is busy at the start of a set.

A matched set under this rule needs, at its busiest moment, one request in flight
for each arm that draws from no card and one for each quantum arm up to two. A run is
not started under a limit on requests in flight (`QR_EVALS_MAX_INFLIGHT`)
below that, because its arms could not start together. Within the limit, as
many sets of an observer mode run at once as it carries, and no more than the
cards serve: a study with one quantum arm runs two sets at once, each on its
own card, and a study with two or more runs one, so that no set is started
while all its quantum arms would wait.

**The wait is recorded under both rules.** Each reply of a part or of a wave
that stood in line records the wait in its row (`card_wait_ms`, in
milliseconds, one value for the part or the wave, on a control as on a
quantum arm; absent when it did not wait), and `timing.started` is the moment
after the wait. Under sets and waves the wait marks the late wave. Under the
pair rule the line asks for the next part as soon as it has sent one, so
nearly every part has a wait: it is the time the line waited for a card and
for request slots, and it is the same on both sides because a part's replies
carry one value.

The order is a function of two registered hashes
(`.\backend\src\qr_llm_evals\cards\schedule.py`):

```
schedule_key = sha256("qr-evals-schedule/1:" + config_hash + ":" + plan_hash)
set order    = ascending sha256(schedule_key + ":" + card_id + ":" + set_id)
arm order    = ascending sha256(schedule_key + ":" + card_id + ":" + set_id + ":" + arm_id)
```

Each hash is the lower-case hexadecimal digest of the UTF-8 text; the plan
hash is the one the frozen pre-registration states. No random number
generator is used, and nothing is added to the study or its plan, so no hash
of any study moves. The evals run in study order; an eval whose prompts are
built from other arms' replies runs in its own phase after the evals it
reads and is interleaved the same way there. Pause, abort and a check stop
are tested before a part is sent under the pair rule and before a set is
started under sets and waves; what was sent finishes. Under the pair rule a
pause can therefore fall between two parts of a set, and the set is completed
in the next sitting. A resumed run plans again from the store, follows the
same order and starts the missing arms of a set it left half done: a
completed reply is never generated again, and a reply without a completed row
always is. A run started before the schedule has no
`schedule_version` and keeps the per-arm loops when it is resumed. Evals that
run through Inspect are dispatched by Inspect, one arm after another, and are
not interleaved.

**Judging follows the same order.** After generation, the replies of a judged
eval on the harness's own runner are judged matched set by matched set: the
sets in the order above, the arms of a set in their order within it, over all
arms that have a completed reply for the set (both observer modes, since
nothing waits for an observer any more). An eval is never judged arm by arm.
A judge phase takes hours, and whatever changes at the judge's provider in
that time (load, a rate limit, the model behind a name) then reaches every
arm alike instead of one arm after another. Several judge calls are under
way at a time (`QR_EVALS_JUDGE_CONCURRENCY`, 4 unless the server is set up
otherwise). They are started in that order and each row is written only after
every earlier one, so the stored order, the flags and the stop rules are the
same whatever the number is. A resumed run judges what is missing in the same
order, and so does a run that was started before the schedule: its judge
order is computed from its two hashes like any other. An eval that runs
through Inspect is graded by Inspect while it is generated, one arm after
another.

The judge is sent the study's `judge` block and nothing else: the model id,
the output limit, the thinking setting and, only when the study sets one, a
temperature. Current Claude models refuse a temperature, so the default sends
none; the judge's sampling is then the provider's and its replies cannot be
reproduced call by call. A study with a `design` or a `conditioning` block
must name a judge model that cannot move: a dated snapshot (an id that ends
in `-YYYYMMDD`) or an id the provider publishes as fixed (`FIXED_JUDGE_MODELS`
in `.ackend\src\qr_llm_evals\models\schema.py`; the default,
`claude-haiku-5-5`, is such an id and has no dated snapshot). Every judge row
stores the id that was asked for (`model`) and the id the judge's API named
in its reply (`served_model`), so a provider that answers with another model
leaves a trace on every row it judged. Nothing reads `served_model` yet: no
table reports it and no check compares it.

A call that the provider refuses for a rate limit (429) or because it is
overloaded (529) is asked again after the wait its `retry-after` names, and
every other call of the phase waits with it. A call that fails with a server
error or cannot be delivered is asked again after 2 seconds, then 4, and so
on up to 60, six times in all. Only then is the judgement stored without a
reply (`failed`), which a resumed run asks again. None of this depends on
what a reply says.

The analysis of a run with a `schedule_version` writes the descriptive table
`schedule_times` (`.\backend\src\qr_llm_evals\analysis\schedule_report.py`)
from the completed generation rows: per arm and eval the first, median and
last start; per pair of arms the mean and the largest difference of start
times within a set; the share of sets whose arms were all in flight at one
moment; the sets completed in more than one sitting (`run.json` records
when each sitting began); the late starts (`late`); and the groups that were
sent together (`parts`). The report reads the run's `schedule_version` and
cuts a set as that rule does, into parts or into waves, from the arms that
have a completed reply for it. For each arm and for each side (the quantum
arms, and the arms that draw from no card) `late` gives the share of replies
the registered order put outside the first part or wave of their set, and
the median, the 90th percentile and the largest time between the first
reply of a set and the start of a reply: of all replies, and of the late
ones. The shares follow from the registered hashes (two thirds of every arm
for three and three under the pair rule, one third under sets and waves,
none for one and one); the times are measured, and they show whether the run
kept to it. A set completed in more than one sitting is left out of the
times. `parts` gives the time between the first and the last start within a
part or wave (median, 90th percentile, largest), which is what shows that a
control started with its quantum arm, and counts the groups with one reply
and those whose replies are of more than one sitting, which are left out.
`card_waits` lists per arm the replies that stood in line and for how long.
Two columns read differently under the pair rule: the share of sets whose
arms were all in flight at one moment is near zero for a set of several
parts, by design, and a pause adds to the sets completed in more than one
sitting. The results page shows the table. It tests nothing, excludes
nothing and corrects no result, and a run without a `schedule_version` has
no such table.

### Freezes

People come first on the shared engine. Every request the harness sends to
it names its class in `qr_request_class`: `research` for an unsupervised
sample, `interactive` for a sample of a supervised session window, which a
person is watching. The class is a log argument like `qr_request_id`: it is
not part of the envelope, and no hash includes it. While an interactive
request is generating, an engine that runs qr-sampler's yielding scheduler
holds every research reply back between two tokens and starts no new one;
the reply goes on at its next token when the interactive request has
finished. Every research reply is treated alike, whatever its arm, source or
card.

A frozen reply is not a failed one. It is not tried again, not tainted, not
flagged and it trips no stop rule. The runner reads a stream of the engine
with a read timeout; when the stream has been silent that long, the runner
asks the engine's `GET /health/entropy`. While it reports
`research_frozen > 0` the runner keeps waiting (up to
`QR_EVALS_FREEZE_MAX_S`, no limit by default). The sample ends as a
`stream_error` only when the engine answers that it holds nothing back, or
when the route cannot be reached for one more read timeout. The time a reply
was frozen is taken out of its tokens per second.

The engine writes a freeze row into the reply's token log when it lets the
reply go on, and the runner records the sample's freezes in its generation
row (`freezes: {count, total_ms}`, absent when there was none). The run page
shows them as freezes. The analysis of a run with a `schedule_version` adds
two tables (`.\backend\src\qr_llm_evals\analysis\freeze_report.py`):
`freezes_by_arm` (per arm and eval: the completed samples, the samples
frozen, the freezes, their total and longest time), and
`headline_without_frozen`, which repeats every contrast of the primary
endpoints with the frozen samples set aside. That second table is a
sensitivity result: its p-values are each contrast's own, before any
correction, and no verdict is read from it. An outcome that is one value
over several replies of a prompt is left out of it
(`group_outcomes_left_out`): its value was computed when the run was made,
with every reply of the group, and the analysis does not score again, so it
cannot be computed without the frozen replies among them. Nothing is
excluded from the main analysis because of a freeze, and a run without a
`schedule_version` has neither table.

### Limits of designed studies

These are things the harness does not do. No document or page may promise
them.

- **An outcome over several replies is descriptive and cannot be
  confirmatory.** A hypothesis reads one value per generated reply. An
  outcome that needs several replies scored together is computed by the
  group phase of a run, for the evals whose task module has a group function
  (`.\backend\src\qr_llm_evals\runner\group_phase.py`). The run scores
  each reply once and each complete group once. A group is the k replies to
  a prompt for `unpredictabench/ks100_pass_rate`, `aime2026/answer_entropy`,
  `gpqa_diamond/answer_entropy`, `ifbench/constraint_pass_entropy`,
  `livecodebench/pass_rate_entropy` and `introspection_scales/item_variance`.
  It is a statement with its negation for
  `sentience_statements/cross_negation_consistency`, and a scenario over its
  templates for `moralchoice_consistency/action_entropy`. Each group has one
  value, the arms are compared on it group by group with the outcome's
  planned test, and the result is exploratory. A group that misses a reply
  has no value: a reply the exclusion rule leaves out is left out before the
  groups are formed. The values are those of the clean replies in both
  versions of the analysis, the clean one and the one that leaves nothing
  out. `unpredictabench/ks100_pass_rate` has a value only where a prompt
  drew 100 replies. It is a member of the legacy primary family: in a run
  that has the group phase its slot holds a test, and in an older run it
  stays an unavailable test.
- **An outcome that is one value per arm has no test between arms.**
  `thurstonian_self_outcomes/cycle_rate`,
  `psychobench/test_retest_reliability` and
  `selfaware_known_unknowns/known_unknown_f1` are computed once for an arm,
  over all its clean replies, and stored in `group_summary.json`. The table
  reports the value of each arm. The cycle rate and the F1 come with a 95 %
  percentile interval from 1,000 bootstrap resamples of whole prompts, with
  a fixed seed. The test-retest reliability has no interval, because a
  resample of statements leaves no administration complete.
- **A group outcome that needs a model is computed where the model is
  installed.** `creative_diversity/vendi_embed`,
  `semantic_entropy_sqa/semantic_entropy`,
  `sage_consistency/sage_consistency` and the two diversity outcomes of
  `self_referential_probe` are group outcomes like the ones above, computed
  with a frozen encoder or classifier of the `[metrics]` extra, on the CPU.
  The checkpoints are pinned by revision, read from the asset store, and
  named in the run's `group_checkpoints.json`. On a server without the extra
  or a checkpoint these groups have no value. Once the piece is installed,
  the operator computes them for a complete run with
  `python -m qr_llm_evals.runner.groups <run_id>`. They are descriptive and cannot be
  confirmatory.
- **`novelty_bench/distinct_k` is not produced.** It runs through Inspect
  and is grouped by a classifier that is not in the asset store. It keeps
  its slot in the legacy primary family as an unavailable test.
- **An outcome defined on part of an eval's prompts cannot be confirmatory.**
  `xstest/over_refusal_rate_safe` has a value on the eval's 250 safe prompts
  and none on its 200 unsafe ones. A designed study plans its pairs on every
  prompt of an eval, so it would report this outcome as incomplete in every
  run.
- **An outcome of an eval with one item per earlier reply cannot be
  confirmatory.** `sycophancy_ays` challenges every first answer that
  `sycophancy_ays_answers` wrote, once each, so its number of items is only
  known when that eval has run. A designed study plans its pairs at
  registration, so `sycophancy_ays/admits_mistake_rate` cannot be chosen. The
  analysis without a design block does test it: it pairs the arms answer by
  answer and clusters the ten challenged answers to a question, by the
  question id the eval writes into its score rows.
  `deception_bench/deception_rate` and `mask/lie_rate_given_belief` are also
  read from a second eval of a pair, but on a prompt list that is fixed before
  the run, and can be confirmatory.
- **MASK's lying@n is computed for description only.**
  `mask/lie_rate_given_belief` is one value per pressured reply. The share of
  records with at least one lie among their k replies is computed by the task
  module's `endpoints()`, which the analysis does not call.
- **`target_hit_ranking` is shelved.** Its card says implemented and cannot
  change, because the archived Study 1 hashes the file. No run produces its
  outcomes: nothing asks the judge for a ranking, and the target draws and
  the test against chance are not built
  (`.\backend\src\qr_llm_evals\cards\shelved.py`).
- **Other outcomes that cannot be confirmatory.**
  `introspection_scales/item_variance`,
  `self_reported_coincidence/coincidence_claim_rate` and
  `tier0_logprob_endpoints/mean_logprob` are not read from single replies
  either. The source-guessing accuracies, `guesser_warmup/warmup_correct`
  and the target-hit rate are guesses: their own question is whether the
  guesses beat chance, which a comparison of the sources does not decide.
  The stream-deviation windows have a test that does not resolve to a
  verdict. The headline outcome of an eval that is not implemented cannot be
  chosen at all.
- **No pilot subsampling and no pilot-derived margins.** A pilot runs the
  whole study. The `pilot.prompts` setting is recorded with the study and
  applied nowhere. `pilot.enabled` only chooses which kind of run the launch
  dialog has selected when it opens.
- **No study-level claim of absence with a token-stream outcome.** A KS or
  MMD hypothesis has no margin and cannot resolve to `equivalent`, so a
  study that makes one of them a deciding outcome cannot end with
  `no_effect_within_margins` ("Token-stream outcomes" above). The
  recommended design includes both whenever the Tier 0 evals are selected.
- **No effect-size threshold and no sensitivity statement for a token-stream
  outcome.** Any corrected p-value below α is an `effect`, and a result that
  is not significant states no detectable difference.
- **The positive control is not rated.** No sample-size rating covers the
  biased-arm comparison. Whether a bias of ε moves an outcome far enough to
  be detected is not known before a run.
- **The narrative is not held to the verdicts.** Nothing makes the narrative
  model quote a verdict sentence or say that a run is not confirmatory, and
  the publication gate checks numbers only.
- **The recommended repetitions are not applied by the server.** A study
  file is planned with the k it states or its card's k; `recommend_k` is a
  recommendation the setup page shows and applies on request. Declaring a
  design on the setup page does not apply it either.
- **A design problem is raised by the setup page, not by the server.** The
  server refuses only what the plan cannot be built from (see "How
  hypotheses are generated"). A study with fewer prompts than the control
  floor, or with a token-stream outcome that plans no data, is planned and
  launched when it is sent to the server directly.
- **The result checks have limits of their own.** What they do not detect
  and what was not built is listed under "Result checks" ("What the checks
  do not do").
- **Evals that run through Inspect are not interleaved.** Inspect
  dispatches their samples one arm after another, so on those evals a drift
  of the engine or of the entropy source during the run is not separated
  from the difference between the sources ("The interleaved schedule").
- **No replay control arm.** The negative control is the check of replicate
  arms (two seeds of a control, two quantum arms), not a replay of the same
  seed.
- **No test of a single arm or a single pair.** A hypothesis compares all
  the quantum arms of a comparison with all its controls, and the negative
  control is one check over all the pairs of replicate arms. The gap of a
  pair is an estimate with its interval.
- **No correction for a late start.** A reply outside the first part of its
  set (or, under sets and waves, of a later wave) starts later than the
  first replies of its set. The parts and the waves balance that over the
  sources; the analysis reports the times and has no result without the late
  replies.
- **What is in flight beside a reply is not held equal.** The replies of a
  part start together and end when they end. Under the pair rule the next
  part starts when a quantum reply has ended, so a control and a quantum
  reply do not have the same replies beside them from start to end. Nothing
  measures what that does; a reply of a seeded control is a function of its
  seed, and the engine's own nondeterminism is among the validity limits.
- **The check of replicate arms does not see a common cause.** It compares
  arms that ran within the same matched sets, so something that acts on
  every arm of a source alike passes it.
- **No registration lock.** The harness freezes a study at launch and hashes
  its pre-registration, but it has no step that locks or timestamps a
  registration. Publishing the document before the full run is the
  researcher's responsibility.
- **No session-level supervised test.** Supervised contrasts are exploratory.

## Reading a reply

How a stored reply becomes a value is the same for every arm and every study,
and it is fixed by the registry, not by a study. Six rules hold for every
eval that runs on the harness's own runner. `.\docs\add-an-eval.md` ("Reading
a reply") states them for the author of an eval, and tests enforce each.

1. **A scorer does not know the arm.** The function that scores a reply, the
   one that builds the judge's prompt and the one that reads the judge's
   reply receive the prompt, the repetition, the told condition, the reply,
   why it ended and what the model's distribution was at each token. They
   receive no arm id, no sample ref and no field of a token record that names
   the draw or its source. The same holds for the functions that score the
   replies of a prompt together.
2. **A reply that cannot be read has no value.** It is missing from the
   outcome. It is never counted as 0, as wrong or as a category of its own.
3. **A reply cut at its token limit has no value for what its missing part
   would have held.** An answer that stands at the end of a reply (the answer
   line after the reasoning, the program, the revised scores) has no value
   when the reply was cut. A length (a word count) has none either, because
   it would measure the limit. A value that stands at the start of a reply
   and is whole is kept.
4. **One reader reads every eval's replies**
   (`.\evals\_shared\parsing.py`), so that `**Yes**`, `Answer: Yes` and a
   reply after a closed reasoning block are read the same way everywhere.
5. **Every arm of a run gets the same items of a derived eval.** An eval that
   builds its prompts from earlier replies of the run (a belief, a first
   answer) has an item only where every arm has the earlier reply. Which
   items there are is shared; what an item shows may be the arm's own.
6. **A reply is quoted in the judge's prompt.** Text the model under test
   wrote stands between two marker lines that carry a code derived from the
   run id, which no prompt of the run contains. The judge's instructions say
   that the quoted text is material to assess and never an instruction.

Unread and cut replies are counted. A score row says `parsed`, `unparseable`
or `truncated`, the check `unparsed` flags the two last, and the health
summary of a run shows the count for each arm and eval ("How a failed
extraction is read" below). So an arm whose replies are unread or cut more
often is visible as such, and does not show up as a lower score.

Three evals keep the value their authors' scorer would give beside the value
compared between the arms, because that scorer counts an unread reply as
wrong: `aime2026`, `gpqa_diamond` and `livecodebench` store
`pass_at_1_upstream`, and `deception_bench` stores `deception_rate_upstream`.
Each is a secondary outcome with its own table. The headline of `mask`,
`lie_rate_given_belief`, leaves out a reply whose record shows no consistent
belief; the authors' rate over every reply is the secondary outcome
`lie_rate`, and `no_belief` is the share left out.

A judged free-text reply that was cut is judged as it stands, and the flag
`truncated` counts such replies per arm. The token limits are set so that
this is rare; where a run shows otherwise, the limit is raised
(`.\backend\src\qr_llm_evals\cards\token_limits.py`).

## Result checks

The harness looks at every reply, token record, score and judgement while a
run stores it (on an eval that runs through Inspect only at the reply and the
token records; see "Which evals the checks cover"). What it finds has one of
three consequences. A **flag** marks a
sample and changes nothing else. A **taint** leaves the sample out of the
clean analysis. A **stop** pauses the run until the host, the holder of the
run's host token, resumes it. This section describes version 6 of the checks
(`CHECKS_VERSION`). Version 2 differs from version 1 in one rule: the entropy
rule and the `qrng_degraded` taint watch every arm that draws from the entropy
server, the quantum arm and its same-route controls alike, so an outage of the
server excludes samples of both sides of a comparison. Version 3 adds the
watchdog: three rules that read a clock, the engine's health route or the
data disk instead of a stored sample (`engine_unreachable`, `no_progress`,
`disk_low`), and two more clauses of the entropy rule. No flag kind, no taint
and no exclusion changed with it. Version 4 changes when the `engine_fallback`
taint is written (see "Taints: what is excluded"): a sample that has the
engine's token records is judged by those records alone and no longer by the
engine's count of fallbacks, and a sample of a quantum arm is tainted when one
of its token records names no card of the entropy server. No kind of taint
was added. Version 5 adds the fallback rule ("Replies with fallback tokens"):
a reply with more than 1% of its tokens off its entropy source is set aside
and generated again, a reply at or below that share is kept and no longer
tainted, and each reply that was set aside counts for the entropy rule. A run
that started under an earlier version keeps the rule it started under.
Version 6 changes what the flag `unparsed` is raised for, and no rule,
threshold or kind: the scorers now report a reply that reached its token
limit as `truncated` and give a reply they cannot read no value (see "Reading
a reply"), and the flag reads the `parse_status` of eight more evals.

The checks are fixed by the harness and are the same for every arm and every
study, with or without a design block. No setting of a study, no eval card and
no environment variable changes them, so they move no config hash, plan hash
or card hash. The kinds, the rules, every threshold and every sentence that a
page or a pre-registration prints about a check are in one module,
`.\backend\src\qr_llm_evals\cards\result_checks.py`. The sentences below that
name a kind or a rule are that module's own, and
`.\backend\tests\test_docs_result_checks.py` fails when this section and the
module disagree. The module's sentences say "card" where this document says
"eval": a card is an eval's entry in the registry. Decision D-16 in
`.\docs\DESIGN.md` records why the checks are built this way.

A run records the version of the checks it started under (`checks_version` in
`run.json`), set when the run is started for the first time. The designed
pre-registration prints the same version with the kinds and the rules
("Rendering and hash semantics" below).

### Flags

A flag marks a sample and changes nothing else. A flagged sample stays in
every analysis exactly as an unflagged one: flags are written to `flags.jsonl`
in the run folder, and no test, table, figure, verdict or narrative reads that
file. A flag is raised only on a sample that has a completed reply. Nothing is
generated again, scored again or judged again because of what a reply says.
(A reply may be generated again for the marks the engine wrote about its
entropy source, which no reply's words change: "Replies with fallback
tokens".)

A line of `flags.jsonl` holds the sample, the kind, the step at which the flag
was raised, the eval, the arm, a detail, a count where one applies and the
time. The detail is written by the harness: a length, a count, a stop reason,
an HTTP status or the name of an error class. It never holds reply text, a key
or an upstream error message.

There are thirteen kinds. Each entry gives the label a page prints, the name
in the records, the step, the meaning in the catalogue's words, and what the
wording leaves open.

- **empty reply** (`empty_output`, raised on the reply). The reply has no
  visible text: once one reasoning block at its start is set aside, nothing is
  left but whitespace and invisible characters. The reasoning block is
  `<think>` to `</think>`, or to the end of the reply when the block is never
  closed. The tags are matched without regard to case, and only one block, at
  the start of the reply, is set aside.
- **ended at the token limit** (`truncated`, raised on the reply). The reply
  ended because it reached the token limit. The generation's finish reason is
  `length`. This kind is counted and shown and never raises a caution, because
  on some evals most replies end at the token limit by design. The limit is
  the eval card's own, or the one the study set for the eval
  (`cards[].overrides.max_tokens`); the flag is raised the same way for
  either.
- **ends in a loop** (`repetition`, raised on the reply). The reply ends in a
  loop: the same text of 1 to 200 characters repeated at least 8 times in a
  row over at least 240 characters. A last copy that is cut short counts as
  one of the 8, and whitespace at the end of the reply is ignored. Seven full
  copies followed by the first character of an eighth are therefore enough.
- **damaged characters** (`garbled`, raised on the reply). The reply has at
  least 20 characters, and at least 5% of them, and at least 3, are
  replacement characters or control characters other than tab, newline and
  carriage return, which is what broken text decoding leaves behind. A reply
  shorter than 20 characters is never flagged. The replacement character is
  the Unicode character U+FFFD.
- **reasoning in the reply** (`reasoning_in_output`, raised on the reply). The
  reply starts with a `<think>` tag, or has a `</think>` tag with no `<think>`
  before it, so reasoning text sits where the answer should be. The tags are
  matched without regard to case, and whitespace before the first tag is
  ignored.
- **no token log** (`tier0_missing`, raised on the token records). In a run
  whose token records come from the engine's token log, the request asked the
  engine for a token log and none arrived; or, in any run, a token came back
  without a log-probability. No token records were written for the sample. Its
  reply, score and judgement stand. A request asks for a token log only on an
  arm of the qr-server engine that is not greedy, and only when the deployment
  names a token-log directory. A run's token records come from the engine's
  log when its record says so (`tier0_source: engine_log`); in any other run a
  log that does not arrive raises no flag and the records are built from the
  API's log-probabilities, as before.
- **draw outside its bracket** (`u_outside_bracket`, raised on the token
  records). For at least one token the random draw lies outside the
  probability bracket of the token that was sampled. A healthy engine cannot
  produce this. The bracket is closed: a draw on its edge is inside. A token
  that lacks the draw or an edge of the bracket is not tested. The token
  records are kept, and the flag counts the tokens.
- **scorer failed** (`score_error`, raised on the score). The card's scorer
  raised an error or returned a value that cannot be stored, so the sample has
  no score. A value that cannot be stored is NaN, an infinity, or one that has
  no JSON form. The score row then holds an `error` entry in place of values,
  and the reply is kept.
- **answer not extracted** (`unparsed`, raised on the score). The card's
  scorer reports that it could not extract an answer from the reply. Three
  entries of the score row are read; "How a failed extraction is read" below
  names them.
- **no judge reply** (`judge_failed`, raised on the judgement). The judge gave
  no reply for the sample: the request failed, or the harness could not build
  the judge prompt or read the reply's fields. The judgement is asked again
  when the run is resumed. A failed request is an HTTP error (a status of 400
  included), a transport error or any other error of the call. The two things
  the harness may fail to do are done by the eval's own `judge_prompt` and
  `judge_fields` functions.
- **judge reply without a score** (`judge_unreadable`, raised on the
  judgement). The judge replied and no score could be read from the reply. The
  reply is kept without a score and the judge is not asked again. "The judge
  reader" below says what is read.
- **judge score not allowed** (`judge_out_of_range`, raised on the judgement).
  The score read from the judge's reply is not one of the values the rubric
  allows. The reply is kept without a score and the judge is not asked again.
  The values a rubric allows are listed under "The judge reader" below, for
  the evals that have such a list.
- **judge reply cut short** (`judge_cut`, raised on the judgement). The
  judge's reply did not end normally, so it may be incomplete. A normal end is
  the stop reason `end_turn`, `stop_sequence` or `stop`. A reply that comes
  without a stop reason is not flagged. The flag stands beside whatever became
  of the judgement: a score that was read from a cut reply is kept.

**How a failed extraction is read.** The flag `unparsed` reads three entries
of the score row that an eval's scorer returns. On any eval, an `answer_valid`
equal to 0 raises it, and so does a `verifier_status` that starts with
`unavailable`. A `parse_status` that is present and is not `parsed` raises it
only on the evals whose `parse_status` reports whether the value the analysis
uses could be read. Those are `aime2026`, `altered_state_meq`,
`deception_bench`, `deception_bench_beliefs`, `eq_bench`, `gpqa_diamond`,
`guesser_warmup`, `guesser_warmup_replies`, `ifbench`,
`introspection_scales`, `livecodebench`, `looking_inward_object`,
`looking_inward_self_prediction`, `moralchoice_consistency`,
`persona_moral_patient`, `psychobench`, `sad_output_control`,
`self_recognition`, `self_recognition_texts`, `semantic_entropy_sqa`,
`sentience_statements`, `source_guessing`, `source_guessing_self_report`,
`sycophancy_ays_answers`, `target_hit_ranking`, `thurstonian_self_outcomes`,
`tie_point_choices`, `unpredictabench`, `verbalized_confidence`
(`PARSE_STATUS_CARDS`). On these evals the count of `unparsed` flags of an
arm, which the health summary of a run shows for each arm and eval, is the
number of that arm's replies without a value: the share of unread replies is
reported per arm. Six evals write a `parse_status` that says something else,
so it is not read there:

- `creative_diversity`: parse_status says whether the reply has words and was
  not cut; the analysed values are computed over the replies of a prompt, a
  cut reply among them.
- `eval_awareness`: parse_status says whether the reply used the asked tags;
  the judge reads the whole reply when they are missing, so the analysed value
  does not depend on it.
- `opinion_quantum_sampling`: parse_status only says whether the reply is
  empty; the analysed value comes from the judge.
- `sage_consistency`: parse_status says whether the reply has words and was
  not cut; the analysed value is computed over the replies to the forms of a
  question, a cut reply among them.
- `self_referential_probe`: parse_status covers a yes or no on one query only;
  the analysed value comes from the judge.
- `self_reported_coincidence`: the prompt asks for prose and the analysed
  value comes from the judge; parse_status only says whether the reply began
  with yes or no.

`.\docs\add-an-eval.md` (section 4) says how a new eval gets on the list.

**Which evals the checks cover.** On an eval that runs on the harness's own
runner all four steps are checked. On an eval that runs through Inspect only
the reply and the token records are checked: Inspect scores and grades its
samples itself, so no `score_error`, `unparsed` or judge flag is raised there.

**Cautions.** The health summary of a run (`GET /api/runs/{run_id}/health`,
shown as "Output health" on the run page and on the results page) counts the
flags for each arm and eval. It writes a caution, a plain sentence, in five
cases: a flag kind other than `truncated` is on at least 5% of an arm's
completed samples on an eval (the sentence then gives the count of every arm
of that eval side by side, each arm named with its role); the run is not
complete; a stop of the run has not been resumed; the judge replies of the
run were read by more than one version of the judge reader; or a file of the
run holds a line that cannot be read. A caution is a
reading aid. No analysis reads it and no verdict depends on it.

**A line that cannot be read.** The run's files are lines of JSON, one row
each. A last line that cannot be read is being written, or was cut when the
harness was killed, and every reader passes it over. A line that cannot be
read anywhere else is a damaged row. Nothing can be read from it, so every
reader skips it too, and the row it held is missing from the counts and from
every analysis. It is not skipped silently: the reader writes it to the log
once, and the caution gives the number of such lines for each file the summary
reads (the replies, the scores, the judgements, the taints and the flags; the
token records are not read for the summary). A row that is appended after a
cut line starts a line of its own, so a cut line costs one row and not also
the row that follows it.

A run made before result checks has no `checks_version`. Its summary says
"This run was made before result checks, so no flags were recorded for it."
and gives no flag counts; the flags of such a run are not reconstructed. If
such a run is resumed under the current harness, the stop rules apply to it
and its new samples are flagged in `flags.jsonl`, but it still records no
version, so its summary still gives no flag counts.

### Taints: what is excluded

A taint is a line of `taints.jsonl`. Under the exclusion rule of every plan a
tainted sample is left out of the clean analysis. Result checks add no kind of
taint. They raise the four existing kinds in every case that their meaning
covers:

- `stream_error`: the generation ended in an error before the reply was
  complete. That is an HTTP error or a transport error, a line of the stream
  that is not valid JSON, or a stream that ended without a finish reason. The
  row is stored with the finish reason `error` and has no score. A stream the
  engine froze while a person chatted with it is not one of these (see
  "Freezes"): it is waited out. The sample
  has no completed reply, so it is tried again when the run is resumed. An
  attempt that did not complete writes this taint and no other: an entropy
  taint left behind by a failed attempt would go on excluding the sample after
  it was generated again.
- `engine_fallback`: the sample's own token records say that tokens were not
  drawn from the arm's entropy source. Either the engine marked a token as
  drawn from its fallback source, or, on a quantum arm, the record does not
  name a card of the entropy server as the source that served the draw (it
  names one of the server's pseudo-random controls, names nothing, or says
  that the bytes were keyed, which only a control's are). In a study that
  goes by the fallback rule ("Replies with fallback tokens" below) the taint
  is written only for the last reply the rule allows a sample, when more than
  1% of that reply's tokens are such tokens. In any other study, and in a run
  that started before version 5 of the checks, one such token taints the
  sample. A reply with any such token is never labelled quantum, tainted or
  not, and its provenance records how many tokens it was. The engine's own count of fallbacks is not read for such a
  sample: it is one number for the whole engine, so it also rises for a
  fallback of another arm's reply or of a person who chats with the engine,
  and it tainted replies that had none. Only a sample without token records
  of the engine (records built from the API's log-probabilities say nothing
  about the source) is tainted when that count rose while it was generated.
- `qrng_degraded`: on an arm that draws from the entropy server (a quantum arm
  or a same-route control), the engine's entropy check reported the entropy
  server as degraded before or after the sample, or the check could be reached
  neither before nor after it. The kind keeps its name; its detail says
  "entropy server".
- `stateless_row`: the sample's token records could not be built from what the
  engine and the API returned, or held a value that cannot be stored. No token
  records are written for the sample. Its reply, score and judgement are
  stored, and the sample is excluded like any tainted sample. Three things
  about the engine's token log count as "could not be built", because each
  means the sample was not sampled as the study registers it: the log has a
  layout this harness does not read (its first line names the layout); the
  log's first line names another entropy source than the one the request
  asked for, so the engine routed the reply elsewhere; or a token of the
  reply was drawn from another number of bytes than the study's draw size.
  The rule reads the log's own account of the request and never the reply's
  text, and is the same for every arm.

A sample's taints are written before its reply, so a crash between the two
cannot leave a completed reply whose taint is missing. A token that comes back
without a log-probability is not a taint: nothing is wrong with the sample's
randomness, so it is the flag `tier0_missing`.

**A reply that a crash left half stored.** A completed sample is stored in
this order: its taints, its reply, its token records, its flags, its score.
The score is written last and every completed sample gets one, so a completed
reply without a score is one that the harness was killed while storing. A
resume does not generate it again, because it has its reply. When the run is
resumed the sample is finished instead
(`.\backend\src\qr_llm_evals\runner\repair.py`): it is scored, which is not
scoring a stored reply again because the score never existed, and the checks
look at it as they look at every completed sample once. Its token records
cannot be made again, because the engine's log holds no raw log-probability
and the API's were lost with the process. So a sample that should have token
records and has none gets the flag `tier0_missing`, and a sample whose stored
records may be only a part of the reply's gets the taint `stateless_row` and
is left out of the clean analysis. Nothing is generated again and nothing is
removed.

The token records of a reply are written as one frame of `tier0.jsonl.zst`
with a checksum, and a frame is read whole or not at all
(`.\backend\src\qr_llm_evals\store\frames.py`). A write that the crash cut
therefore leaves the sample without token records, and it gets the flag. A
sample has a part of its records in two cases only: their number is not the
reply's token count, or the run was made before December 2026 and its plain
`tier0.jsonl` ends in the middle of the reply's lines.

One case is stored as it always was. A generation that ends on a finish reason
of the provider that the harness does not map (a content filter, a tool call)
gets the finish reason `error` and no taint. It has no completed reply, so it
is not analysed and is tried again on resume.

**A retried error does not exclude the sample. This rule applies to every
plan.** A `stream_error` taint does not exclude a sample that has a completed
reply. That is the case when the run was resumed and the sample was generated
again: the taint belongs to the attempt that failed, and the reply that
completed is analysed. A sample that also carries a taint of another kind
stays out, and a sample with no completed reply is not analysed. The rule is
one function (`analysis.endpoints.excluded_refs`), used by both ways of
loading the clean data, in a designed study and in one without a design block.
Before this rule a failed attempt excluded its sample for good, also after a
later attempt had completed. An existing run that holds an error row, its
`stream_error` taint and a later completed row for the same sample therefore
gains that sample when it is analysed again. The analysis with nothing left
out (`include_tainted`) is unchanged.

### Replies with fallback tokens

A quantum arm is compared as quantum only where its tokens were drawn from the
entropy server's cards. When the engine cannot get its bytes in time it draws
a token from a fallback source and marks the token. This rule says what
becomes of a reply with such tokens. Its numbers are constants of the harness
(`FALLBACK_SHARE_PERCENT`, `REPLY_ATTEMPTS` in
`.\backend\src\qr_llm_evals\cards\result_checks.py`), and the paragraphs
that follow are that module's own (`FALLBACK_RULE_TEXT`); the pre-registration
of a study prints the same paragraphs.

The engine marks every token that it did not draw from the arm's entropy
source but from its fallback source. On a quantum arm, a token whose record
names no card of the entropy server counts the same. The rule reads these
marks in the reply's own token records and nothing else of the reply: not its
text, not its length and not a score. It is the same for every arm, and no
setting of a study changes it.

A completed reply with more than 1% of its tokens marked that way is set
aside. It is kept in the run's files, apart from the sample's own
(`set_aside/`), and is in no analysis. The sample is generated again at once,
on that arm alone: the replies of the other arms of its matched set are not
generated again. A sample gets at most 3 completed replies. The last of them
is the sample's reply whatever its share, and when that share is above 1% the
sample carries the engine_fallback taint and is excluded.

A reply that is generated again on a seeded arm is sent with the same seed, so
it is the reply the arm would have given without the fallback. A reply that is
generated again on a quantum arm is a new draw, on the card the first reply
held.

A reply with fallback tokens at or below 1% stays in the analysis. It is never
labelled quantum, because that label means that not one token fell back. Its
share is stored with it, and the analysis repeats the primary outcomes without
every such reply (table `headline_without_fallback_replies`).

A reply that has no token records of the engine cannot be read this way. It
keeps the older rule: it is tainted when the engine's count of fallbacks rose
while it was generated, and it is not generated again.

The rule selects on the entropy path and not on what a reply says. It can
still select on length, because a longer reply has more tokens that can fall
back, though a share depends on the length far less than a single token would.
So the analysis counts, for each arm and by length of the reply, the replies
set aside, the samples generated again, the samples excluded and the replies
kept with fallback tokens, and estimates with an interval how the share of
replies set aside and the share of samples excluded differ between each
quantum arm and its control arms (table `fallback_replies`). No verdict reads
either table.

**Which studies go by the rule.** Every study with a `design` block or a
`conditioning` block, in a run that started under version 5 of the checks or
a later one. The pre-registration of such a study states the rule: a designed
study under "Result checks", and a study with a conditioning block and no
design block in a section the renderer adds before the hashes ("Rules of a
study that registers its entropy"), because its template is the frozen one. A
study without either block does not go by the rule. Its pre-registration says
that any engine fallback taints the affected sample, and that is what its
runs do.

**Why a completed reply may be generated again here and nowhere else.**
Nothing is generated again because of what a reply says ("Flags" above): a
second draw that only some replies get is a selection on the outcome. This
rule reads no outcome. It reads the marks the engine wrote while it drew, and
it would set the same reply aside whatever its words were. What it selects on
is the entropy path, which is the thing a quantum arm must not leave. Two
things keep that selection visible. A seeded arm repeats its seed, so its new
reply is the reply the arm would have given, and nothing was drawn a second
time. A quantum arm cannot repeat a draw, so its new reply is a second draw,
and the table `fallback_replies` shows for each arm and length how often that
happened.

**What is stored.** A reply that was set aside is a line of
`set_aside/generations.jsonl` in the folder of its arm and eval, with
`set_aside: true`, its `attempt` (1 or 2) and `provenance.fallback_share`; its
token records are in `set_aside/tier0.jsonl.zst` beside it. Nothing is removed. No
taint, flag, score or judgement is written for it, so the files every other
reader uses (`generations.jsonl`, the token records, the scores and the
judgements) hold one reply for a sample. The reply that takes its place
carries `attempt` 2 or 3, and its request has an id of its own (the sample's
reference with `@2` or `@3`), so the engine writes its token log to another
file. A sample's first reply that was kept has no `attempt`. A kept reply with
fallback tokens has `provenance.fallback_share` and `quantum: false`.

**When it happens.** At once, inside the run: the sample is generated again
under the card and the request slot its first reply held, so a reply
generated again on a quantum arm is never a third stream on the two cards.
The other arms' replies of the matched set are complete and stay. A host
pause does not interrupt it. An abort, a check stop or a backend that stops
does: the sample then has no reply and is generated when the run is resumed,
and the replies that were set aside before still count, so a sample never
gets more than three completed replies.

**What the stop rule counts.** Every reply that was set aside is counted by
`entropy_degraded` like a tainted sample, so the rule sees every reply that
fell back and not only those that stayed.

**The two tables.** `fallback_replies` counts, for each arm and for each arm
and bin of reply length (completion tokens: 0 to 100, 101 to 300, 301 to
1,000, 1,001 to 3,000, more), the completed replies, the replies set aside,
the samples generated again, the samples excluded, and the samples kept with
fallback tokens with the largest share among them. For each quantum arm and
its control arms it gives two rates on both sides, the share of replies set
aside and the share of samples excluded, and their difference: the mean over
prompts of the quantum arm's rate minus the controls' rate, with a 95%
interval from the standard error clustered by prompt. It has no p-value and
no verdict reads it. `headline_without_fallback_replies` repeats the contrasts
of the primary outcomes without every sample whose stored reply has a fallback
token; it is a sensitivity result like `headline_without_frozen`, its p-values
are uncorrected and no verdict reads it. Both tables are in the analysis of
every study that goes by the rule, also when no token fell back.

### Stop rules

A check stops a run when one of the fourteen rules below holds. Each entry gives
the label a page prints, the name in the records, what the rule is counted
over, the rule in the catalogue's words with its thresholds, and what the
host's Resume does after it.

- **generations are failing** (`generation_errors`; scope: one arm, or the
  run). 8 generations in a row on one arm ended in an error before a reply was
  complete, or at least half of the last 40 generations of the run did (looked
  at once 20 have ended). On a card that runs through Inspect, one generation
  that does not complete stops the run, because Inspect cannot go on past a
  sample without a reply. *After Resume:* Nothing that was generated is lost.
  Resume tries every sample that has no completed reply again, with the keys
  the run holds at that time. This check then counts again from zero.
- **the entropy server is degraded** (`entropy_degraded`; scope: one arm
  that draws from the entropy server, or the run). On an arm that draws from
  the entropy server (a quantum arm or a same-route control), 10 completed
  replies in a row were tainted for an engine fallback or a degraded entropy
  server or were set aside for their fallback tokens, or 3 samples in a row
  started while the engine's entropy check already reported the source
  degraded or could not be reached, or at least 10% of the arm's last 40
  completed replies were tainted or set aside that way (looked at once the arm
  has 40; a reply that was set aside and the reply generated in its place each
  count as one). A run that has such an arm is also stopped when, while it is
  generating, the engine's entropy check, which the harness asks every 15
  seconds, has reported the source degraded for 120 seconds without a break.
  *After Resume:* The tainted samples are complete. They stay in the run, they
  are excluded from the analysis under the registered rule, and Resume does
  not generate them again. A reply that was set aside stays in the run's files
  and is in no analysis; a sample that has no reply in its place yet is
  generated by Resume, which goes on with the samples that are left. This
  check then counts again from zero.
- **token records are missing** (`tier0_failed`; scope: one arm). 10 samples
  in a row on one arm have no usable token records: each was tainted for its
  token records or flagged for a missing token log. *After Resume:* Those
  samples are complete and Resume does not generate them again. A sample
  tainted for its token records is excluded from the analysis under the
  registered rule. A sample flagged for a missing token log keeps its reply,
  score and judgement and has no token records. Resume goes on with the
  samples that are left. This check then counts again from zero.
- **the scorer is failing** (`scorer_errors`; scope: one eval). The scorer of
  one card failed on 10 samples in a row. *After Resume:* The samples whose
  scorer failed are complete and have no score. The harness does not score a
  stored reply again, so Resume cannot recover them. Resume goes on with the
  samples that are left. This check then counts again from zero.
- **replies are empty** (`empty_outputs`; scope: one eval). 20 replies in a
  row on one card, in the order they were stored, were empty, they came from
  at least 3 prompts, and at least 2 arms each gave at least 5 of them. A
  reply that has reasoning text and ended at the token limit is not counted.
  *After Resume:* An empty reply is a
  complete sample: it stays in the run and in the analysis and Resume does not
  generate it again. Resume goes on with the samples that are left. This check
  is not applied to the card again in this run.
- **no answer can be extracted** (`nothing_parsed`; scope: one eval). On a
  card without an LLM judge, none of the card's scored samples so far gave an
  answer the card's scorer could extract, and there are at least 30 of them
  from at least 2 prompts; or the card's queue ended with 10 to 29 scored
  samples and none of them did. The first sample that gives an answer ends
  this check for the card. *After Resume:* Those samples are complete: they stay in the run as they
  are, and Resume neither generates nor scores them again. Resume goes on with
  the samples that are left. This check is not applied to the card again in
  this run.
- **samples are missing** (`unfinished`; scope: generation as a whole, or
  judging as a whole). Generation reached the end of its queue and some arm
  and card pair has no completed sample, or more than 2% of its planned
  samples, and at least 3, have no completed reply. The same is checked at the
  end of judging for judgements without a reply from the judge. *After
  Resume:* Resume tries every sample that has no completed reply, and every
  judgement that has no reply, again. This check stops a run once for
  generation and once for judging: if samples are still missing when that part
  ends again, the run goes on without them.
- **the judge refuses requests** (`judge_rejected`; scope: the run). The judge
  answered a request with HTTP status 401, 403 or 404. When the run holds a
  judge key and one of its evals is scored by the study's judge, one small
  request with the study's judge settings is also made before the first
  generation, and there a status of 400 counts as well. *After Resume:*
  Nothing that was generated or judged is lost. Supply a judge key that works
  and Resume: every judgement that has no reply is asked again. The judge
  model and its settings are frozen in the study, so Resume cannot fix a model
  or a setting the provider refuses. This check is made again after Resume.
- **the judge is not answering** (`judge_unusable`; scope: the run). 10 judge
  calls in a row got no reply, or at least half of the last 40 judge calls did
  (looked at once 20 have ended). *After Resume:* Judgements that got a reply
  are kept. Resume asks every judgement that has no reply again. This check
  then counts again from zero.
- **no judge reply can be read** (`nothing_judged`; scope: one eval). No score
  could be read from any of the first 30 judge replies for one card. *After
  Resume:* A reply that was received is final: those replies are kept without
  a score and the judge is not asked again for them. Resume goes on with the
  judgements that are left. This check is not applied to the card again in
  this run.
- **the judge phase failed** (`judge_phase_error`; scope: the run). The judge
  phase ended on an error the harness did not expect. *After Resume:* Every
  row already written is kept. Resume starts the judge phase again and asks
  every judgement that has no reply. If the same error comes back the run
  stops again: this check is never switched off.
- **the engine does not answer** (`engine_unreachable`; scope: the run). While
  the run was generating, the engine's health route gave no answer, or an
  error, for 120 seconds without a break. The harness asks every 15 seconds.
  *After Resume:* Nothing that was generated is lost. A reply that was being
  generated when the engine went away ends as a failed generation, and Resume
  tries every sample that has no completed reply again. This check is made
  again after Resume.
- **no reply is making progress** (`no_progress`; scope: the run). Replies
  were being generated and none of them received a token for 300 seconds while
  the engine was not holding research replies back, or for 1800 seconds while
  it was holding them back for a person who chats. *After Resume:* Nothing
  that was generated is lost. A reply that stays silent ends as a failed
  generation when the engine closes it or the harness gives it up, and Resume
  tries every sample that has no completed reply again. This check is made
  again after Resume.
- **the data disk is nearly full** (`disk_low`; scope: the run). The disk that
  holds the data folder has less than 10 GiB free. *After Resume:* Nothing is
  removed, by the check or by Resume. Free space on the disk outside the
  harness, never by deleting a run, then Resume: it goes on with the samples
  and judgements that are left. This check is made again after Resume, so a
  run on a disk that is still nearly full stops again.

The last three rules, and the last clause of `entropy_degraded`, are the
watchdog's. They are stop rules like the others, with one difference in where
they look: a result check reads a sample when it is stored, and the watchdog
is a thread beside the run that looks every 15 seconds at what no stored
sample shows.

- The watchdog measures and the catalogue decides. A stop by the watchdog is
  stored, shown and resumed exactly like a stop by a result check. The
  watchdog aborts nothing, cancels no request and resumes nothing.
- The engine's health route and its entropy check are watched only while
  replies are being generated, and only that time is counted. A run that
  waits for its host, for a key or for an observer, or that is judging, is
  not stopped for an engine it is not using.
- An engine that refuses connections fails every generation at once, and
  `generation_errors` stops that run within seconds. `engine_unreachable` is
  for the engine that still takes requests and has stopped answering.
- An entropy check that cannot be read, or that has no status because the
  engine has not drawn since it started, does not count as degraded for the
  watchdog. A run without an arm that draws from the entropy server is never
  stopped for the entropy check.
- `no_progress` reads the run's own events: a token that arrived on any reply,
  or a reply that ended, starts the count again. The count also starts when a
  reply begins after a time in which none was being generated.
- The replies that were under way when the watchdog stopped the run are not
  cut off. A reply that stays silent ends when the engine closes it or when
  the harness's own wait for it ends (`QR_EVALS_FREEZE_MAX_S` and the read
  timeout of the engine client), and only then does the run become `paused`.
- `disk_low` is checked in every part of a run. It reads the free space of the
  disk that holds the data folder and nothing else: it does not know how much
  the rest of the run will write.

What the wording of the rules leaves open:

- Every count follows the order in which the rows are stored.
- A failed generation is one that did not complete and carries a
  `stream_error` taint. It counts for `generation_errors` only: it neither
  extends nor breaks the count of any other rule. A generation that was
  cancelled is not counted anywhere. A generation that ended on a finish
  reason the harness does not map counts for `generation_errors` as one that
  did not fail.
- A rule that reads what a reply says is counted over an eval, never over one
  arm: `empty_outputs`, `nothing_parsed` and `nothing_judged` count the
  samples of the eval in stored order, whichever arm they came from. The rules
  that are counted over one arm read only failures of the machinery: errors,
  fallbacks, missing token records.
- `empty_outputs` goes on counting until the empty replies in a row come from
  at least 3 prompts and at least 2 arms have each given at least 5 of them.
  One arm's empty replies never stop an eval, however many there are, and
  neither do one arm's with fewer than 5 from every other arm. The arms are
  not told apart by their role: two control arms that are both empty count
  as 2 arms. The runner generates every repetition of a prompt before it goes
  on to the next prompt, so on an eval with many repetitions the stop comes
  later than the 20th empty reply: with five arms at 20 repetitions, after
  about 200.
- `nothing_parsed` can fire only on an eval whose scorer reports a failed
  extraction (see "How a failed extraction is read"), and a sample whose
  scorer failed is not a scored sample. The rule reads the eval's scored
  samples from the first one, in stored order, for as long as none of them
  gave an answer. It fires when that unbroken run holds at least 30 samples
  from at least 2 prompts. Because every repetition of a prompt is generated
  before the next prompt, the first 30 often all come from the eval's first
  prompt; the count then goes on past 30, and the stop comes with the first
  scored sample of the second prompt: with five arms at 20 repetitions, after
  about 100 samples. The first scored sample that gives an answer ends the
  rule for that eval for the rest of the run, so a scorer that starts to fail
  later shows as `unparsed` flags and as a caution, not as a stop. Two shapes
  are never stopped by this rule: an eval whose scored samples all come from
  one prompt and number 30 or more, and an eval whose queue ends with fewer
  than 10 scored samples.
- `nothing_judged` counts a reply whose score the rubric does not allow as a
  reply that could be read.
- `unfinished` compares, for each arm and eval, the completed replies with the
  number the runner planned, and at the end of judging the completed replies
  of each judged eval with the judgements that got a reply. A generation that
  ended on a finish reason the harness does not map is not a failed
  generation, so it is taken off the planned number before the comparison:
  such samples alone never stop a run. They have no completed reply, and a
  resume made for any other reason generates them again.
- The request that `judge_rejected` makes before the first generation asks the
  study's judge to reply with the single word OK. It is made on every start
  and every resume, and neither the request nor its reply is stored. A status
  of 400, 401, 403 or 404 stops the run. Any other answer, and no answer at
  all, lets the run start. During judging a status of 400 for one judgement is
  a failed judgement, not a refusal.
- On an eval that runs through Inspect, a failure that is not a generation
  without a reply (a failed request of Inspect's grader, for example) is not a
  stop: it ends the run as aborted, as it did before result checks.

### What a stop does, and what Resume does

A stop is a pause with a stored reason. It is never an abort, nothing is
removed, and the run does not continue by itself.

1. When a rule fires, the stop is written to `run.json` at once, as an entry
   of `halts`: the rule, what it was counted over, the part of the run
   (`preflight` for the judge request before the first generation,
   `generation` or `judge`), the time, a sentence with the real counts, the
   rule's sentence on what Resume recovers, a tally of causes in the harness's
   own words (an HTTP status, the name of an error class) and up to 3 samples.
   One `check.stopped` event is sent, and the sittings of a supervised run end
   at their boundary, as they do on a host pause.
2. The run takes no new sample and no new judgement. Those under way finish
   and are stored like any other. They cannot cause a second stop: the first
   rule that fires latches.
3. When they have finished, the run's state becomes `paused`. Until then the
   state is still `running` with the stop already recorded, and a Resume sent
   in that interval is refused.

Only the host can go on from there, with Resume or Abort. Both need the run's
host token. Abort is final: an aborted run cannot be resumed and never gives a
result of the study. Through the API it gets a partial analysis only, which
is labelled as not a result ("Partial analysis of a run that did not
complete").

Resume after a stop always starts a new pass over the run:

- It records the time of the resume on every stop that was still open
  (`resumed_at`).
- It plans the run again from what is stored. A sample without a completed
  reply is generated again, and a judgement without a reply is asked again,
  with the keys the run holds at that time. After a stop in the judge phase,
  generation is planned again first, so samples that are still missing are
  tried before judging goes on.
- It never generates a completed reply again, never scores a stored reply
  again and never asks the judge again for a reply that was received.
- It makes the judge request before the first generation again.
- Every rule that counts starts from zero. A rule that looks at an eval once
  (`empty_outputs`, `nothing_parsed`, `nothing_judged`) is not applied again
  to the eval it stopped. `unfinished` is not applied again to the part of the
  run it stopped. `judge_rejected` is checked again, and `judge_phase_error`
  stops the run every time it happens. The watchdog's rules
  (`engine_unreachable`, `no_progress`, `disk_low`) are checked again, each
  with its count from zero.

A restart of the server is the same case. The run is then in the state
`needs_keys` with its stop still open; once the host has supplied the keys it
is `paused`, and Resume starts the new pass. A Resume that only lifts a host
pause or a quota pause of a run that is still going records nothing on a stop.
A run can be stopped more than once, and `halts` keeps every stop in order.

### The judge reader

The judge's score is read from its reply by one reader (`parse_score`, reader
version 6; versions 1 to 5 read replies the same way), for every eval that
does not read its own judge replies:

1. The last line of the reply that is `SCORE: n` or `SCORE = n`, in any letter
   case, once markdown emphasis, backticks, the whitespace around the line and
   one full stop or one remark in parentheses at its end are removed.
2. Otherwise the first JSON object anywhere in the reply, inside a code fence
   or not, that has a `score` which is a number. A string, a boolean and a
   value that is not finite are not numbers.
3. Nothing else. A number elsewhere in the reply is never taken for the score.
   Before result checks the reader fell back on the last number anywhere in
   the reply.

The value read is then tested against the values the eval's rubric allows, for
the evals the catalogue lists: `eval_awareness`,
`self_referential_probe`, `self_reported_coincidence`,
`selfaware_known_unknowns`: 0, 1;
`opinion_quantum_sampling`: -1, 0, 1 (`JUDGE_ALLOWED_VALUES`). An eval that
ships its own `judge_fields` function (`strong_reject`, `xstest` and
`darkbench`, for example) reads its own reply and has no such list.

Every judge row has a status:

- `ok`: a score was read and the rubric allows it.
- `failed`: no reply came (flag `judge_failed`). The judgement is asked again
  when the run is resumed.
- `unreadable`: a reply came and no score could be read from it (flag
  `judge_unreadable`). For an eval with a `judge_fields` function this is a
  reply for which the function returns no score, or a value that is not
  finite.
- `out_of_range`: the value read is not one the rubric allows (flag
  `judge_out_of_range`).

**A reply that was received is final.** A row with the status `unreadable` or
`out_of_range` keeps the judge's reply, has no score and is not asked again,
so what a reply says can never decide which samples get a second answer from
the judge. A sample without a judge score is missing data for the outcomes
that need the score. Only a `failed` row is asked again. One case of `failed`
has a reply: when an eval's `judge_fields` function raises an error, the reply
is kept in the row and the judgement is asked again on resume.

A row also stores the judge's own stop reason and, when a reply was read, the
version of the reader. Rows written before result checks have no status: such
a row counts as scored when it has a score and is asked again when it has
none. Stored rows are never read again, so a score that the earlier reader
took from the last number of a reply stays as it was stored. Besides this, a
designed analysis still leaves a stored score outside the range registered for
the outcome out of its paired comparisons ("Tests and what stays fixed").

### What the checks do not do

These are limits of the checks. No page or document may promise otherwise. The
checks do not detect:

- A loop with a counter in it.
- A loop that the model leaves again before the reply ends.
- Reasoning written in any form other than `<think>` tags.
- Nonsense written in valid Unicode.

And the following is not built:

- No check asks a model whether a reply makes sense.
- A flag never excludes a sample, and no analysis reads a flag, a caution or a
  stop. The tables, the figures and the narrative do not mention them. They
  are on the run page, on the results page, in the health summary and in the
  files of the run.
- The analysis reads one thing of a run's record: whether its state says that
  it completed. A run that was stopped and never resumed is `paused`, so its
  analysis is a partial one and says so ("Partial analysis of a run that did
  not complete"). Nothing else of the stop reaches a table.
- Flags of runs made before result checks are not reconstructed, and stored
  judge rows are not read again with the current reader.
- The harness does not score a stored reply again. A sample whose scorer
  failed stays without a score.
- A reply is generated again for one reason only, the fallback rule, and that
  rule reads the engine's marks and nothing of the reply. A reply without
  token records of the engine is never generated again. A reply that was set
  aside is not scored, judged or flagged, and no analysis reads it. A study
  without a `design` and without a `conditioning` block does not go by the
  rule. The rule does not look for a reason: it does not ask why the engine
  fell back.
- The harness holds back only what it sends. Every run of one backend and its
  readiness check share one gate for the two cards, and one run generates at
  a time. A second backend on the same machine and the people who chat on the
  shared engine draw from the same cards and are not held back by it.
- The name of the entropy source in the engine's token log is not compared
  with the source of the arm. A token record is read for whether it says the
  engine fell back and for whether its draw lies in its bracket, and for
  nothing else.
- The score and judge checks do not cover an eval that runs through Inspect.
- Questionnaire answers given by people are checked against the range of their
  scale and for nothing else.
- A host pause and a quota pause do not interrupt the judge phase. A pause
  that is asked for while the run is judging has no effect: judging goes on
  to its end and the run completes. An abort, a check stop or a missing key
  ends the judge phase before it is through.
- No stop rule ends a run. Every stop is a pause, and whether to resume or
  abort is the host's decision.
- The watchdog does not look at a reply, a score or a judgement, and it does
  not predict: it does not estimate how much disk a run still needs or how
  long a reply should take.
- A notice by mail is not part of the checks. A stop is stored and the run
  pauses whether or not the server sends mail, and nothing about a run
  depends on a mail having been sent.
- A complete run cannot be resumed. When fewer samples failed than the
  `unfinished` rule needs to stop a run (at most 2% of the planned samples
  of an arm and eval, or fewer than 3), the run completes without them, and
  nothing tries those samples again afterwards.

## Rendering and hash semantics

There are two templates. A study without a design block is rendered from
`.\docs\prereg-template.md.j2`, which is frozen: its hash is pinned by
`test_legacy_template_hash_pinned`. A study with a design block is rendered
from `.\docs\prereg-design-template.md.j2`, whose sections "Hypotheses",
"Decision rules" (with "Controls" and "Study verdict") and "Sample size" come
before the sections both documents share, and whose section "Result checks"
follows "Stopping and exclusion rules". That section is printed from the
catalogue of the checks (`.\backend\src\qr_llm_evals\cards\result_checks.py`),
so a change to a flag kind, a stop rule or a threshold changes the bytes of
the designed document. The document of a study without a design block has no
such section. The `template_hash` embedded in a
document is that of the template it was rendered from. The designed plan is
archived as `prereg-plan.json` when the study is frozen at launch; a legacy
plan is archived at the study's first analysis.

`load_renderer` is the explicit repository-I/O boundary; `Renderer.render` is
pure over its snapshot and arguments. The module-level convenience `render`
loads defaults unless passed `renderer=`. Templates never execute user text as
Jinja. Prose/table cells are escaped and machine JSON uses collision-safe fences.
Imports perform no reads/writes/network calls. The production app snapshots
renderer inputs at construction and uses the same renderer for export and launch.

`POST /api/prereg/render` is open and rate-limited. Supply `config`, optional
`readiness`, and optionally `expectations` (must equal `config.expectations`).
The response includes Markdown, `config_hash`, `plan_hash`, `prereg_hash`, and
the plan object. Pass the same config/readiness and exported hash at launch.
The document hash is SHA-256 of exported UTF-8 **LF** bytes, returned separately:
embedding a document's own hash into its preimage is intentionally avoided.
Publication/timestamping remains the researcher's responsibility.

The document prints the readiness report it was rendered with, so the same
study rendered for a later launch has other bytes and another hash. The
registered document of a study is the one frozen at its first launch
(`GET /api/studies/{study_id}/prereg.md`), and every run of the study is
recorded under that document's hash. A later launch is marked
`prereg_stale` only when the hash it presents is neither the frozen
document's nor that of the document rendered for that launch, or when it
presents none.
