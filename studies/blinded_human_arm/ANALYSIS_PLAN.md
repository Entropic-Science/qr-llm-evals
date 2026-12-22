# Analysis plan — blinded human-arm study (fixed at pre-registration freeze)

## Primary outcome

Composite subjective-experience index per session, z-scored within participant
over their two sessions:

```
index = mean(flow, coherence, surprise_appropriate, mc_variety)
      + (7 - predictability_distracting)
```

(attention_check and free-text items never enter the index.)

## Primary test

Paired difference per participant (QRNG − PRNG):

- paired t-test, two-sided alpha .05, direction of H1 read off the sign with
  the directional hypothesis fixed at freeze;
- Wilcoxon signed-rank as the registered robustness check; report both.

## Secondary (exploratory, labelled as such in any write-up)

- free-text surprise mention rate: QRNG vs PRNG, McNemar on paired
  mention/no-mention;
- manipulation checks mc_variety / mc_engagement by arm (arm-parity sanity);
- carry-over: order effect (first-vs-second session) — report, do not adjust
  the primary.

## Exclusions (applied before looking at any arm label)

1. attention_check blank → session flagged; both sessions of that participant
   removed (conservative, symmetric);
2. duplicate submission for a session → keep the first, note it;
3. blinding-integrity audit failure (`blind_assignment.py audit`) on any
   session → remove that participant pair; if audit fails for >5% of sessions,
   stop and report the study as integrity-impaired rather than analysing.

## Integrity gates run before analysis

- `blind_assignment.py verify` — schedule matches the published commitment;
- `blind_assignment.py audit` — served log matches the schedule and every
  session carries an entropy_source;
- entropy-lane spot check: at least one QRNG session's uniforms re-checked
  against the Qbert0G entropy-lane integrity battery (fleet_audit / the
  qr-llm-evals card) to confirm the lane was a real source during the study
  window.

## Blinding of the analyst

The analyst receives the schedule only after the exclusions are applied and
the commitment verified; the commitment digest published at freeze makes any
post-hoc relabelling detectable.

## Reporting

Aggregate-only public reporting (per the idea's ethics requirement): n, means,
paired differences, both test statistics, effect size with CI, exclusion
counts, integrity-gate outcomes. Individual sessions and free text are not
published.
