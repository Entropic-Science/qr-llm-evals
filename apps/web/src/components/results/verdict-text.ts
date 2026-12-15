import type { DecisionRow, DecisionsTable } from "@qr-evals/contracts";

/**
 * The words the results page uses for a script-computed verdict.
 *
 * Nothing here decides anything: a verdict, its reason and its sentence are
 * read from `tables/decisions.json`. This file only names them for a reader.
 */

export type Verdict = DecisionRow["verdict"];
export type Reason = NonNullable<DecisionRow["reason"]>;
export type StudyVerdict = DecisionsTable["study_verdict"];
export type NonConfirmatoryReason = NonNullable<DecisionsTable["non_confirmatory_reason"]>;

/** The stamp of a verdict: a word and a glyph, so that colour is never the only channel. */
export const VERDICT_STAMP: Readonly<Record<Verdict, { label: string; glyph: string }>> = {
  effect: { label: "Effect", glyph: "≠" },
  effect_within_margin: { label: "Effect within margin", glyph: "≈" },
  equivalent: { label: "Equivalent", glyph: "=" },
  inconclusive: { label: "Inconclusive", glyph: "?" },
  invalid: { label: "Invalid", glyph: "✕" },
  unavailable: { label: "Unavailable", glyph: "∅" },
};

/**
 * Why a verdict is unavailable, invalid or inconclusive. The inconclusive
 * texts are those of `INCONCLUSIVE_REASON_TEXT` in `cards/design.py`, which
 * the pre-registration prints (checked against `fixtures/design.json`).
 */
export const REASON_TEXT: Readonly<Record<Reason, string>> = {
  not_produced: "the required data were not produced",
  incomplete: "too little of the planned data was analysed",
  negative_control: "arms that should be replicates of one another differed (two seeds of the pseudo-random generator, or two quantum arms), or the check of replicate arms is missing",
  negative_control_cannot_fail: "the check of replicate arms had too few prompts or permutations to be able to fail, so it shows nothing",
  equivalence_not_claimed: "the study registered no equivalence claim",
  equivalence_not_testable: "this test has no equivalence margin",
  no_margin: "no margin was registered for this outcome",
  interval_exceeds_margin: "the equivalence test did not pass after correction",
  positive_control_absent: "the positive control was not run",
  positive_control_failed: "the positive control was not detected",
};

export const STUDY_VERDICT_TEXT: Readonly<Record<StudyVerdict, { label: string; glyph: string; sentence: string }>> = {
  not_confirmatory: { label: "Not confirmatory", glyph: "○", sentence: "Not confirmatory." },
  invalid: {
    label: "Invalid",
    glyph: "✕",
    sentence: "This run supports no conclusion: at least one hypothesis is invalid.",
  },
  effect: {
    label: "Effect",
    glyph: "≠",
    sentence: "At least one hypothesis resolved to an effect: quantum and pseudo-random sampling differ on a registered outcome.",
  },
  no_effect_within_margins: {
    label: "No effect within margins",
    glyph: "=",
    sentence: "Every hypothesis resolved to equivalent: no registered outcome differs by more than its margin.",
  },
  mixed_or_inconclusive: {
    label: "Mixed or inconclusive",
    glyph: "?",
    // A hypothesis that resolved to "effect within margin" did detect a
    // difference, and the roll-up still ends here (`study_verdict` in
    // `analysis/decisions.py`), so the sentence names the two verdicts by
    // their stamps and never says that nothing differed.
    sentence: `The study as a whole is mixed or inconclusive: no hypothesis resolved to “${VERDICT_STAMP.effect.label}”, and not every hypothesis resolved to “${VERDICT_STAMP.equivalent.label}”. A difference that stays within its margin (“${VERDICT_STAMP.effect_within_margin.label}”) does not count as an effect for the study as a whole. See each hypothesis below.`,
  },
};

/** The headline and the explanation of a run that cannot confirm anything. */
export const NOT_CONFIRMATORY_TEXT: Readonly<Record<NonConfirmatoryReason, { sentence: string; detail: string }>> = {
  pilot_run: {
    sentence: "Not confirmatory: this is a pilot run.",
    detail: "A pilot run never confirms a hypothesis.",
  },
  not_first_full_run: {
    sentence: "Not confirmatory: this is not the first full run of the study.",
    detail: "Only the first full run of a study is confirmatory.",
  },
  partial_run: {
    sentence: "Not confirmatory: the run did not complete, and this is a partial analysis of it.",
    detail: "A run that is paused or aborted confirms nothing. What is shown was computed from the replies stored so far and is not a result of the study.",
  },
};

export const TEST_TEXT: Readonly<Record<DecisionRow["test"], { name: string; estimate: string }>> = {
  paired_permutation: {
    name: "Paired permutation test on the mean difference",
    estimate: "Mean difference, quantum minus pseudo-random",
  },
  ks_two_sample: {
    name: "Two-sample Kolmogorov–Smirnov test on pooled tokens",
    estimate: "KS statistic",
  },
  mmd_hamming_permutation: {
    name: "Permutation test on the maximum mean discrepancy (Hamming kernel)",
    estimate: "MMD statistic",
  },
};

/** What "could not have failed" means for the check, as `control_can_fail` of `cards/design.py` decides it. */
const CANNOT_FAIL_TEXT = "The check had too few prompts or permutations to be able to return a difference at the corrected level.";

function replicatePairs(count: number): string {
  return count === 1 ? "1 pair of replicate arms" : `${count} pairs of replicate arms`;
}

/**
 * The negative control of one hypothesis, in words: a gate under decision matrix version 2, a check that
 * is reported and decides nothing under version 3 (`negative_control.gate`).
 *
 * The control is one check for each hypothesis: arms that ran the same pipeline on the same source (two seeds
 * of a control, two quantum arms) must not differ by more than chance. The table holds whether it passed, how
 * many pairs of replicate arms it covers, its Holm-adjusted p and whether it could have failed. It passes when
 * it was computed, finds no difference after correction and could have failed, so a check that could have
 * failed and did not pass found a difference, also where the table rounded its p up to the level. Each
 * sentence here states what the row settles, and says so where rounding leaves it open.
 */
export function negativeControlText(
  row: Pick<DecisionRow, "negative_control" | "reason">,
  table: Pick<DecisionsTable, "alpha" | "precision">,
): { passed: boolean; text: string } {
  const { passed, text } = checkText(row, table);
  // Decision matrix version 3: the check is reported beside the verdict and no row reads it.
  return row.negative_control.gate === false ? { passed, text: `${text} ${NOT_A_GATE_TEXT}` } : { passed, text };
}

/** What a check of a version-3 plan adds: it does not change the verdict. */
export const NOT_A_GATE_TEXT = "The check is reported beside the verdict and does not change it.";

function checkText(
  row: Pick<DecisionRow, "negative_control" | "reason">,
  table: Pick<DecisionsTable, "alpha" | "precision">,
): { passed: boolean; text: string } {
  const control = row.negative_control;
  const { passed, n_pairs: pairs } = control;
  const adjusted = control.p_adjusted ?? null;
  if (pairs === 0) {
    return { passed, text: "This comparison has one arm on each side, so no two arms are replicates of one another and no check could be made. The control is missing." };
  }
  if (adjusted === null) {
    return { passed, text: `The check of replicate arms (${replicatePairs(pairs)}) was not computed, so the control is missing.` };
  }
  const p = pRelation(adjusted, table.precision);
  const covered = `${replicatePairs(pairs)}; Holm-adjusted ${p}`;
  if (passed) {
    return { passed, text: `Replicate arms agree: the largest gap between two arms of one source is within chance (${covered}).` };
  }
  // A table written before the check was asked whether it could fail has no `can_fail`.
  const cannotFail = control.can_fail === false;
  // The table rounds, so an adjusted p shown at the level may have been just below it. The recorded reason
  // settles that when the control is what the script stopped at; an earlier row of the matrix leaves it open.
  const differs = adjusted < table.alpha || !cannotFail || row.reason === "negative_control" ? true
    : adjusted > table.alpha || row.reason === "negative_control_cannot_fail" ? false
      : null;
  const sentences: string[] = [];
  if (differs === true) {
    const rounded = adjusted < table.alpha ? "" : `, which was below the level α = ${tableNumber(table.alpha)} before the table rounded it`;
    sentences.push(`Replicate arms differ: the largest gap between two arms of one source is larger than chance allows (${covered}${rounded}).`);
    if (cannotFail) sentences.push(`In addition, the check could not have failed. ${CANNOT_FAIL_TEXT}`);
  } else if (differs === false) {
    sentences.push(`The check found no difference between replicate arms (${covered}). But it could not have failed. ${CANNOT_FAIL_TEXT} A check that could not have failed shows nothing.`);
  } else {
    sentences.push(`The Holm-adjusted ${p} is at the level α = ${tableNumber(table.alpha)} after rounding, so the table does not show whether the replicate arms differ. The check could not have failed. ${CANNOT_FAIL_TEXT}`);
  }
  return { passed, text: sentences.join(" ") };
}

/** One gap between two replicate arms, as the page lists it: an estimate with its interval and no p-value. */
export function gapText(gap: NonNullable<DecisionRow["negative_control"]["gaps"]>[number], level: number): string {
  const arms = `${gap.arm_a} minus ${gap.arm_b} (${gap.source === "quantum" ? "quantum arms" : "control seeds"})`;
  if (gap.gap === null) return `${arms}: not computed.`;
  const interval = gap.ci_lower === null || gap.ci_upper === null ? "" : `, ${percentText(level)} interval ${tableNumber(gap.ci_lower)} to ${tableNumber(gap.ci_upper)}`;
  return `${arms}: ${tableNumber(gap.gap)}${interval}.`;
}

/** A number exactly as the table holds it. */
export function tableNumber(value: number): string {
  return String(value);
}

/**
 * A p-value as the table holds it. The table rounds to `precision` places, so
 * a stored 0 means "smaller than the last place", which is what is printed.
 */
export function pText(value: number, precision: number): string {
  if (value !== 0 || !Number.isInteger(precision) || precision < 1 || precision > 12) return String(value);
  return `< ${(10 ** -precision).toFixed(precision)}`;
}

/** A p-value inside a sentence: "p = 0.0006", or "p < 0.000001" for a stored 0. */
export function pRelation(value: number, precision: number): string {
  const text = pText(value, precision);
  return text.startsWith("<") ? `p ${text}` : `p = ${text}`;
}

/** A share or a level (0.99) as a percentage (99%), without floating-point noise. */
export function percentText(value: number): string {
  return `${Number((value * 100).toFixed(4))}%`;
}

/** ε with two decimals, as the result sentences print it. */
export function epsilonText(value: number): string {
  return value.toFixed(2);
}
