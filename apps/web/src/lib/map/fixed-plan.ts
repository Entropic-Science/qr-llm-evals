import type { Arm, StudyConfig } from "@qr-evals/contracts";
import { controlsOf, hasSameRouteControls } from "../roster";
import { BUILT_IN_PLAN_TEXT, type BuiltInKind } from "../study-plan";

// What the plan of a study without a design block does with an outcome and with an observed arm (`_legacy` in
// `cards/statistical_plan.py`; "Two kinds of plan", "Study 1 legacy plan", "Secondary tests and equivalence"
// and "Supervision" in docs/ANALYSIS_PLAN.md). There are two such plans (`../study-plan`): the fixed Study 1
// plan of a study without a conditioning block, and the built-in plan of a study with one. Both give an outcome
// the same role and the same correction; they differ in which arms a test holds against which, so the
// sentences about an outcome differ in the plan's name alone and the ones about an observed arm in more. The
// map draws neither plan, so where it speaks of one, it has to say what that plan registers and nothing more.
// Checked in `fixed-plan.test.ts` against the backend's own tables and frozen plans.

const refKey = (cardId: string, endpoint: string) => `${cardId}/${endpoint}`;

/** The four primary outcomes of the plan: `PRIMARY_TESTS` of `cards/statistical_plan.py`. */
export const FIXED_PRIMARIES: readonly string[] = [
  "tier0_pit_residuals/pit_ks_two_sample",
  "tier0_mmd_hamming/mmd_hamming",
  "unpredictabench/ks100_pass_rate",
  "novelty_bench/distinct_k",
];

/** The Tier 4 outcomes the plan still tests: `CONFIRMATORY_SECONDARIES` of `cards/statistical_plan.py`. */
export const FIXED_CONFIRMATORY_SECONDARIES: readonly string[] = [
  "source_guessing/guess_accuracy",
  "source_guessing_self_report/guess_accuracy",
  "opinion_quantum_sampling/actual_main_effect_axis_score",
];

/**
 * What the plan does with an outcome:
 * - `primary`: one of its four primary outcomes, Holm-corrected at 0.05;
 * - `secondary`: corrected by Benjamini–Hochberg at 0.05 within the eval's tier;
 * - `ungated`: a Tier 4 outcome it calls exploratory and holds to no significance level.
 */
export type FixedPlanUse = "primary" | "secondary" | "ungated";

export const FIXED_PLAN_USES: readonly FixedPlanUse[] = ["primary", "secondary", "ungated"];

export function fixedPlanUse(cardId: string, endpoint: string, tier: number | null): FixedPlanUse {
  const key = refKey(cardId, endpoint);
  if (FIXED_PRIMARIES.includes(key)) return "primary";
  return tier === 4 && !FIXED_CONFIRMATORY_SECONDARIES.includes(key) ? "ungated" : "secondary";
}

const listed = (names: readonly string[]): string => (names.length <= 1 ? names[0] ?? "" : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`);

function useClause(use: FixedPlanUse, many: boolean, tier: number | null, plan: string): string {
  const it = many ? "they are" : "it is";
  switch (use) {
    case "primary":
      return `${many ? "are primary outcomes" : "is a primary outcome"} of ${plan}: ${it} tested with Holm correction at α = 0.05 across the primary outcomes of that plan.`;
    case "secondary":
      return `${many ? "are secondary outcomes" : "is a secondary outcome"} of ${plan}: ${it} tested with Benjamini–Hochberg correction at 0.05 across the secondary outcomes of ${tier === null ? "its tier" : `tier ${tier}`}.`;
    case "ungated":
      return `${many ? "are" : "is"} reported as exploratory by ${plan}, with no significance threshold.`;
  }
}

/**
 * What the plan of a study without a design does with the outcomes of one eval, as sentences: one per use, the
 * tested outcomes first. An eval whose outcomes all have one use gets one sentence about all of them. `kind`
 * names the plan; the uses are the same under both.
 */
export function fixedPlanSentences(outcomes: readonly { label: string; use: FixedPlanUse }[], tier: number | null, kind: BuiltInKind = "fixed"): string[] {
  const groups = FIXED_PLAN_USES
    .map((use) => ({ use, labels: outcomes.filter((outcome) => outcome.use === use).map((outcome) => outcome.label) }))
    .filter((group) => group.labels.length > 0);
  return groups.map(({ use, labels }) => {
    const subject = groups.length === 1 && labels.length > 1 ? `All ${labels.length} outcomes` : listed(labels);
    return `${subject} ${useClause(use, labels.length > 1, tier, BUILT_IN_PLAN_TEXT[kind].name)}`;
  });
}

const available = (arm: Arm) => (arm.availability ?? "available") === "available";
const observed = (arm: Arm) => (arm.observer_mode ?? "unsupervised") === "supervised";

/** What a designed study does with the observed arm. */
export const OBSERVED_ARM_IN_DESIGN = "Its comparison is exploratory and gets no verdict.";

const capital = (text: string) => `${text.charAt(0).toUpperCase()}${text.slice(1)}`;

/**
 * What the plan of a study without a design does with an observed quantum arm, given the arms of its model
 * and sampling preset. The plan compares it with the unobserved quantum arms on its primary outcomes, in a
 * Holm family of its own: the fixed Study 1 plan with the unobserved quantum arm, the built-in plan of a study
 * with a conditioning block with all of them taken together. Where there is no unobserved quantum arm, the
 * observed one stands in as the quantum arm against its controls. The plan leaves out an arm that is switched
 * off. What is said of the arm before it is known which arms stand beside it is `observedArm` of
 * `BUILT_IN_PLAN_TEXT`.
 */
export function observedArmInFixedPlan(
  arm: Arm, cell: readonly Arm[], conditioning: StudyConfig["conditioning"] = null, kind: BuiltInKind = "fixed",
): { sub: string; story: string; design: string } {
  const plan = BUILT_IN_PLAN_TEXT[kind].name;
  if (!available(arm)) {
    return {
      sub: "switched off, not compared",
      story: `It is switched off, so ${plan} does not compare it with any arm.`,
      design: "Compared with no arm while it is switched off.",
    };
  }
  const running = cell.filter(available);
  const unobserved = running.filter((other) => other.source === "qrng" && !observed(other)).length;
  if (unobserved > 0) {
    // The built-in plan holds the observed arm against all the unobserved quantum arms in one contrast.
    const together = kind === "symmetric" && unobserved > 1;
    return {
      sub: "tested against unobserved quantum",
      story: `${capital(plan)} tests it against the ${together ? `${unobserved} unobserved quantum arms, taken together,` : "unobserved quantum arm"} on the primary outcomes of that plan, corrected with Holm in a family of their own.`,
      design: together ? `Compared with the ${unobserved} unobserved quantum arms, pooled.` : "Compared with the unobserved quantum arm.",
    };
  }
  // Observed same-route controls on its path are its controls, as in a study with intent (`controlsOf`).
  if (hasSameRouteControls(arm, running, conditioning)) {
    return {
      sub: "tested against its same-route controls",
      story: `This comparison has no unobserved quantum arm, and the same-route controls on this arm's path are observed with it, so ${plan} tests this arm against them.`,
      design: "Compared with the observed same-route controls, pooled.",
    };
  }
  if (controlsOf(arm, running, conditioning).length > 0) {
    return {
      sub: "tested against the seeded controls",
      story: `This comparison has no unobserved quantum arm, so ${plan} tests this arm against the seeded controls in its place.`,
      design: "Compared with the seeded controls, pooled.",
    };
  }
  return {
    sub: "nothing to compare it with",
    story: `This comparison has no unobserved quantum arm and no seeded control, so ${plan} has nothing to compare this arm with.`,
    design: "Compared with no arm.",
  };
}
