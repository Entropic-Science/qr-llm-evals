import type { Arm, StudyConfig } from "@qr-evals/contracts";
import { controlsOf, hasSameRouteControls } from "../roster";
import { BUILT_IN_PLAN_TEXT, type BuiltInKind } from "../study-plan";

// What the plan of a study without a design block does with an outcome and with an observed arm
// (`StatisticalPlan.base` in `cards/statistical_plan.py`; "A study with a design block and a study without one"
// and "Supervision" in docs/ANALYSIS_PLAN.md). Every outcome of such a study is exploratory: it is reported as an
// estimate with its interval, with no correction and no verdict. The map draws no test of that plan, so where it
// speaks of one, it says what the plan registers and nothing more.

/** What the plan does with an outcome: it reports it as an estimate. */
export type FixedPlanUse = "estimate";

export const FIXED_PLAN_USES: readonly FixedPlanUse[] = ["estimate"];

export function fixedPlanUse(_cardId: string, _endpoint: string, _tier: number | null): FixedPlanUse {
  return "estimate";
}

const listed = (names: readonly string[]): string => (names.length <= 1 ? names[0] ?? "" : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`);

/**
 * What the plan of a study without a design does with the outcomes of one eval, as one sentence about all of them.
 */
export function fixedPlanSentences(outcomes: readonly { label: string; use: FixedPlanUse }[], _tier: number | null, kind: BuiltInKind = "estimates"): string[] {
  if (outcomes.length === 0) return [];
  const labels = outcomes.map((outcome) => outcome.label);
  const subject = labels.length > 1 ? `All ${labels.length} outcomes` : listed(labels);
  const verb = labels.length > 1 ? "are" : "is";
  return [`${subject} ${verb} reported by ${BUILT_IN_PLAN_TEXT[kind].name} as ${labels.length > 1 ? "estimates" : "an estimate"} with ${labels.length > 1 ? "their intervals" : "its interval"}, with no verdict.`];
}

const available = (arm: Arm) => (arm.availability ?? "available") === "available";
const observed = (arm: Arm) => (arm.observer_mode ?? "unsupervised") === "supervised";

/** What a designed study does with the observed arm. */
export const OBSERVED_ARM_IN_DESIGN = "Its comparison is exploratory and gets no verdict.";

const capital = (text: string) => `${text.charAt(0).toUpperCase()}${text.slice(1)}`;

/**
 * What the plan of a study without a design does with an observed quantum arm, given the arms of its model
 * and sampling preset. The plan compares it with all the unobserved quantum arms taken together. Where there is
 * no unobserved quantum arm, the observed one stands in as the quantum arm against its controls. The plan leaves
 * out an arm that is switched off. What is said of the arm before it is known which arms stand beside it is
 * `observedArm` of `BUILT_IN_PLAN_TEXT`.
 */
export function observedArmInFixedPlan(
  arm: Arm, cell: readonly Arm[], conditioning: StudyConfig["conditioning"] = undefined, kind: BuiltInKind = "estimates",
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
    const together = unobserved > 1;
    return {
      sub: "compared with unobserved quantum",
      story: `${capital(plan)} compares it with the ${together ? `${unobserved} unobserved quantum arms, taken together` : "unobserved quantum arm"}, and reports the result as an estimate with its interval.`,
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
