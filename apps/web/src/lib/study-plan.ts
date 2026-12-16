import type { StudyConfig } from "@qr-evals/contracts";
import { planContrasts } from "./design";

// Which analysis plan the server gives a study, and the words the page has for it.
//
// `StatisticalPlan.from_config` (`cards/statistical_plan.py`) builds one plan for every study, under the
// comparison rule of `comparison_version: 2`: one test of the sources for each comparison, all its quantum arms
// against all its controls, the arm labels permuted within a prompt; the pairs of replicate arms reported beside
// it. A study with a `design` block registers hypotheses (`designed`). A study without one registers none
// (`estimates`): every outcome is exploratory and reported as an estimate with its interval, without a verdict.
//
// Every view that speaks of the plan of a study without a design asks here, so that no sentence names a plan
// the server does not apply.

export type PlanKind = "estimates" | "designed";
/** The plan of a study without a design block. */
export type BuiltInKind = Exclude<PlanKind, "designed">;

/** Which plan the server builds for the study. */
export function planKind(config: Pick<StudyConfig, "design">): PlanKind {
  return (config.design ?? null) !== null ? "designed" : "estimates";
}

/** What the page says of a plan without a design, wherever it does not depend on the study's arms. */
export interface BuiltInPlanText {
  /** The plan inside a sentence. */
  name: string;
  /** The plan as a label. */
  title: string;
  /**
   * That the draft is on it: the message of the problem `design.estimates_only`, which `problems()` of
   * `cards/design.py` states in the same words, and how the map's banner begins.
   */
  uses: string;
  /** The Design step, where the fields of a design would be. */
  untilDeclared: string;
  /** The load report, after the counts of the file. */
  loaded: string;
  /** The evidence preview beside the estimate. */
  notRated: string;
  /** The "Hypotheses" row of the Review step. */
  hypotheses: string;
  /** What becomes of a designed study when its design block is taken out. */
  afterRemoval: string;
  /** What the plan does with an observed quantum arm, said before it is known which arms stand beside it. */
  observedArm: string;
}

export const BUILT_IN_PLAN_TEXT: Readonly<Record<BuiltInKind, BuiltInPlanText>> = {
  estimates: {
    name: "the built-in plan",
    title: "Built-in plan",
    uses: "This draft registers no hypothesis: its results are estimates with intervals, and no verdict is reached.",
    untilDeclared: "Until a design is declared, the built-in plan applies: every outcome is exploratory and reported as an estimate with its interval, with all the quantum arms of a comparison taken together against all its controls. It resolves no hypothesis to a verdict, and no sample size is rated for it.",
    loaded: "No design block: every outcome will be reported as an estimate with its interval, and no verdict is reached, until you add a design on the Design step.",
    notRated: "This draft registers no hypothesis, so no sample size is rated here.",
    hypotheses: "None: every outcome is reported as an estimate.",
    afterRemoval: "The study then registers no hypothesis: every outcome is reported as an estimate with its interval, and its hash changes.",
    observedArm: "Without a design it is compared with the unobserved quantum arms of the same comparison, taken together, and the result is reported as an estimate with its interval. In a comparison without an unobserved quantum arm it is compared with its controls instead.",
  },
};

/** One test of the sources: the arms of both sides, by id. */
export interface PlanSource { model: string; sampling: string; quantum: string[]; controls: string[] }

export interface StudyPlan {
  kind: PlanKind;
  /** The words for the plan of a study without a design block; `null` for a designed study. */
  text: BuiltInPlanText | null;
  /** The tests of the sources the plan makes for each outcome, in the plan's order. */
  sources: PlanSource[];
  /** Pairs of replicate arms the plan reports: control seeds, and quantum arms. */
  pairs: { seeds: number; quantum: number };
  /**
   * What the built-in plan does with this study's arms, in sentences: the rule, then the arms it found. Empty
   * for a designed study, which draws its tests.
   */
  arms: string[];
  /** The last of `arms` alone, for a text that has stated the rule already: the arms it found; else `null`. */
  found: string | null;
  /** The pairs of replicate arms the symmetric plan reports, and that it has no check of them; else `null`. */
  replicates: string | null;
  /** How the symmetric plan tests an outcome, for the reader who asks; empty otherwise. */
  tests: string[];
  /** The banner of the study map; `null` for a designed study, whose tests are drawn. */
  banner: string | null;
}

/** What the map does not draw of a study without a design. */
const NOT_DRAWN = "Tests, gates and verdicts are not drawn.";

const counted = (count: number, noun: string) => `${count} ${noun}${count === 1 ? "" : "s"}`;
const listed = (parts: readonly string[]) => (parts.length <= 1 ? parts[0] ?? "" : `${parts.slice(0, -1).join(", ")}, and ${parts[parts.length - 1]}`);
const sides = (source: PlanSource) => `${counted(source.quantum.length, "quantum arm")} against ${counted(source.controls.length, "control")}`;

function armSentences(sources: readonly PlanSource[]): string[] {
  if (sources.length === 0) return ["No comparison of this draft has both a quantum arm and a control, so the plan has no test of the sources yet."];
  const rule = "For each outcome it tests the sources once in a comparison: all the quantum arms together against all the controls.";
  const first = sources[0]!;
  if (sources.length === 1) return [rule, `Here that is ${sides(first)}.`];
  const alike = sources.every((source) => source.quantum.length === first.quantum.length && source.controls.length === first.controls.length);
  if (alike) return [rule, `Here that is ${sides(first)} in each of the ${sources.length} comparisons.`];
  return [rule, `Here that is ${listed(sources.map((source) => `${sides(source)} in ${source.model} · ${source.sampling}`))}.`];
}

function replicateSentence(pairs: StudyPlan["pairs"]): string {
  const check = "the check of replicate arms belongs to a design and is not made";
  const parts = [
    ...(pairs.seeds > 0 ? [`${counted(pairs.seeds, "pair")} of control seeds`] : []),
    ...(pairs.quantum > 0 ? [`${counted(pairs.quantum, "pair")} of quantum arms`] : []),
  ];
  if (parts.length === 0) return `No two arms of one source run, so no pair of replicate arms is reported; ${check}.`;
  const total = pairs.seeds + pairs.quantum;
  const said = parts.join(" and ");
  return `${said.charAt(0).toUpperCase()}${said.slice(1)} ${total === 1 ? "is" : "are"} reported beside that test; ${check}.`;
}

const SYMMETRIC_TESTS: readonly string[] = [
  "A paired outcome is compared by permuting the arm labels within a prompt, a yes-or-no outcome included. The token tests (KS, MMD) pool the tokens of each side. Every result is an estimate with its interval.",
];

/** The plan the server builds for the study, and what the page says of it. */
export function studyPlan(config: StudyConfig): StudyPlan {
  const kind = planKind(config);
  const contrasts = planContrasts(config);
  const sources = contrasts.filter((contrast) => contrast.kind === "source")
    .map((contrast) => ({ model: contrast.model, sampling: contrast.sampling, quantum: [...contrast.a], controls: [...contrast.b] }));
  const pairs = {
    seeds: contrasts.filter((contrast) => contrast.kind === "seed_vs_seed").length,
    quantum: contrasts.filter((contrast) => contrast.kind === "quantum_vs_quantum").length,
  };
  if (kind === "designed") return { kind, text: null, sources, pairs, arms: [], found: null, replicates: null, tests: [], banner: null };
  const text = BUILT_IN_PLAN_TEXT[kind];
  const arms = armSentences(sources);
  return {
    kind, text, sources, pairs, arms, found: arms[arms.length - 1] ?? null, replicates: replicateSentence(pairs), tests: [...SYMMETRIC_TESTS],
    banner: [text.uses, ...arms, NOT_DRAWN].join(" "),
  };
}

/** The words for the plan of a study without a design block; `null` for a designed study. */
export function builtInPlanText(config: Pick<StudyConfig, "design">): BuiltInPlanText | null {
  const kind = planKind(config);
  return kind === "designed" ? null : BUILT_IN_PLAN_TEXT[kind];
}
