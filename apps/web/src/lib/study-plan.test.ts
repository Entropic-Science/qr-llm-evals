import type { StudyConfig } from "@qr-evals/contracts";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

import fixture from "../../../../packages/contracts/fixtures/design.json";
import { studyTemplate } from "./config-store";
import { BUILT_IN_PLAN_TEXT, builtInPlanText, planKind, studyPlan } from "./study-plan";

const repo = (path: string) => readFileSync(resolve(process.cwd(), "../..", path), "utf-8");

interface Contrast { kind: string; model: string; sampling: string; a: string[]; b: string[] }
interface Case { name: string; config: Record<string, unknown>; contrasts: Contrast[] | null; problems: { code: string; message: string }[] }
const cases = fixture.cases as unknown as Case[];
const named = (name: string): Case => {
  const found = cases.find((item) => item.name === name);
  if (!found) throw new Error(`design.json has no case ${name}`);
  return found;
};
const configOf = (item: Case) => item.config as unknown as StudyConfig;
const blocks = (item: Case) => ({ design: item.config.design ?? null }) as Pick<StudyConfig, "design">;

describe("which plan the server gives a study", () => {
  it("is decided by the design block alone", () => {
    expect(planKind({ design: null })).toBe("estimates");
    expect(planKind({})).toBe("estimates");
    expect(planKind({ design: studyTemplate().design! })).toBe("designed");
    const has = (path: string, block: string) => new RegExp(`^${block}:`, "m").test(repo(path));
    expect(has("studies/registry_canary.yaml", "design")).toBe(false);
    expect(has("studies/thesis_prompt_or_physics/smoke.yaml", "design")).toBe(true);
  });

  it.each(cases.filter((item) => item.contrasts !== null).map((item) => [item.name, item] as const))("%s: finds the arms of each test of the sources as the backend's plan has them", (_name, item) => {
    const plan = studyPlan(configOf(item));
    const sources = item.contrasts!.filter((contrast) => contrast.kind === "source");
    expect(plan.sources).toEqual(sources.map((contrast) => ({ model: contrast.model, sampling: contrast.sampling, quantum: contrast.a, controls: contrast.b })));
    expect(plan.pairs).toEqual({
      seeds: item.contrasts!.filter((contrast) => contrast.kind === "seed_vs_seed").length,
      quantum: item.contrasts!.filter((contrast) => contrast.kind === "quantum_vs_quantum").length,
    });
  });

  it("says that a draft is on a plan without a design in the backend's own words", () => {
    const without = cases.filter((item) => (item.config.design ?? null) === null);
    for (const item of without) {
      const said = item.problems.find((problem) => problem.code === "design.estimates_only");
      expect(said?.message, item.name).toBe(BUILT_IN_PLAN_TEXT.estimates.uses);
      expect(builtInPlanText(blocks(item)), item.name).toBe(BUILT_IN_PLAN_TEXT.estimates);
    }
    expect(builtInPlanText(blocks(named("three_quantum_arms")))).toBeNull();
  });
});

describe("the words for a plan without a design", () => {
  it("promises nothing it does not do", () => {
    for (const [key, sentence] of Object.entries(BUILT_IN_PLAN_TEXT.estimates)) {
      expect(sentence, key).not.toMatch(/Study 1 plan|Holm|negative control|check of replicate arms (is|are) made|McNemar/);
    }
    expect(BUILT_IN_PLAN_TEXT.estimates.name).toBe("the built-in plan");
  });

  it("says what the built-in plan does with the arms of the thesis template's shape", () => {
    const plan = studyPlan(configOf(named("three_quantum_arms_no_design")));
    expect(plan.kind).toBe("estimates");
    expect(plan.sources).toEqual([{
      model: "qr-llm", sampling: "creative",
      quantum: ["qrng_unsupervised", "qrng_unsupervised_2", "qrng_unsupervised_3"],
      controls: ["prng_uniform_1", "prng_uniform_7", "prng_uniform_42"],
    }]);
    expect(plan.arms).toEqual([
      "For each outcome it tests the sources once in a comparison: all the quantum arms together against all the controls.",
      "Here that is 3 quantum arms against 3 controls.",
    ]);
    expect(plan.found).toBe("Here that is 3 quantum arms against 3 controls.");
    expect(plan.replicates).toBe("3 pairs of control seeds and 3 pairs of quantum arms are reported beside that test; the check of replicate arms belongs to a design and is not made.");
    expect(plan.tests).toEqual(["A paired outcome is compared by permuting the arm labels within a prompt, a yes-or-no outcome included. The token tests (KS, MMD) pool the tokens of each side. Every result is an estimate with its interval."]);
    expect(plan.banner).toBe(`${BUILT_IN_PLAN_TEXT.estimates.uses} ${plan.arms.join(" ")} Tests, gates and verdicts are not drawn.`);
  });

  it("counts what it found: one arm on a side, several comparisons, none", () => {
    const base = configOf(named("three_quantum_arms_no_design"));
    const only = (ids: readonly string[]) => ({ ...base, arms: base.arms.filter((arm) => ids.includes(arm.id)) });

    const one = studyPlan(only(["qrng_unsupervised", "prng_uniform_1"]));
    expect(one.arms[1]).toBe("Here that is 1 quantum arm against 1 control.");
    expect(one.replicates).toBe("No two arms of one source run, so no pair of replicate arms is reported; the check of replicate arms belongs to a design and is not made.");

    const oneSeedPair = studyPlan(only(["qrng_unsupervised", "prng_uniform_1", "prng_uniform_7"]));
    expect(oneSeedPair.replicates).toBe("1 pair of control seeds is reported beside that test; the check of replicate arms belongs to a design and is not made.");

    const second = base.arms.map((arm) => ({ ...arm, id: `${arm.id}__t1`, sampling: "t1_minp" as const }));
    const alike = studyPlan({ ...base, arms: [...base.arms, ...second] });
    expect(alike.arms[1]).toBe("Here that is 3 quantum arms against 3 controls in each of the 2 comparisons.");

    const uneven = studyPlan({ ...base, arms: [...base.arms, ...second.filter((arm) => !["qrng_unsupervised_2__t1", "qrng_unsupervised_3__t1", "prng_uniform_42__t1"].includes(arm.id))] });
    expect(uneven.arms[1]).toBe("Here that is 3 quantum arms against 3 controls in qr-llm · creative, and 1 quantum arm against 2 controls in qr-llm · t1_minp.");

    const none = studyPlan(only(["prng_uniform_1", "prng_uniform_7"]));
    expect(none.arms).toEqual(["No comparison of this draft has both a quantum arm and a control, so the plan has no test of the sources yet."]);
    expect(none.found).toBe(none.arms[0]);
    expect(none.banner).toContain("Tests, gates and verdicts are not drawn.");
  });

  it("has nothing to say of a designed study, whose tests are drawn", () => {
    expect(studyPlan(configOf(named("three_quantum_arms")))).toMatchObject({ kind: "designed", text: null, arms: [], found: null, replicates: null, tests: [], banner: null });
  });
});
