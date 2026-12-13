import type { StudyConfig } from "@qr-evals/contracts";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

import fixture from "../../../../packages/contracts/fixtures/design.json";
import { studyTemplate } from "./config-store";
import { BUILT_IN_PLAN_TEXT, builtInPlanText, planKind, studyPlan, type BuiltInKind } from "./study-plan";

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
const blocks = (item: Case) => ({ design: item.config.design ?? null, conditioning: item.config.conditioning ?? null }) as Pick<StudyConfig, "design" | "conditioning">;

describe("which plan the server gives a study", () => {
  it("is decided by the two blocks the backend reads", () => {
    // The rule `planKind` restates. If either line moves, the three kinds have to be read again.
    const source = repo("backend/src/qr_llm_evals/cards/statistical_plan.py");
    expect(source).toContain('return data.get("design") is not None or data.get("conditioning") is not None');
    expect(source).toContain('if data.get("design") is None:\n            return cls._legacy(data, cards, symmetric=registers_comparison(data))');
    expect(source).toContain("comparison_version=COMPARISON_VERSION if symmetric else None,");

    const design = studyTemplate().design!;
    const conditioning = studyTemplate().conditioning!;
    expect(planKind({ design: null, conditioning: null })).toBe("fixed");
    expect(planKind({})).toBe("fixed");
    expect(planKind({ design: null, conditioning })).toBe("symmetric");
    expect(planKind({ design, conditioning })).toBe("designed");
    expect(planKind({ design, conditioning: null })).toBe("designed");
  });

  it("reads the three study files an operator loads as the three kinds", () => {
    // The web app has no YAML parser; a block is a key at the start of a line.
    const has = (path: string, block: string) => new RegExp(`^${block}:`, "m").test(repo(path));
    const kindOf = (path: string) => planKind({
      design: has(path, "design") ? studyTemplate().design! : null,
      conditioning: has(path, "conditioning") ? studyTemplate().conditioning! : null,
    });
    expect(kindOf("studies/study1.yaml")).toBe("fixed");
    // The acceptance canary registers its entropy and no hypotheses.
    expect(kindOf("studies/registry_canary.yaml")).toBe("symmetric");
    // The thesis study registers the recommended design (the owner's decision of 13 December 2026), as its smoke does.
    expect(kindOf("studies/thesis_prompt_or_physics/study.yaml")).toBe("designed");
    expect(kindOf("studies/thesis_prompt_or_physics/smoke.yaml")).toBe("designed");
  });

  it("covers all three kinds in the fixture, the thesis template's shape among them", () => {
    const kinds = new Set(cases.map((item) => planKind(blocks(item))));
    expect(kinds).toEqual(new Set(["fixed", "symmetric", "designed"]));
    expect(planKind(blocks(named("study1_legacy")))).toBe("fixed");
    expect(planKind(blocks(named("three_quantum_arms_no_design")))).toBe("symmetric");
    expect(planKind(blocks(named("with_intent")))).toBe("symmetric");
    expect(planKind(blocks(named("three_quantum_arms")))).toBe("designed");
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
    expect(new Set(without.map((item) => planKind(blocks(item))))).toEqual(new Set(["fixed", "symmetric"]));
    for (const item of without) {
      const kind = planKind(blocks(item)) as BuiltInKind;
      const said = item.problems.find((problem) => problem.code === "design.legacy_plan");
      expect(said?.message, item.name).toBe(BUILT_IN_PLAN_TEXT[kind].uses);
      expect(builtInPlanText(blocks(item)), item.name).toBe(BUILT_IN_PLAN_TEXT[kind]);
    }
    expect(builtInPlanText(blocks(named("three_quantum_arms")))).toBeNull();
  });
});

describe("the words for a plan without a design", () => {
  it("keeps every sentence about the fixed Study 1 plan as it was", () => {
    expect(BUILT_IN_PLAN_TEXT.fixed).toEqual({
      name: "the fixed Study 1 plan",
      title: "Fixed Study 1 plan",
      uses: "This draft uses the fixed Study 1 plan.",
      untilDeclared: "Until a design is declared, the built-in Study 1 plan applies. Its hypotheses, outcomes and tests are fixed by the harness and cannot be edited here; it resolves no hypothesis to a verdict, and no sample size is rated for it.",
      loaded: "No design block: the analysis plan will be the built-in Study 1 plan until you add one on the Design step.",
      notRated: "This draft uses the fixed Study 1 plan, so no sample size is rated here.",
      hypotheses: "None of its own: the built-in Study 1 plan applies.",
      afterRemoval: "The study is then analysed on the built-in Study 1 plan, which resolves no hypothesis to a verdict, and its hash changes.",
      observedArm: "The fixed Study 1 plan tests it against the unobserved quantum arm of the same comparison on the primary outcomes of that plan, corrected with Holm in a family of their own. In a comparison without an unobserved quantum arm it is tested against the seeded controls instead.",
    });
    const plan = studyPlan(configOf(named("study1_legacy")));
    expect(plan).toMatchObject({ kind: "fixed", arms: [], found: null, replicates: null, tests: [], banner: "This draft uses the fixed Study 1 plan. Tests, gates and verdicts are not drawn." });
  });

  it("never calls the plan of a study with a conditioning block the Study 1 plan as such, and promises nothing it does not do", () => {
    const text = BUILT_IN_PLAN_TEXT.symmetric;
    expect(Object.keys(text)).toEqual(Object.keys(BUILT_IN_PLAN_TEXT.fixed));
    for (const [key, sentence] of Object.entries(text)) {
      expect(sentence, key).not.toMatch(/the (fixed|built-in) Study 1 plan/);
      // No design: no verdict, no check of replicate arms, no rated sample size, no registered hypothesis of its own.
      expect(sentence, key).not.toMatch(/negative control|check of replicate arms (is|are) made|McNemar/);
    }
    expect(text.name).toBe("the built-in plan");
    expect(text.uses).toBe("This draft uses the built-in plan, which resolves no hypothesis to a verdict.");
    // What the analysis plan says the plan is: the built-in plan with the comparison of all arms.
    const doc = repo("docs/ANALYSIS_PLAN.md").replace(/\s+/g, " ");
    expect(doc).toContain("A study with a `conditioning` block and no `design` block gets the built-in plan with that comparison: one source contrast for each comparison instead of one for each quantum arm, the pairs of quantum arms beside the pairs of seeds, the permutation of arm labels as its paired test, and no McNemar test.");
  });

  it("says what the built-in plan does with the arms of the thesis template's shape", () => {
    const plan = studyPlan(configOf(named("three_quantum_arms_no_design")));
    expect(plan.kind).toBe("symmetric");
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
    expect(plan.tests).toEqual(["A paired outcome is tested by permuting the arm labels within a prompt, a yes-or-no outcome included. The token tests (KS, MMD) pool the tokens of each side."]);
    expect(plan.banner).toBe(`${BUILT_IN_PLAN_TEXT.symmetric.uses} ${plan.arms.join(" ")} Tests, gates and verdicts are not drawn.`);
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
