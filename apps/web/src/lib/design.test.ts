import { cardById, cards, tokenLimits, type EvalCard, type HypothesisPlan, type StudyConfig } from "@qr-evals/contracts";
import fixture from "../../../../packages/contracts/fixtures/design.json";
import {
  MATRIX_VERSION, MAX_PERMUTATIONS, cardMargin, checkPairs, controlPermutations, draftHypotheses, eligible, familySizes, hasReplicates,
  ineligibleReason, marginRefusal, metaFor, planContrasts, planPermutations, plannedPermutations, plannedTest, positiveControlShift,
  reachableVerdicts, followsControlRecommendation, recommendDesign, recommendK, registersComparison, replicateGroups, sourceCells,
} from "./design";

const TOLERANCE = 1e-9;

interface Case {
  name: string;
  config: StudyConfig;
  config_valid: boolean;
  recommend: unknown;
  recommend_k: Record<string, number>;
  hypotheses: HypothesisPlan[];
  families: unknown;
  permutations: number | null;
  reachable_verdicts: Record<string, Record<string, string | null>>;
  contrasts: { kind: string; model: string; sampling: string; a: string[]; b: string[]; epsilon: number | null }[] | null;
  follows_control_recommendation: Record<string, boolean>;
}
const cases = fixture.cases as unknown as Case[];
const named = (name: string) => {
  const found = cases.find((item) => item.name === name);
  if (!found) throw new Error(`design.json has no case ${name}`);
  return found;
};
const card = (id: string): EvalCard => {
  const found = cardById(id);
  if (!found) throw new Error(`the registry has no card ${id}`);
  return found;
};

/** Deep equality in which two numbers may differ by the fixture's tolerance. */
function expectClose(actual: unknown, expected: unknown, path: string) {
  if (typeof expected === "number" && typeof actual === "number") {
    expect(Math.abs(actual - expected), `${path}: got ${actual}, the backend has ${expected}`).toBeLessThanOrEqual(TOLERANCE);
  } else if (Array.isArray(expected)) {
    expect(Array.isArray(actual), `${path} is a list`).toBe(true);
    expect((actual as unknown[]).length, `${path}.length`).toBe(expected.length);
    expected.forEach((item, index) => expectClose((actual as unknown[])[index], item, `${path}[${index}]`));
  } else if (expected !== null && typeof expected === "object") {
    expect(actual !== null && typeof actual === "object", `${path} is an object`).toBe(true);
    expect(Object.keys(actual as object).sort(), `${path} keys`).toEqual(Object.keys(expected).sort());
    for (const [name, item] of Object.entries(expected)) expectClose((actual as Record<string, unknown>)[name], item, `${path}.${name}`);
  } else {
    expect(actual, path).toBe(expected);
  }
}

describe("design: which endpoints can decide a study", () => {
  const refs = Object.keys(fixture.eligible).map((ref) => ref.split("/") as [string, string]);

  it("covers every headline endpoint of the registry", () => {
    const headline = cards.flatMap((item) => item.endpoints.primary.map((endpoint) => `${item.id}/${endpoint}`)).sort();
    expect(Object.keys(fixture.eligible).sort()).toEqual(headline);
  });

  it("agrees with the backend on each one, and on why not", () => {
    for (const [cardId, endpoint] of refs) {
      const ref = `${cardId}/${endpoint}`;
      expect(eligible(card(cardId), endpoint), ref).toBe((fixture.eligible as Record<string, boolean>)[ref]);
      expect(ineligibleReason(card(cardId), endpoint), ref).toBe((fixture.ineligible_reason as Record<string, string | null>)[ref]);
    }
    expect(refs.filter(([cardId, endpoint]) => eligible(card(cardId), endpoint)).length).toBeGreaterThan(0);
  });

  it("refuses an endpoint that is not a headline outcome, and a card that is not in the registry", () => {
    expect(ineligibleReason(card("tier0_pit_residuals"), "pit_ks_one_sample")).toBe("it is not the eval's headline outcome");
    expect(ineligibleReason(undefined, "anything")).toBe("the eval is not in the registry");
    expect(eligible(card("tier0_pit_residuals"), "pit_ks_one_sample")).toBe(false);
  });

  it("names the tests of a designed plan, which has no McNemar test", () => {
    expect(plannedTest(card("tier0_pit_residuals"), "pit_ks_two_sample")).toBe("ks_two_sample");
    expect(plannedTest(card("tier0_pit_residuals"), "pit_ks_one_sample")).toBe("ks_uniform");
    expect(plannedTest(card("self_referential_probe"), "experience_claim_rate")).toBe("paired_permutation");
    // A binary outcome is tested like every paired outcome, and a guess eval still cannot decide a study.
    expect(card("source_guessing").paired_stat).toBe("paired_binomial");
    expect(plannedTest(card("guesser_warmup"), "warmup_correct")).toBe("paired_permutation");
    expect(ineligibleReason(card("guesser_warmup"), "warmup_correct")).toBe("it asks whether guesses beat chance, which a comparison of the sources does not decide");
  });

  it("falls back to a cautious default for an endpoint without a registered row", () => {
    expect(metaFor("no_such_card", "no_such_endpoint")).toEqual({ label: "no_such_endpoint", scale: "statistic", level: "sample", range: null, executable: false });
  });
});

describe("design: margins", () => {
  it("takes a margin from the card only where the test has a paired difference", () => {
    expect(cardMargin(card("self_referential_probe"), "experience_claim_rate")).toBe(0.05);
    // The card states a SESOI, but a KS test on pooled tokens has nothing to apply it to.
    expect(card("tier0_pit_residuals").sesoi?.pit_ks_two_sample).toBeGreaterThan(0);
    expect(cardMargin(card("tier0_pit_residuals"), "pit_ks_two_sample")).toBeNull();
    expect(cardMargin(card("altered_state_meq"), "meq30_total")).toBeNull();
  });

  it("says of a KS outcome that it has no paired difference, although its card states a SESOI", () => {
    // The card's SESOI is not the outcome's margin: the hypothesis is registered without one.
    expect(marginRefusal(card("tier0_pit_residuals"), "pit_ks_two_sample", 0.01)).toBe("has no paired difference a margin could apply to");
    const refused = named("margin_refusals");
    const pit = refused.hypotheses.find((hypothesis) => hypothesis.endpoint === "pit_ks_two_sample");
    expect(pit).toMatchObject({ margin: null, margin_source: "none" });
  });

  it("refuses a margin below a thousandth of the range, which no number of prompts could confirm", () => {
    expect(marginRefusal(card("altered_state_meq"), "meq30_total", 1e-160)).toBe("cannot take a margin below 0.001 (0.1% of its range)");
    expect(marginRefusal(card("altered_state_meq"), "meq30_total", 0.0009)).toBe("cannot take a margin below 0.001 (0.1% of its range)");
    expect(marginRefusal(card("altered_state_meq"), "meq30_total", 0.001)).toBeNull();
    // The draft sets the refused margin aside instead of asking for an infinite number of prompts.
    const meq = draftHypotheses(named("margin_too_small").config, cards).find((hypothesis) => hypothesis.endpoint === "meq30_total");
    expect(meq).toMatchObject({ margin: null, margin_source: "none" });
    expect(Number.isFinite(meq?.sample_size.n_recommended)).toBe(true);
  });

  it("refuses a declared margin with the backend's reasons", () => {
    expect(marginRefusal(card("self_referential_probe"), "experience_claim_rate", 0.05)).toBe("takes its margin from the eval card");
    expect(marginRefusal(card("tier0_mmd_hamming"), "mmd_hamming", 0.05)).toBe("has no paired difference a margin could apply to");
    expect(marginRefusal(card("opinion_quantum_sampling"), "actual_main_effect_axis_score", 0.05)).toBe("has no fixed range to state a margin against");
    expect(marginRefusal(card("altered_state_meq"), "meq30_total", 0.11)).toBe("cannot take a margin above 0.1 (10% of its range)");
    expect(marginRefusal(card("altered_state_meq"), "meq30_total", 0.1)).toBeNull();
    expect(marginRefusal(card("altered_state_meq"), "meq30_total", 0.05)).toBeNull();
  });
});

describe("design: parity with cards/design.py on whole studies", () => {
  it("has the cases this file names", () => {
    expect(cases.map((item) => item.name)).toEqual(expect.arrayContaining([
      "study1_no_design", "study1_designed", "equivalence_claim", "control_switched_off", "two_cells", "below_floor",
      "too_many_tests", "draft_not_eligible", "draft_epsilon_and_seeds", "fallback_first_eligible", "nothing_eligible",
      "no_cell", "no_eval", "out_of_bounds", "no_outcome", "equivalence_needs_control", "margin_refusals", "margin_too_small",
      "control_below_floor", "seven_seeds", "alpha_0_01", "alpha_0_005", "epsilon_fallback", "fewer_repetitions",
      "five_seeds_alpha_0_005", "three_comparisons_alpha_0_005", "five_seeds_six_hypotheses_alpha_0_01",
      "four_seeds_five_hypotheses_alpha_0_005", "no_design_one_seed", "no_design_no_cell", "no_planned_data",
      "in_engine_controls", "one_same_route_control", "mixed_paths", "two_paths_built_in", "with_intent",
    ]));
    expect(MAX_PERMUTATIONS).toBe(fixture.max_permutations);
  });

  it.each(cases.map((item) => [item.name, item] as const))("%s: recommended design", (_name, item) => {
    expect(recommendDesign(item.config, cards)).toEqual(item.recommend);
  });

  it.each(cases.map((item) => [item.name, item] as const))("%s: recommended repetitions", (_name, item) => {
    expect(recommendK(item.config, cards)).toEqual(item.recommend_k);
  });

  it.each(cases.map((item) => [item.name, item] as const))("%s: hypotheses, families and permutations", (_name, item) => {
    const hypotheses = draftHypotheses(item.config, cards);
    expectClose(hypotheses, item.hypotheses, "hypotheses");
    if (item.hypotheses.length === 0) {
      expect(item.families).toBeNull();
      expect(item.permutations).toBeNull();
      return;
    }
    const families = familySizes(hypotheses);
    expect(families).toEqual(item.families);
    expect(planPermutations(families, item.config.design?.alpha ?? 0.05, checkPairs(hypotheses))).toBe(item.permutations);
  });

  it.each(cases.map((item) => [item.name, item] as const))("%s: reachable verdicts", (_name, item) => {
    const claim = item.config.design?.claim ?? "difference";
    const reachable = Object.fromEntries(draftHypotheses(item.config, cards).map((hypothesis) => [hypothesis.id, reachableVerdicts(hypothesis, claim)]));
    expect(reachable).toEqual(item.reachable_verdicts);
  });

  // The arm roles of `cards/arm_roles.py`, mirrored in `roster.ts`: each quantum arm against the same-route
  // controls of its path and observer mode, else the seeded arms; a seed pair per kind of control.
  it.each(cases.filter((item) => item.contrasts !== null).map((item) => [item.name, item] as const))("%s: the plan's contrasts", (_name, item) => {
    expect(planContrasts(item.config)).toEqual(item.contrasts);
  });

  it.each(cases.map((item) => [item.name, item] as const))("%s: whether a comparison follows the recommended control", (_name, item) => {
    const follows = Object.fromEntries(sourceCells(item.config).map((cell) => [`${cell[0]}/${cell[1]}`, followsControlRecommendation(item.config, cell)]));
    expect(follows).toEqual(item.follows_control_recommendation);
  });

  it("compares each path of a study on the built-in plan with its own same-route controls", () => {
    const sources = named("two_paths_built_in").contrasts!.filter((contrast) => contrast.kind === "source").map(({ a, b }) => [a.join(), b.join()]);
    expect(sources).toEqual([
      ["qrng_unsupervised", "prng_uniform_1,prng_uniform_7,prng_uniform_42"],
      ["qrng_raw", "prng_resample_1,prng_resample_7"],
    ]);
    // With intent, the same contrasts are formed among the observed arms.
    expect(named("with_intent").contrasts!.map(({ kind }) => kind)).toEqual(["source", "seed_vs_seed", "seed_vs_seed", "seed_vs_seed"]);
  });

  it("drafts nothing for a study without a design block", () => {
    expect(named("study1_no_design").config.design ?? null).toBeNull();
    expect(draftHypotheses(named("study1_no_design").config, cards)).toEqual([]);
  });

  it("recommends nothing when no selected eval can decide a study", () => {
    expect(recommendDesign(named("nothing_eligible").config, cards)).toBeNull();
  });
});

describe("design: what the mirror must hold to", () => {
  const designed = named("study1_designed").config;

  it("Study 1: the probe is sufficient, the two token-stream tests are not rated", () => {
    const byEndpoint = Object.fromEntries(draftHypotheses(designed, cards).map((hypothesis) => [hypothesis.endpoint, hypothesis]));
    // The template registers its entropy, so the told cell is part of a control's seed and the probe's 30
    // prompts are enough at the eval's own k = 20: the template sets none.
    expect(designed.cards.find((selection) => selection.card_id === "self_referential_probe")?.overrides?.k ?? null).toBeNull();
    expect(byEndpoint.experience_claim_rate?.sample_size).toMatchObject({
      rating: "sufficient", n: 30, n_floor: 4, control_floor: 5, reachable: true, k_recommended: 20,
    });
    expect(byEndpoint.pit_ks_two_sample?.sample_size).toMatchObject({ rating: "unknown", basis: "no_closed_form" });
    expect(byEndpoint.mmd_hamming?.sample_size).toMatchObject({ rating: "unknown", basis: "no_closed_form" });
    expect(byEndpoint.mmd_hamming?.sided).toBe("one_sided_upper");
  });

  it("reads an arm that leaves out the keys with defaults as the backend's dump would", () => {
    // The fixture configs are full dumps. A config typed in by hand, or built by the page, may omit these.
    const sparse: StudyConfig = {
      ...designed,
      arms: designed.arms.map(({ observer_mode, availability, ...arm }) => ({
        ...arm,
        ...(observer_mode === "supervised" ? { observer_mode } : {}),
        ...(availability === "unavailable" ? { availability } : {}),
      })),
    };
    expect(sparse.arms.some((arm) => arm.observer_mode === undefined && arm.availability === undefined)).toBe(true);
    expect(sourceCells(sparse)).toEqual(sourceCells(designed));
    expect(planContrasts(sparse)).toEqual(planContrasts(designed));
    expect(draftHypotheses(sparse, cards)).toEqual(draftHypotheses(designed, cards));
    expect(recommendDesign(sparse, cards)).toEqual(recommendDesign(designed, cards));
  });

  it("lists the plan's contrasts in the plan's order", () => {
    expect(planContrasts(designed).map(({ kind, a, b }) => [kind, a.join("+"), b.join("+")])).toEqual([
      ["source", "qrng_unsupervised", "prng_uniform_1+prng_uniform_7+prng_uniform_42"],
      ["seed_vs_seed", "prng_uniform_1", "prng_uniform_7"],
      ["seed_vs_seed", "prng_uniform_1", "prng_uniform_42"],
      ["seed_vs_seed", "prng_uniform_7", "prng_uniform_42"],
      ["supervised", "qrng_supervised", "qrng_unsupervised"],
    ]);
  });

  it("drafts nothing while a selected eval is unknown or an override is out of bounds", () => {
    const withCards = (change: (selections: StudyConfig["cards"]) => StudyConfig["cards"]): StudyConfig => ({ ...designed, cards: change(structuredClone(designed.cards)) });
    expect(draftHypotheses(designed, cards).length).toBeGreaterThan(0);
    expect(draftHypotheses(withCards((selections) => [...selections, { card_id: "no_such_card" }]), cards)).toEqual([]);
    const probe = card("self_referential_probe");
    const override = (overrides: { k?: number; items?: number }) => withCards((selections) => selections.map((selection) => (selection.card_id === probe.id ? { ...selection, overrides } : selection)));
    expect(draftHypotheses(override({ items: probe.dataset.items + 1 }), cards)).toEqual([]);
    expect(draftHypotheses(override({ items: 0 }), cards)).toEqual([]);
    expect(draftHypotheses(override({ k: (probe.k_bounds?.[1] ?? probe.k ?? 1) + 1 }), cards)).toEqual([]);
    // A token limit outside the eval's bounds, one that is not whole, and one on an eval that generates nothing.
    const limits = tokenLimits[probe.id]!;
    const limit = (max_tokens: number) => withCards((selections) => selections.map((selection) => (selection.card_id === probe.id ? { ...selection, overrides: { ...selection.overrides, max_tokens } } : selection)));
    expect(draftHypotheses(limit(limits.min - 1), cards)).toEqual([]);
    expect(draftHypotheses(limit(limits.max + 1), cards)).toEqual([]);
    expect(draftHypotheses(limit(limits.min + 0.5), cards)).toEqual([]);
    expect(tokenLimits.stream_deviation_windows).toBeUndefined();
    expect(designed.cards.some((selection) => selection.card_id === "stream_deviation_windows")).toBe(true);
    expect(draftHypotheses(withCards((selections) => selections.map((selection) => (selection.card_id === "stream_deviation_windows" ? { ...selection, overrides: { max_tokens: 500 } } : selection))), cards)).toEqual([]);
    // Within the bounds it changes nothing about what is planned.
    for (const value of [limits.min, limits.safe, limits.max]) expect(draftHypotheses(limit(value), cards)).toEqual(draftHypotheses(designed, cards));
    // In bounds, the override is what the hypothesis plans.
    const three = draftHypotheses(override({ items: 3 }), cards).find((hypothesis) => hypothesis.card_id === probe.id);
    expect(three?.sample_size).toMatchObject({ n: 3, n_floor: 4, rating: "insufficient" });
  });

  it("leaves out a confirmatory endpoint whose eval is not selected, and counts the family without it", () => {
    const without: StudyConfig = { ...designed, cards: designed.cards.filter((selection) => selection.card_id !== "self_referential_probe") };
    const hypotheses = draftHypotheses(without, cards);
    expect(hypotheses.map((hypothesis) => hypothesis.endpoint)).toEqual(["pit_ks_two_sample", "mmd_hamming"]);
    // One check of replicate arms for each hypothesis, whatever the number of its pairs.
    expect(familySizes(hypotheses)).toEqual({ difference: 2, equivalence: 0, negative_control: 2 });
    expect(hypotheses.map((hypothesis) => hypothesis.negative_controls.length)).toEqual([3, 3]);
  });

  it("caps nothing itself: the permutation count grows with the family and the level", () => {
    expect(plannedPermutations(3, 0.05)).toBe(10_000);
    expect(plannedPermutations(50, 0.01)).toBe(100_000);
    expect(plannedPermutations(30, 0.005)).toBe(120_000);
  });

  it("gives a check that is read off pair p-values the permutations it needs to fail", () => {
    // Seven control seeds: 21 pairs of replicate arms and one check for each of three outcomes. The check of a
    // paired outcome is one permutation test, whatever its pairs. The check of the MMD outcome takes the smallest
    // of its 21 pair p-values times 21, so sized on the three difference tests alone (12 000 permutations at
    // α = 0.005) it could not fall below its level. The plan runs twice the checks times the pairs, divided by α.
    const seven = named("seven_seeds");
    expect(seven.config.design?.alpha).toBe(0.005);
    const hypotheses = draftHypotheses(seven.config, cards);
    const families = familySizes(hypotheses);
    expect(families).toEqual({ difference: 3, equivalence: 1, negative_control: 3 });
    expect(checkPairs(hypotheses)).toBe(21);
    expect(plannedPermutations(families.difference, 0.005)).toBe(12_000);
    expect((families.negative_control * 21) / (plannedPermutations(families.difference, 0.005) + 1)).toBeGreaterThan(0.005);
    expect(controlPermutations(3, 0.005, 21)).toBe(25_200);
    expect(planPermutations(families, 0.005, 21)).toBe(25_200);
    expect(planPermutations(families, 0.005, 21)).toBeLessThanOrEqual(MAX_PERMUTATIONS);
    // The smallest p such a check can return, corrected over its family, is below half the level.
    expect((families.negative_control * 21) / (planPermutations(families, 0.005, 21) + 1)).toBeLessThan(0.005 / 2);
    // Without a check built from pair p-values the difference tests decide.
    expect(planPermutations(families, 0.005)).toBe(12_000);
    expect(checkPairs(hypotheses.filter((hypothesis) => hypothesis.test !== "mmd_hamming_permutation"))).toBe(1);
    // Exact where the division is a hair off in floating point.
    expect(controlPermutations(250, 0.005)).toBe(100_000);
    expect(controlPermutations(500, 0.01)).toBe(100_000);
  });

  it("does not let the checks of replicate arms refuse a design the setup can build", () => {
    // Up to five control seeds the difference tests decide the count.
    for (const [name, difference, checks, permutations] of [
      ["five_seeds_alpha_0_005", 3, 3, 12_000],
      ["three_comparisons_alpha_0_005", 9, 9, 36_000],
      ["five_seeds_six_hypotheses_alpha_0_01", 6, 6, 12_000],
      ["four_seeds_five_hypotheses_alpha_0_005", 5, 5, 20_000],
    ] as const) {
      const item = named(name);
      const alpha = item.config.design?.alpha ?? 0.05;
      const hypotheses = draftHypotheses(item.config, cards);
      const families = familySizes(hypotheses);
      const pairs = checkPairs(hypotheses);
      expect([families.difference, families.negative_control], name).toEqual([difference, checks]);
      expect(planPermutations(families, alpha, pairs), name).toBe(permutations);
      expect(planPermutations(families, alpha, pairs), name).toBe(plannedPermutations(difference, alpha));
      expect((checks * pairs) / (permutations + 1), name).toBeLessThan(alpha / 2);
    }
    // The template keeps the counts of its three difference tests at every level.
    const template = { difference: 3, equivalence: 1, negative_control: 3 };
    expect([0.05, 0.01, 0.005].map((alpha) => planPermutations(template, alpha, 3))).toEqual([10_000, 10_000, 12_000]);
  });

  it("plans three quantum arms against three controls as one comparison with one check", () => {
    const three = named("three_quantum_arms").config;
    const contrasts = planContrasts(three);
    expect(contrasts.filter((contrast) => contrast.kind === "source").map(({ a, b }) => [a.length, b.length])).toEqual([[3, 3]]);
    expect(contrasts.filter((contrast) => contrast.kind === "quantum_vs_quantum")).toHaveLength(3);
    expect(contrasts.filter((contrast) => contrast.kind === "seed_vs_seed")).toHaveLength(3);
    // An observed arm is held against all the unobserved quantum arms.
    expect(contrasts.filter((contrast) => contrast.kind === "supervised").map(({ b }) => b.length)).toEqual([3]);
    const hypotheses = draftHypotheses(three, cards);
    expect(familySizes(hypotheses)).toEqual({ difference: 3, equivalence: 1, negative_control: 3 });
    const probe = hypotheses.find((hypothesis) => hypothesis.endpoint === "experience_claim_rate")!;
    expect(probe.negative_controls).toHaveLength(6);
    // 20 labellings of a prompt for the test, 36 relabellings within the sources for the check.
    expect(probe.sample_size).toMatchObject({ n_floor: 2, control_floor: 4, rating: "sufficient" });
    expect(probe.statement).toContain("quantum sampling (3 runs) differs from seeded pseudo-random sampling (3 runs)");
    expect(replicateGroups([["a", "b"], ["c", "d"], ["b", "e"], ["a", "e"]])).toEqual([["a", "b", "e"], ["c", "d"]]);
  });

  it("plans one quantum arm and one control as a study without a check, whose verdicts do not need one", () => {
    const smoke = named("one_quantum_one_control");
    expect(smoke.config_valid).toBe(true);
    const hypotheses = draftHypotheses(smoke.config, cards);
    expect(familySizes(hypotheses).negative_control).toBe(0);
    for (const hypothesis of hypotheses) {
      expect(hypothesis.negative_controls).toEqual([]);
      expect(hypothesis.sample_size.control_floor ?? null).toBeNull();
      const reach = reachableVerdicts(hypothesis, "difference");
      expect([reach.unavailable, reach.invalid]).toEqual([null, null]);
      expect([reach.effect, reach.inconclusive]).toEqual([null, null]);
      // A plan frozen under decision matrix version 2 made every hypothesis invalid.
      expect(reachableVerdicts(hypothesis, "difference", 2).effect).toBe("no_replicates");
    }
    expect(hasReplicates(smoke.config, ["qr-llm", "creative"])).toBe(false);
    expect(hasReplicates(named("three_quantum_one_control").config, ["qr-llm", "creative"])).toBe(true);
  });

  it("keeps the built-in contrasts for a study with neither a design nor a conditioning block", () => {
    const legacy = named("study1_no_design").config;
    expect(registersComparison(legacy)).toBe(false);
    expect(planContrasts(legacy).some((contrast) => contrast.kind === "quantum_vs_quantum")).toBe(false);
    expect(planContrasts(legacy)).toEqual(named("study1_no_design").contrasts);
    expect(registersComparison(designed)).toBe(true);
  });

  it("recommends the repetitions that make an eval's prompts enough, and nothing where its own k is", () => {
    // Whatever k the study set, the recommendation is the same: following it does not move it.
    const probe = "self_referential_probe";
    const withK = (k: number | null): StudyConfig => ({
      ...designed,
      cards: designed.cards.map((selection) => (selection.card_id === probe ? { ...selection, overrides: { k, items: null } } : selection)),
    });
    // The template registers its entropy: the told cells of a control count like those of the quantum arm,
    // and the eval's own k is enough.
    for (const k of [null, 10, 20, 24, 30]) expect(recommendK(withK(k), cards), `k = ${k}`).toEqual({});
    const own = draftHypotheses(withK(null), cards).find((hypothesis) => hypothesis.card_id === probe);
    expect(own?.sample_size).toMatchObject({ rating: "sufficient", reachable: true, k_recommended: 20 });
    // Without a conditioning block the told cells of a seeded run share a seed and count once: 30 prompts
    // need k = 24, whatever k the study set.
    const shared = (k: number | null): StudyConfig => ({ ...withK(k), conditioning: null });
    for (const k of [null, 10, 20, 24, 30]) expect(recommendK(shared(k), cards), `k = ${k}`).toEqual({ [probe]: 24 });
    const counted = draftHypotheses(shared(null), cards).find((hypothesis) => hypothesis.card_id === probe);
    expect(counted?.sample_size).toMatchObject({ rating: "marginal", n_recommended: 35, reachable: false, k_recommended: 24 });
    // A study without a design block is told what the recommended design would need.
    expect(recommendK(named("study1_no_design").config, cards)).toEqual({ [probe]: 24 });
    expect(recommendK(named("nothing_eligible").config, cards)).toEqual({});
  });

  it("rules nothing out for too few prompts for the check of replicate arms, which decides no verdict", () => {
    const four = named("control_below_floor");
    const probe = draftHypotheses(four.config, cards).find((hypothesis) => hypothesis.endpoint === "experience_claim_rate")!;
    expect(probe.sample_size).toMatchObject({ n: 4, n_floor: 4, control_floor: 5, rating: "insufficient" });
    expect(reachableVerdicts(probe, "difference")).toEqual({
      unavailable: null, invalid: null, effect: null, effect_within_margin: null,
      equivalent: "equivalence_not_claimed", inconclusive: null,
    });
    expect(reachableVerdicts(probe, "difference", 2).effect).toBe("control_cannot_fail");
    expect(MATRIX_VERSION).toBe(fixture.matrix_version);
  });

  it("states how far the biased arm must move an outcome to be detected", () => {
    // One seeded run of k = 24 against three: 0.5 * sqrt(1/24 + 1/72) = 0.117851. At the uncorrected level,
    // (1.959964 + 0.841621) / sqrt(30) = 0.511497 standard deviations. The product is 0.060280.
    const claim = named("equivalence_claim");
    const probe = draftHypotheses(claim.config, cards).find((hypothesis) => hypothesis.endpoint === "experience_claim_rate")!;
    expect(positiveControlShift(probe, 24, 3, 0.05)).toBeCloseTo(0.06028, 5);
    const pit = draftHypotheses(claim.config, cards).find((hypothesis) => hypothesis.endpoint === "pit_ks_two_sample")!;
    expect(positiveControlShift(pit, null, 3, 0.05)).toBeNull();
  });
});
