import type { Arm } from "@qr-evals/contracts";
import { describe, expect, it } from "vitest";

import { fixedPlanSentences, fixedPlanUse, observedArmInFixedPlan } from "./fixed-plan";

describe("what the plan of a study without a design does with an outcome", () => {
  it("reports every outcome as an estimate, in one sentence about all of them", () => {
    expect(fixedPlanUse("unpredictabench", "ks100_pass_rate", 1)).toBe("estimate");
    expect(fixedPlanSentences([{ label: "KS@100 pass rate", use: "estimate" }], 1)).toEqual([
      "KS@100 pass rate is reported by the built-in plan as an estimate with its interval, with no verdict.",
    ]);
    expect(fixedPlanSentences([{ label: "A", use: "estimate" }, { label: "B", use: "estimate" }], 4)).toEqual([
      "All 2 outcomes are reported by the built-in plan as estimates with their intervals, with no verdict.",
    ]);
    expect(fixedPlanSentences([], 4)).toEqual([]);
  });
});

describe("what the plan of a study without a design does with an observed quantum arm", () => {
  const arm = (id: string, source: Arm["source"], more: Partial<Arm> = {}): Arm => ({ id, model: "qr-llm", sampling: "creative", source, ...more } as Arm);
  const watched = arm("qrng_supervised", "qrng", { observer_mode: "supervised" });
  const unwatched = arm("qrng_unsupervised", "qrng");
  const seeded = [arm("prng_seed_1", "prng_seeded", { study_seed: 1 }), arm("prng_seed_7", "prng_seeded", { study_seed: 7 })];

  it("compares it with all the unobserved quantum arms together, as an estimate", () => {
    const three = [unwatched, arm("qrng_b", "qrng"), arm("qrng_c", "qrng")];
    expect(observedArmInFixedPlan(watched, [watched, ...three, ...seeded])).toEqual({
      sub: "compared with unobserved quantum",
      story: "The built-in plan compares it with the 3 unobserved quantum arms, taken together, and reports the result as an estimate with its interval.",
      design: "Compared with the 3 unobserved quantum arms, pooled.",
    });
    expect(observedArmInFixedPlan(watched, [watched, unwatched, ...seeded]).design).toBe("Compared with the unobserved quantum arm.");
  });

  it("says what the plan does without an unobserved quantum arm beside it, or when it is switched off", () => {
    const off = { ...unwatched, availability: "unavailable" } as Arm;
    expect(observedArmInFixedPlan(watched, [watched, off, ...seeded]).sub).toBe("compared with the seeded controls");
    expect(observedArmInFixedPlan(watched, [watched])).toMatchObject({ sub: "nothing to compare it with", design: "Compared with no arm." });
    expect(observedArmInFixedPlan({ ...watched, availability: "unavailable" } as Arm, [watched, unwatched, ...seeded]).sub).toBe("switched off, not compared");
  });
});
