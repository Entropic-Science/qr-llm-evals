import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import constants from "../../../../packages/contracts/src/generated/constants.json";
import { PILOT_FREE_TOKENS } from "./approvals";
import { AES_DEFAULT, DISCARD_BITS_ALLOWED, LEGACY_DRAW_BYTES } from "./conditioning";
import {
  CONTROL_PERMUTATIONS_PER_LEVEL, HYPOTHESIS_TESTS, MAX_CONFIRMATORY, MIN_PERMUTATIONS, PAIRED_TEST, PERMUTATIONS_PER_LEVEL,
  PREFERRED_EPSILON, PRIMARY_TESTS, SPECIAL_TESTS,
} from "./design";
import { UNCONFIRMED_MARK } from "./problems";
import { SAME_ROUTE_CONTROLS, SERVER_DRAWN } from "./roster";

// Constants this app repeats by hand from the backend, compared with the values the backend exports.
//
// The functions that use them are checked against vectors (design.json, power.json), and a vector only fails
// where a case happens to cross the constant. So each value is also compared with
// packages/contracts/src/generated/constants.json, which scripts/export_schemas.py writes from the module that
// owns it. A constant that moves there fails here by name once the file is generated again.
// MAX_PERMUTATIONS is compared with design.json in design.test.ts.

const repo = resolve(process.cwd(), "../..");

describe("the design constants (cards/design.py)", () => {
  it("the numbers of the design rules", () => {
    expect({
      max_confirmatory: MAX_CONFIRMATORY,
      min_permutations: MIN_PERMUTATIONS,
      permutations_per_level: PERMUTATIONS_PER_LEVEL,
      control_permutations_per_level: CONTROL_PERMUTATIONS_PER_LEVEL,
      preferred_epsilon: PREFERRED_EPSILON,
    }).toEqual({
      max_confirmatory: constants.design.max_confirmatory,
      min_permutations: constants.design.min_permutations,
      permutations_per_level: constants.design.permutations_per_level,
      control_permutations_per_level: constants.design.control_permutations_per_level,
      preferred_epsilon: constants.design.preferred_epsilon,
    });
  });

  it("the paired test and the tests a hypothesis can be registered on", () => {
    expect(PAIRED_TEST).toBe(constants.design.paired_test);
    expect(HYPOTHESIS_TESTS).toEqual(constants.design.hypothesis_tests);
    expect(HYPOTHESIS_TESTS).toContain(PAIRED_TEST);
  });
});

describe("the tests of the named endpoints (cards/statistical_plan.py)", () => {
  it("the primary outcomes of the built-in plan, in its order", () => {
    expect(constants.plan.primary_tests.length).toBeGreaterThan(0);
    expect(PRIMARY_TESTS).toEqual(constants.plan.primary_tests);
  });

  it("the outcomes with a test of their own, in the module's order", () => {
    expect(constants.plan.special_tests.length).toBeGreaterThan(0);
    expect(SPECIAL_TESTS).toEqual(constants.plan.special_tests);
  });
});

describe("the conditioning defaults (models/schema.py, models/envelope.py)", () => {
  it("a new study's block is the block the schema fills in", () => {
    // The generated contract carries the defaults of the pydantic model.
    const schema = JSON.parse(readFileSync(resolve(repo, "packages/contracts/schema/StudyConfig.json"), "utf-8")) as { $defs: { Conditioning: { properties: Record<string, { default?: unknown }> } } };
    const defaults = Object.fromEntries(Object.entries(schema.$defs.Conditioning.properties).map(([key, property]) => [key, property.default]));
    expect(AES_DEFAULT).toEqual({ mode: defaults.mode, key: defaults.key, discard_bits: defaults.discard_bits, draw_bytes: defaults.draw_bytes });
    // Every other key of the block is absent by default, as it is in `AES_DEFAULT`.
    for (const [key, value] of Object.entries(defaults)) if (!(key in AES_DEFAULT)) expect(value, key).toBeNull();
  });

  it("the bits that may be discarded and the draw of a study without the block", () => {
    expect(DISCARD_BITS_ALLOWED).toEqual(constants.conditioning.discard_bits_allowed);
    expect(LEGACY_DRAW_BYTES).toBe(constants.conditioning.legacy_sample_count);
  });
});

describe("the sources that draw from the entropy server (cards/arm_roles.py)", () => {
  it("the same-route controls, and with the quantum source every server-drawn one", () => {
    expect([...SAME_ROUTE_CONTROLS].sort()).toEqual(constants.arm_roles.same_route_controls);
    expect(constants.arm_roles.quantum_source).toBe("qrng");
    expect([...SERVER_DRAWN].sort()).toEqual([constants.arm_roles.quantum_source, ...constants.arm_roles.same_route_controls].sort());
  });
});

describe("the mark of a study that is still to be confirmed (models/schema.py)", () => {
  it("is the word the server refuses a launch for", () => {
    expect(UNCONFIRMED_MARK).toBe(constants.unconfirmed_mark);
  });
});

describe("the free size of a start (api/approvals.py)", () => {
  it("a start above this estimate needs an admin's approval, on both sides", () => {
    expect(PILOT_FREE_TOKENS).toBe(constants.approvals.pilot_free_tokens);
  });
});
