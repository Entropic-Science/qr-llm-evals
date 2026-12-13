import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { AES_DEFAULT, DISCARD_BITS_ALLOWED, LEGACY_DRAW_BYTES } from "./conditioning";
import {
  CONTROL_PERMUTATIONS_PER_LEVEL, HYPOTHESIS_TESTS, MAX_CONFIRMATORY, MAX_PERMUTATIONS, MIN_PERMUTATIONS, PAIRED_TEST, PERMUTATIONS_PER_LEVEL,
  PREFERRED_EPSILON, PRIMARY_TESTS, SPECIAL_TESTS,
} from "./design";
import { UNCONFIRMED_MARK } from "./problems";
import { SAME_ROUTE_CONTROLS, SERVER_DRAWN } from "./roster";

// Constants this app repeats by hand from the backend, compared with the backend's own source.
//
// The functions that use them are checked against vectors (design.json, power.json), and a vector only fails
// where a case happens to cross the constant. So each value is also read from the Python module that owns it.
// A constant that moves there fails here by name, in the change that moves it.

const repo = resolve(process.cwd(), "../..");
const python = (path: string) => readFileSync(resolve(repo, "backend/src/qr_llm_evals", path), "utf-8");

/** `NAME = 10_000` or `NAME: Final[int] = 0.10`, at the start of a line. */
function number(source: string, name: string): number {
  const found = new RegExp(`^${name}(?::[^=\n]+)? = ([0-9_.]+)$`, "m").exec(source)?.[1];
  if (found === undefined) throw new Error(`${name} is not a number constant of the module any more`);
  return Number(found.replaceAll("_", ""));
}

/** The quoted strings of `NAME... = <open> ... <close>`, in their order. */
function strings(source: string, start: RegExp, close: string): string[] {
  const from = start.exec(source);
  if (!from) throw new Error(`${String(start)} matches nothing in the module any more`);
  const rest = source.slice(from.index + from[0].length);
  return [...rest.slice(0, rest.indexOf(close)).matchAll(/"([^"]+)"/g)].map((match) => match[1]!);
}

/** The rows of a `{("card", "endpoint"): "test", ...}` table. */
function testTable(source: string, name: string): string[][] {
  const from = source.indexOf(`\n${name} = {`);
  if (from < 0) throw new Error(`${name} is not a table of the module any more`);
  const block = source.slice(from, source.indexOf("\n}", from));
  return [...block.matchAll(/\("([^"]+)", "([^"]+)"\): "([^"]+)"/g)].map((match) => [match[1]!, match[2]!, match[3]!]);
}

describe("the design constants (cards/design.py)", () => {
  const design = python("cards/design.py");

  it.each([
    ["MAX_CONFIRMATORY", MAX_CONFIRMATORY],
    ["MIN_PERMUTATIONS", MIN_PERMUTATIONS],
    ["MAX_PERMUTATIONS", MAX_PERMUTATIONS],
    ["PERMUTATIONS_PER_LEVEL", PERMUTATIONS_PER_LEVEL],
    ["CONTROL_PERMUTATIONS_PER_LEVEL", CONTROL_PERMUTATIONS_PER_LEVEL],
    ["PREFERRED_EPSILON", PREFERRED_EPSILON],
  ] as const)("%s", (name, mirrored) => {
    expect(mirrored).toBe(number(design, name));
  });

  it("the paired test and the tests a hypothesis can be registered on", () => {
    expect(PAIRED_TEST).toBe(/^PAIRED_TEST = "([^"]+)"$/m.exec(design)?.[1]);
    expect(HYPOTHESIS_TESTS).toEqual(strings(python("cards/design_schema.py"), /^HypothesisTest = Literal\[/m, "]"));
    expect(HYPOTHESIS_TESTS).toContain(PAIRED_TEST);
  });
});

describe("the tests of the named endpoints (cards/statistical_plan.py)", () => {
  const plan = python("cards/statistical_plan.py");

  it("the primary outcomes of the built-in plan, in its order", () => {
    const backend = testTable(plan, "PRIMARY_TESTS");
    expect(backend.length).toBeGreaterThan(0);
    expect(PRIMARY_TESTS).toEqual(backend);
  });

  it("the outcomes with a test of their own", () => {
    const backend = testTable(plan, "SPECIAL_TESTS");
    expect(backend.length).toBeGreaterThan(0);
    expect(SPECIAL_TESTS).toEqual(backend);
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
    const schema = python("models/schema.py");
    expect(DISCARD_BITS_ALLOWED).toEqual(/^DISCARD_BITS_ALLOWED: tuple\[int, \.\.\.\] = \(([0-9, ]+)\)$/m.exec(schema)?.[1]?.split(",").map(Number));
    expect(LEGACY_DRAW_BYTES).toBe(number(python("models/envelope.py"), "LEGACY_SAMPLE_COUNT"));
  });
});

describe("the sources that draw from the entropy server (cards/arm_roles.py)", () => {
  it("the same-route controls, and with the quantum source every server-drawn one", () => {
    const roles = python("cards/arm_roles.py");
    const controls = strings(roles, /^SAME_ROUTE_CONTROLS: frozenset\[str\] = frozenset\(\{/m, "}");
    expect([...SAME_ROUTE_CONTROLS].sort()).toEqual([...controls].sort());
    expect(/^QUANTUM_SOURCE = "([^"]+)"$/m.exec(roles)?.[1]).toBe("qrng");
    expect([...SERVER_DRAWN].sort()).toEqual(["qrng", ...controls].sort());
  });
});

describe("the mark of a study that is still to be confirmed (models/schema.py)", () => {
  it("is the word the server refuses a launch for", () => {
    expect(/^UNCONFIRMED_MARK = "([^"]+)"$/m.exec(python("models/schema.py"))?.[1]).toBe(UNCONFIRMED_MARK);
  });
});
