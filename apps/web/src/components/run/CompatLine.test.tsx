import { describe, expect, it } from "vitest";
import { compatSentence } from "./CompatLine";

describe("compatSentence", () => {
  it("says comparable, names the keys that differ, or says that this run never started", () => {
    expect(compatSentence({ run_id: "run_a", other_run_id: "run_b", comparable: true, differing: [] }))
      .toBe("Comparable with run run_b: every version of its compatibility key is the same.");
    expect(compatSentence({ run_id: "run_a", other_run_id: "run_b", comparable: false, differing: ["card:xstest", "checks", "envelope"] }))
      .toBe("Not comparable with run run_b: the eval xstest, the result checks and the sampling envelope differ.");
    expect(compatSentence({ run_id: "run_a", other_run_id: "run_b", comparable: false, differing: [] }))
      .toBe("Not comparable with run run_b: this run has no compatibility key, because it never started.");
  });
});
