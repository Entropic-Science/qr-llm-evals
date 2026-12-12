import { describe, expect, it } from "vitest";
import { SAMPLING_LABELS } from "../routes/configure/fields/compare";
import { comparisonWords } from "../components/study/design/hypothesis-text";

// Contract-notes decision 1: a new study (one with a conditioning block, which
// every study the setup makes has) samples `creative` without a top-p cut. The
// guard is kept only by a study without the block, and no page may describe
// `creative` as guarded or cut.
const sources = import.meta.glob<string>(["../**/*.{ts,tsx}", "!../**/*.test.{ts,tsx}"], {
  eager: true,
  query: "?raw",
  import: "default",
});

describe("the copy of creative sampling", () => {
  it("names creative sampling plainly wherever it is labelled", () => {
    expect(SAMPLING_LABELS.creative).toBe("Creative sampling");
    expect(comparisonWords({ model: "qr-llm", sampling: "creative" })).toContain("Creative sampling");
  });

  it("describes no top-p guard or cut of creative sampling anywhere in the app", () => {
    const guarded = /top[-_ ]?p\s*(0?\.95|guard|cut)|far[- ]tail guard|qr_top_p/i;
    const hits = Object.entries(sources)
      .filter(([, source]) => guarded.test(source))
      .map(([path]) => path);
    expect(Object.keys(sources).length).toBeGreaterThan(50);
    expect(hits).toEqual([]);
  });
});
