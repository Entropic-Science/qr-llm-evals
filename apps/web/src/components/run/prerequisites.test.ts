import { describe, expect, it } from "vitest";
import { prerequisiteLine } from "./prerequisites";

describe("prerequisiteLine", () => {
  it("says what a run and its analysis do without each kind of piece", () => {
    const piece = { card: "novelty_bench", kind: "checkpoint", name: "deberta", fix: "Fetch it." } as const;
    expect(prerequisiteLine({ ...piece, needed_for: "group_scores" })).toBe(
      "novelty_bench: model checkpoint deberta is missing (its outcomes over several replies stay empty until it is there; the next analysis you ask for then computes them).",
    );
    expect(prerequisiteLine({ ...piece, needed_for: "scores" })).toBe("novelty_bench: model checkpoint deberta is missing (its replies are stored without scores).");
    expect(prerequisiteLine({ ...piece, needed_for: "prompts" })).toBe("novelty_bench: model checkpoint deberta is missing (the run stops at this eval).");
  });
});
