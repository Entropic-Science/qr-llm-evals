import { describe, expect, it } from "vitest";
import { setConditioning } from "./config-edits";
import {
  AES_DEFAULT, DISCARD_BITS_ALLOWED, HALF_RULE_MESSAGE, KEY_LENGTH_MESSAGE, REFERENCE_CHOICE, conditioningProblems, drawBytes, keptBits, modeLabel,
  rawBytesPerToken, resolveConditioning,
} from "./conditioning";
import { studyTemplate } from "./config-store";
import { problems } from "./problems";

// The contract every repo of the stack shares (spec 2.1), pinned as constants. The discard of a new study is
// not among them: the stack's process default is 80, and a study of this harness starts at 88 and sends its own
// discard with every request.
const CONTRACT = {
  defaultKey: "00000000000000000000000000000000",
  discardBitsAllowed: [64, 72, 80, 88, 96, 104, 112, 120],
  halfRule: "Bits discarded must be a whole number of bytes between 64 and 120. Serving more than half of each block may compromise the integrity of the signal.",
  referenceChoice: "A frozen baseline sees a sustained push, and it also reads the card's drift as a push. A sliding baseline removes drift, and with it any push that lasts longer than the window.",
};

describe("entropy conditioning", () => {
  it("starts a new study on AES-128 with the zero key, 88 bits discarded and a 25,600-byte draw", () => {
    expect(studyTemplate().conditioning).toEqual({ mode: "aes128", key: "00000000000000000000000000000000", discard_bits: 88, draw_bytes: 25_600 });
    expect(AES_DEFAULT).toEqual(studyTemplate().conditioning);
  });

  it("uses the contract's names and texts", () => {
    expect(AES_DEFAULT.key).toBe(CONTRACT.defaultKey);
    expect(CONTRACT.discardBitsAllowed).toContain(AES_DEFAULT.discard_bits);
    expect(DISCARD_BITS_ALLOWED).toEqual(CONTRACT.discardBitsAllowed);
    expect(HALF_RULE_MESSAGE).toBe(CONTRACT.halfRule);
    expect(REFERENCE_CHOICE).toBe(CONTRACT.referenceChoice);
  });

  it("names the mode with its own numbers", () => {
    expect(modeLabel(AES_DEFAULT)).toBe("AES-128: uniform bytes, 40 of 128 bits kept");
    expect(modeLabel({ ...AES_DEFAULT, discard_bits: 64 })).toBe("AES-128: uniform bytes, 64 of 128 bits kept");
    expect(modeLabel({ mode: "raw" })).toBe("Raw: the card's measured bytes");
    expect(keptBits(88)).toBe(40);
    expect(keptBits(80)).toBe(48);
  });

  it("reads a study without the block as the default AES block, as the backend does", () => {
    expect(resolveConditioning(undefined)).toEqual(AES_DEFAULT);
    expect(resolveConditioning(null)).toEqual(AES_DEFAULT);
    expect(drawBytes(undefined)).toBe(25_600);
    expect(rawBytesPerToken(undefined)).toBe(81_920);
    expect(conditioningProblems(undefined)).toEqual([]);
  });

  it("reads 81,920 raw bytes for a token at the defaults, and the draw itself for raw", () => {
    expect(rawBytesPerToken(AES_DEFAULT)).toBe(81_920);
    expect(rawBytesPerToken({ ...AES_DEFAULT, discard_bits: 80, draw_bytes: 4800 })).toBe(12_800);
    expect(rawBytesPerToken({ ...AES_DEFAULT, discard_bits: 64 })).toBe(51_200);
    expect(rawBytesPerToken({ ...AES_DEFAULT, discard_bits: 120, draw_bytes: 4800 })).toBe(76_800);
    expect(rawBytesPerToken({ ...AES_DEFAULT, mode: "raw" })).toBe(25_600);
  });

  it("refuses a discard below 64 bits or not in whole bytes, and a key of the wrong length", () => {
    expect(conditioningProblems(AES_DEFAULT)).toEqual([]);
    for (const discard_bits of [0, 56, 81, 128]) {
      expect(conditioningProblems({ ...AES_DEFAULT, discard_bits })).toEqual([{ message: HALF_RULE_MESSAGE, path: "conditioning.discard_bits" }]);
    }
    for (const key of ["", "00", "0".repeat(31), "0".repeat(33), "g".repeat(32)]) {
      expect(conditioningProblems({ ...AES_DEFAULT, key })).toEqual([{ message: KEY_LENGTH_MESSAGE, path: "conditioning.key" }]);
    }
    expect(conditioningProblems({ ...AES_DEFAULT, key: "000102030405060708090A0B0C0D0E0F" })).toEqual([]);
    expect(conditioningProblems({ ...AES_DEFAULT, draw_bytes: 4801 }).map((problem) => problem.path)).toEqual(["conditioning.draw_bytes"]);
    // 10,000 bytes is a whole number of 5-byte blocks and not of 6-byte ones; raw has no blocks.
    expect(conditioningProblems({ ...AES_DEFAULT, draw_bytes: 10_000 })).toEqual([]);
    expect(conditioningProblems({ ...AES_DEFAULT, discard_bits: 80, draw_bytes: 10_000 }).map((problem) => problem.path)).toEqual(["conditioning.draw_bytes"]);
    expect(conditioningProblems({ mode: "raw", draw_bytes: 4801 })).toEqual([]);
  });

  it("edits one setting and keeps the rest, and gives a study without the block the default one", () => {
    const template = studyTemplate();
    expect(setConditioning(template, { discard_bits: 64 }).conditioning).toEqual({ ...AES_DEFAULT, discard_bits: 64 });
    const without = { ...template };
    delete without.conditioning;
    expect(setConditioning(without, { key: "1".repeat(32) }).conditioning).toEqual({ ...AES_DEFAULT, key: "1".repeat(32) });
  });

  it("lists a refused setting among the study's problems, on the compare step", () => {
    const bad = setConditioning(studyTemplate(), { discard_bits: 56 });
    const found = problems(bad, []).filter((problem) => problem.code === "compare.conditioning");
    expect(found).toHaveLength(1);
    expect(found[0]).toMatchObject({ severity: "error", stepId: "compare", path: "conditioning.discard_bits", message: HALF_RULE_MESSAGE });
    expect(problems(studyTemplate(), []).some((problem) => problem.code === "compare.conditioning")).toBe(false);
  });
});
