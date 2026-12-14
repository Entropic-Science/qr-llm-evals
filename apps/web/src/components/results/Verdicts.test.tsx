import { DecisionsTableSchema, type DecisionRow } from "@qr-evals/contracts";
import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import designFixture from "../../../../../packages/contracts/fixtures/design.json";
import decisionsSchema from "../../../../../packages/contracts/schema/DecisionsTable.json";
import {
  cannotFailRow,
  decisionsWith,
  designedDecisions,
  designedPlan,
  effectRow,
  effectWithinMarginRow,
  equivalentRow,
  incompleteRow,
  ksRow,
  mmdRow,
  negativeControlRow,
  noClaimRow,
  notConfirmatory,
  positiveFailedRow,
  unavailableRow,
} from "./decisions-fixture";
import { Verdicts } from "./Verdicts";
import { NOT_CONFIRMATORY_TEXT, REASON_TEXT, STUDY_VERDICT_TEXT, TEST_TEXT, VERDICT_STAMP, negativeControlText, pRelation, pText, percentText } from "./verdict-text";

afterEach(cleanup);

/** The block of one hypothesis, found by its heading. */
function block(label: string): HTMLElement {
  const heading = screen.getByRole("heading", { level: 3, name: label });
  const article = heading.closest("article");
  if (!article) throw new Error(`no block for ${label}`);
  return article;
}

/** The value printed for one term of a hypothesis's figures. */
function figure(article: HTMLElement, term: string): string {
  const dt = within(article).getAllByText(term, { selector: "dt" })[0];
  return dt?.nextElementSibling?.textContent ?? "";
}

function gate(article: HTMLElement, name: RegExp): HTMLElement {
  const item = within(article).getByText(name, { selector: ".results-gate__name" }).closest("li");
  if (!item) throw new Error(`no gate ${String(name)}`);
  return item;
}

/** The values one field of the generated decisions schema may hold, null left out. */
function enumOf(property: unknown): string[] {
  const node = property as { enum?: unknown[]; anyOf?: { enum?: unknown[] }[] };
  const values = node.enum ?? node.anyOf?.flatMap((branch) => branch.enum ?? []) ?? [];
  return values.filter((value): value is string => typeof value === "string");
}

const ROW_SCHEMA = decisionsSchema.$defs.DecisionRow.properties;

describe("the fixtures", () => {
  it("are decisions tables as the generated contract defines them", () => {
    const rows = [ksRow, mmdRow, equivalentRow, effectRow, effectWithinMarginRow, incompleteRow, negativeControlRow, cannotFailRow, unavailableRow, positiveFailedRow, noClaimRow];
    expect(DecisionsTableSchema.safeParse(designedDecisions).success).toBe(true);
    expect(DecisionsTableSchema.safeParse(decisionsWith(rows)).success).toBe(true);
    expect(DecisionsTableSchema.safeParse(notConfirmatory("pilot_run")).success).toBe(true);
    expect(DecisionsTableSchema.safeParse({ ...designedDecisions, rows: [{ ...ksRow, verdict: "supported" }] }).success).toBe(false);
  });

  it("carry the sentences the decision matrix writes for rows 1 to 3", () => {
    // The fixture's table is one of a plan frozen under decision matrix version 2, whose row 3 is the check.
    expect(designedDecisions.matrix_version).toBe(2);
    const rule = (number: number) => designFixture.verdict_rules_v2.find((entry) => entry.number === number);
    expect(unavailableRow.wording).toBe(rule(1)?.wording);
    expect(incompleteRow.wording).toBe(rule(2)?.wording);
    expect(negativeControlRow.wording).toBe(rule(3)?.wording);
    expect(cannotFailRow.wording).toBe(rule(3)?.wording);
    expect(rule(3)?.reasons).toEqual(["negative_control", "negative_control_cannot_fail"]);
  });
});

describe("study verdict", () => {
  it("comes first, as one sentence with a stamp", () => {
    render(<Verdicts table={designedDecisions} />);
    const section = screen.getByRole("region", { name: "Verdicts" });
    const sentence = within(section).getByText(STUDY_VERDICT_TEXT.mixed_or_inconclusive.sentence);
    const firstBlock = block("Token sampling residuals (KS)");
    expect(sentence.compareDocumentPosition(firstBlock) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(sentence.closest(".results-study-verdict")).toHaveTextContent("Mixed or inconclusive");
    expect(screen.queryByText(/Not confirmatory/)).not.toBeInTheDocument();
  });

  it.each([
    ["invalid", [incompleteRow]],
    ["effect", [{ ...effectRow, hypothesis_id: "H4" }, equivalentRow]],
    ["no_effect_within_margins", [equivalentRow]],
    ["mixed_or_inconclusive", [ksRow, equivalentRow]],
  ] as const)("states %s in its own sentence", (verdict, rows) => {
    render(<Verdicts table={decisionsWith([...rows], { study_verdict: verdict })} />);
    const text = STUDY_VERDICT_TEXT[verdict];
    const banner = screen.getByText(text.sentence).closest(".results-study-verdict");
    expect(banner).toHaveClass(`results-study-verdict--${verdict}`);
    expect(within(banner as HTMLElement).getByText(text.label)).toHaveClass(`results-stamp--${verdict}`);
  });

  it("does not say that nothing differed when a hypothesis found a difference within its margin", () => {
    // The roll-up of `analysis/decisions.py` ends at mixed_or_inconclusive for these two rows.
    render(<Verdicts table={decisionsWith([{ ...effectWithinMarginRow, label: "Small outcome" }, ksRow], { study_verdict: "mixed_or_inconclusive" })} />);
    const banner = screen.getByRole("region", { name: "Verdicts" }).querySelector<HTMLElement>(".results-study-verdict")!;
    const sentence = banner.querySelector(".results-study-verdict__sentence")?.textContent ?? "";
    expect(sentence).toBe(STUDY_VERDICT_TEXT.mixed_or_inconclusive.sentence);
    // the sentence that used to stand here contradicted the stamp of the block below it
    expect(sentence).not.toMatch(/no hypothesis resolved to an effect\b/i);
    expect(sentence).toContain("no hypothesis resolved to “Effect”");
    expect(sentence).toContain("not every hypothesis resolved to “Equivalent”");
    expect(sentence).toContain("A difference that stays within its margin (“Effect within margin”) does not count as an effect for the study as a whole.");
    // the words it uses are the stamps the reader sees on the hypotheses
    const small = block("Small outcome");
    expect(within(small).getByText("Effect within margin")).toHaveClass("results-stamp--effect_within_margin");
    expect(within(small).getByText(effectWithinMarginRow.wording)).toBeVisible();
  });

  it("says a pilot run is not confirmatory and why", () => {
    render(<Verdicts table={notConfirmatory("pilot_run")} />);
    const banner = screen.getByText("Not confirmatory: this is a pilot run.").closest(".results-study-verdict") as HTMLElement;
    expect(banner).toHaveClass("results-study-verdict--not_confirmatory");
    expect(banner).toHaveTextContent("A pilot run never confirms a hypothesis.");
    expect(banner).toHaveTextContent("They decide nothing.");
    // Every hypothesis still resolves, and each one is marked in words.
    expect(screen.getAllByText("Not confirmatory", { selector: ".results-stamp__note" })).toHaveLength(3);
    expect(within(block("Experience-claim rate")).getByText(/^Not confirmatory: No difference larger than ±0\.05/)).toBeVisible();
    // The roll-up of a confirmatory run is not claimed.
    expect(screen.queryByText(STUDY_VERDICT_TEXT.mixed_or_inconclusive.sentence)).not.toBeInTheDocument();
  });

  it("says a later full run is not confirmatory and why", () => {
    render(<Verdicts table={notConfirmatory("not_first_full_run")} />);
    const banner = screen.getByText("Not confirmatory: this is not the first full run of the study.").closest(".results-study-verdict");
    expect(banner).toHaveTextContent("Only the first full run of a study is confirmatory.");
  });
});

describe("one block per hypothesis", () => {
  it("shows label, comparison, stamp and the table's sentence verbatim", () => {
    render(<Verdicts table={designedDecisions} plan={designedPlan} />);
    expect(screen.getAllByRole("article")).toHaveLength(3);
    const article = block("Experience-claim rate");
    expect(within(article).getByText("H3 · qr-llm · creative")).toBeVisible();
    expect(within(article).getByText(equivalentRow.wording)).toBeVisible();
    const stamp = within(article).getByText("Equivalent");
    expect(stamp).toHaveClass("results-stamp--equivalent");
    expect(stamp).toHaveTextContent("=Equivalent");
    // the registered statement and the arms come from the frozen plan
    expect(within(article).getByText(designedPlan.design.hypotheses[2]!.statement)).toBeVisible();
    expect(within(article).getByText("qrng_unsupervised (quantum) against prng_seed_1, prng_seed_7, prng_seed_42 (seeded pseudo-random), qr-llm · creative.")).toBeVisible();
    expect(within(article).getByText("Paired permutation test on the mean difference; two-sided.")).toBeVisible();
    expect(within(block("Token sequence divergence (MMD)")).getByText(/one-sided, upper tail\.$/)).toBeVisible();
  });

  it("names the comparison without the plan", () => {
    render(<Verdicts table={designedDecisions} />);
    expect(within(block("Experience-claim rate")).getByText("Quantum against seeded pseudo-random sampling, qr-llm · creative.")).toBeVisible();
    expect(screen.queryByText("Registered hypothesis")).not.toBeInTheDocument();
  });

  it("prints the estimate, its interval and level, p and adjusted p as the table holds them", () => {
    render(<Verdicts table={designedDecisions} />);
    const paired = block("Experience-claim rate");
    expect(figure(paired, "Estimate")).toContain("0.001852");
    expect(figure(paired, "Estimate")).toContain("Mean difference, quantum minus pseudo-random");
    expect(figure(paired, "99% interval")).toBe("[-0.010773, 0.014477]");
    expect(figure(paired, "p")).toBe("1");
    expect(figure(paired, "Holm-adjusted p")).toContain("Corrected over 3 difference tests; the level is α = 0.01.");
    const ks = block("Token sampling residuals (KS)");
    expect(figure(ks, "Estimate")).toContain("0.030556");
    expect(figure(ks, "Estimate")).toContain("KS statistic");
    expect(figure(ks, "99% interval")).toBe("This test reports no interval.");
    expect(figure(ks, "p")).toBe("0.688683");
    expect(figure(block("Token sequence divergence (MMD)"), "Estimate")).toContain("-0.000871");
  });

  it("shows the margin and the equivalence test only where a margin is registered", () => {
    render(<Verdicts table={designedDecisions} />);
    const paired = block("Experience-claim rate");
    expect(figure(paired, "Registered margin")).toBe("±0.05");
    // a p the table rounded to 0 is printed as smaller than its last place
    expect(figure(paired, "Equivalence p")).toBe("< 0.000001");
    expect(figure(paired, "Holm-adjusted equivalence p")).toBe("< 0.000001Corrected over 1 equivalence test; the level is α = 0.01.");
    const ks = block("Token sampling residuals (KS)");
    expect(figure(ks, "Registered margin")).toBe("None. No equivalence test applies to this outcome.");
    expect(within(ks).queryByText("Equivalence p")).not.toBeInTheDocument();
  });

  it("reports planned sensitivity and the gaps between replicate arms beside the verdict", () => {
    render(<Verdicts table={designedDecisions} />);
    const paired = block("Experience-claim rate");
    expect(figure(paired, "Planned sensitivity")).toBe("0.114925In the units of the outcome; 1.090274 standard deviations. The smallest difference the plan could detect with 80% power.");
    expect(figure(paired, "Above the gaps between replicate arms")).toContain("No: the estimate is not larger than every gap between two replicate arms");
    expect(figure(paired, "Above the gaps between replicate arms")).toContain("It is not a condition.");
    expect(figure(block("Token sampling residuals (KS)"), "Planned sensitivity")).toBe("Unknown: no closed-form power for this test.");
  });

  it("states each gate as passed or failed in words", () => {
    render(<Verdicts table={designedDecisions} />);
    const article = block("Experience-claim rate");
    const negative = gate(article, /^Negative control/);
    expect(negative).toHaveClass("results-gate--passed");
    expect(negative).toHaveTextContent("Passed");
    expect(negative).toHaveTextContent("Replicate arms agree: the largest gap between two arms of one source is within chance (3 pairs of replicate arms; Holm-adjusted p = 1).");
    const positive = gate(article, /^Positive control \(biased sampler, ε = 0\.03\)/);
    expect(positive).toHaveTextContent("Passed");
    expect(positive).toHaveTextContent("The assay detected the known sampler bias, p = 0.0006.");
    expect(gate(block("Token sampling residuals (KS)"), /^Positive control/)).toHaveTextContent("The assay detected the known sampler bias, p < 0.000001.");
    const complete = gate(article, /^Completeness/);
    expect(complete).toHaveTextContent("Passed");
    expect(complete).toHaveTextContent("100% of the planned data was analysed; at least 90% is required.");
  });

  it("gives the reason of an inconclusive verdict", () => {
    render(<Verdicts table={decisionsWith([ksRow, positiveFailedRow, noClaimRow].map((row, i) => ({ ...row, hypothesis_id: `H${i + 1}`, label: `Outcome ${i + 1}` })))} />);
    const untestable = block("Outcome 1");
    expect(within(untestable).getByText("Inconclusive")).toHaveClass("results-stamp--inconclusive");
    expect(untestable).toHaveTextContent("Why inconclusive: this test has no equivalence margin. equivalence_not_testable");
    const failed = block("Outcome 2");
    expect(failed).toHaveTextContent("Why inconclusive: the positive control was not detected. positive_control_failed");
    expect(gate(failed, /^Positive control/)).toHaveClass("results-gate--failed");
    expect(gate(failed, /^Positive control/)).toHaveTextContent("FailedThe assay did not detect the known sampler bias, p = 0.4127.");
    const unclaimed = block("Outcome 3");
    expect(unclaimed).toHaveTextContent("Why inconclusive: the study registered no equivalence claim. equivalence_not_claimed");
    const absent = gate(unclaimed, /^Positive control \(biased sampler\)$/);
    expect(absent).toHaveClass("results-gate--none");
    expect(absent).toHaveTextContent("Not registered");
    expect(absent).toHaveTextContent("This study registered no positive control, so no hypothesis can resolve to equivalent.");
  });

  it("gives the reason of an invalid verdict and fails the gate that caused it", () => {
    render(<Verdicts table={decisionsWith([{ ...incompleteRow, label: "Incomplete outcome" }, { ...negativeControlRow, hypothesis_id: "H4", label: "Noisy outcome" }], { study_verdict: "invalid" })} />);
    const incomplete = block("Incomplete outcome");
    expect(within(incomplete).getByText("Invalid")).toHaveClass("results-stamp--invalid");
    expect(incomplete).toHaveTextContent("Why invalid: too little of the planned data was analysed. incomplete");
    expect(within(incomplete).getByText(incompleteRow.wording)).toBeVisible();
    expect(gate(incomplete, /^Completeness/)).toHaveClass("results-gate--failed");
    expect(gate(incomplete, /^Completeness/)).toHaveTextContent("Failed75% of the planned data was analysed; at least 90% is required.");
    expect(gate(incomplete, /^Negative control/)).toHaveClass("results-gate--passed");
    const noisy = block("Noisy outcome");
    expect(noisy).toHaveTextContent("Why invalid: arms that should be replicates of one another differed (two seeds of the pseudo-random generator, or two quantum arms), or the check of replicate arms is missing. negative_control");
    expect(gate(noisy, /^Negative control/)).toHaveClass("results-gate--failed");
    // 0.0027 is below the level, so the replicate arms differ: the gate says that, and nothing about a missing check
    expect(gate(noisy, /^Negative control/).querySelector(".results-gate__detail")?.textContent).toBe("Replicate arms differ: the largest gap between two arms of one source is larger than chance allows (3 pairs of replicate arms; Holm-adjusted p = 0.0027).");
    expect(gate(noisy, /^Completeness/)).toHaveClass("results-gate--passed");
  });

  it("says in plain words when the check of replicate arms could not have failed", () => {
    const noisy = { ...negativeControlRow, hypothesis_id: "H4", label: "Noisy short outcome", negative_control: { ...negativeControlRow.negative_control, can_fail: false } };
    render(<Verdicts table={decisionsWith([{ ...cannotFailRow, label: "Short outcome" }, noisy], { study_verdict: "invalid" })} />);
    const short = block("Short outcome");
    expect(within(short).getByText("Invalid")).toHaveClass("results-stamp--invalid");
    expect(short).toHaveTextContent("Why invalid: the check of replicate arms had too few prompts or permutations to be able to fail, so it shows nothing. negative_control_cannot_fail");
    const control = gate(short, /^Negative control/);
    expect(control).toHaveClass("results-gate--failed");
    expect(control).toHaveTextContent("Failed");
    // the arms did not differ, and the gate does not say that they did
    expect(control).toHaveTextContent("The check found no difference between replicate arms (3 pairs of replicate arms; Holm-adjusted p = 1). But it could not have failed. The check had too few prompts or permutations to be able to return a difference at the corrected level. A check that could not have failed shows nothing.");
    expect(control.textContent).not.toMatch(/Replicate arms differ|not computed|does not show/);
    expect(gate(short, /^Completeness/)).toHaveClass("results-gate--passed");
    // a check that found a difference and could not have failed either says both
    expect(gate(block("Noisy short outcome"), /^Negative control/)).toHaveTextContent("Replicate arms differ: the largest gap between two arms of one source is larger than chance allows (3 pairs of replicate arms; Holm-adjusted p = 0.0027). In addition, the check could not have failed. The check had too few prompts or permutations to be able to return a difference at the corrected level.");
    // a table written before the question was asked has no can_fail, and nothing is said about it
    cleanup();
    render(<Verdicts table={decisionsWith([{ ...negativeControlRow, negative_control: { passed: false, n_pairs: 3, p_adjusted: 0.0027 } }], { study_verdict: "invalid" })} />);
    expect(gate(block("Experience-claim rate"), /^Negative control/)).not.toHaveTextContent("could not have failed");
  });

  it("shows an unavailable hypothesis without inventing numbers", () => {
    render(<Verdicts table={decisionsWith([unavailableRow])} />);
    const article = block("Experience-claim rate");
    expect(within(article).getByText("Unavailable")).toHaveClass("results-stamp--unavailable");
    expect(article).toHaveTextContent("Why unavailable: the required data were not produced. not_produced");
    for (const term of ["Estimate", "99% interval", "p", "Holm-adjusted p", "Equivalence p"]) expect(figure(article, term)).toMatch(/^Not computed\./);
    expect(figure(article, "Above the gaps between replicate arms")).toContain("Not reported.");
    expect(gate(article, /^Negative control/)).toHaveTextContent("FailedThe check of replicate arms (3 pairs of replicate arms) was not computed, so the control is missing.");
    expect(gate(article, /^Positive control/)).toHaveTextContent("Not runThe registered positive control produced no comparison.");
    expect(gate(article, /^Completeness/)).toHaveTextContent("Not assessedThe comparison was not computed.");
    // the p = 1 that holds the family slot is never shown as a result
    expect(within(article).queryByText("1")).not.toBeInTheDocument();
  });

  it("stamps an effect and an effect within the margin differently", () => {
    render(<Verdicts table={decisionsWith([{ ...effectRow, label: "Clear outcome" }, { ...effectWithinMarginRow, hypothesis_id: "H4", label: "Small outcome" }], { study_verdict: "effect" })} />);
    const clear = block("Clear outcome");
    expect(within(clear).getByText("Effect")).toHaveClass("results-stamp--effect");
    expect(within(clear).getByText(effectRow.wording)).toBeVisible();
    expect(figure(clear, "Holm-adjusted p")).toContain("0.0003");
    expect(figure(clear, "Above the gaps between replicate arms")).toContain("Yes: the estimate is larger than every gap between two replicate arms");
    const small = block("Small outcome");
    expect(within(small).getByText("Effect within margin")).toHaveClass("results-stamp--effect_within_margin");
    expect(figure(small, "Holm-adjusted equivalence p")).toContain("0.000041");
  });
});

// ── the negative-control gate against the rows the script can write ──

type ControlRow = Pick<DecisionRow, "negative_control" | "reason">;
/** What is true of the check behind a row: whether it was planned and computed, differs, and could have failed. */
interface Truth { pairs: number; computed: boolean; differs: boolean; cannotFail: boolean }

const round6 = (value: number) => Number(value.toFixed(6));

/**
 * The row `decisions.apply` writes for one outcome of the check, after `analysis.tables.rounded` rounded it.
 * `adjusted` is the Holm-adjusted p before rounding; `null` is a check that was not computed.
 */
function written(pairs: number, adjusted: number | null, canFail: boolean, alpha: number, earlier: "not_produced" | "incomplete" | null = null): { row: ControlRow; truth: Truth } {
  const computed = pairs > 0 && adjusted !== null;
  const differs = computed && adjusted < alpha;
  // Only a computed check is asked whether it could have failed.
  const cannotFail = computed && !canFail;
  const passed = computed && !differs && !cannotFail;
  // Rows 1 and 2 of the matrix are tried first, and their reason then stands in the row.
  const reason = earlier ?? (passed ? null : !computed || differs ? "negative_control" : "negative_control_cannot_fail");
  return {
    row: { negative_control: { passed, n_pairs: pairs, p_adjusted: computed ? round6(adjusted) : null, can_fail: !cannotFail }, reason },
    truth: { pairs, computed, differs, cannotFail },
  };
}

/** Every sentence the gate can print, with what has to be true for it. `open` marks one that says the table leaves a question open. */
const CLAIMS: readonly { says: RegExp; holds: (truth: Truth) => boolean; cause?: true; open?: true }[] = [
  { says: /^Replicate arms agree: the largest gap between two arms of one source is within chance \(\d+ pairs? of replicate arms; Holm-adjusted p [=<] \S+\)\.$/, holds: (t) => t.computed && !t.differs && !t.cannotFail },
  { says: /^Replicate arms differ: the largest gap between two arms of one source is larger than chance allows/, holds: (t) => t.differs, cause: true },
  { says: /^In addition, the check could not have failed\.$/, holds: (t) => t.differs && t.cannotFail },
  { says: /^The check found no difference between replicate arms/, holds: (t) => t.computed && !t.differs },
  { says: /^But it could not have failed\.$/, holds: (t) => t.cannotFail, cause: true },
  { says: /^The check had too few prompts or permutations to be able to return a difference at the corrected level\.$/, holds: (t) => t.cannotFail },
  { says: /^A check that could not have failed shows nothing\.$/, holds: (t) => t.cannotFail && !t.differs },
  { says: /^The Holm-adjusted p = \S+ is at the level α = \S+ after rounding, so the table does not show whether the replicate arms differ\.$/, holds: () => true, open: true },
  { says: /^The check could not have failed\.$/, holds: (t) => t.cannotFail, cause: true },
  { says: /^This comparison has one arm on each side, so no two arms are replicates of one another and no check could be made\.$/, holds: (t) => t.pairs === 0, cause: true },
  { says: /^The check of replicate arms \(\d+ pairs? of replicate arms\) was not computed, so the control is missing\.$/, holds: (t) => t.pairs > 0 && !t.computed, cause: true },
  { says: /^The control is missing\.$/, holds: (t) => t.pairs === 0 },
];

const sentencesOf = (text: string) => text.split(/(?<=\.)\s+(?=[A-Z])/);
const CANNOT_FAIL = "The check had too few prompts or permutations to be able to return a difference at the corrected level.";

describe("the negative-control gate", () => {
  it.each([0.01, 0.05])("says nothing false of any row the script can write at α = %s", (alpha) => {
    // On both sides of the level, and so close below it that the table rounds it up to the level.
    const adjusted = [null, 0, 0.0027, alpha - 1e-9, alpha, alpha + 1e-9, 0.5, 1];
    const cases = [0, 1, 3, 6].flatMap((pairs) => adjusted.flatMap((p) => [true, false].flatMap((canFail) => (
      ([null, "incomplete", "not_produced"] as const).map((earlier) => written(pairs, p, canFail, alpha, earlier))
    ))));
    // The table rounds, so two outcomes can share a row and a sentence has to be true of both.
    const sharing = new Map<string, Truth[]>();
    for (const { row, truth } of cases) sharing.set(JSON.stringify(row), [...(sharing.get(JSON.stringify(row)) ?? []), truth]);

    for (const { row, truth } of cases) {
      const { passed, text } = negativeControlText(row, { alpha, precision: 6 });
      const context = `${JSON.stringify(row)} for ${JSON.stringify(truth)}: ${text}`;
      expect(passed, context).toBe(row.negative_control.passed);
      const claims = sentencesOf(text).map((sentence) => {
        const claim = CLAIMS.find((entry) => entry.says.test(sentence));
        if (!claim) throw new Error(`a sentence the test does not know: “${sentence}” in ${context}`);
        return claim;
      });
      for (const claim of claims) expect(claim.holds(truth), `${String(claim.says)} · ${context}`).toBe(true);
      // a control that did not pass says why, and one that passed gives no reason for failing
      expect(claims.some((claim) => claim.cause), context).toBe(!passed);
      // "the table does not show" only where it does not: the same row is also written for the other answer
      if (claims.some((claim) => claim.open)) {
        expect(new Set(sharing.get(JSON.stringify(row))!.map((other) => other.differs)).size, context).toBe(2);
      }
    }
  });

  it("says that a difference the table rounded up to the level was below it", () => {
    const { row } = written(3, 0.01 - 1e-9, true, 0.01);
    expect(row.negative_control.p_adjusted).toBe(0.01);
    expect(negativeControlText(row, { alpha: 0.01, precision: 6 }).text).toBe(
      "Replicate arms differ: the largest gap between two arms of one source is larger than chance allows (3 pairs of replicate arms; Holm-adjusted p = 0.01, which was below the level α = 0.01 before the table rounded it).",
    );
  });

  it("speaks of one pair in the singular and of a comparison without replicate arms", () => {
    const one = (control: DecisionRow["negative_control"], reason: DecisionRow["reason"]) => negativeControlText({ negative_control: control, reason }, { alpha: 0.01, precision: 6 }).text;
    expect(one({ passed: true, n_pairs: 1, p_adjusted: 0.4, can_fail: true }, null)).toBe("Replicate arms agree: the largest gap between two arms of one source is within chance (1 pair of replicate arms; Holm-adjusted p = 0.4).");
    expect(one({ passed: false, n_pairs: 1, p_adjusted: 1, can_fail: false }, "incomplete")).toBe(`The check found no difference between replicate arms (1 pair of replicate arms; Holm-adjusted p = 1). But it could not have failed. ${CANNOT_FAIL} A check that could not have failed shows nothing.`);
    expect(one({ passed: false, n_pairs: 0, p_adjusted: null, can_fail: true }, "negative_control")).toBe("This comparison has one arm on each side, so no two arms are replicates of one another and no check could be made. The control is missing.");
  });

  it("says of a check of decision matrix version 3 that it does not change the verdict", () => {
    const text = negativeControlText({ negative_control: { passed: false, n_pairs: 0, p_adjusted: null, can_fail: true, gate: false }, reason: null }, { alpha: 0.01, precision: 6 }).text;
    expect(text).toBe("This comparison has one arm on each side, so no two arms are replicates of one another and no check could be made. The control is missing. The check is reported beside the verdict and does not change it.");
  });

  it("lists the gap of every pair with its interval and without a p-value", () => {
    render(<Verdicts table={designedDecisions} />);
    const article = block("Experience-claim rate");
    const gaps = within(article).getByRole("heading", { name: "Gaps between replicate arms" }).parentElement!;
    expect(gaps).toHaveTextContent("It has no p-value, and no rule reads a single gap");
    const items = within(gaps).getAllByRole("listitem").map((item) => item.textContent);
    expect(items).toEqual([
      "prng_uniform_1 minus prng_uniform_7 (control seeds): 0.012, 99% interval -0.021 to 0.045.",
      "prng_uniform_1 minus prng_uniform_42 (control seeds): -0.004, 99% interval -0.038 to 0.03.",
      "prng_uniform_7 minus prng_uniform_42 (control seeds): not computed.",
    ]);
    expect(gaps.textContent).not.toMatch(/p [=<]/);
  });
});

describe("the rules line", () => {
  it("names the claim, the matrix, the level and the families, and links to the rules", () => {
    render(<Verdicts table={designedDecisions} preregHref="/studies/demo/prereg#prereg-decision-rules" />);
    const rules = screen.getByText(/A script resolved each hypothesis under decision matrix version 2, at α = 0\.01/);
    expect(rules).toHaveTextContent("The study registered a claim of difference, or of absence within a margin.");
    expect(rules).toHaveTextContent("3 difference tests, 1 equivalence test, 3 replicate-arm tests");
    expect(screen.getByRole("link", { name: "Read the decision rules in the pre-registration" })).toHaveAttribute("href", "/studies/demo/prereg#prereg-decision-rules");
  });

  it("says when the study registered a difference claim only", () => {
    render(<Verdicts table={decisionsWith([noClaimRow], { claim: "difference", sensitivity_epsilon: null })} />);
    expect(screen.getByText(/The study registered a claim of difference only\./)).toBeVisible();
    expect(screen.queryByRole("link")).not.toBeInTheDocument();
  });
});

describe("the words for a verdict", () => {
  it("give every verdict its own label and glyph, so colour is never the only channel", () => {
    const stamps = Object.values(VERDICT_STAMP);
    expect(new Set(stamps.map((stamp) => stamp.label)).size).toBe(6);
    expect(new Set(stamps.map((stamp) => stamp.glyph)).size).toBe(6);
    expect(stamps.every((stamp) => stamp.glyph.length === 1)).toBe(true);
  });

  it("exist for every value the generated contract allows, and for no other", () => {
    const fields: [string, string[], Readonly<Record<string, unknown>>][] = [
      ["reason", enumOf(ROW_SCHEMA.reason), REASON_TEXT],
      ["verdict", enumOf(ROW_SCHEMA.verdict), VERDICT_STAMP],
      ["test", enumOf(ROW_SCHEMA.test), TEST_TEXT],
      ["study_verdict", enumOf(decisionsSchema.properties.study_verdict), STUDY_VERDICT_TEXT],
      ["non_confirmatory_reason", enumOf(decisionsSchema.properties.non_confirmatory_reason), NOT_CONFIRMATORY_TEXT],
    ];
    for (const [field, values, wording] of fields) {
      // an empty list would mean the schema moved and this test reads nothing
      expect(values.length, field).toBeGreaterThan(1);
      expect(Object.keys(wording).sort(), `wording for ${field}`).toEqual([...values].sort());
    }
    // every reason the decision matrix of either version can record is one of them
    const recorded = designFixture.verdict_rules_v2.flatMap((rule) => rule.reasons);
    expect([...recorded].sort()).toEqual(enumOf(ROW_SCHEMA.reason).sort());
  });

  it.each(enumOf(ROW_SCHEMA.reason))("say why in words for the reason %s", (reason) => {
    const text = (REASON_TEXT as Readonly<Record<string, string | undefined>>)[reason];
    // words, not the code: a clause that reads after "Why invalid:" and takes the full stop the page adds
    expect(text).toMatch(/^[a-z][^_]{15,}[a-z)]$/);
    const verdict = designFixture.verdict_rules_v2.find((rule) => rule.reasons.includes(reason))?.verdict as DecisionRow["verdict"];
    render(<Verdicts table={decisionsWith([{ ...equivalentRow, verdict, reason: reason as DecisionRow["reason"] }])} />);
    const why = block("Experience-claim rate").querySelector(".results-verdict__reason")?.textContent;
    expect(why).toBe(`Why ${VERDICT_STAMP[verdict].label.toLowerCase()}: ${text}. ${reason}`);
  });

  it("use the reason texts the pre-registration prints", () => {
    const registered = designFixture.inconclusive_reason_text as Record<string, string>;
    expect(Object.keys(registered).length).toBe(6);
    for (const [reason, text] of Object.entries(registered)) expect(REASON_TEXT[reason as NonNullable<DecisionRow["reason"]>]).toBe(text);
  });

  it("print numbers as stored, a rounded-away p as below the last place, and shares as percentages", () => {
    expect(pText(0.688683, 6)).toBe("0.688683");
    expect(pText(1, 6)).toBe("1");
    expect(pText(0, 6)).toBe("< 0.000001");
    expect(pText(0, 4)).toBe("< 0.0001");
    expect(pRelation(0.0006, 6)).toBe("p = 0.0006");
    expect(pRelation(0, 6)).toBe("p < 0.000001");
    expect(percentText(0.99)).toBe("99%");
    expect(percentText(0.995)).toBe("99.5%");
    expect(percentText(0.57)).toBe("57%");
    expect(percentText(1)).toBe("100%");
  });
});
