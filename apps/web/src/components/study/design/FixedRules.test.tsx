import { cards } from "@qr-evals/contracts";
import { cleanup, render, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import flagSchema from "../../../../../../packages/contracts/schema/ResultFlag.json";
import { RULES, SUMMARIES } from "../../run/checks-fixture";
import { studyTemplate } from "../../../lib/config-store";
import { getDocSlugs } from "../../../lib/docs";
import { rate } from "../../../lib/recommendations";
import { FixedRules, RESULT_CHECKS_DOC, RESULT_CHECKS_TEXT, fixedRules } from "./FixedRules";

afterEach(cleanup);

describe("FixedRules: result checks", () => {
  const recs = rate(studyTemplate(), cards);

  it("says in one sentence what the harness checks, and links to the analysis plan", () => {
    const { container } = render(<FixedRules recs={recs} />);
    const row = container.querySelector('[data-path="fixed.result_checks"]') as HTMLElement;
    expect(within(row).getByText("Result checks")).toBeInTheDocument();
    expect(row).toHaveTextContent("The harness checks every reply, score and judgement as the run goes: it flags what looks wrong without excluding it from any analysis, and it pauses the run when something is plainly broken.");
    expect(row).toHaveTextContent(RESULT_CHECKS_TEXT);
    const link = within(row).getByRole("link", { name: 'See "Result checks" in the analysis plan.' });
    expect(link).toHaveAttribute("href", "/docs/ANALYSIS_PLAN");
    // It sits in the list and is not a rule with a value.
    expect(row.closest("dl")).toHaveClass("fixed-rules__list");
    expect(row.querySelector(".rec--locked")).toBeNull();
  });

  it("counts in the heading the rows it lists, the Holm families and the result checks included", () => {
    const plain = render(<FixedRules recs={recs} />);
    const listed = plain.container.querySelectorAll(".fixed-rules__list > div").length;
    expect(listed).toBe(fixedRules(recs).length + 1);
    expect(plain.container.querySelector("summary small")).toHaveTextContent(`${listed} rules that are not choices`);
    plain.unmount();
    const withFamilies = render(<FixedRules recs={recs} families={{ difference: 2, equivalence: 0, negative_control: 3 }} />);
    const rows = withFamilies.container.querySelectorAll(".fixed-rules__list > div").length;
    expect(rows).toBe(listed + 1);
    expect(withFamilies.container.querySelector("summary small")).toHaveTextContent(`${rows} rules that are not choices`);
  });

  it("names no flag kind and no stop rule: the setup lists none", () => {
    const { container } = render(<FixedRules recs={recs} />);
    const kinds = flagSchema.properties.kind.enum;
    expect(kinds).toContain("empty_output");
    expect(RULES).toContain("judge_phase_error");
    // As whole words: "repetition" is a kind and also an ordinary word, which the list does not use.
    const words = (container.textContent ?? "").split(/[^a-z0-9_]+/i);
    expect(words.length).toBeGreaterThan(20);
    for (const name of [...kinds, ...RULES]) expect(words, name).not.toContain(name);
    // Nor by label: the sentence stays general.
    const labels = SUMMARIES.complete.flag_kinds.map((flag) => flag.label);
    expect(labels).toContain("empty reply");
    for (const label of labels) expect(container.textContent, label).not.toContain(label);
  });

  it("links to a document the app really shows", () => {
    expect(getDocSlugs().map((slug) => `/docs/${slug}`)).toContain(RESULT_CHECKS_DOC);
  });

  it("speaks of every phase a flag can be raised in", () => {
    const { container } = render(<FixedRules recs={recs} />);
    const row = container.querySelector('[data-path="fixed.result_checks"]') as HTMLElement;
    // The token records belong to a reply, so a flag of the tier0 phase is about a reply too.
    const word: Record<string, string> = { generation: "reply", tier0: "reply", score: "score", judge: "judgement" };
    for (const phase of flagSchema.properties.phase.enum) {
      expect(word[phase], `no word for the phase ${phase}`).toBeDefined();
      expect(row.textContent, phase).toContain(word[phase]);
    }
  });
});
