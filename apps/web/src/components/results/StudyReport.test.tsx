import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import type { StudyReportStatus } from "../../lib/results";
import { StudyReport } from "./StudyReport";

afterEach(cleanup);

/** The record `analysis/study_module.py::run_report` writes for a completed report of the thesis module. */
const COMPLETE: StudyReportStatus = {
  module: "thesis_prompt_or_physics",
  status: "complete",
  title: "Prompt or Physics? The study's own decision",
  summary: "decisions.md",
  files: ["contrasts.json", "decisions.json", "decisions.md"],
  figures: ["effects", "sampler", "first_word"],
  partial: null,
};
const SUMMARY = "# Decision\n\n**Verdict: no_effect**\n\n| Test | p |\n| --- | --- |\n| H1 | 0.012 |\n";
const urls = {
  fileUrl: (name: string) => `/files/${name}`,
  figureUrl: (name: string) => `/figures/${name}.svg`,
};

describe("StudyReport", () => {
  it("shows the module's summary, its figures and its files under the module's heading", () => {
    render(<StudyReport report={COMPLETE} summary={SUMMARY} {...urls} />);
    const section = screen.getByRole("region", { name: "Prompt or Physics? The study's own decision" });
    expect(section).toHaveTextContent("Computed by the study's own module thesis_prompt_or_physics after the analysis");
    expect(section).toHaveTextContent("the harness's verdicts and tables on this page do not read it, and it changes none of them");
    // The summary is the script's Markdown, rendered: its table is a table and its numbers are untouched.
    expect(within(section).getByRole("heading", { name: "Decision" })).toBeInTheDocument();
    expect(within(section).getByRole("cell", { name: "0.012" })).toBeInTheDocument();
    expect(within(section).getAllByRole("img").map((image) => image.getAttribute("src"))).toEqual([
      "/figures/effects.svg", "/figures/sampler.svg", "/figures/first_word.svg",
    ]);
    expect(within(section).getByRole("img", { name: /^first word \| drawn by the study's script/ })).toBeInTheDocument();
    expect(COMPLETE.files.map((name) => within(section).getByRole("link", { name }).getAttribute("href"))).toEqual([
      "/files/contrasts.json", "/files/decisions.json", "/files/decisions.md",
    ]);
    expect(within(section).queryByRole("note")).toBeNull();
    expect(within(section).queryByRole("alert")).toBeNull();
  });

  it("says that the report of a partial analysis is not a result", () => {
    const note = "Partial analysis: the run is paused and did not complete. Not a result of the study.";
    render(<StudyReport report={{ ...COMPLETE, partial: { run_state: "paused", note } }} summary={SUMMARY} {...urls} />);
    const marked = screen.getByRole("note");
    expect(marked).toHaveTextContent("Not a result of the study.");
    expect(marked).toHaveTextContent(note);
  });

  it("lists the files when the summary could not be loaded", () => {
    render(<StudyReport report={COMPLETE} summary={null} {...urls} />);
    expect(screen.getByRole("status")).toHaveTextContent("The summary of this report could not be loaded.");
    expect(screen.getByRole("link", { name: "decisions.json" })).toBeInTheDocument();
  });

  it("says why a failed report failed, and shows no number, figure or file of it", () => {
    const failed = { ...COMPLETE, status: "failed", title: null, summary: null, files: [], figures: [], reason: "decision module 'thesis_prompt_or_physics': report failed: MemoryError" };
    render(<StudyReport report={failed} summary={null} {...urls} />);
    const section = screen.getByRole("region", { name: "The study's own decision report" });
    const alert = within(section).getByRole("alert");
    expect(alert).toHaveTextContent("The report could not be computed: decision module 'thesis_prompt_or_physics': report failed: MemoryError");
    expect(alert).toHaveTextContent("The tables, figures and verdicts of the analysis are not affected.");
    expect(within(section).queryByRole("img")).toBeNull();
    expect(within(section).queryByRole("link")).toBeNull();
  });

  it("says so when the report is not there yet", () => {
    render(<StudyReport report={{ ...COMPLETE, status: "running", title: null, summary: null, files: [], figures: [] }} summary={null} {...urls} />);
    expect(screen.getByRole("status")).toHaveTextContent("The report is not there yet");
    expect(screen.queryByRole("img")).toBeNull();
  });
});
