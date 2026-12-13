import type { StudyConfig, StudyView } from "@qr-evals/contracts";
import { API_BASE, apiFetch, ApiError } from "./api";

export interface Comparison {
  id: string;
  kind: string;
  arms_a: string[];
  arms_b: string[];
  available: boolean;
  effect?: number;
  statistic?: number;
  p_adjusted?: number;
  p_value?: number;
  ci_lower?: number;
  ci_upper?: number;
  ci_level?: number;
  epsilon?: number | null;
  claim_supported?: boolean;
  reason?: string;
  [key: string]: unknown;
}
export interface ResultsTableData {
  card_id: string;
  endpoint: string;
  tier: number;
  role: string;
  available: boolean;
  correction: string;
  comparisons: Comparison[];
  controls: Comparison[];
  epsilon_curve: Comparison[];
  test: string;
  precision?: number;
  caption?: string;
  [key: string]: unknown;
}
/**
 * A table the analysis writes that is not an endpoint table: it describes the run and tests nothing, so it
 * has no role, tier, test, correction or comparison rows (`tier0_topk_coverage` is one).
 */
export type DescriptiveTableData = Record<string, unknown>;
/** Whether a loaded table has what the endpoint views read: comparison rows and a tier. */
export function isEndpointTable(table: unknown): table is ResultsTableData {
  if (typeof table !== "object" || table === null) return false;
  const fields = table as Record<string, unknown>;
  return Array.isArray(fields.comparisons) && typeof fields.tier === "number";
}
export interface FrozenPlan {
  claim_rule: string;
  epsilon_rule?: string;
  exclusion_rule?: string;
  endpoints?: {
    card_id: string;
    endpoint: string;
    role: string;
    tier: number;
  }[];
  [key: string]: unknown;
}
export interface Manifest {
  plan_hash?: string;
  narrative?: { published?: boolean };
  /** Present on the analysis of a run that did not complete: the run's state and the sentence every table carries. */
  partial?: { run_state?: string; note?: string; replies_stored?: number; replies_planned?: number };
  [key: string]: unknown;
}
/**
 * Whether an analysis is of a run that did not complete. The server names such an analysis `p_…` and a
 * result `a_…` (`analysis/partial.py`), so the two are told apart before anything of them is loaded.
 */
export function isPartialAnalysis(analysisId: string): boolean {
  return analysisId.startsWith("p_");
}
/** What the study page says above a partial analysis when its manifest has not been read yet. */
export const PARTIAL_ANALYSIS_NOTE = "Partial analysis: the run did not complete. Computed from the replies that were stored when the analysis was made. Not a result of the study.";
export interface ProvenanceArm {
  arm_id: string;
  source_label: string;
  quantum?: boolean;
  samples: number;
  tainted_samples: number;
  /** Samples the clean analysis leaves out for a taint. An index written before this count has none. */
  excluded_samples?: number;
  failed_samples?: number;
  /** What the requests asked of the entropy (`aes128;<key>;<bits>` or `raw:<reference>`). Older rows have none. */
  conditioning?: string[];
  /** The cards or controls that served the arm's tokens, from the engine's token log. */
  entropy_devices?: string[];
}
export interface PublicRun {
  run_id: string;
  kind: string;
  state: string;
  withdrawn?: boolean;
  taints?: unknown[];
  determinism_tier?: string;
}
export interface PublicStudy extends Omit<StudyView, "study" | "runs"> {
  study: {
    config_hash?: string;
    prereg_hash?: string;
    frozen_at?: string;
    config?: Partial<StudyConfig> & { title?: string };
  };
  runs: PublicRun[];
}
/**
 * The record of the report a study's decision module wrote for one analysis (`study_report/report.json`,
 * `analysis/study_module.py`). `files` and `figures` are what a completed report holds; a report that failed
 * or is being computed lists none.
 */
export interface StudyReportStatus {
  module: string;
  status: string;
  /** The heading the module gives its report. */
  title: string | null;
  /** The Markdown file among `files` that is shown on the page. */
  summary: string | null;
  files: string[];
  figures: string[];
  /** Present when the analysed run did not complete: the run's state and the sentence every table carries. */
  partial: { run_state?: string; note?: string } | null;
  /** Why a failed report failed. */
  reason?: string;
}
export interface AnalysisIndex {
  plan: FrozenPlan;
  manifest: Manifest;
  tables: string[];
  figures: string[];
  provenance: ProvenanceArm[];
  /** The report of the study's decision module; `null` for a study without one. An older server sends none. */
  study_report?: StudyReportStatus | null;
}
/** A table the index lists and that could not be loaded, with what the server or the network said. */
export interface FailedTable {
  name: string;
  message: string;
}
export interface AnalysisResults extends AnalysisIndex {
  loadedTables: Record<string, ResultsTableData>;
  /** The tables that are missing from `loadedTables`. Every view that reads a table must say so when this is not empty. */
  failedTables: FailedTable[];
  narrative: string | null;
  /** The summary of the study's own decision report, when it has one and it could be loaded. */
  studyReportSummary: string | null;
}
/** Table requests under way at once. An analysis has about a hundred tables, some of them large. */
export const TABLE_REQUESTS_AT_ONCE = 6;
export function studyPath(id: string) {
  return `/api/studies/${encodeURIComponent(id)}`;
}
export function artifactPath(
  studyId: string,
  analysisId: string,
  runId: string,
  artifact: string,
) {
  return `${studyPath(studyId)}/analysis/${encodeURIComponent(analysisId)}/${artifact}?run_id=${encodeURIComponent(runId)}`;
}
export function downloadUrl(id: string, artifact: string) {
  return `${API_BASE}${studyPath(id)}/${artifact}`;
}
export async function loadText(path: string, signal?: AbortSignal) {
  const response = await fetch(`${API_BASE}${path}`, signal ? { signal } : {});
  if (!response.ok)
    throw new ApiError(
      `Artifact unavailable (${response.status})`,
      response.status,
    );
  return response.text();
}
export function loadStudy(id: string, signal: AbortSignal) {
  return apiFetch<PublicStudy>(studyPath(id), { signal });
}
export async function loadAnalysis(
  studyId: string,
  analysisId: string,
  runId: string,
  signal: AbortSignal,
): Promise<AnalysisResults> {
  const path = (artifact: string) =>
    artifactPath(studyId, analysisId, runId, artifact);
  const index = await apiFetch<AnalysisIndex>(path("index"), { signal });
  // Each table is settled on its own: one that fails is named as missing and the others are still shown.
  const loadedTables: Record<string, ResultsTableData> = {};
  const failed = new Map<string, string>();
  const waiting = [...index.tables];
  const worker = async () => {
    for (let name = waiting.shift(); name !== undefined; name = waiting.shift()) {
      try {
        loadedTables[name] = await apiFetch<ResultsTableData>(
          path(`tables/${encodeURIComponent(name)}.json`),
          { signal },
        );
      } catch (error) {
        if (signal.aborted) throw error;
        failed.set(name, error instanceof Error ? error.message : "The table could not be loaded.");
      }
    }
  };
  await Promise.all(
    Array.from({ length: Math.min(TABLE_REQUESTS_AT_ONCE, waiting.length) }, worker),
  );
  let narrative: string | null = null;
  if (index.manifest.narrative?.published === true) {
    try {
      narrative = await loadText(path("narrative.md"), signal);
    } catch (error) {
      if (signal.aborted)
        throw error; /* Optional narrative must not hide numerical results. */
    }
  }
  let studyReportSummary: string | null = null;
  const report = index.study_report;
  if (report?.status === "complete" && report.summary) {
    try {
      studyReportSummary = await loadText(path(`study-report/${encodeURIComponent(report.summary)}`), signal);
    } catch (error) {
      if (signal.aborted)
        throw error; /* The report's files are still listed without its summary. */
    }
  }
  // Both in the order of the index, whatever order the answers came in.
  return {
    ...index,
    loadedTables: Object.fromEntries(
      index.tables.filter((name) => name in loadedTables).map((name) => [name, loadedTables[name]!]),
    ),
    failedTables: index.tables.filter((name) => failed.has(name)).map((name) => ({ name, message: failed.get(name)! })),
    narrative,
    studyReportSummary,
  };
}
/**
 * How many samples the clean analysis leaves out, summed over the arm ledger; nothing when the ledger is
 * empty or any row lacks the count, so a missing count is never read as zero.
 */
export function excludedSamples(
  arms: readonly ProvenanceArm[] | undefined,
): number | undefined {
  if (!arms?.length) return undefined;
  let total = 0;
  for (const arm of arms) {
    if (typeof arm.excluded_samples !== "number") return undefined;
    total += arm.excluded_samples;
  }
  return total;
}
export function numberText(value: unknown) {
  return typeof value === "number" && Number.isFinite(value)
    ? String(value)
    : "Unavailable";
}
/** The caption of a figure drawn from a table that tests nothing: its own label, or its name. */
function descriptiveCaption(table: DescriptiveTableData, name: string | undefined): string {
  const label = typeof table.label === "string" ? table.label : typeof table.endpoint === "string" ? table.endpoint : (name ?? "table");
  return `${label}. Descriptive: script-generated counts, no test.`;
}
export function figureCaption(
  name: string,
  tables: Record<string, ResultsTableData>,
) {
  const match = Object.keys(tables)
    .sort((a, b) => b.length - a.length)
    .find((stem) => name === stem || name.startsWith(`${stem}--`));
  const table = match ? tables[match] : undefined;
  return (
    table?.caption ??
    (table && !isEndpointTable(table) ? descriptiveCaption(table, match) : undefined) ??
    (table
      ? `${table.card_id} | ${table.endpoint} | ${table.test} | ${table.role}, tier ${table.tier}. ${table.available ? "Script-generated estimates; unavailable contrasts are hatched, not measured zeros." : "Endpoint unavailable; no effect can be inferred."}`
      : "Script-generated figure; table caption unavailable.")
  );
}
