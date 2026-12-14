import { ExactJson } from "./ExactJson";

/**
 * The `schedule_times` table of a run that records a schedule version (backend
 * `analysis/schedule_report.py`): when each arm's samples started and ended,
 * how many replies each line had in flight at once, how far apart the replies
 * of a matched set were generated (over its arms, within a line and between
 * the two lines),
 * how many sets overlapped in time, and which sets were generated in more
 * than one sitting. Every number is an estimate that describes the run: the
 * table tests nothing. A run started before the schedule has no such table.
 *
 * Under schedule version 2 the quantum arms share one line and the other arms
 * another, and nothing couples the replies of a set in time. A table of a
 * version 1 run (matched sets started together) has the same blocks but for
 * the lines; what this view does not draw of it is in the exact JSON below.
 */
export const SCHEDULE_TABLE = "schedule_times";

interface ArmTimes {
  arm_id: string;
  card_id: string;
  n_samples: number;
  first_start: string;
  median_start: string;
  last_start: string;
  last_end?: string | null;
}
interface LineTimes {
  line: string;
  arms: string[];
  n_samples: number;
  first_start: string;
  last_end?: string | null;
  max_in_flight: number;
}
interface PairTimes {
  arm_a: string;
  arm_b: string;
  n_sets: number;
  mean_start_difference_s: number;
  largest_start_difference_s: number;
}
interface SplitSet {
  card_id: string;
  set_id: string;
  sittings: number[];
}
interface Spread {
  n_sets?: number;
  median_s?: number | null;
  p90_s?: number | null;
  max_s?: number | null;
}
interface SourceSpread extends Spread {
  available?: boolean;
  card_id?: string;
  mean_quantum_later_s?: number | null;
  by_card?: SourceSpread[];
}
interface Overlap {
  n_sets?: number;
  all_arms?: number;
  share_all_arms?: number | null;
  any_two?: number;
  share_any_two?: number | null;
  /** A table written under schema version 1. */
  overlapped?: number;
  share?: number | null;
}

function list<T>(value: unknown): T[] {
  return Array.isArray(value) ? (value as T[]) : [];
}

function record<T>(value: unknown): T {
  return (typeof value === "object" && value !== null ? value : {}) as T;
}

function seconds(value: number | null | undefined) {
  return value === null || value === undefined ? "none" : `${value.toLocaleString("en", { maximumFractionDigits: 3 })} s`;
}

function percent(value: number | null | undefined) {
  return `${Math.round((value ?? 0) * 1000) / 10}%`;
}

function time(value: string | null | undefined) {
  if (!value) return "none";
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime())
    ? value
    : parsed.toISOString().replace("T", " ").replace(/\.\d+Z$|Z$/, " UTC");
}

/** Which source started later on average, in words. */
function later(value: number | null | undefined) {
  if (value === null || value === undefined) return "none";
  if (value === 0) return "neither";
  return `${value > 0 ? "quantum arms" : "other arms"} later by ${seconds(Math.abs(value))}`;
}

const LINE_NAMES: Record<string, string> = {
  quantum: "Quantum line",
  pseudo_random: "Pseudo-random line",
  all: "All arms (the frozen study could not be read)",
};

function intro(version: unknown) {
  const lines =
    "This run sent its replies in two lines: the quantum arms in one and the other arms in the other, each line in the order its registered hashes fix, prompt by prompt across its arms. At most half of the requests in flight were quantum replies, and no reply waited for a reply of the other line. A matched set (one prompt, one repetition and one told condition on every arm) is the unit of the analysis, not of time: the lines are balanced in order, not in time.";
  const together =
    "This run generated each eval in matched sets (one prompt, one repetition and one told condition on every arm), the arms of a set started together, in the order its registered hashes fix (schedule version 1).";
  return version === 1 ? together : lines;
}

export function ScheduleReport({ table }: { table: Record<string, unknown> }) {
  const byArm = list<ArmTimes>(table.by_arm);
  const lines = list<LineTimes>(table.lines);
  const pairs = list<PairTimes>(table.pairs);
  const split = list<SplitSet>(table.split_sets);
  const nSplit = typeof table.n_split_sets === "number" ? table.n_split_sets : split.length;
  const overlap = record<Overlap>(table.overlap);
  const allArms = overlap.all_arms ?? overlap.overlapped ?? 0;
  const shareAll = overlap.share_all_arms ?? overlap.share;
  const spread = record<{ arms?: Spread; within_line?: Record<string, Spread | boolean | string>; sources?: SourceSpread }>(table.spread);
  const withinLine = spread.within_line?.available === true
    ? ["quantum", "pseudo_random"].flatMap((line) => {
        const row = spread.within_line?.[line];
        return typeof row === "object" && row !== null && (row.n_sets ?? 0) > 0 ? [{ line, ...row }] : [];
      })
    : [];
  const sources = spread.sources;
  const sourceRows = sources?.available === true ? [{ ...sources, card_id: undefined }, ...list<SourceSpread>(sources.by_card)] : [];
  const sittings = typeof table.sittings === "number" ? table.sittings : null;
  const hasEnds = byArm.some((row) => row.last_end !== undefined);
  return (
    <section aria-labelledby="schedule-report">
      <h2 id="schedule-report">When the samples were generated</h2>
      <p>
        {intro(table.schedule_version)} The tables below come from the times stored with each
        completed sample. Every number is an estimate that describes the run: nothing here is a test, and no result
        is corrected for when a reply was generated.
      </p>
      {table.available === false ? (
        <p>No completed samples to report.</p>
      ) : (
        <>
          <p>
            {overlap.n_sets
              ? `${allArms} of ${overlap.n_sets} sets with more than one arm had all their arms in flight at one moment (${percent(shareAll)})${
                  overlap.any_two === undefined ? "" : `, and ${overlap.any_two} had at least two (${percent(overlap.share_any_two)})`
                }.`
              : "No set had more than one completed arm."}{" "}
            {sittings !== null &&
              `Generation ran in ${sittings} sitting${sittings === 1 ? "" : "s"}; the replies of ${nSplit} set${nSplit === 1 ? " were" : "s were"} generated in more than one${
                nSplit > 0 && spread.arms ? ", and those sets are left out of the differences below" : ""
              }.`}
          </p>
          <div className="results-table" tabIndex={0}>
            <table>
              <caption>Start of the samples, by arm and eval</caption>
              <thead>
                <tr>
                  <th>Arm</th>
                  <th>Eval</th>
                  <th>Samples</th>
                  <th>First start</th>
                  <th>Median start</th>
                  <th>Last start</th>
                  {hasEnds && <th>End of the last reply</th>}
                </tr>
              </thead>
              <tbody>
                {byArm.map((row) => (
                  <tr key={`${row.arm_id}/${row.card_id}`}>
                    <th scope="row">
                      <code>{row.arm_id}</code>
                    </th>
                    <td>
                      <code>{row.card_id}</code>
                    </td>
                    <td>{row.n_samples}</td>
                    <td>{time(row.first_start)}</td>
                    <td>{time(row.median_start)}</td>
                    <td>{time(row.last_start)}</td>
                    {hasEnds && <td>{time(row.last_end)}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {lines.length > 0 && (
            <div className="results-table" tabIndex={0}>
              <table>
                <caption>The lines: their arms and the most replies in flight at one moment (the streams each had)</caption>
                <thead>
                  <tr>
                    <th>Line</th>
                    <th>Arms</th>
                    <th>Samples</th>
                    <th>First start</th>
                    <th>End of the last reply</th>
                    <th>Replies in flight</th>
                  </tr>
                </thead>
                <tbody>
                  {lines.map((row) => (
                    <tr key={row.line}>
                      <th scope="row">{LINE_NAMES[row.line] ?? row.line}</th>
                      <td>{row.arms.map((arm, i) => <span key={arm}>{i > 0 ? ", " : ""}<code>{arm}</code></span>)}</td>
                      <td>{row.n_samples}</td>
                      <td>{time(row.first_start)}</td>
                      <td>{time(row.last_end)}</td>
                      <td>{row.max_in_flight}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {spread.arms && (
            <div className="results-table" tabIndex={0}>
              <table>
                <caption>How far apart the replies of a matched set started</caption>
                <thead>
                  <tr>
                    <th>Difference</th>
                    <th>Eval</th>
                    <th>Sets</th>
                    <th>Median</th>
                    <th>90th percentile</th>
                    <th>Largest</th>
                    <th>Which source started later, on average</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th scope="row">Earliest to latest start of a set's arms</th>
                    <td>all</td>
                    <td>{spread.arms.n_sets ?? 0}</td>
                    <td>{seconds(spread.arms.median_s)}</td>
                    <td>{seconds(spread.arms.p90_s)}</td>
                    <td>{seconds(spread.arms.max_s)}</td>
                    <td>not applicable</td>
                  </tr>
                  {withinLine.map((row) => (
                    <tr key={`within:${row.line}`}>
                      <th scope="row">Earliest to latest start within the {row.line === "quantum" ? "quantum" : "pseudo-random"} line</th>
                      <td>all</td>
                      <td>{row.n_sets ?? 0}</td>
                      <td>{seconds(row.median_s)}</td>
                      <td>{seconds(row.p90_s)}</td>
                      <td>{seconds(row.max_s)}</td>
                      <td>not applicable</td>
                    </tr>
                  ))}
                  {sourceRows.map((row) => (
                    <tr key={`sources:${row.card_id ?? "all"}`}>
                      <th scope="row">Mean start of the quantum line against the other line</th>
                      <td>{row.card_id === undefined ? "all" : <code>{row.card_id}</code>}</td>
                      <td>{row.n_sets ?? 0}</td>
                      <td>{seconds(row.median_s)}</td>
                      <td>{seconds(row.p90_s)}</td>
                      <td>{seconds(row.max_s)}</td>
                      <td>{later(row.mean_quantum_later_s)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {sources && sources.available === false && (
            <p>The difference between the two sources is not reported: no set has a completed reply of a quantum arm and of another arm, or the frozen study could not be read.</p>
          )}
          {pairs.length > 0 && (
            <div className="results-table" tabIndex={0}>
              <table>
                <caption>
                  Difference of start times within a set, by pair of arms
                </caption>
                <thead>
                  <tr>
                    <th>Arms</th>
                    <th>Sets</th>
                    <th>Mean difference</th>
                    <th>Largest difference</th>
                  </tr>
                </thead>
                <tbody>
                  {pairs.map((row) => (
                    <tr key={`${row.arm_a}|${row.arm_b}`}>
                      <th scope="row">
                        <code>{row.arm_a}</code> and <code>{row.arm_b}</code>
                      </th>
                      <td>{row.n_sets}</td>
                      <td>{seconds(row.mean_start_difference_s)}</td>
                      <td>{seconds(row.largest_start_difference_s)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {split.length > 0 && (
            <details>
              <summary>
                Sets generated in more than one sitting
                {nSplit > split.length ? ` (the first ${split.length} of ${nSplit})` : ""}
              </summary>
              <ul>
                {split.map((row) => (
                  <li key={`${row.card_id}/${row.set_id}`}>
                    <code>
                      {row.card_id}/{row.set_id}
                    </code>
                    : sittings {row.sittings.join(", ")}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </>
      )}
      <ExactJson value={table} />
    </section>
  );
}
