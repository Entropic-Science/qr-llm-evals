import { ExactJson } from "./ExactJson";

/**
 * The `schedule_times` table of a run started under the interleaved schedule
 * (backend `analysis/schedule_report.py`): when each arm's samples started, how
 * far apart the arms of a set started, how many sets had their arms in flight
 * together, which sets were completed in more than one sitting, the late
 * starts and how far apart the replies that were sent together started. The
 * run's `schedule_version` says how a set was sent: 2 is the pair rule (a set
 * in parts, each one quantum arm and its share of the other arms, the next
 * part as soon as a card is free), 1 is sets and waves (a set with more
 * quantum arms than the entropy server has cards in waves, the next set when
 * the set has ended). Both hold the sources alike, and the table shows the
 * share of late replies and their wait on each side. It tests nothing; a run
 * started before the schedule has no such table.
 */
export const SCHEDULE_TABLE = "schedule_times";

interface ArmTimes {
  arm_id: string;
  card_id: string;
  n_samples: number;
  first_start: string;
  median_start: string;
  last_start: string;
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
interface Waits {
  median_s: number | null;
  p90_s: number | null;
  max_s: number | null;
}
interface LateRow {
  arm_id?: string;
  side: string;
  n_arms?: number;
  n_replies: number;
  n_late: number;
  share_late: number | null;
  start_after_first: Waits;
  late_start_after_first: Waits;
}

interface Parts {
  available?: boolean;
  n_groups?: number;
  n_measured?: number;
  n_split_over_sittings?: number;
  start_spread?: Waits;
}

/** `Run.schedule_version` of a run sent under the pair rule (`cards/schedule.PAIR_RULE`). */
const PAIR_RULE = 2;

const SIDE_LABEL: Readonly<Record<string, string>> = {
  quantum: "Quantum arms",
  control: "Arms that draw from no card",
};

function waits(value: Waits | undefined) {
  if (!value || value.median_s === null || value.p90_s === null || value.max_s === null) return "none";
  return `${seconds(value.median_s)} / ${seconds(value.p90_s)} / ${seconds(value.max_s)}`;
}

function share(value: number | null) {
  return value === null ? "none" : `${Math.round(value * 1000) / 10}%`;
}

function list<T>(value: unknown): T[] {
  return Array.isArray(value) ? (value as T[]) : [];
}

function seconds(value: number) {
  return `${value.toLocaleString("en", { maximumFractionDigits: 3 })} s`;
}

function time(value: string) {
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime())
    ? value
    : parsed.toISOString().replace("T", " ").replace(/\.\d+Z$|Z$/, " UTC");
}

export function ScheduleReport({ table }: { table: Record<string, unknown> }) {
  const byArm = list<ArmTimes>(table.by_arm);
  const pairs = list<PairTimes>(table.pairs);
  const split = list<SplitSet>(table.split_sets);
  const overlap =
    typeof table.overlap === "object" && table.overlap !== null
      ? (table.overlap as {
          n_sets?: number;
          overlapped?: number;
          share?: number | null;
        })
      : {};
  const sittings = typeof table.sittings === "number" ? table.sittings : null;
  const late =
    typeof table.late === "object" && table.late !== null
      ? (table.late as { available?: boolean; by_arm?: unknown; by_side?: unknown })
      : {};
  const lateRows = [...list<LateRow>(late.by_side), ...list<LateRow>(late.by_arm)];
  const anyLate = lateRows.some((row) => row.n_late > 0);
  const pairRule = table.schedule_version === PAIR_RULE;
  const group = pairRule ? "part" : "wave";
  const parts = typeof table.parts === "object" && table.parts !== null ? (table.parts as Parts) : {};
  const measured = parts.n_measured ?? 0;
  const cut = parts.n_split_over_sittings ?? 0;
  return (
    <section aria-labelledby="schedule-report">
      <h2 id="schedule-report">When the samples were generated</h2>
      <p>
        This run generated each eval in matched sets: one prompt, one
        repetition and one told condition on every arm of one observer mode,{" "}
        {pairRule
          ? "in the order its registered hashes fix. A set was sent in parts, each one quantum arm and its share of the other arms, started together, and the next part was sent as soon as a card of the entropy server and the limit on requests in flight allowed."
          : "started together, in the order its registered hashes fix."}{" "}
        The tables below come from the
        times stored with each completed sample. They describe the run and test
        nothing. Evals that ran through Inspect were not interleaved.
      </p>
      {table.available === false ? (
        <p>No completed samples to report.</p>
      ) : (
        <>
          <p>
            {overlap.n_sets
              ? `${overlap.overlapped ?? 0} of ${overlap.n_sets} sets with more than one arm had all their arms in flight at one moment (${Math.round((overlap.share ?? 0) * 1000) / 10}%).`
              : "No set had more than one completed arm."}{" "}
            {sittings !== null &&
              `Generation ran in ${sittings} sitting${sittings === 1 ? "" : "s"}; ${split.length} set${split.length === 1 ? " was" : "s were"} completed in more than one.`}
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
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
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
          {parts.available === true && measured > 0 && (
            <p>
              {`The replies of a ${group} are sent together. In the ${measured} ${group}${measured === 1 ? "" : "s"} with more than one reply, the first and the last reply started ${waits(parts.start_spread)} apart (median / 90th percentile / largest).`}{" "}
              {cut > 0 &&
                `${cut} ${group}${cut === 1 ? " was" : "s were"} completed in more than one sitting and ${cut === 1 ? "is" : "are"} left out.`}
            </p>
          )}
          {late.available === true && !anyLate && (
            <p>
              {pairRule
                ? "Every matched set of this run was sent as one part: no reply started late by design."
                : "No matched set of this run was sent in more than one wave: no reply started late by design."}
            </p>
          )}
          {late.available === true && anyLate && (
            <>
              {pairRule ? (
                <p>
                  A matched set with more than one quantum arm is sent in parts, each one quantum arm and its
                  share of the other arms. A reply that is not in the first part of its set starts later than
                  the first replies of its set. The shares below follow from the registered order and are
                  equal on both sides where a set has as many other arms as quantum arms; the times are
                  measured, and they show whether the run kept to it. No result is corrected for a late start.
                </p>
              ) : (
                <p>
                  The entropy server has two quantum cards, so a matched set with more quantum arms is sent in
                  waves that hold both sources alike. A reply of a later wave starts later than the first replies
                  of its set. The shares below are equal on both sides by construction; the times are measured,
                  and they show whether the run kept to it. No result is corrected for a late start.
                </p>
              )}
              <div className="results-table" tabIndex={0}>
                <table>
                  <caption>
                    {pairRule
                      ? "Replies outside the first part of their set, by side and by arm"
                      : "Replies sent in a later wave, by side and by arm"}
                  </caption>
                  <thead>
                    <tr>
                      <th>Side or arm</th>
                      <th>Replies</th>
                      <th>{pairRule ? "Outside the first part" : "In a later wave"}</th>
                      <th>Share</th>
                      <th>Start after the first reply of the set, all replies (median / 90th percentile / largest)</th>
                      <th>{pairRule ? "The same, replies outside the first part" : "The same, replies of a later wave"}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {lateRows.map((row) => (
                      <tr key={row.arm_id ?? `side:${row.side}`}>
                        <th scope="row">
                          {row.arm_id === undefined ? (SIDE_LABEL[row.side] ?? row.side) : <code>{row.arm_id}</code>}
                        </th>
                        <td>{row.n_replies}</td>
                        <td>{row.n_late}</td>
                        <td>{share(row.share_late)}</td>
                        <td>{waits(row.start_after_first)}</td>
                        <td>{waits(row.late_start_after_first)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
          {split.length > 0 && (
            <details>
              <summary>Sets completed in more than one sitting</summary>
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
