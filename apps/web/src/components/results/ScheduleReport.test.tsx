import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { ScheduleReport } from "./ScheduleReport";

afterEach(cleanup);

const BY_ARM = [
  {
    arm_id: "qrng",
    card_id: "stub_free",
    n_samples: 12,
    first_start: "2026-09-14T12:00:00+00:00",
    median_start: "2026-09-14T12:00:05+00:00",
    last_start: "2026-09-14T12:00:10+00:00",
    last_end: "2026-09-14T12:00:15+00:00",
  },
  {
    arm_id: "prng_uniform_7",
    card_id: "stub_free",
    n_samples: 12,
    first_start: "2026-09-14T12:00:02+00:00",
    median_start: "2026-09-14T12:00:07+00:00",
    last_start: "2026-09-14T12:00:12+00:00",
    last_end: "2026-09-14T12:00:17+00:00",
  },
];
const PAIRS = [
  {
    arm_a: "prng_uniform_7",
    arm_b: "qrng",
    n_sets: 11,
    mean_start_difference_s: 2.004,
    largest_start_difference_s: 2.021,
  },
];
const SOURCE_ROW = { n_sets: 11, median_s: 2, p90_s: 2.01, max_s: 2.021, mean_quantum_later_s: -2.004 };

/** The shape `analysis/schedule_report.py` writes (schema version 2). */
const TABLE = {
  schema_version: 2,
  endpoint: "schedule_times",
  precision: 3,
  available: true,
  schedule_version: 2,
  sittings: 2,
  by_arm: BY_ARM,
  lines: [
    { line: "quantum", arms: ["qrng"], n_samples: 12, first_start: "2026-09-14T12:00:00+00:00", last_end: "2026-09-14T12:00:15+00:00", max_in_flight: 6 },
    { line: "pseudo_random", arms: ["prng_uniform_7"], n_samples: 12, first_start: "2026-09-14T12:00:02+00:00", last_end: "2026-09-14T12:00:17+00:00", max_in_flight: 6 },
  ],
  pairs: PAIRS,
  spread: {
    arms: { n_sets: 11, median_s: 2, p90_s: 2.01, max_s: 2.021 },
    within_line: {
      available: true,
      quantum: { n_sets: 0, median_s: null, p90_s: null, max_s: null },
      pseudo_random: { n_sets: 0, median_s: null, p90_s: null, max_s: null },
    },
    sources: { available: true, ...SOURCE_ROW, by_card: [{ card_id: "stub_free", ...SOURCE_ROW }] },
  },
  overlap: { n_sets: 12, all_arms: 11, share_all_arms: 0.917, any_two: 12, share_any_two: 1 },
  n_split_sets: 1,
  split_sets: [{ card_id: "stub_free", set_id: "p2/1/told_qrng", sittings: [1, 2] }],
};

describe("ScheduleReport", () => {
  it("says that the run was sent in two lines and that nothing here is a test", () => {
    render(<ScheduleReport table={TABLE} />);
    const section = screen.getByRole("region", { name: "When the samples were generated" });
    expect(section).toHaveTextContent("This run sent its replies in two lines");
    expect(section).toHaveTextContent("At most half of the requests in flight were quantum replies");
    expect(section).toHaveTextContent("the lines are balanced in order, not in time");
    expect(section).toHaveTextContent("nothing here is a test");
    expect(section).not.toHaveTextContent(/interleav|wave|started together|p-value/i);
  });

  it("shows the starts and ends per arm, the streams, the spread, the pairs, the overlap and the split sets", () => {
    render(<ScheduleReport table={TABLE} />);
    const section = screen.getByRole("region", { name: "When the samples were generated" });
    expect(section).toHaveTextContent(
      "11 of 12 sets with more than one arm had all their arms in flight at one moment (91.7%), and 12 had at least two (100%).",
    );
    expect(section).toHaveTextContent(
      "Generation ran in 2 sittings; the replies of 1 set were generated in more than one, and those sets are left out of the differences below.",
    );
    const starts = within(section).getByRole("table", { name: "Start of the samples, by arm and eval" });
    expect(within(starts).getAllByRole("row")).toHaveLength(3);
    expect(starts).toHaveTextContent("2026-09-14 12:00:05 UTC");
    expect(within(starts).getByRole("columnheader", { name: "End of the last reply" })).toBeVisible();
    expect(starts).toHaveTextContent("2026-09-14 12:00:17 UTC");

    const lines = within(section).getByRole("table", { name: /The lines: their arms and the most replies in flight/ });
    expect(within(lines).getAllByRole("row")).toHaveLength(3);
    const quantum = within(lines).getByRole("row", { name: /Quantum line/ });
    expect(quantum).toHaveTextContent("qrng");
    expect(quantum).toHaveTextContent("2026-09-14 12:00:15 UTC");
    expect(quantum.lastChild).toHaveTextContent("6");
    expect(within(lines).getByRole("row", { name: /Pseudo-random line/ })).toHaveTextContent("prng_uniform_7");

    const spread = within(section).getByRole("table", { name: "How far apart the replies of a matched set started" });
    const rows = within(spread).getAllByRole("row");
    // The header, the arms, the sources overall and the sources of the one eval.
    expect(rows).toHaveLength(4);
    expect(rows[1]).toHaveTextContent("Earliest to latest start of a set's arms");
    expect(rows[1]).toHaveTextContent("2.021 s");
    expect(rows[2]).toHaveTextContent("Mean start of the quantum line against the other line");
    expect(rows[2]).toHaveTextContent("other arms later by 2.004 s");
    expect(rows[3]).toHaveTextContent("stub_free");

    const pairs = within(section).getByRole("table", {
      name: "Difference of start times within a set, by pair of arms",
    });
    expect(pairs).toHaveTextContent("2.004 s");
    expect(pairs).toHaveTextContent("2.021 s");
    expect(section).toHaveTextContent("stub_free/p2/1/told_qrng: sittings 1, 2");
  });

  it("says which source started later, and neither where the mean is zero", () => {
    const sources = { available: true, ...SOURCE_ROW, mean_quantum_later_s: 1.5, by_card: [{ card_id: "stub_free", ...SOURCE_ROW, mean_quantum_later_s: 0 }] };
    render(<ScheduleReport table={{ ...TABLE, spread: { ...TABLE.spread, sources } }} />);
    const spread = screen.getByRole("table", { name: "How far apart the replies of a matched set started" });
    const rows = within(spread).getAllByRole("row");
    expect(rows[2]).toHaveTextContent("quantum arms later by 1.5 s");
    expect(rows[3]).toHaveTextContent("neither");
  });

  it("says so where the two sources cannot be compared", () => {
    const sources = { available: false, reason: "the frozen study could not be read" };
    render(<ScheduleReport table={{ ...TABLE, spread: { ...TABLE.spread, sources } }} />);
    expect(screen.getByText(/The difference between the two sources is not reported/)).toBeVisible();
    const spread = screen.getByRole("table", { name: "How far apart the replies of a matched set started" });
    expect(within(spread).getAllByRole("row")).toHaveLength(2);
  });

  it("says how many split sets there are when only the first are listed", () => {
    render(<ScheduleReport table={{ ...TABLE, n_split_sets: 240 }} />);
    expect(screen.getByText(/Sets generated in more than one sitting \(the first 1 of 240\)/)).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "When the samples were generated" })).toHaveTextContent(
      "the replies of 240 sets were generated in more than one",
    );
  });

  it("shows the spread within a line when a line has two arms in a set", () => {
    const withinLine = { available: true, quantum: { n_sets: 10, median_s: 0.5, p90_s: 0.9, max_s: 1.25 }, pseudo_random: { n_sets: 0 } };
    render(<ScheduleReport table={{ ...TABLE, spread: { ...TABLE.spread, within_line: withinLine } }} />);
    const rows = within(screen.getByRole("table", { name: "How far apart the replies of a matched set started" })).getAllByRole("row");
    expect(rows).toHaveLength(5);
    expect(rows[2]).toHaveTextContent("Earliest to latest start within the quantum line");
    expect(rows[2]).toHaveTextContent("1.25 s");
  });

  it("reads a run that was sent under schedule version 1", () => {
    // A table as schema version 1 wrote it: no streams, no spread, another overlap block.
    const old = {
      schema_version: 1,
      endpoint: "schedule_times",
      available: true,
      schedule_version: 1,
      sittings: 1,
      by_arm: BY_ARM.map(({ last_end: _end, ...row }) => row),
      pairs: PAIRS,
      overlap: { n_sets: 12, overlapped: 11, share: 0.917 },
      split_sets: [],
      late: { available: true, by_arm: [], by_side: [] },
      card_waits: [],
    };
    render(<ScheduleReport table={old} />);
    const section = screen.getByRole("region", { name: "When the samples were generated" });
    expect(section).toHaveTextContent("the arms of a set started together");
    expect(section).toHaveTextContent("schedule version 1");
    expect(section).toHaveTextContent("11 of 12 sets with more than one arm had all their arms in flight at one moment (91.7%).");
    expect(screen.queryByRole("table", { name: /How far apart/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("columnheader", { name: "End of the last reply" })).not.toBeInTheDocument();
    expect(screen.queryByRole("table", { name: /The lines/ })).not.toBeInTheDocument();
  });

  it("says so when there is nothing to report", () => {
    render(<ScheduleReport table={{ ...TABLE, available: false, by_arm: [], pairs: [] }} />);
    expect(screen.getByText("No completed samples to report.")).toBeVisible();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });
});
