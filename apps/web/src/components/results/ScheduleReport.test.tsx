import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { ScheduleReport } from "./ScheduleReport";

afterEach(cleanup);

/** The shape `analysis/schedule_report.py` writes. */
const TABLE = {
  schema_version: 1,
  endpoint: "schedule_times",
  precision: 3,
  available: true,
  schedule_version: 1,
  sittings: 2,
  by_arm: [
    {
      arm_id: "qrng",
      card_id: "stub_free",
      n_samples: 12,
      first_start: "2026-09-14T12:00:00+00:00",
      median_start: "2026-09-14T12:00:05+00:00",
      last_start: "2026-09-14T12:00:10+00:00",
    },
    {
      arm_id: "prng_uniform_7",
      card_id: "stub_free",
      n_samples: 12,
      first_start: "2026-09-14T12:00:00+00:00",
      median_start: "2026-09-14T12:00:05+00:00",
      last_start: "2026-09-14T12:00:10+00:00",
    },
  ],
  pairs: [
    {
      arm_a: "prng_uniform_7",
      arm_b: "qrng",
      n_sets: 12,
      mean_start_difference_s: 0.004,
      largest_start_difference_s: 0.021,
    },
  ],
  overlap: { n_sets: 12, overlapped: 11, share: 0.917 },
  split_sets: [{ card_id: "stub_free", set_id: "p2/1/told_qrng", sittings: [1, 2] }],
};

describe("ScheduleReport", () => {
  it("shows the starts per arm, the pairs, the overlap and the split sets", () => {
    render(<ScheduleReport table={TABLE} />);
    const section = screen.getByRole("region", { name: "When the samples were generated" });
    expect(section).toHaveTextContent(
      "11 of 12 sets with more than one arm had all their arms in flight at one moment (91.7%).",
    );
    expect(section).toHaveTextContent("Generation ran in 2 sittings; 1 set was completed in more than one.");
    expect(section).toHaveTextContent("Evals that ran through Inspect were not interleaved.");
    const starts = within(section).getByRole("table", { name: "Start of the samples, by arm and eval" });
    expect(within(starts).getAllByRole("row")).toHaveLength(3);
    expect(starts).toHaveTextContent("2026-09-14 12:00:05 UTC");
    const pairs = within(section).getByRole("table", {
      name: "Difference of start times within a set, by pair of arms",
    });
    expect(pairs).toHaveTextContent("0.004 s");
    expect(pairs).toHaveTextContent("0.021 s");
    expect(section).toHaveTextContent("stub_free/p2/1/told_qrng: sittings 1, 2");
  });

  it("shows the late wave on both sides, with the shares and the measured times", () => {
    const waited = { median_s: 20, p90_s: 21.5, max_s: 30 };
    const all = { median_s: 0, p90_s: 20, max_s: 30 };
    const row = (extra: Record<string, unknown>) => ({ n_replies: 180, n_late: 60, share_late: 0.333, start_after_first: all, late_start_after_first: waited, ...extra });
    const late = {
      available: true,
      by_side: [row({ side: "quantum", n_arms: 3 }), row({ side: "control", n_arms: 3 })],
      by_arm: [
        { arm_id: "qrng_a", side: "quantum", n_replies: 60, n_late: 21, share_late: 0.35, start_after_first: all, late_start_after_first: waited },
        { arm_id: "prng_uniform_7", side: "control", n_replies: 60, n_late: 0, share_late: 0, start_after_first: all, late_start_after_first: { median_s: null, p90_s: null, max_s: null } },
      ],
    };
    render(<ScheduleReport table={{ ...TABLE, late }} />);
    expect(screen.getByText(/sent in\s+waves that hold both sources alike/)).toBeVisible();
    expect(screen.getByText(/No result is corrected for a late start\./)).toBeVisible();
    const table = screen.getByRole("table", { name: "Replies sent in a later wave, by side and by arm" });
    const rows = within(table).getAllByRole("row").slice(1).map((item) => within(item).getAllByRole("cell").map((cell) => cell.textContent));
    const headers = within(table).getAllByRole("rowheader").map((cell) => cell.textContent);
    expect(headers).toEqual(["Quantum arms", "Arms that draw from no card", "qrng_a", "prng_uniform_7"]);
    expect(rows[0]).toEqual(["180", "60", "33.3%", "0 s / 20 s / 30 s", "20 s / 21.5 s / 30 s"]);
    expect(rows[1]).toEqual(rows[0]);
    expect(rows[3]).toEqual(["60", "0", "0%", "0 s / 20 s / 30 s", "none"]);
  });

  it("says that nothing started late by design where every set was one wave, and nothing where the block is missing", () => {
    const none = { median_s: null, p90_s: null, max_s: null };
    const late = { available: true, by_side: [{ side: "quantum", n_arms: 1, n_replies: 12, n_late: 0, share_late: 0, start_after_first: none, late_start_after_first: none }], by_arm: [] };
    render(<ScheduleReport table={{ ...TABLE, late }} />);
    expect(screen.getByText("No matched set of this run was sent in more than one wave: no reply started late by design.")).toBeVisible();
    expect(screen.queryByRole("table", { name: /later wave/ })).not.toBeInTheDocument();
    cleanup();
    // A table written before the block, or one whose study could not be read, shows neither.
    render(<ScheduleReport table={{ ...TABLE, late: { available: false, reason: "the frozen study or its registered hashes could not be read" } }} />);
    expect(screen.queryByText(/later wave|started late by design/)).not.toBeInTheDocument();
    cleanup();
    render(<ScheduleReport table={TABLE} />);
    expect(screen.queryByText(/later wave|started late by design/)).not.toBeInTheDocument();
  });

  it("says parts, not waves, for a run sent under the pair rule", () => {
    const waited = { median_s: 20, p90_s: 21.5, max_s: 30 };
    const all = { median_s: 12, p90_s: 20, max_s: 30 };
    const row = (extra: Record<string, unknown>) => ({ n_replies: 180, n_late: 120, share_late: 0.667, start_after_first: all, late_start_after_first: waited, ...extra });
    const late = { available: true, by_side: [row({ side: "quantum", n_arms: 3 }), row({ side: "control", n_arms: 3 })], by_arm: [] };
    const parts = { available: true, kind: "part", n_groups: 180, n_single_reply: 0, n_split_over_sittings: 2, n_measured: 178, start_spread: { median_s: 0.002, p90_s: 0.005, max_s: 0.011 } };
    render(<ScheduleReport table={{ ...TABLE, schedule_version: 2, late, parts }} />);
    const section = screen.getByRole("region", { name: "When the samples were generated" });
    expect(section).toHaveTextContent("A set was sent in parts, each one quantum arm and its share of the other arms, started together");
    expect(section).toHaveTextContent("In the 178 parts with more than one reply, the first and the last reply started 0.002 s / 0.005 s / 0.011 s apart (median / 90th percentile / largest).");
    expect(section).toHaveTextContent("2 parts were completed in more than one sitting and are left out.");
    const table = screen.getByRole("table", { name: "Replies outside the first part of their set, by side and by arm" });
    expect(within(table).getAllByRole("columnheader").map((cell) => cell.textContent).slice(2, 3)).toEqual(["Outside the first part"]);
    expect(within(table).getAllByRole("row")[1]).toHaveTextContent("66.7%");
    expect(screen.queryByText(/wave/)).not.toBeInTheDocument();
    cleanup();
    // One quantum arm: a set is one part, and the page says so in the pair rule's words.
    const none = { median_s: null, p90_s: null, max_s: null };
    const smoke = { available: true, by_side: [{ side: "quantum", n_arms: 1, n_replies: 12, n_late: 0, share_late: 0, start_after_first: none, late_start_after_first: none }], by_arm: [] };
    render(<ScheduleReport table={{ ...TABLE, schedule_version: 2, late: smoke }} />);
    expect(screen.getByText("Every matched set of this run was sent as one part: no reply started late by design.")).toBeVisible();
    expect(screen.queryByText(/wave/)).not.toBeInTheDocument();
  });

  it("shows how far apart the replies of a wave started in a run sent set by set", () => {
    const parts = { available: true, kind: "wave", n_groups: 24, n_single_reply: 0, n_split_over_sittings: 0, n_measured: 1, start_spread: { median_s: 0.004, p90_s: 0.004, max_s: 0.004 } };
    render(<ScheduleReport table={{ ...TABLE, parts }} />);
    const section = screen.getByRole("region", { name: "When the samples were generated" });
    expect(section).toHaveTextContent("In the 1 wave with more than one reply, the first and the last reply started 0.004 s / 0.004 s / 0.004 s apart");
    expect(section).not.toHaveTextContent("left out");
    expect(section).toHaveTextContent("started together, in the order its registered hashes fix.");
  });

  it("says so when the run has no completed sample", () => {
    render(
      <ScheduleReport
        table={{ ...TABLE, available: false, by_arm: [], pairs: [], split_sets: [] }}
      />,
    );
    expect(screen.getByText("No completed samples to report.")).toBeInTheDocument();
  });
});
