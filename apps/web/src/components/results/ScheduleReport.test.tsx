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

  it("says so when the run has no completed sample", () => {
    render(
      <ScheduleReport
        table={{ ...TABLE, available: false, by_arm: [], pairs: [], split_sets: [] }}
      />,
    );
    expect(screen.getByText("No completed samples to report.")).toBeInTheDocument();
  });
});
