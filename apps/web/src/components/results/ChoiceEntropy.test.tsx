import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { CHOICE_ENTROPY_TABLE, ChoiceEntropy } from "./ChoiceEntropy";

afterEach(cleanup);

/** The shape `tier0/endpoints.py::choice_entropy_table` writes. */
const TABLE = {
  schema_version: 1,
  endpoint: CHOICE_ENTROPY_TABLE,
  precision: 6,
  available: true,
  label: "effective choice entropy per eval and arm",
  rows: [
    { card_id: "stub_free", arm_id: "prng_uniform_1", n_tokens: 1200, mean_nats: 1.098612, effective_choices: 3 },
    { card_id: "stub_free", arm_id: "qrng", n_tokens: 1200, mean_nats: 0.693147, effective_choices: 2 },
  ],
};

describe("ChoiceEntropy", () => {
  it("lists the tokens, the mean in nats and the effective number of choices per eval and arm", () => {
    render(<ChoiceEntropy table={TABLE} />);
    const section = screen.getByRole("region", { name: "How many choices each token had" });
    expect(section).toHaveTextContent("It is not a test, it enters no verdict and no token is left out");
    const table = within(section).getByRole("table", { name: "Choice entropy, by eval and arm" });
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows.map((row) => row.textContent)).toEqual([
      "stub_freeprng_uniform_11,2001.09863",
      "stub_freeqrng1,2000.69312",
    ]);
  });

  it("says so when no token carries the field", () => {
    render(<ChoiceEntropy table={{ ...TABLE, rows: [] }} />);
    expect(screen.getByText("No token of this run carries a choice entropy.")).toBeInTheDocument();
  });
});
