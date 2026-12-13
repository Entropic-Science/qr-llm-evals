import { render, screen } from "@testing-library/react";
import { ProvenanceSummary } from "./ProvenanceSummary";

describe("ProvenanceSummary", () => {
  it("shows what the arms asked of the entropy and what served them", () => {
    render(
      <ProvenanceSummary
        arms={[
          {
            arm_id: "qrng",
            source_label: "quantum",
            samples: 4,
            tainted_samples: 0,
            conditioning: ["aes128;00000000000000000000000000000000;80"],
            entropy_devices: ["dragonfly-0", "dragonfly-1"],
          },
          { arm_id: "prng_seed_7", source_label: "seeded_prng", samples: 4, tainted_samples: 0 },
        ]}
      />,
    );
    expect(screen.getByRole("columnheader", { name: "Entropy asked" })).toBeInTheDocument();
    expect(screen.getByText("aes128;00000000000000000000000000000000;80")).toBeInTheDocument();
    expect(screen.getByText("dragonfly-0, dragonfly-1")).toBeInTheDocument();
    expect(screen.getAllByText("not recorded")).toHaveLength(2);
  });

  it("leaves out the entropy columns for rows written before the server reported them", () => {
    render(
      <ProvenanceSummary
        arms={[{ arm_id: "qrng", source_label: "quantum", samples: 1, tainted_samples: 0 }]}
      />,
    );
    expect(screen.queryByRole("columnheader", { name: "Entropy asked" })).not.toBeInTheDocument();
    expect(screen.queryByRole("columnheader", { name: "Served by" })).not.toBeInTheDocument();
    expect(screen.getAllByRole("columnheader").map((header) => header.textContent)).toEqual(["Arm", "Source label", "Samples", "Tainted samples"]);
  });
});
