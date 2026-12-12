import type { ReadinessReport } from "@qr-evals/contracts";
import { render, screen, within } from "@testing-library/react";
import { CHECK_LABELS, ReadinessPanel } from "./ReadinessPanel";

const BASE: ReadinessReport = {
  at: "2026-12-12T12:00:00Z",
  entropy: { rpc_ok: true, currently_degraded: false, fallback_count: 0 },
  arms: {
    qrng: { available: true },
    prng_uniform_1: { available: false, reason: "route_test: sample_mean differs at token 0" },
  },
  equivalence_ok: true,
  determinism_tier: "load_invariant",
  tier0_source: "engine_log",
  epsilon_supported: true,
};

describe("ReadinessPanel", () => {
  it("lists the checks of the entropy server's route and the warnings", () => {
    render(
      <ReadinessPanel
        readiness={{
          ...BASE,
          checks: [
            { name: "server_control", arm_id: "prng_uniform_1", ok: true, detail: "keying 'seed'" },
            { name: "route_test", arm_id: "prng_uniform_1", ok: false, detail: "sample_mean differs at token 0" },
          ],
          warnings: ["max_inflight is 2, below the study's 3 arms"],
        }}
        tier0Source={null}
        determinismTier={null}
      />,
    );
    const checks = screen.getByRole("list", { name: "Entropy server route checks" });
    expect(within(checks).getByText(`${CHECK_LABELS.server_control}: passed — keying 'seed'`)).toBeInTheDocument();
    expect(within(checks).getByText(`${CHECK_LABELS.route_test}: failed — sample_mean differs at token 0`)).toBeInTheDocument();
    expect(screen.getByRole("note")).toHaveTextContent("max_inflight is 2");
    expect(screen.getByText(/unavailable — route_test: sample_mean differs/)).toBeInTheDocument();
  });

  it("shows no route checks for a report that has none", () => {
    render(<ReadinessPanel readiness={BASE} tier0Source={null} determinismTier={null} />);
    expect(screen.queryByRole("list", { name: "Entropy server route checks" })).not.toBeInTheDocument();
    expect(screen.queryByRole("note")).not.toBeInTheDocument();
  });
});
