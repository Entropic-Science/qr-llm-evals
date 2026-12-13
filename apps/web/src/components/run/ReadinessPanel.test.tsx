import type { ReadinessReport } from "@qr-evals/contracts";
import { render, screen, within } from "@testing-library/react";
import { CHECK_LABELS, ReadinessPanel, componentLines, quantumLoadLine } from "./ReadinessPanel";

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
  it("says how many quantum replies the check generated at once and which cards served them", () => {
    const load = { streams: 8, completed: 8, cards: { "dragonfly-0": 4, "dragonfly-1": 4 }, tokens: 1024, fallback_tokens: 0 };
    expect(quantumLoadLine(load)).toBe("8 at once, 8 completed; served by dragonfly-0 (4) and dragonfly-1 (4); 0 of 1024 tokens fell back");
    // Without the engine's token log the cards are not known, and the line says so.
    expect(quantumLoadLine({ streams: 2, completed: 1, cards: {}, tokens: 0, fallback_tokens: 0 })).toBe("2 at once, 1 completed; the cards that served them were not read");
    expect(quantumLoadLine(undefined)).toBeNull();
    expect(quantumLoadLine(null)).toBeNull();

    const { rerender } = render(<ReadinessPanel readiness={{ ...BASE, quantum_load: load }} tier0Source={null} determinismTier={null} />);
    expect(screen.getByText("Quantum replies in flight, as in a run")).toBeInTheDocument();
    expect(screen.getByText(/8 at once, 8 completed; served by dragonfly-0 \(4\)/)).toBeInTheDocument();
    rerender(<ReadinessPanel readiness={BASE} tier0Source={null} determinismTier={null} />);
    expect(screen.queryByText("Quantum replies in flight, as in a run")).not.toBeInTheDocument();
  });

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

  it("names the qr-sampler and the entropy server that answered the check", () => {
    const components = { sampler_version: "0.9.2", token_log_version: 2, entropy_server_version: "1.1.0", entropy_api_level: 2 };
    const { unmount } = render(<ReadinessPanel readiness={{ ...BASE, components }} tier0Source={null} determinismTier={null} />);
    expect(screen.getByText("Sampler (qr-sampler)").nextElementSibling).toHaveTextContent("0.9.2 · token log layout 2");
    expect(screen.getByText("Entropy server (Qbert0G)").nextElementSibling).toHaveTextContent("1.1.0 · contract level 2");
    unmount();
    // A part that named no version says so; a report from before the handshake has no such lines.
    expect(componentLines({ sampler_version: "0.9.2", token_log_version: null, entropy_server_version: null, entropy_api_level: null }))
      .toEqual({ sampler: "0.9.2", server: "not reported" });
    expect(componentLines(null)).toBeNull();
    render(<ReadinessPanel readiness={BASE} tier0Source={null} determinismTier={null} />);
    expect(screen.queryByText("Sampler (qr-sampler)")).not.toBeInTheDocument();
    expect(screen.queryByText("Entropy server (Qbert0G)")).not.toBeInTheDocument();
  });

  it("shows no route checks for a report that has none", () => {
    render(<ReadinessPanel readiness={BASE} tier0Source={null} determinismTier={null} />);
    expect(screen.queryByRole("list", { name: "Entropy server route checks" })).not.toBeInTheDocument();
    expect(screen.queryByRole("note")).not.toBeInTheDocument();
  });
});
