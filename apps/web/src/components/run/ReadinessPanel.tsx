import type { ReadinessReport } from "@qr-evals/contracts";
import { Badge } from "../Badge";
import { prerequisiteLine } from "./prerequisites";

type ReadinessCheck = NonNullable<ReadinessReport["checks"]>[number];

/** What each check of the entropy server's route confirms (spec 8.5, 9.3). */
export const CHECK_LABELS: Record<ReadinessCheck["name"], string> = {
  server_control: "Server reports keyed pseudo-random bytes",
  same_route_equivalence: "Same envelope as the quantum arm but for source and seed",
  route_test: "Route test: engine and server draw the same bytes",
  raw_reference: "Registered fingerprint and window",
  conditioning_applied: "Registered conditioning applied",
  quantum_card: "A card of the entropy server serves the quantum arm",
};

export function ReadinessPanel({ readiness, tier0Source, determinismTier }: { readiness: ReadinessReport | null | undefined; tier0Source: string | null | undefined; determinismTier: string | null | undefined }) {
  const arms = Object.entries(readiness?.arms ?? {});
  const missing = readiness?.prerequisites ?? [];
  return <section className="run-panel readiness-panel" aria-labelledby="readiness-title">
    <header className="run-section-heading"><div><p className="eyebrow">Instrument check</p><h2 id="readiness-title">Readiness &amp; provenance</h2></div><Badge tone={readiness?.equivalence_ok ? "positive" : "warning"}>{readiness ? (readiness.equivalence_ok ? "Equivalent" : "Check failed") : "Unavailable"}</Badge></header>
    <dl className="readiness-ledger">
      <div><dt>Determinism tier</dt><dd><code>{determinismTier ?? readiness?.determinism_tier ?? "unavailable"}</code></dd></div>
      <div><dt>Tier 0 source</dt><dd><code>{tier0Source ?? readiness?.tier0_source ?? "unavailable"}</code></dd></div>
      <div><dt>Entropy RPC</dt><dd>{readiness ? (readiness.entropy.rpc_ok ? "reachable" : "unavailable") : "unavailable"}</dd></div>
      <div><dt>Engine fallbacks</dt><dd className="data-value">{readiness?.entropy.fallback_count ?? "unavailable"}</dd></div>
    </dl>
    {(readiness?.warnings ?? []).map((warning) => <p key={warning} className="run-alert run-alert--warning" role="note">{warning}</p>)}
    {(readiness?.checks?.length ?? 0) > 0 && <ul className="readiness-arms readiness-checks" aria-label="Entropy server route checks">{readiness?.checks?.map((check, i) => <li key={`${check.name}-${check.arm_id}-${i}`}><code>{check.arm_id}</code><span>{CHECK_LABELS[check.name] ?? check.name}: {check.ok ? "passed" : "failed"} — {check.detail}</span></li>)}</ul>}
    {arms.length > 0 ? <ul className="readiness-arms">{arms.map(([armId, arm]) => <li key={armId}><code>{armId}</code><span>{arm?.available ? "available" : `unavailable${arm?.reason ? ` — ${arm.reason}` : ""}`}</span></li>)}</ul> : <p className="run-unavailable">Per-arm readiness unavailable.</p>}
    {missing.length > 0 ? <><p className="run-unavailable">Missing on the server when the run was created:</p><ul className="readiness-arms">{missing.map((piece) => <li key={`${piece.card}/${piece.kind}/${piece.name}`}><span>{prerequisiteLine(piece)} {piece.fix}</span></li>)}</ul></> : null}
  </section>;
}
