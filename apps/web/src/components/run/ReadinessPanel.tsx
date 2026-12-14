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

/**
 * Which qr-sampler and which entropy server answered the check, as two short statements: the sampler with the
 * layout of the token logs it writes, the entropy server with its contract level. "not reported" for a part
 * that named no version (an engine or a server from before the handshake), and nothing at all for a report
 * that has no such block.
 */
export function componentLines(components: ReadinessReport["components"]): { sampler: string; server: string } | null {
  if (components === null || components === undefined) return null;
  const layout = components.token_log_version;
  const level = components.entropy_api_level;
  return {
    sampler: components.sampler_version
      ? `${components.sampler_version}${layout === null || layout === undefined ? "" : ` · token log layout ${layout}`}`
      : "not reported",
    server: components.entropy_server_version
      ? `${components.entropy_server_version}${level === null || level === undefined ? "" : ` · contract level ${level}`}`
      : "not reported",
  };
}

/**
 * The quantum replies the check generated at once (as many as a run of the study has in flight), and how they
 * were served: by which cards, and whether a token fell back. Nothing for a report without the block.
 */
export function quantumLoadLine(load: ReadinessReport["quantum_load"]): string | null {
  if (load === null || load === undefined) return null;
  const cards = Object.entries(load.cards ?? {});
  const served = cards.length > 0
    ? `; served by ${cards.map(([card, replies]) => `${card} (${replies})`).join(" and ")}`
    : "; the cards that served them were not read";
  const tokens = load.tokens ?? 0;
  const fallen = load.fallback_tokens ?? 0;
  const fallback = tokens > 0 ? `; ${fallen} of ${tokens} tokens fell back` : "";
  return `${load.streams} at once, ${load.completed} completed${served}${fallback}`;
}

/** How the engine shares itself, as it reported at the check, beside this backend's limit and priority. */
export function engineLine(engine: ReadinessReport["engine"]): string | null {
  if (engine === null || engine === undefined) return null;
  const ours = `this backend: ${engine.max_inflight ?? "?"} in flight at priority ${engine.priority ?? "?"}`;
  if (!engine.reported) return `not reported by the engine; ${ours}`;
  const slots = engine.max_num_seqs != null ? `${engine.max_num_seqs} slots` : "slots not reported";
  const queue = engine.scheduling_policy ? `${engine.scheduling_policy} queue` : "queue not reported";
  // qr-sampler's freeze is archived: named only if an engine still reports it on.
  return `${slots}, ${queue}${engine.freeze ? ", freezes research" : ""}; ${ours}`;
}

/** The engine's KV cache against the study's worst case. */
export function kvBudgetLine(budget: ReadinessReport["kv_budget"]): string | null {
  if (budget === null || budget === undefined) return null;
  const n = (value: number) => value.toLocaleString("en");
  const left = budget.left_tokens >= 0 ? `${n(budget.left_tokens)} left for people` : `${n(-budget.left_tokens)} short`;
  return `${n(budget.capacity_tokens)} tokens; worst case ${n(budget.worst_case_tokens)} (${budget.streams} × (${n(budget.largest_token_limit)} + ${budget.prompt_allowance})); ${left}`;
}

export function ReadinessPanel({ readiness, tier0Source, determinismTier }: { readiness: ReadinessReport | null | undefined; tier0Source: string | null | undefined; determinismTier: string | null | undefined }) {
  const arms = Object.entries(readiness?.arms ?? {});
  const missing = readiness?.prerequisites ?? [];
  const components = componentLines(readiness?.components);
  const quantumLoad = quantumLoadLine(readiness?.quantum_load);
  const engine = engineLine(readiness?.engine);
  const kvBudget = kvBudgetLine(readiness?.kv_budget);
  return <section className="run-panel readiness-panel" aria-labelledby="readiness-title">
    <header className="run-section-heading"><div><p className="eyebrow">Instrument check</p><h2 id="readiness-title">Readiness &amp; provenance</h2></div><Badge tone={readiness?.equivalence_ok ? "positive" : "warning"}>{readiness ? (readiness.equivalence_ok ? "Equivalent" : "Check failed") : "Unavailable"}</Badge></header>
    <dl className="readiness-ledger">
      <div><dt>Determinism tier</dt><dd><code>{determinismTier ?? readiness?.determinism_tier ?? "unavailable"}</code></dd></div>
      <div><dt>Tier 0 source</dt><dd><code>{tier0Source ?? readiness?.tier0_source ?? "unavailable"}</code></dd></div>
      <div><dt>Entropy RPC</dt><dd>{readiness ? (readiness.entropy.rpc_ok ? "reachable" : "unavailable") : "unavailable"}</dd></div>
      <div><dt>Engine fallbacks</dt><dd className="data-value">{readiness?.entropy.fallback_count ?? "unavailable"}</dd></div>
      {components ? <>
        <div><dt>Sampler (qr-sampler)</dt><dd><code>{components.sampler}</code></dd></div>
        <div><dt>Entropy server (Qbert0G)</dt><dd><code>{components.server}</code></dd></div>
      </> : null}
      {quantumLoad ? <div><dt>Quantum replies in flight, as in a run</dt><dd>{quantumLoad}</dd></div> : null}
      {engine ? <div><dt>Engine sharing</dt><dd>{engine}</dd></div> : null}
      {kvBudget ? <div><dt>KV cache</dt><dd>{kvBudget}</dd></div> : null}
    </dl>
    {(readiness?.warnings ?? []).map((warning) => <p key={warning} className="run-alert run-alert--warning" role="note">{warning}</p>)}
    {(readiness?.checks?.length ?? 0) > 0 && <ul className="readiness-arms readiness-checks" aria-label="Entropy server route checks">{readiness?.checks?.map((check, i) => <li key={`${check.name}-${check.arm_id}-${i}`}><code>{check.arm_id}</code><span>{CHECK_LABELS[check.name] ?? check.name}: {check.ok ? "passed" : "failed"} — {check.detail}</span></li>)}</ul>}
    {arms.length > 0 ? <ul className="readiness-arms">{arms.map(([armId, arm]) => <li key={armId}><code>{armId}</code><span>{arm?.available ? "available" : `unavailable${arm?.reason ? ` — ${arm.reason}` : ""}`}</span></li>)}</ul> : <p className="run-unavailable">Per-arm readiness unavailable.</p>}
    {missing.length > 0 ? <><p className="run-unavailable">Missing on the server when the run was created:</p><ul className="readiness-arms">{missing.map((piece) => <li key={`${piece.card}/${piece.kind}/${piece.name}`}><span>{prerequisiteLine(piece)} {piece.fix}</span></li>)}</ul></> : null}
  </section>;
}
