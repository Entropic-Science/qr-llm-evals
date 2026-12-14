import { Link, useLocation } from "wouter";
import { Markdown } from "../components/Markdown";
import { getDocSlugs, useDoc } from "../lib/docs";

const labels: Record<string, string> = { determinism: "Determinism", DESIGN: "System design", evals: "Eval registry", "add-an-eval": "Adding an eval", API: "API", ANALYSIS_PLAN: "Analysis plan", SETUP_GUIDE: "Setup guide", ACCEPTANCE: "Acceptance", EVAL_REQUIREMENTS: "Eval requirements", PRIVACY: "Privacy", "inspect-bridge": "Inspect bridge", "supervised-mode": "Supervised mode" };

export function Docs() {
  const [location] = useLocation();
  const requested = decodeURIComponent(location.replace(/^\/docs\/?/, ""));
  const available = getDocSlugs();
  const slug = requested || (available.includes("DESIGN") ? "DESIGN" : available[0]);
  const doc = useDoc(slug);
  if (doc.status === "missing") return <section className="empty-state"><p className="eyebrow">Documentation</p><h1>Document not found</h1><p>The requested research note is not part of this build.</p><Link className="text-link" href="/docs">Browse available docs →</Link></section>;
  return <div className="docs-layout"><aside className="docs-index"><p className="eyebrow">Research notes</p><nav aria-label="Documentation">{available.map((item) => <Link key={item} href={`/docs/${item}`} className={item === slug ? "docs-link is-active" : "docs-link"}>{labels[item] ?? item}</Link>)}</nav></aside>{doc.status === "ready" ? <Markdown source={doc.source} /> : doc.status === "failed" ? <p role="alert">This document could not be loaded. Reload the page to try again.</p> : <p role="status">Loading the document…</p>}</div>;
}
