import { useState } from "react";
import { Markdown } from "../components/Markdown";
import { useDoc } from "../lib/docs";

export function EvalsAdd() {
  const doc = useDoc("add-an-eval");
  const contributionBrief = doc.status === "ready" ? doc.source : null;
  const [copyState, setCopyState] = useState<"idle" | "copied" | "error">("idle");
  async function copyBrief() {
    if (contributionBrief === null) return;
    try { await navigator.clipboard.writeText(contributionBrief); setCopyState("copied"); }
    catch { setCopyState("error"); }
  }
  return <div className="contribution-page"><header className="page-header page-header--rule"><div><div className="page-heading"><p className="eyebrow">Open registry</p><h1>Bring a benchmark into the study.</h1></div><p>The document below is designed to be handed directly to a coding agent together with the repository conventions.</p></div><div className="copy-control"><button className="button button--primary" type="button" disabled={contributionBrief === null} onClick={() => void copyBrief()}>Copy agent brief</button><span className="copy-status" role="status">{copyState === "copied" ? "Copied to clipboard." : copyState === "error" ? "Clipboard blocked—select the text below." : "Includes schema, tests, and PR checklist."}</span></div></header>{contributionBrief !== null ? <Markdown source={contributionBrief} /> : doc.status === "loading" ? <p role="status">Loading the contribution instructions…</p> : <p role="alert">The contribution instructions could not be loaded. They are <code>docs/add-an-eval.md</code> in the repository.</p>}</div>;
}
