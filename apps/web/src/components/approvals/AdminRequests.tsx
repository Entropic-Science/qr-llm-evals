import type { ApprovalView } from "@qr-evals/contracts";
import { useCallback, useEffect, useState } from "react";
import { Link } from "wouter";
import { api, ApiError } from "../../lib/api";
import { APPROVAL_TEXT, whenText } from "../../lib/approvals";
import { formatTokens } from "../UsageTotalsTable";

const ANSWERED_DAYS = 30;

function RequestFacts({ request }: { request: ApprovalView }) {
  return <dl className="approval-request__facts">
    <div><dt>Who</dt><dd>{request.requester}</dd></div>
    <div><dt>What</dt><dd>{request.action}</dd></div>
    <div><dt>Study</dt><dd><Link className="text-link" href={`/studies/${encodeURIComponent(request.study_id)}`}>{request.study_title ?? request.study_id}</Link></dd></div>
    <div><dt>Run</dt><dd><Link className="text-link" href={`/runs/${encodeURIComponent(request.run_id)}`}><code>{request.run_id}</code></Link></dd></div>
    {request.estimate_tokens !== null && request.estimate_tokens !== undefined ? <div><dt>Estimate</dt><dd>{formatTokens(request.estimate_tokens)} generated tokens</dd></div> : null}
    {request.stops?.length ? <div><dt>Stops</dt><dd><ul>{request.stops.map((stop) => <li key={stop}><code>{stop}</code></li>)}</ul><Link className="text-link" href={`/runs/${encodeURIComponent(request.run_id)}`}>The run's health and its stops</Link></dd></div> : null}
    <div><dt>Asked</dt><dd>{whenText(request.requested_at)}</dd></div>
    <div><dt>Reason</dt><dd>{request.note || "(none)"}</dd></div>
  </dl>;
}

function Pending({ request, token, onAnswered }: { request: ApprovalView; token: string; onAnswered: () => void }) {
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  async function answer(decision: "approve" | "refuse") {
    setBusy(true); setMessage("");
    try { await api.decideApproval(request.approval_id, { decision, note: note.trim() }, token); onAnswered(); }
    catch (error) { setMessage(error instanceof Error ? error.message : "The answer was not saved."); }
    finally { setBusy(false); }
  }
  return <li className="approval-request" data-approval={request.approval_id}>
    <RequestFacts request={request} />
    <label>{APPROVAL_TEXT.adminAnswerLabel(request.requester)}<textarea value={note} maxLength={2000} onChange={(event) => setNote(event.target.value)} /></label>
    <div className="approval-request__actions">
      <button type="button" className="button button--primary" disabled={busy} onClick={() => void answer("approve")}>{APPROVAL_TEXT.approve}</button>
      <button type="button" className="button button--danger" disabled={busy} onClick={() => void answer("refuse")}>{APPROVAL_TEXT.refuse}</button>
    </div>
    {message ? <p role="alert">{message}</p> : null}
  </li>;
}

/** How often the admin page asks for the requests again while it is open. */
export const REQUESTS_REFRESH_MS = 30_000;

/** The admin page's "Requests": what is waiting for an answer, then what was answered in the last 30 days. */
export function AdminRequests({ token, onUnauthorized }: { token: string; onUnauthorized: () => void }) {
  const [requests, setRequests] = useState<ApprovalView[] | null>(null);
  const [error, setError] = useState("");
  const load = useCallback(async () => {
    try { setRequests((await api.approvals(token)).approvals); setError(""); }
    catch (cause) {
      if (cause instanceof ApiError && cause.status === 401) { onUnauthorized(); return; }
      setError(cause instanceof Error ? cause.message : "The requests could not be loaded.");
    }
  }, [onUnauthorized, token]);
  // Asked again while the page is open: a request sent after the page loaded shows up without a reload.
  useEffect(() => {
    void load();
    const timer = window.setInterval(() => void load(), REQUESTS_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [load]);
  const since = Date.now() - ANSWERED_DAYS * 24 * 3_600_000;
  const pending = (requests ?? []).filter((request) => request.state === "pending");
  const answered = (requests ?? []).filter((request) => request.state !== "pending" && Date.parse(request.decided_at ?? request.requested_at) >= since);
  return <section className="usage-section" id="requests" aria-labelledby="requests-title">
    <h2 id="requests-title">{APPROVAL_TEXT.adminTitle}</h2>
    <p className="step-intro">{APPROVAL_TEXT.adminIntro}</p>
    {error ? <p className="prereg-error" role="alert">{error}</p> : null}
    {requests === null ? null : pending.length === 0 ? <p className="usage-empty">{APPROVAL_TEXT.adminNone}</p> : <ul className="approval-requests">{pending.map((request) => <Pending key={request.approval_id} request={request} token={token} onAnswered={() => void load()} />)}</ul>}
    {answered.length ? <><h3>{APPROVAL_TEXT.adminAnswered}</h3><ul className="approval-requests approval-requests--answered">{answered.map((request) => <li key={request.approval_id} className="approval-request" data-approval={request.approval_id}><RequestFacts request={request} /><p><strong>{request.state}</strong>{request.decision_note ? `: ${request.decision_note}` : ""}</p></li>)}</ul></> : null}
  </section>;
}

/** The account page's "Your requests". */
export function YourRequests({ requests }: { requests: ApprovalView[] }) {
  return <div className="your-requests">
    <h3>{APPROVAL_TEXT.yourRequests}</h3>
    {requests.length === 0 ? <p className="usage-empty">{APPROVAL_TEXT.noRequests}</p> : <ul>{requests.map((request) => <li key={request.approval_id} data-approval={request.approval_id}>
      <strong>{request.action}</strong> <Link className="text-link" href={`/runs/${encodeURIComponent(request.run_id)}`}><code>{request.run_id}</code></Link>: {request.state}{request.state === "approved" && request.expires_at ? ` until ${whenText(request.expires_at)}` : ""}{request.decision_note ? `. ${APPROVAL_TEXT.adminNote} ${request.decision_note}` : ""}
    </li>)}</ul>}
  </div>;
}
