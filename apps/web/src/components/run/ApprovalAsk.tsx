import type { RunApproval } from "@qr-evals/contracts";
import { useState, type FormEvent } from "react";
import { api } from "../../lib/api";
import { APPROVAL_TEXT, whenText } from "../../lib/approvals";

/**
 * In place of a button whose action needs an admin's approval (`row.needed`): the way to ask, the wait for an
 * answer, or the refusal with the admin's note. Asking takes a session, because a request names its account.
 */
export function ApprovalAsk({ runId, row, bearer, onChanged }: { runId: string; row: RunApproval; bearer: string | undefined; onChanged: () => void }) {
  const [open, setOpen] = useState(false);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const latest = row.latest;

  async function send(event: FormEvent) {
    event.preventDefault();
    if (!bearer) return;
    setBusy(true); setMessage("");
    try { await api.requestApproval({ run_id: runId, action: row.action, note: note.trim() }, bearer); setOpen(false); setNote(""); setMessage(APPROVAL_TEXT.sent); onChanged(); }
    catch (error) { setMessage(error instanceof Error ? error.message : "The request was not sent."); }
    finally { setBusy(false); }
  }
  async function cancel(approvalId: string) {
    if (!bearer) return;
    setBusy(true);
    try { await api.cancelApproval(approvalId, bearer); onChanged(); }
    catch (error) { setMessage(error instanceof Error ? error.message : "The request was not cancelled."); }
    finally { setBusy(false); }
  }

  const status = message ? <p role="status" className="approval-ask__message">{message}</p> : null;
  if (latest?.state === "pending") {
    return <div className="approval-ask" data-action={row.action} data-state="pending">
      <p>{APPROVAL_TEXT.waiting(whenText(latest.requested_at))}</p>
      <button type="button" className="text-link" disabled={busy || !bearer} onClick={() => void cancel(latest.approval_id)}>{APPROVAL_TEXT.cancel}</button>
      {status}
    </div>;
  }
  const refused = latest?.state === "refused" ? <div className="approval-ask__refused"><p>{APPROVAL_TEXT.refused}</p>{latest.decision_note ? <p>{APPROVAL_TEXT.adminNote} {latest.decision_note}</p> : null}</div> : null;
  if (!open) {
    return <div className="approval-ask" data-action={row.action} data-state={latest?.state === "refused" ? "refused" : "ask"}>
      {refused}
      <button type="button" className="button button--secondary" disabled={!bearer} onClick={() => setOpen(true)}>{latest?.state === "refused" ? `${APPROVAL_TEXT.askAgain}: ${APPROVAL_TEXT.ask[row.action].toLowerCase()}` : APPROVAL_TEXT.ask[row.action]}</button>
      {status}
    </div>;
  }
  return <form className="approval-ask approval-ask--form" data-action={row.action} data-state="form" onSubmit={(event) => void send(event)}>
    {refused}
    <p>{row.reason}</p>
    <label>{APPROVAL_TEXT.reasonLabel}<textarea value={note} maxLength={2000} onChange={(event) => setNote(event.target.value)} /></label>
    <button type="submit" className="button button--primary" disabled={busy}>{APPROVAL_TEXT.send}</button>
    <button type="button" className="text-link" disabled={busy} onClick={() => setOpen(false)}>{APPROVAL_TEXT.close}</button>
    {status}
  </form>;
}

/** Under a button whose action an approval allows: until when. */
export function ApprovedUntil({ row }: { row: RunApproval | undefined }) {
  return row?.approved_until ? <p className="approval-ask__approved" data-action={row.action}>{APPROVAL_TEXT.approved(whenText(row.approved_until))}</p> : null;
}
