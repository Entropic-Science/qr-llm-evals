import type { RunApproval } from "@qr-evals/contracts";
import { useState, type FormEvent } from "react";
import { api } from "../../lib/api";
import type { RunAuth } from "../../lib/host-token";
import { ApprovalAsk, ApprovedUntil } from "./ApprovalAsk";

/**
 * Withdraw this run from its study, with the reason that is shown beside it. Offered to a visitor who may act on
 * the run. The run stays stored and listed, marked withdrawn; it is never analysed again.
 */
export function WithdrawForm({ studyId, runId, auth, approval, onWithdrawn }: { studyId: string; runId: string; auth: RunAuth; approval?: RunApproval | undefined; onWithdrawn: () => void }) {
  const [open, setOpen] = useState(false);
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!reason.trim()) return;
    setBusy(true); setMessage("Withdrawing…");
    try {
      await api.withdraw(studyId, { reason: reason.trim(), run_id: runId }, auth);
      setMessage("The run is withdrawn.");
      onWithdrawn();
    } catch (error) { setMessage(error instanceof Error ? error.message : "The run could not be withdrawn."); }
    finally { setBusy(false); }
  }
  // A withdrawal needs an admin's approval unless an admin acts: then the way to ask stands in for the form.
  if (approval?.needed) return <section className="run-withdraw"><ApprovalAsk runId={runId} row={approval} bearer={auth.bearer} onChanged={onWithdrawn} /></section>;
  if (!open) return <section className="run-withdraw"><button type="button" className="text-link" onClick={() => setOpen(true)}>Withdraw this run from its study…</button><ApprovedUntil row={approval} /></section>;
  return <form className="run-alert run-withdraw" onSubmit={(event) => void submit(event)}>
    <div><strong>Withdraw this run</strong><span>A withdrawn run stays stored and listed, marked withdrawn; your reason is kept with its record. It is never analysed again and gives no result of the study. This cannot be undone.</span></div>
    <label>Reason<textarea value={reason} onChange={(event) => setReason(event.target.value)} maxLength={20000} required /></label>
    <button className="button button--danger" type="submit" disabled={busy || !reason.trim()}>Withdraw the run</button>
    <button className="text-link" type="button" disabled={busy} onClick={() => setOpen(false)}>Cancel</button>
    {message ? <p role="status">{message}</p> : null}
  </form>;
}
