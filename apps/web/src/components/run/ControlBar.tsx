import type { RunApproval, RunControlRequest } from "@qr-evals/contracts";
import { approvalFor } from "../../lib/approvals";
import { ApprovalAsk, ApprovedUntil } from "./ApprovalAsk";

type Action = RunControlRequest["action"];

/**
 * The run's controls, for a visitor the server says may act on the run (`can_control` of the run record). An
 * action that needs an admin's approval (`approvals[].needed`) shows the way to ask instead of its button. Pause
 * never needs one.
 */
export function ControlBar({ canControl, state, busy, message, onAction, approvals, runId = "", bearer, onApprovalChanged = () => undefined }: {
  canControl: boolean;
  state: string | undefined;
  busy?: boolean;
  message?: string;
  onAction: (action: Action) => void;
  approvals?: RunApproval[] | undefined;
  runId?: string;
  /** The session, which a request for an approval needs. */
  bearer?: string | undefined;
  onApprovalChanged?: () => void;
}) {
  if (!canControl) return null;
  // "pausing": the run record still says running while the replies under way end (the control says paused).
  const actions: Action[] = state === "created" || state === "ready" ? ["start", "abort"] : state === "running" ? ["pause", "abort"] : state === "pausing" ? ["abort"] : state === "paused" ? ["resume", "abort"] : [];
  return <section className="control-bar" aria-label="Host run controls"><div><p className="eyebrow">Host authority</p><strong>Manual control only</strong><span>Timers and events never start this run.</span></div><div className="control-bar__actions">{actions.map((action) => {
    const row = action === "pause" ? undefined : approvalFor(approvals, action);
    if (row?.needed) return <ApprovalAsk key={action} runId={runId} row={row} bearer={bearer} onChanged={onApprovalChanged} />;
    return <div key={action} className="control-bar__action"><button className={action === "abort" ? "button button--danger" : "button button--primary"} type="button" disabled={busy} onClick={() => onAction(action)}>{action[0]?.toUpperCase()}{action.slice(1)}</button><ApprovedUntil row={row} /></div>;
  })}</div>{message ? <p role="status" className="control-bar__message">{message}</p> : null}</section>;
}
