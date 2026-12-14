import type { RunApproval, StudyConfig, EstimatesResponse } from "@qr-evals/contracts";
import { durations } from "@qr-evals/contracts";

/**
 * Admin approval of the actions on a run that need one, as the web app says it. Every sentence of the flow is in
 * this file, so the runbook can quote it. The rule is the server's (`api/approvals.py`): the pages only show what
 * `RunView.approvals` says, and the server refuses an action without an approval whatever a page shows.
 */

/** A start of a study estimated above this many generated tokens on the shared engine needs an approval. The same
 * number as `PILOT_FREE_TOKENS` of the backend; a test compares the two through `constants.json`. */
export const PILOT_FREE_TOKENS = 5_000_000;

export type GatedAction = RunApproval["action"];

export const APPROVAL_TEXT = {
  ask: {
    start: "Ask an admin to start this run",
    resume: "Ask an admin to resume this run",
    abort: "Ask an admin to abort this run",
    withdraw: "Ask an admin to withdraw this run",
  } satisfies Record<GatedAction, string>,
  reasonLabel: "Your reason, for the admin",
  send: "Send the request",
  close: "Not now",
  waiting: (since: string) => `Waiting for an admin since ${since}.`,
  cancel: "Cancel the request",
  approved: (until: string) => `Approved by an admin until ${until}.`,
  refused: "An admin refused the request.",
  adminNote: "The admin's note:",
  askAgain: "Ask again",
  stopNeedsApproval: "Resuming a run that a check or the watchdog stopped needs an admin's approval, each time. Ask for it with the button below; once an admin approves, press Resume.",
  sent: "Request sent. Every admin sees it on the admin page, and is told by mail when the server sends mail; this page shows the answer.",
  launchNeeds: (free: string) => `This study is estimated at more than ${free} generated tokens on the shared engine, so its start needs an admin's approval. Launching freezes the study first; then ask for the approval on the run page and press Start once it is given.`,
  adminTitle: "Requests",
  adminIntro: `Users ask here for what needs an admin: a start above the free size, a resume after a stop by a check or the watchdog, the abort of a run that has started, a withdrawal. An approval does nothing by itself: the user presses the button afterwards, and an approval holds for ${durations.approvalValidHours} hours.`,
  adminNone: "No request is waiting.",
  adminAnswered: "Answered in the last 30 days",
  adminAnswerLabel: (who: string) => `Your answer to ${who}`,
  approve: "Approve",
  refuse: "Refuse",
  yourRequests: "Your requests",
  noRequests: "You have asked for no approval.",
} as const;

/** The row of `RunView.approvals` for one action, if the server sent one. */
export function approvalFor(approvals: RunApproval[] | undefined, action: GatedAction): RunApproval | undefined {
  return approvals?.find((row) => row.action === action);
}

/** A time as the pages print it. */
export function whenText(iso: string | null | undefined): string {
  if (!iso) return "";
  const at = new Date(iso);
  return Number.isNaN(at.getTime()) ? iso : at.toLocaleString();
}

/** The study's estimated generated tokens on the shared engine (its qr-server arms), as the server counts them. */
export function engineTokens(config: StudyConfig, estimate: EstimatesResponse): number {
  const providers = new Map(config.models.map((model) => [model.id, model.provider]));
  return config.arms.reduce((sum, arm) => sum + (providers.get(arm.model) === "qr_server" ? (estimate.by_arm[arm.id]?.tokens_per_arm ?? 0) : 0), 0);
}
