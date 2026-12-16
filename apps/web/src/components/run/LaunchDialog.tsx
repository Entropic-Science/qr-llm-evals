import type { ReadinessResponse, StudyConfig } from "@qr-evals/contracts";
import { durations } from "@qr-evals/contracts";
import { useEffect, useState } from "react";
import { Link } from "wouter";
import { api, ApiError } from "../../lib/api";
import { APPROVAL_TEXT, engineTokens, PILOT_FREE_TOKENS } from "../../lib/approvals";
import { setHostToken } from "../../lib/host-token";
import { clearSession, getSession } from "../../lib/session";
import { Modal } from "../Modal";
import { prerequisiteLine } from "./prerequisites";

interface LaunchDialogProps {
  open: boolean;
  config: StudyConfig;
  providerKeys: Record<string, string>;
  /** Judge with the key the account saved; the server adds it, the browser never holds it. */
  useSavedKey?: boolean;
  /** Save the typed judge key on the account once the run is created. */
  saveKey?: boolean;
  onClose: () => void;
  onClearKeys: () => void;
  onLaunched: (runId: string) => void;
}

// Both kinds run every prompt and repetition the study specifies: nothing
// subsamples a pilot, and nothing derives a margin from one.
/** Run-kind labels of a study with a design block, whose verdicts a script computes. */
export const DESIGNED_KIND_LABELS = {
  pilot: "Pilot: runs the study as configured and is labelled non-confirmatory. It does not set margins.",
  // The plan of a designed study registers this as its stopping rule.
  full: "Full run: runs the study as configured. Only the first full run of a study can be confirmatory.",
} as const;
/** Run-kind labels of a study without a design block, which has no verdicts whichever plan it is analysed on. */
export const LEGACY_KIND_LABELS = {
  pilot: "Pilot: runs the study as configured. Its results are labelled as a pilot. It does not set margins.",
  full: "Full run: runs the study as configured.",
} as const;

export function LaunchDialog({ open, config, providerKeys, useSavedKey = false, saveKey = false, onClose, onClearKeys, onLaunched }: LaunchDialogProps) {
  const [state, setState] = useState<"idle" | "checking" | "missing" | "refused" | "launching" | "error">("idle");
  // The readiness check of a server that lacks something a selected eval needs. The host
  // sees the list and decides; "Launch anyway" continues with this same check.
  const [held, setHeld] = useState<ReadinessResponse | null>(null);
  // Why the server would refuse to launch the study, in its own sentences. Nothing overrides these.
  const [refused, setRefused] = useState<string[]>([]);
  const [signedOut, setSignedOut] = useState(false);
  const [message, setMessage] = useState("");
  // The study's pilot setting chooses which kind is selected when the dialog opens; both stay on offer. A
  // study that says nothing about a pilot starts on one, as the server's default has it.
  const [kind, setKind] = useState<"pilot" | "full">((config.pilot?.enabled ?? true) ? "pilot" : "full");
  const labels = config.design != null ? DESIGNED_KIND_LABELS : LEGACY_KIND_LABELS;
  // Whether the start will need an admin's approval, said before anything is frozen. The server decides at Start
  // from the same estimate; an admin's own start needs none.
  const [needsApproval, setNeedsApproval] = useState(false);
  const isAdmin = getSession()?.user.is_admin ?? false;
  useEffect(() => {
    if (!open || isAdmin) return;
    let live = true;
    api.estimates(config).then((estimate) => { if (live) setNeedsApproval(engineTokens(config, estimate) > PILOT_FREE_TOKENS); }).catch(() => undefined);
    return () => { live = false; };
  }, [config, isAdmin, open]);
  async function launch() {
    const session = getSession();
    if (!session) { setState("error"); setSignedOut(true); setMessage("Your session has ended. Sign in again to launch."); return; }
    setSignedOut(false);
    const launchKey = session.token;
    try {
      let issued = held;
      if (issued === null) {
        setRefused([]);
        setState("checking"); setMessage("Checking engine, entropy, and arm equivalence…");
        issued = await api.readiness({ config, throughput_probe: false }, launchKey);
        if (issued.blocking.length > 0) {
          setRefused(issued.blocking); setState("refused");
          setMessage("The readiness check does not let this study start. Nothing has been created.");
          return;
        }
        if ((issued.report.prerequisites ?? []).length > 0) {
          setHeld(issued); setState("missing");
          setMessage("The server lacks something the selected evaluations need. Nothing has been created.");
          return;
        }
      }
      setHeld(null);
      setState("launching"); setMessage("Readiness recorded. Freezing the pre-registration and creating the run…");
      // The hash of the pre-registration of exactly this configuration, rendered without a readiness
      // report: the document the pre-registration page shows. The server takes it as this study's and
      // adds the report of this launch, which it holds itself, to the document it freezes. The report
      // is never sent back from here: it carries each control arm's derived seed, a 63-bit number a
      // browser cannot hold exactly, so a document rendered from the browser's copy has another hash,
      // and the run would be marked as launched under a stale pre-registration.
      const prereg = await api.prereg({ config });
      // The launch names the report; the server uses its own copy and takes none from here.
      const result = await api.launch({ config, readiness_id: issued.report_id, kind, prereg_hash: prereg.prereg_hash, provider_keys: providerKeys, use_saved_key: useSavedKey, save_key: saveKey }, launchKey);
      setHostToken(result.run_id, result.host_token);
      onClearKeys();
      onLaunched(result.run_id);
    } catch (error) {
      setHeld(null);
      setState("error");
      if (error instanceof ApiError && error.status === 401) { clearSession(); setSignedOut(true); setMessage("Your session has ended. Sign in again to launch."); return; }
      setMessage(error instanceof Error ? error.message : "Launch failed.");
    }
  }
  return <Modal open={open} onClose={state === "checking" || state === "launching" ? () => undefined : onClose} eyebrow="Final launch gate" title="Readiness before generation" footer={<div className="launch-dialog__actions"><button className="button button--secondary" type="button" disabled={state === "checking" || state === "launching"} onClick={onClose}>Cancel</button><button className="button button--primary" type="button" disabled={state === "checking" || state === "launching"} onClick={() => void launch()}>{held ? "Launch anyway" : <>Check readiness &amp; launch</>}</button></div>}>
    <p>This performs the preregistered readiness check first, then creates the run. <strong>It does not start generation.</strong> The host must explicitly press Start on the run page. Start goes by this check for {durations.readinessMaxAgeMinutes} minutes and makes a new one after that; every Resume makes a new one.</p>
    <p>Anyone who has the id of a run can open its page, and anyone who has the id of its study can download the study's data. Put nothing private in the study.</p>
    <fieldset className="launch-kind"><legend>Kind of run</legend>
      <label><input type="radio" name="run-kind" checked={kind === "pilot"} onChange={() => setKind("pilot")} /> <span>{labels.pilot}</span></label>
      <label><input type="radio" name="run-kind" checked={kind === "full"} onChange={() => setKind("full")} /> <span>{labels.full}</span></label>
    </fieldset>
    <dl className="launch-ledger"><div><dt>Arms</dt><dd>{config.arms.length}</dd></div><div><dt>Evaluations</dt><dd>{config.cards.length}</dd></div><div><dt>Provider keys</dt><dd>{useSavedKey ? "Your saved judge key" : saveKey ? "Sent once · the judge key is saved on your account" : "Sent once · cleared after success"}</dd></div></dl>
    {needsApproval ? <p className="launch-dialog__approval" role="note">{APPROVAL_TEXT.launchNeeds(PILOT_FREE_TOKENS.toLocaleString("en-US"))}</p> : null}
    {message ? <p className={state === "error" || state === "refused" ? "prereg-error" : "launch-dialog__status"} role={state === "error" || state === "refused" ? "alert" : "status"}>{message}{signedOut ? <> <Link className="text-link" href="/login?next=/">Sign in</Link> (provider keys need typing again).</> : null}</p> : null}
    {state === "refused" ? <ul className="launch-dialog__missing" aria-label="Why the study cannot start">{refused.map((reason) => <li key={reason}>{reason}</li>)}</ul> : null}
    {held ? <ul className="launch-dialog__missing" aria-label="Missing on the server">{(held.report.prerequisites ?? []).map((piece) => <li key={`${piece.card}/${piece.kind}/${piece.name}`}>{prerequisiteLine(piece)} {piece.fix}</li>)}</ul> : null}
  </Modal>;
}
