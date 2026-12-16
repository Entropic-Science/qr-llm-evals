import type { RunControlRequest, RunView } from "@qr-evals/contracts";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useReducer, useState } from "react";
import { Link } from "wouter";
import { OutputHealth, OutputHealthUnavailable } from "../components/results/OutputHealth";
import { flagKindsOfEvent, haltFromEvent, openHalts, withHalt } from "../components/run/checks";
import { CompatLine } from "../components/run/CompatLine";
import { ControlBar } from "../components/run/ControlBar";
import { KeyForm } from "../components/run/KeyForm";
import { NoticeList } from "../components/run/NoticeList";
import { ProgressGrid } from "../components/run/ProgressGrid";
import { ReadinessPanel } from "../components/run/ReadinessPanel";
import { StopNotice } from "../components/run/StopNotice";
import { TaintList } from "../components/run/TaintList";
import { WithdrawForm } from "../components/run/WithdrawForm";
import { api, isTerminalRunState, openEvents, type RunEvent } from "../lib/api";
import { runAuth, type RunAuth } from "../lib/host-token";
import { useSession } from "../lib/session";
import { approvalFor } from "../lib/approvals";
import { downloadUrl } from "../lib/results";
import { listedTaints, reduceRunEvent, runEventState, withServerView, type RunEventState } from "../lib/run-events";

type RouteProps = { params: { runId: string } };
type Connection = "connecting" | "live" | "reconnecting";
/** How often the record and the health summary of a run that can still change are read again without an event. */
const POLL_MS = 30_000;

/** One line for an event in the recent-activity list. `flagLabel` gives a flag kind its name from the catalogue. */
export function eventSummary(event: RunEvent, flagLabel: (kind: string) => string = (kind) => kind.replaceAll("_", " ")): string {
  const data = typeof event.data === "object" && event.data !== null ? event.data as Record<string, unknown> : {};
  if (event.type === "run.state") return `state → ${String(data.state ?? "unknown")}`;
  if (event.type === "run.progress") return `${String(data.done ?? 0)} / ${String(data.total ?? 0)} complete`;
  if (event.type === "sample.started") return `${String(data.arm_id ?? "arm")} · ${String(data.card_id ?? "card")}`;
  if (event.type === "sample.finished") {
    const flags = flagKindsOfEvent(event.data).map(flagLabel);
    return `${String(data.finish_reason ?? "finished")} · ${String(data.tokens ?? "?")} tokens${flags.length ? ` · flagged: ${flags.join(", ")}` : ""}`;
  }
  if (event.type === "check.stopped") return `stopped by a check · ${typeof data.sentence === "string" ? data.sentence : "see the notice above"}`;
  if (event.type === "taint") return String(data.kind ?? "integrity warning");
  if (event.type === "resync") return `stream gap · ${String(data.dropped ?? "unknown")} dropped`;
  if (event.type === "error") return String(data.message ?? "runner error");
  return event.type.replaceAll(".", " ");
}

function NeedsKeys({ runId, canControl, auth, onSupplied }: { runId: string; canControl: boolean; auth: RunAuth; onSupplied: () => void }) {
  if (!canControl) return <div className="run-alert"><strong>This run needs provider keys.</strong><span>Only the account that launched it, or an admin, can re-supply them.</span></div>;
  return <KeyForm runId={runId} auth={auth} title="Provider keys required" onSupplied={onSupplied}>The backend restarted. Re-supply a key to resume; it remains in React memory only.</KeyForm>;
}

/** The view after one event. A stop by a check is added to the run's halts at once, so its notice needs no reload. */
function reduceEvent(state: RunEventState, event: RunEvent): RunEventState {
  const next = reduceRunEvent(state, event);
  const halt = event.type === "check.stopped" ? haltFromEvent(event.data) : null;
  return halt ? { ...next, view: withHalt(next.view, halt) } : next;
}

/**
 * What to say once the server has taken a control request. The answer carries the state the record had when the
 * request was taken, and a run that is started or resumed changes to running only afterwards, so the state named
 * there would be out of date at once. The run state at the top of the page is the one to read.
 */
export function controlAccepted(action: RunControlRequest["action"], state: string): string {
  if (action === "start") return "Start accepted. The run state above changes to running when generation begins.";
  if (action === "resume") return "Resume accepted. The run state above changes to running when the run has taken up its work again.";
  if (action === "pause") return state === "paused" ? "Run is paused." : "Pause accepted. Requests under way finish first, then the run state above changes to paused.";
  return `Run is ${state}.`;
}

/** The page of one run. Another run in the address is another page: nothing the stream said of the first stays. */
export function Run({ params }: RouteProps) {
  const runId = decodeURIComponent(params.runId);
  return <RunRecord key={runId} runId={runId} />;
}

function RunRecord({ runId }: { runId: string }) {
  const queryClient = useQueryClient();
  const session = useSession();
  const sessionToken = session?.token;
  // What this browser can show the server: the session (kept across tabs and reloads) and, in the tab that
  // launched the run, its host token. The server answers in `can_control` whether that lets this visitor act.
  const auth = useMemo(() => runAuth(runId, sessionToken), [runId, sessionToken]);
  // The account is part of the key: signing in or out asks again, and the answer's `can_control` follows.
  const queryKey = ["run", runId, session?.user.user_id ?? null] as const;
  const healthKey = ["run-health", runId] as const;
  // A run that is complete or aborted changes no more by itself, so its record is not read again on a timer.
  const query = useQuery({ queryKey, queryFn: () => api.run(runId, auth), refetchInterval: (current) => isTerminalRunState(current.state.data?.run.state) ? false : POLL_MS });
  const [liveState, dispatch] = useReducer((state: RunEventState | null, action: RunEvent | RunView) => {
    if ("run" in action) return state ? withServerView(state, action) : runEventState(action);
    return state ? reduceEvent(state, action) : state;
  }, null);
  const view = liveState?.view ?? query.data;
  const ended = isTerminalRunState(view?.run.state);
  const health = useQuery({ queryKey: healthKey, queryFn: ({ signal }) => api.health(runId, signal), refetchInterval: ended ? false : POLL_MS, retry: false });
  // The stream is wanted once the record is here and for as long as the run can still change.
  const streaming = view !== undefined && !ended;
  const [connection, setConnection] = useState<Connection>("connecting");
  const [controlBusy, setControlBusy] = useState(false);
  const [controlMessage, setControlMessage] = useState("");
  // A note on a control request speaks of the state the run had then: once the state moves on, it is out of date.
  const shownState = view?.run.state;
  useEffect(() => { setControlMessage(""); }, [shownState]);

  useEffect(() => { if (query.data) dispatch(query.data); }, [query.data]);
  useEffect(() => {
    if (!streaming) return;
    setConnection("connecting");
    const readAgain = () => { void queryClient.invalidateQueries({ queryKey: ["run", runId] }); void queryClient.invalidateQueries({ queryKey: ["run-health", runId] }); };
    return openEvents(runId, {
      // After an interruption the record is read once, when the stream is back: what was sent meanwhile is lost.
      onOpen: (again) => { setConnection("live"); if (again) readAgain(); },
      onEvent: (event) => {
        dispatch(event);
        if (event.type === "quota.exhausted") void queryClient.invalidateQueries({ queryKey: ["run", runId] });
        // A stop, and any change of state (a resume closes the stop), is read again from the stored record.
        if (event.type === "check.stopped" || event.type === "run.state") readAgain();
      },
      onResync: (event) => dispatch(event),
      onError: () => setConnection("reconnecting"),
    });
  }, [queryClient, runId, streaming]);
  useEffect(() => { if (liveState?.refetchRequired) void queryClient.invalidateQueries({ queryKey: ["run", runId] }); }, [liveState?.refetchRequired, queryClient, runId]);

  async function control(action: RunControlRequest["action"]) {
    setControlBusy(true); setControlMessage(`${action} requested…`);
    try { const result = await api.controlRun(runId, { action }, auth); setControlMessage(controlAccepted(action, result.state)); await query.refetch(); void health.refetch(); }
    catch (error) { setControlMessage(error instanceof Error ? error.message : "Control request failed."); }
    finally { setControlBusy(false); }
  }

  async function analyse() {
    setControlBusy(true); setControlMessage("analysis requested…");
    try {
      const started = await api.analyseRun(runId, auth);
      setControlMessage(started.partial
        ? "Partial analysis started on the server. The run keeps its state. Its tables are on the study page in a moment, under an analysis marked partial: they are not a result of the study."
        : "Analysis started on the server. Its tables are on the study page once the run state above is complete again.");
      await query.refetch();
    }
    catch (error) { setControlMessage(error instanceof Error ? error.message : "The analysis could not be started."); }
    finally { setControlBusy(false); }
  }

  if (query.isLoading && !liveState) return <section className="run-loading" aria-live="polite"><span aria-hidden="true" /><p>Loading run instrument <code>{runId}</code>…</p></section>;
  if (query.isError && !liveState) return <section className="empty-state"><p className="eyebrow">Run unavailable</p><h1>Could not load this run.</h1><p>{query.error instanceof Error ? query.error.message : "The run endpoint is unavailable."}</p><Link className="text-link" href="/">Return to instrument →</Link></section>;
  if (!view) return null;
  const run = view.run;
  const canControl = view.can_control === true;
  const readiness = view.readiness ?? run.readiness;
  const needsKeys = Boolean(run.needs_keys) || run.state === "needs_keys";
  // A pause is stored once the replies under way have ended; until then the record says running.
  const pausing = run.state === "running" && view.control_state === "paused";
  // A key that is accepted changes the run record, and the health summary names the run's state.
  const refreshRecord = () => { void query.refetch(); void health.refetch(); };
  const flagLabels = new Map((health.data?.flag_kinds ?? []).map((legend) => [legend.kind as string, legend.label]));
  const flagLabel = (kind: string) => flagLabels.get(kind) ?? kind.replaceAll("_", " ");
  return <div className="run-page">
    <header className="run-header"><div><div className="page-heading"><p className="eyebrow"><Link href="/">Instrument</Link> / Run</p><h1>Live run record</h1></div><code className="run-id">{run.run_id}</code></div><div className="run-status" aria-live="polite"><span className={`run-status__lamp run-status__lamp--${run.state ?? "unknown"}`} aria-hidden="true" /><div><small>Run state</small><strong>{pausing ? "Pausing…" : (run.state ?? "unavailable")}</strong><span>{view.live ? "worker active" : "server record"} · {view.subscribers ?? 0} viewer{view.subscribers === 1 ? "" : "s"}</span></div></div></header>
    {run.withdrawn ? <div className="run-alert run-alert--warning" role="note"><strong>Withdrawn</strong><span>This run was withdrawn from its study. It stays stored and listed, is not analysed again and gives no result of the study.</span></div> : null}
    {run.prereg_stale ? <div className="run-alert run-alert--warning" role="alert"><strong>Pre-registration is stale</strong><span>The hash supplied at launch does not match the configuration frozen by the server. Treat comparisons accordingly.</span></div> : null}
    {run.state === "paused" && view.owner_quota_exhausted ? <div className="run-alert run-alert--warning" role="alert"><strong>Token quota used up</strong><span>The account that launched this run has no tokens left, so the run was paused. It can be resumed once an admin raises the quota.</span></div> : null}
    {run.state === "complete" && run.study_id ? <div className="run-alert run-alert--note" role="note"><strong>Keep your own copy</strong><span>This run is finished. <a className="text-link" href={downloadUrl(run.study_id, "bundle.tar.zst")}>Download its data</a> to your machine, or <a className="text-link" href={downloadUrl(run.study_id, "bundle.tar.zst?parts=slim")}>the same without its token records</a>, which is much smaller; the server is working storage, not an archive.</span>{canControl && !run.withdrawn ? <span>The analysis needs no download: <button type="button" className="text-link" disabled={controlBusy} onClick={() => void analyse()}>Analyse on the server</button> computes the tables there, and the <Link className="text-link" href={`/studies/${encodeURIComponent(run.study_id)}`}>study page</Link> shows them.</span> : null}</div> : null}
    {(run.state === "paused" || run.state === "aborted" || run.state === "needs_keys") && run.study_id && canControl && !run.withdrawn ? <div className="run-alert run-alert--note" role="note"><strong>Look at what is stored</strong><span>This run is {run.state === "needs_keys" ? "waiting for its keys" : run.state} and did not complete. <button type="button" className="text-link" disabled={controlBusy} onClick={() => void analyse()}>Analyse what is stored (partial)</button> computes the tables on the server from the replies stored so far, and the <Link className="text-link" href={`/studies/${encodeURIComponent(run.study_id)}`}>study page</Link> shows them. A partial analysis is not a result of the study: every table and figure of it says so, it confirms nothing, and no summary is written for it. The run keeps its state{run.state === "aborted" ? "" : " and can be resumed afterwards"}.</span></div> : null}
    {openHalts(run.halts).map((halt) => <StopNotice key={`${halt.rule}-${halt.at}`} runId={runId} halt={halt} state={run.state} needsKeys={needsKeys} canControl={canControl} auth={auth} resumeNeedsApproval={approvalFor(view.approvals, "resume")?.needed === true} onKeysSupplied={refreshRecord} />)}
    {needsKeys ? <NeedsKeys runId={runId} canControl={canControl} auth={auth} onSupplied={refreshRecord} /> : null}
    <NoticeList notices={view.notices} />
    <TaintList taints={liveState ? listedTaints(liveState) : run.taints} />
    {!canControl && !session && !ended ? <p className="run-sign-in"><Link className="text-link" href={`/login?next=${encodeURIComponent(`/runs/${runId}`)}`}>Sign in</Link> as the account that launched this run to pause, resume or analyse it.</p> : null}
    <ControlBar canControl={canControl} state={pausing ? "pausing" : run.state} busy={controlBusy} message={controlMessage} onAction={(action) => void control(action)} approvals={view.approvals} runId={runId} bearer={sessionToken} onApprovalChanged={refreshRecord} />
    {canControl && run.study_id && !run.withdrawn ? <WithdrawForm studyId={run.study_id} runId={runId} auth={auth} approval={approvalFor(view.approvals, "withdraw")} onWithdrawn={refreshRecord} /> : null}
    <StoredRecord run={run} />
    <CompatLine runId={runId} />
    <ReadinessPanel readiness={readiness} tier0Source={run.tier0_source} determinismTier={run.determinism_tier} />
    <ProgressGrid progress={run.progress} sourceByArm={liveState?.sourceByArm} />
    {health.data ? <OutputHealth summary={health.data} variant="run" /> : <OutputHealthUnavailable variant="run" loading={health.isPending} message={health.error instanceof Error ? health.error.message : undefined} />}
    <section className="run-panel event-viewer" aria-labelledby="events-title"><header className="run-section-heading"><div><p className="eyebrow">Server-sent events</p><h2 id="events-title">Recent activity</h2></div><span className={`connection-state connection-state--${ended ? "ended" : connection}`} role="status">{ended ? "ended" : connection}</span></header>{liveState?.events.length ? <ol>{[...liveState.events].reverse().map((event, index) => <li key={`${event.id ?? "local"}-${index}`}><code>{event.type}</code><span>{eventSummary(event, flagLabel)}</span></li>)}</ol> : <p className="run-unavailable">{ended ? `This run is ${run.state}, so it sends no more events. The run record above is what was stored.` : "Waiting for the event stream. The durable run record remains authoritative."}</p>}</section>
  </div>;
}

/** What the server stored about the run itself: when it began, what it froze, and a restart that interrupted it. */
function StoredRecord({ run }: { run: RunView["run"] }) {
  return <section className="run-panel" aria-labelledby="record-title">
    <header className="run-section-heading"><div><p className="eyebrow">Stored with the run</p><h2 id="record-title">Run record</h2></div></header>
    <dl className="readiness-ledger">
      <div><dt>Created</dt><dd>{run.created_at ? new Date(run.created_at).toLocaleString() : "unavailable"}</dd></div>
      <div><dt>Config hash</dt><dd><code>{run.config_hash ?? "unavailable"}</code></dd></div>
      <div><dt>Pre-registration hash</dt><dd><code>{run.prereg_hash ?? "unavailable"}</code></dd></div>
      {run.interrupted_at ? <div><dt>Interrupted</dt><dd>A restart of the server interrupted this run at {new Date(run.interrupted_at).toLocaleString()}. Nothing resumes by itself.</dd></div> : null}
    </dl>
  </section>;
}

