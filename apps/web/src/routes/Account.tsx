import type { ApprovalView, BillingView, MyRunsResponse, QuotaView, SavedKeysResponse, StorageResponse, UsageResponse } from "@qr-evals/contracts";
import { YourRequests } from "../components/approvals/AdminRequests";
import { useEffect, useState, type FormEvent } from "react";
import { Link, useLocation } from "wouter";
import { formatBytes, formatTokens, formatUsd, UsageTotalsTable } from "../components/UsageTotalsTable";
import { downloadUrl } from "../lib/results";
import { api, ApiError } from "../lib/api";
import { clearSession, setSession, updateSessionUser, useSession, type Session } from "../lib/session";

const SOURCE_LABELS: Record<string, string> = {
  quantum: "Quantum (QRNG)",
  seeded_prng: "Seeded PRNG",
  system_prng: "System PRNG",
  seeded_prng_biased: "Seeded PRNG, biased",
  resampled_prng: "Resampled device-pool PRNG",
  provider_prng: "External provider",
  server_uniform_prng: "Same-route PRNG (entropy server)",
  server_markov_prng: "Markov-model device PRNG",
  unlabelled: "Unlabelled",
};
const KIND_LABELS: Record<string, string> = { generation: "Generation", judge: "Judge", narrative: "Narrative" };

export function QuotaMeter({ quota }: { quota: QuotaView }) {
  const limit = quota.limit;
  if (limit === null) return <div className="quota-meter"><p className="quota-meter__figure"><strong>{formatTokens(quota.used)}</strong> tokens used</p><p className="quota-meter__note">This account has no token limit.</p></div>;
  const share = Math.min(1, quota.used / limit);
  return <div className={quota.exhausted ? "quota-meter is-exhausted" : "quota-meter"}>
    <p className="quota-meter__figure"><strong>{formatTokens(quota.used)}</strong> of {formatTokens(limit)} tokens used</p>
    <div className="quota-meter__track" role="progressbar" aria-label="Token quota used" aria-valuemin={0} aria-valuemax={limit} aria-valuenow={Math.min(quota.used, limit)}><span style={{ width: `${share * 100}%` }} /></div>
    <p className="quota-meter__note">{quota.exhausted
      ? "The quota is used up. New runs are refused and running ones are paused until an admin raises it."
      : `${formatTokens(quota.remaining ?? 0)} left. Only tokens on the qr-server engine count; calls on your own provider key, such as the judge, do not.`}</p>
  </div>;
}

export function Outstanding({ billing }: { billing: BillingView }) {
  const { prices } = billing;
  const credit = billing.outstanding_microusd < 0;
  return <div className="outstanding">
    <p className="outstanding__figure"><strong>{formatUsd(Math.abs(billing.outstanding_microusd))}</strong> {credit ? "in credit" : "outstanding"}</p>
    <p className="quota-meter__note">Per million tokens: QRNG ${prices.qrng_input} in and ${prices.qrng_output} out, PRNG ${prices.prng_input} in and ${prices.prng_output} out. Input is the prompt sent to the model, output is what it generated. Nothing is charged automatically; an admin marks the balance as paid once you have paid.</p>
    {billing.settlements.length > 0 ? <ul className="outstanding__history" aria-label="Payments recorded">{billing.settlements.map((item) => <li key={item.settled_at}>{new Date(item.settled_at).toLocaleDateString()}: {formatUsd(item.amount_microusd)} paid{item.note ? ` (${item.note})` : ""}</li>)}</ul> : null}
  </div>;
}

const FINISHED = new Set(["complete", "aborted"]);

function StoragePanel({ storage }: { storage: StorageResponse }) {
  const finished = storage.runs.filter((run) => FINISHED.has(run.state)).length;
  return <section className="account-panel" aria-labelledby="account-storage">
    <h2 id="account-storage">Storage</h2>
    {storage.runs.length === 0 ? <p className="usage-empty">No run data is stored for this account.</p> : <>
      <p className="outstanding__figure"><strong>{formatBytes(storage.total_bytes)}</strong> stored across {storage.runs.length} {storage.runs.length === 1 ? "run" : "runs"}</p>
      <p className="quota-meter__note">{finished > 0 ? "Download your finished runs and keep your own copy. " : ""}The server is working storage, not an archive: its backups are a safety net, and your own copy is the one you control.</p>
      <div className="table-frame usage-table"><table>
        <caption className="sr-only">Disk space used by each of your runs</caption>
        <thead><tr><th scope="col">Run</th><th scope="col">State</th><th scope="col">Started</th><th scope="col" className="num">Size</th><th scope="col">Your copy</th></tr></thead>
        <tbody>{storage.runs.map((run) => <tr key={run.run_id}>
          <th scope="row"><Link className="text-link" href={`/runs/${encodeURIComponent(run.run_id)}`}>{run.run_id}</Link></th>
          <td>{run.state}</td>
          <td>{new Date(run.created_at).toLocaleDateString()}</td>
          <td className="num">{formatBytes(run.size_bytes)}</td>
          <td><a className="text-link" href={downloadUrl(run.study_id, "bundle.tar.zst")} aria-label={`Download the data of ${run.run_id}`}>Download</a></td>
        </tr>)}</tbody>
      </table></div>
    </>}
  </section>;
}

function LinkedKey({ session }: { session: Session }) {
  const [apiKey, setApiKey] = useState("");
  const [state, setState] = useState<{ kind: "idle" | "busy" | "ok" | "error"; message: string }>({ kind: "idle", message: "" });
  const { user } = session;
  async function submit(event: FormEvent) {
    event.preventDefault();
    setState({ kind: "busy", message: "" });
    try {
      const updated = await api.linkKey({ api_key: apiKey }, session.token);
      setApiKey("");
      updateSessionUser(updated);
      setState({ kind: "ok", message: "Key linked." });
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 401) { clearSession(); return; }
      setState({ kind: "error", message: cause instanceof ApiError ? cause.message : "The request did not reach the server. Try again." });
    }
  }
  return <section className="account-panel" aria-labelledby="account-key">
    <h2 id="account-key">Linked key</h2>
    <dl className="review-ledger"><div><dt>Key name</dt><dd>{user.key_name ?? "Not named"}</dd></div><div><dt>Fingerprint</dt><dd><code>{user.key_fingerprint}</code></dd></div><div><dt>Linked</dt><dd>{new Date(user.key_linked_at).toLocaleDateString()}</dd></div></dl>
    <form className="field-stack auth-form" onSubmit={(event) => void submit(event)}>
      <label>Link a different api.entropic.science key<input type="password" autoComplete="off" required placeholder="qrk_…" value={apiKey} onChange={(event) => setApiKey(event.target.value)} /></label>
      {state.message ? <p className={state.kind === "error" ? "prereg-error" : "privacy-note"} role="status">{state.message}</p> : null}
      <div className="auth-form__actions"><button className="button button--secondary" type="submit" disabled={state.kind === "busy" || !apiKey}>Link key</button></div>
    </form>
  </section>;
}

/** A new password, given with the current one. Every other session of the account ends; this one goes on. */
function Password({ session }: { session: Session }) {
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [state, setState] = useState<{ kind: "idle" | "busy" | "ok" | "error"; message: string }>({ kind: "idle", message: "" });
  async function submit(event: FormEvent) {
    event.preventDefault();
    setState({ kind: "busy", message: "" });
    try {
      setSession(await api.changePassword({ current_password: current, new_password: next }, session.token));
      setCurrent("");
      setNext("");
      setState({ kind: "ok", message: "Password changed. You were signed out everywhere else." });
    } catch (cause) {
      setState({ kind: "error", message: cause instanceof ApiError ? cause.message : "The request did not reach the server. Try again." });
    }
  }
  return <section className="account-panel" aria-labelledby="account-password">
    <h2 id="account-password">Password</h2>
    <form className="field-stack auth-form" onSubmit={(event) => void submit(event)}>
      <label>Current password<input type="password" autoComplete="current-password" required value={current} onChange={(event) => setCurrent(event.target.value)} /></label>
      <label>New password<input type="password" autoComplete="new-password" required value={next} onChange={(event) => setNext(event.target.value)} /></label>
      {state.message ? <p className={state.kind === "error" ? "prereg-error" : "privacy-note"} role="status">{state.message}</p> : null}
      <div className="auth-form__actions"><button className="button button--secondary" type="submit" disabled={state.kind === "busy" || !current || !next}>Change password</button></div>
    </form>
  </section>;
}

/**
 * Where the server sends notices about this account's runs. The address is optional and gets no confirmation
 * message; whether any mail is sent at all is the server's setting, which this page cannot see.
 */
function NoticeAddress({ session }: { session: Session }) {
  const current = session.user.email ?? "";
  const [email, setEmail] = useState(current);
  const [state, setState] = useState<{ kind: "idle" | "busy" | "ok" | "error"; message: string }>({ kind: "idle", message: "" });
  useEffect(() => { setEmail(current); }, [current]);
  async function save(next: string | null) {
    setState({ kind: "busy", message: "" });
    try {
      const updated = await api.setEmail({ email: next }, session.token);
      updateSessionUser(updated);
      setState({ kind: "ok", message: updated.email ? `Notices about your runs go to ${updated.email}.` : "Address removed. No notices are sent to you." });
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 401) { clearSession(); return; }
      setState({ kind: "error", message: cause instanceof ApiError ? cause.message : "The request did not reach the server. Try again." });
    }
  }
  return <section className="account-panel" aria-labelledby="account-notices">
    <h2 id="account-notices">Notices by mail</h2>
    <p className="quota-meter__note">When the server sends mail, it writes to this address when one of your runs is stopped by a check, completes, needs a key or was interrupted by a restart. A run never resumes by itself, so a stop waits for you. The address is used for nothing else and gets no confirmation message.</p>
    <form className="field-stack auth-form" onSubmit={(event: FormEvent) => { event.preventDefault(); void save(email.trim() || null); }}>
      <label>Email address for notices<input type="email" autoComplete="email" placeholder="you@example.org" value={email} onChange={(event) => setEmail(event.target.value)} /></label>
      {state.message ? <p className={state.kind === "error" ? "prereg-error" : "privacy-note"} role="status">{state.message}</p> : null}
      <div className="auth-form__actions">
        <button className="button button--secondary" type="submit" disabled={state.kind === "busy" || email.trim() === current}>Save address</button>
        {current ? <button className="button button--secondary" type="button" disabled={state.kind === "busy"} onClick={() => void save(null)}>Remove address</button> : null}
      </div>
    </form>
  </section>;
}

export function SavedJudgeKey({ session, initial }: { session: Session; initial: SavedKeysResponse }) {
  const [saved, setSaved] = useState(initial);
  const [replacing, setReplacing] = useState(false);
  const [key, setKey] = useState("");
  const [state, setState] = useState<{ kind: "idle" | "busy" | "ok" | "error"; message: string }>({ kind: "idle", message: "" });
  const current = saved.keys.find((one) => one.provider === "anthropic");
  async function act(request: () => Promise<SavedKeysResponse>, done: string) {
    setState({ kind: "busy", message: "" });
    try {
      setSaved(await request());
      setKey(""); setReplacing(false);
      setState({ kind: "ok", message: done });
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 401) { clearSession(); return; }
      setState({ kind: "error", message: cause instanceof ApiError ? cause.message : "The request did not reach the server. Try again." });
    }
  }
  return <section className="account-panel" aria-labelledby="account-saved-key">
    <h2 id="account-saved-key">Saved judge key</h2>
    <p className="quota-meter__note">A saved key judges your runs without being typed at each launch. It is kept encrypted on this server and is opened only for a run you launch with it.</p>
    {current
      ? <dl className="launch-ledger"><div><dt>Provider</dt><dd>Anthropic</dd></div><div><dt>Fingerprint</dt><dd>{current.fingerprint} (…{current.last4})</dd></div><div><dt>Saved</dt><dd>{new Date(current.saved_at).toLocaleString()}</dd></div></dl>
      : <p className="usage-empty">No key is saved. Tick "Save this key for future runs" when you launch, or save one here.</p>}
    {replacing || !current
      ? <form className="field-stack auth-form" onSubmit={(event: FormEvent) => { event.preventDefault(); void act(() => api.saveKey({ api_key: key.trim() }, session.token), "Key saved."); }}>
        <label>Anthropic judge key<input type="password" autoComplete="off" placeholder="sk-ant-…" value={key} onChange={(event) => setKey(event.target.value)} /></label>
        <div className="auth-form__actions"><button className="button button--secondary" type="submit" disabled={state.kind === "busy" || key.trim().length < 8}>Save key</button>{replacing ? <button className="button button--secondary" type="button" onClick={() => { setReplacing(false); setKey(""); }}>Cancel</button> : null}</div>
      </form>
      : <div className="auth-form__actions">
        <button className="button button--secondary" type="button" disabled={state.kind === "busy"} onClick={() => setReplacing(true)}>Replace</button>
        <button className="button button--secondary" type="button" disabled={state.kind === "busy"} onClick={() => void act(() => api.deleteSavedKey(session.token), "Key deleted.")}>Delete</button>
      </div>}
    {state.message ? <p className={state.kind === "error" ? "prereg-error" : "privacy-note"} role="status">{state.message}</p> : null}
  </section>;
}

function Usage({ usage }: { usage: UsageResponse }) {
  return <>
    <section className="account-panel" aria-labelledby="account-balance"><h2 id="account-balance">Balance</h2><Outstanding billing={usage.billing} /></section>
    <section className="account-panel" aria-labelledby="account-quota"><h2 id="account-quota">Token quota</h2><QuotaMeter quota={usage.quota} /></section>
    <section className="account-panel" aria-labelledby="account-usage">
      <h2 id="account-usage">Token usage</h2>
      <h3>By kind of call</h3>
      <UsageTotalsTable caption="Token usage by kind of call" keyLabel="Kind" buckets={usage.by_kind} empty="No runs have used tokens yet." labelFor={(key) => KIND_LABELS[key] ?? key} />
      <h3>Generations by randomness source</h3>
      <UsageTotalsTable caption="Generation tokens by randomness source" keyLabel="Source" buckets={usage.by_source} empty="No generations yet." labelFor={(key) => SOURCE_LABELS[key] ?? key} />
      <h3>By day (UTC)</h3>
      <UsageTotalsTable caption="Token usage by day" keyLabel="Day" buckets={usage.by_day} empty="No usage in the last 30 days." />
      <h3>By run</h3>
      <UsageTotalsTable caption="Token usage by run" keyLabel="Run" buckets={usage.by_run} empty="No runs yet." labelFor={(key) => <Link className="text-link" href={`/runs/${encodeURIComponent(key)}`}>{key}</Link>} />
    </section>
  </>;
}

/**
 * "Your runs": every run of the account, newest first, with where it stands. A run is controlled from its page by
 * the signed-in account that launched it, so a closed tab loses nothing.
 */
export function YourRuns({ runs, requests }: { runs: MyRunsResponse["runs"]; requests: ApprovalView[] }) {
  return <section className="usage-section" id="runs" aria-labelledby="your-runs-title">
    <h2 id="your-runs-title">Your runs</h2>
    {runs.length === 0 ? <p className="usage-empty">You have launched no runs yet.</p> : <table className="data-table">
      <caption className="sr-only">Your runs, newest first</caption>
      <thead><tr><th scope="col">Study</th><th scope="col">Kind</th><th scope="col">State</th><th scope="col">Launched</th><th scope="col">Run</th></tr></thead>
      <tbody>{runs.map((run) => <tr key={run.run_id}>
        <td><Link className="text-link" href={`/studies/${encodeURIComponent(run.study_id)}`}>{run.study_title ?? run.study_id}</Link></td>
        <td>{run.kind}</td>
        <td>{run.state}{run.withdrawn ? <span className="badge">withdrawn</span> : null}{run.open_stops > 0 ? <span className="badge">{run.open_stops === 1 ? "stopped by a check" : `${run.open_stops} stops`}</span> : null}</td>
        <td>{new Date(run.created_at).toLocaleString()}</td>
        <td><Link className="text-link" href={`/runs/${encodeURIComponent(run.run_id)}`}><code>{run.run_id}</code></Link></td>
      </tr>)}</tbody>
    </table>}
    <YourRequests requests={requests} />
  </section>;
}

export function Account() {
  const session = useSession();
  const [, navigate] = useLocation();
  const [usage, setUsage] = useState<UsageResponse | null>(null);
  const [storage, setStorage] = useState<StorageResponse | null>(null);
  const [runs, setRuns] = useState<MyRunsResponse | null>(null);
  const [requests, setRequests] = useState<ApprovalView[]>([]);
  const [savedKeys, setSavedKeys] = useState<SavedKeysResponse | null>(null);
  const [error, setError] = useState("");
  const token = session?.token;

  useEffect(() => {
    setUsage(null); setStorage(null); setRuns(null); setRequests([]); setSavedKeys(null); setError("");
    if (!token) return;
    let live = true;
    api.myRuns(token).then((value) => { if (live) setRuns(value); }).catch(() => undefined);
    api.approvals(token).then((value) => { if (live) setRequests(value.approvals); }).catch(() => undefined);
    // The storage read-out is secondary: if it fails the rest of the page still shows.
    api.storage(token).then((value) => { if (live) setStorage(value); }).catch(() => undefined);
    api.savedKeys(token).then((value) => { if (live) setSavedKeys(value); }).catch(() => undefined);
    api.usage(token).then((value) => { if (live) setUsage(value); }).catch((cause: unknown) => {
      if (!live) return;
      if (cause instanceof ApiError && cause.status === 401) { clearSession(); return; }
      setError(cause instanceof Error ? cause.message : "Usage could not be loaded.");
    });
    return () => { live = false; };
  }, [token]);

  if (!session) return <section className="auth-page"><div className="page-heading"><p className="eyebrow">Account</p><h1>You are signed out</h1></div><p className="step-intro">Sign in to see your linked key and the tokens your runs have used.</p><div className="auth-form__actions"><Link className="button button--primary" href="/login?next=/account">Sign in</Link><Link className="text-link" href="/signup?next=/account">Create an account</Link></div></section>;

  async function signOut(current: Session) {
    try { await api.logout(current.token); } catch { /* The local session is cleared either way. */ }
    clearSession();
    navigate("/");
  }

  return <div className="account-page">
    <header className="configure-header"><div><div className="page-heading"><p className="eyebrow">Account</p><h1>{session.user.username}</h1></div></div><div className="auth-form__actions">{session.user.is_admin ? <Link className="button button--secondary" href="/admin">All accounts</Link> : null}<button className="button button--secondary" type="button" onClick={() => void signOut(session)}>Sign out</button></div></header>
    {error ? <p className="prereg-error" role="alert">{error}</p> : null}
    {runs ? <YourRuns runs={runs.runs} requests={requests} /> : null}
    {usage ? <Usage usage={usage} /> : error ? null : <p className="usage-empty" role="status">Loading usage…</p>}
    {storage ? <StoragePanel storage={storage} /> : null}
    <NoticeAddress session={session} />
    {/* Off, and not shown, on a server without the key file. */}
    {savedKeys?.enabled ? <SavedJudgeKey session={session} initial={savedKeys} /> : null}
    <LinkedKey session={session} />
    <Password session={session} />
  </div>;
}
