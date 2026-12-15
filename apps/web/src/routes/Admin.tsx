import type { AdminUsersResponse, AdminUserUpdate, AdminUserView } from "@qr-evals/contracts";
import { useCallback, useEffect, useState, type FormEvent } from "react";
import { Link } from "wouter";
import { formatBytes, formatTokens, formatUsd } from "../components/UsageTotalsTable";
import { AdminRequests } from "../components/approvals/AdminRequests";
import { api, ApiError } from "../lib/api";
import { clearSession, useSession } from "../lib/session";

/** An account has a token limit only when an admin set one; otherwise none. */
export function quotaLabel(row: AdminUserView): string {
  return row.quota.limit === null ? "No limit" : formatTokens(row.quota.limit);
}

function QuotaEditor({ row, onSave }: { row: AdminUserView; onSave: (update: AdminUserUpdate) => Promise<void> }) {
  const [value, setValue] = useState(row.token_quota === null ? "" : String(row.token_quota));
  const [busy, setBusy] = useState(false);
  const [invalid, setInvalid] = useState(false);
  async function submit(event: FormEvent) {
    event.preventDefault();
    const trimmed = value.trim();
    if (trimmed !== "" && !/^[1-9]\d*$/.test(trimmed)) { setInvalid(true); return; }
    setInvalid(false);
    setBusy(true);
    try { await onSave({ token_quota: trimmed === "" ? null : Number(trimmed) }); } finally { setBusy(false); }
  }
  return <form className="quota-editor" onSubmit={(event) => void submit(event)}>
    <label><span className="sr-only">Token quota for {row.user.username}. Empty for no limit.</span><input inputMode="numeric" placeholder="no limit" aria-invalid={invalid} value={value} onChange={(event) => { setValue(event.target.value); setInvalid(false); }} /></label>
    <button className="button button--secondary" type="submit" disabled={busy} aria-label={`Set quota for ${row.user.username}`}>Set</button>
    {invalid ? <span className="quota-editor__error" role="alert">A whole number of at least 1, or empty for no limit</span> : null}
  </form>;
}

export function Admin() {
  const session = useSession();
  const [data, setData] = useState<AdminUsersResponse | null>(null);
  const [error, setError] = useState("");
  const token = session?.token;
  const isAdmin = session?.user.is_admin ?? false;

  const load = useCallback(async () => {
    if (!token) return;
    try { setData(await api.adminUsers(token)); setError(""); } catch (cause) {
      if (cause instanceof ApiError && cause.status === 401) { clearSession(); return; }
      setError(cause instanceof Error ? cause.message : "Accounts could not be loaded.");
    }
  }, [token]);
  useEffect(() => { if (isAdmin) void load(); }, [isAdmin, load]);

  if (!session) return <section className="auth-page"><div className="page-heading"><p className="eyebrow">Admin</p><h1>You are signed out</h1></div><div className="auth-form__actions"><Link className="button button--primary" href="/login?next=/admin">Sign in</Link></div></section>;
  if (!isAdmin) return <section className="auth-page"><div className="page-heading"><p className="eyebrow">Admin</p><h1>Admins only</h1></div><p className="step-intro">This page lists every account. Your account is not an admin.</p><Link className="text-link" href="/account">Back to your account</Link></section>;

  async function update(userId: string, body: AdminUserUpdate) {
    if (!token) return;
    try { await api.adminUpdateUser(userId, body, token); await load(); } catch (cause) {
      if (cause instanceof ApiError && cause.status === 401) { clearSession(); return; }
      setError(cause instanceof Error ? cause.message : "The change was not saved.");
    }
  }

  async function markPaid(row: AdminUserView) {
    if (!token) return;
    const owed = formatUsd(row.outstanding_microusd);
    if (!window.confirm(`Record that ${row.user.username} has paid ${owed}? Their usage history stays; only the balance returns to zero.`)) return;
    try { await api.adminSettle(row.user.user_id, {}, token); await load(); } catch (cause) {
      if (cause instanceof ApiError && cause.status === 401) { clearSession(); return; }
      setError(cause instanceof Error ? cause.message : "The payment was not recorded.");
    }
  }

  async function resetPassword(row: AdminUserView) {
    if (!token) return;
    const password = window.prompt(`A new password for ${row.user.username}. Every session of the account ends; tell them the password another way, and they change it on their account page.`);
    if (!password) return;
    try { await api.adminResetPassword(row.user.user_id, { password }, token); await load(); } catch (cause) {
      if (cause instanceof ApiError && cause.status === 401) { clearSession(); return; }
      setError(cause instanceof Error ? cause.message : "The password was not reset.");
    }
  }

  return <div className="account-page">
    <header className="configure-header"><div><div className="page-heading"><p className="eyebrow">Admin</p><h1>All accounts</h1></div></div><Link className="button button--secondary" href="/account">Your account</Link></header>
    {error ? <p className="prereg-error" role="alert">{error}</p> : null}
    {token ? <AdminRequests token={token} onUnauthorized={clearSession} /> : null}
    {data === null ? (error ? null : <p className="usage-empty" role="status">Loading accounts…</p>) : <>
      <p className="step-intro">An account has no token limit unless you set one here. Enter a number of tokens to set a limit; leave it empty for no limit.</p>
      <p className="step-intro">Prices per million tokens: QRNG ${data.prices.qrng_input} in and ${data.prices.qrng_output} out, PRNG ${data.prices.prng_input} in and ${data.prices.prng_output} out. Disk: {formatBytes(data.disk_free_bytes)} free of {formatBytes(data.disk_total_bytes)}.</p>
      <div className="table-frame usage-table"><table>
        <caption className="sr-only">Every account with its token usage, balance, storage and quota</caption>
        <thead><tr><th scope="col">Account</th><th scope="col">Key</th><th scope="col" className="num">QRNG in</th><th scope="col" className="num">QRNG out</th><th scope="col" className="num">PRNG in</th><th scope="col" className="num">PRNG out</th><th scope="col" className="num">Outstanding</th><th scope="col" className="num">Storage</th><th scope="col">Quota</th><th scope="col">Set quota</th><th scope="col">Access</th></tr></thead>
        <tbody>{data.users.map((row) => {
          const self = row.user.user_id === session.user.user_id;
          return <tr key={row.user.user_id} className={row.disabled ? "is-disabled" : undefined}>
            <th scope="row">{row.user.username}{row.user.is_admin ? <span className="badge">admin</span> : null}{row.disabled ? <span className="badge">disabled</span> : null}</th>
            <td>{row.user.key_name ?? row.user.key_fingerprint}</td>
            <td className="num">{formatTokens(row.totals.qrng_input)}</td>
            <td className="num">{formatTokens(row.totals.qrng_output)}</td>
            <td className="num">{formatTokens(row.totals.prng_input)}</td>
            <td className="num">{formatTokens(row.totals.prng_output)}</td>
            <td className="num"><span className="outstanding-cell">{formatUsd(row.outstanding_microusd)}{row.outstanding_microusd > 0 ? <button className="button button--secondary" type="button" aria-label={`Mark ${row.user.username} as paid`} onClick={() => void markPaid(row)}>Mark paid</button> : null}</span></td>
            <td className="num">{formatBytes(row.storage_bytes)}</td>
            <td>{quotaLabel(row)}{row.quota.exhausted ? <span className="badge">used up</span> : null}</td>
            <td><QuotaEditor key={`${row.user.user_id}:${row.token_quota ?? "none"}`} row={row} onSave={(body) => update(row.user.user_id, body)} /></td>
            <td><button className="button button--secondary" type="button" disabled={self} title={self ? "You cannot disable your own account" : undefined} aria-label={`${row.disabled ? "Enable" : "Disable"} ${row.user.username}`} onClick={() => void update(row.user.user_id, { disabled: !row.disabled })}>{row.disabled ? "Enable" : "Disable"}</button><button className="button button--secondary" type="button" aria-label={`Reset the password of ${row.user.username}`} onClick={() => void resetPassword(row)}>Reset password</button></td>
          </tr>;
        })}</tbody>
      </table></div>
    </>}
  </div>;
}
