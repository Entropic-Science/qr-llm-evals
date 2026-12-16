import { useEffect, useState } from "react";
import { Link } from "wouter";
import { api, ApiError } from "../../lib/api";
import { DEFAULT_JUDGE, needsStudyJudge } from "../../lib/judge";
import { clearSession, useSession } from "../../lib/session";
import { useLaunch } from "./Launch";
import { useStudy } from "./StudyContext";

type Check = { kind: "idle" | "busy" | "ok" | "error"; message: string };

/**
 * The account a launch runs under and the provider keys it needs.
 *
 * The keys are typed here and nowhere else. They stay in this page's memory, are sent once at launch, and are
 * not part of the study: not in the saved draft, not in a share link, not in a study file.
 */
export function KeysPanel() {
  const { config, cards } = useStudy();
  const { keys, setKeys, saved, setSaved } = useLaunch();
  const session = useSession();
  const token = session?.token;
  // Whether the server saves keys and which one this account saved. Nothing is shown of it where it saves none.
  useEffect(() => {
    if (!token) { setSaved({ enabled: false, key: null }); return; }
    let live = true;
    api.savedKeys(token).then((value) => {
      if (!live) return;
      const key = value.keys.find((one) => one.provider === "anthropic");
      setSaved({ enabled: value.enabled, key: key ? { last4: key.last4, fingerprint: key.fingerprint } : null });
    }).catch(() => undefined);
    return () => { live = false; };
  }, [token, setSaved]);
  const [check, setCheck] = useState<Check>({ kind: "idle", message: "" });
  const judged = needsStudyJudge(config, cards);
  const judge = { ...DEFAULT_JUDGE, ...config.judge };

  async function testJudge() {
    if (!session) { setCheck({ kind: "error", message: "Sign in first; the test runs through your account." }); return; }
    setCheck({ kind: "busy", message: "Asking the judge for a one-word answer…" });
    try {
      const result = await api.judgeCheck({ judge, api_key: keys.anthropic }, session.token);
      setCheck(result.ok
        ? { kind: "ok", message: `${result.model ?? judge.model} answered. ${result.detail}` }
        : { kind: "error", message: `The judge call failed${result.status ? ` (${result.status})` : ""}: ${result.detail}` });
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 401) { clearSession(); return; }
      setCheck({ kind: "error", message: cause instanceof Error ? cause.message : "The test did not reach the server." });
    }
  }

  return <section className="keys-panel" aria-labelledby="keys-title">
    <h3 id="keys-title">Access keys</h3>
    <p className="field-note">Provider keys stay in this page's memory, are sent once at launch, and are never stored in this browser or written into the study. Only a judge key you choose to save is kept, encrypted, on your account.</p>
    <div className="field-stack">
      {session
        ? <p className="account-line">Launching as <strong>{session.user.username}</strong>, with the key {session.user.key_name ?? session.user.key_fingerprint}. <Link className="text-link" href="/account">Account</Link></p>
        : <p className="validation-note">Launching needs an account. <Link className="text-link" href="/login?next=/">Sign in</Link> or <Link className="text-link" href="/signup?next=/">create one</Link> before typing keys here: the study configuration is kept across sign-in, the keys typed here are not.</p>}
      <label>Anthropic judge key<input type="password" autoComplete="off" required={judged} value={keys.anthropic} onChange={(event) => { setKeys({ ...keys, anthropic: event.target.value }); setCheck({ kind: "idle", message: "" }); }} placeholder={saved.key ? `saved key (…${saved.key.last4})` : "sk-ant-…"} /></label>
      {saved.key && !keys.anthropic ? <p className="field-note">The launch uses the key saved on your account (…{saved.key.last4}). Type a key to use another one for this launch. <Link className="text-link" href="/account">Manage it</Link></p> : null}
      {saved.enabled && keys.anthropic ? <label className="toggle-line"><input type="checkbox" checked={keys.saveAnthropic} onChange={(event) => setKeys({ ...keys, saveAnthropic: event.target.checked })} /> Save this key for future runs{saved.key ? ` (replaces …${saved.key.last4})` : ""}</label> : null}
      <p className="field-note">{judged
        ? "Required. This study has evals scored by the judge. The judge runs on your own Anthropic key and Anthropic bills you for it; the run cannot launch without the key."
        : "Not needed: none of the selected evals uses the judge."}</p>
      <div className="auth-form__actions"><button className="button button--secondary" type="button" disabled={!keys.anthropic || check.kind === "busy"} onClick={() => void testJudge()}>Test the judge</button><span className="field-note">One short call to {judge.model || "the judge model"} with the judge settings of this study.</span></div>
      {check.message ? <p className={check.kind === "error" ? "prereg-error" : "privacy-note"} role={check.kind === "error" ? "alert" : "status"}>{check.message}</p> : null}
      <label>External provider key <span className="optional">optional</span><input type="password" autoComplete="off" value={keys.external} onChange={(event) => setKeys({ ...keys, external: event.target.value })} /></label>
    </div>
    <p className="privacy-note">Nothing typed here is included in the saved draft or the share link.</p>
  </section>;
}
