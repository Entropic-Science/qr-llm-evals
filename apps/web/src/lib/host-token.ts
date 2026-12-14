const PREFIX = "qr-evals.host-token.v1.";

function storage(): Storage | undefined {
  try {
    return typeof window === "undefined" ? undefined : window.sessionStorage;
  } catch {
    return undefined;
  }
}

export function getHostToken(runId: string): string | undefined {
  try {
    return storage()?.getItem(`${PREFIX}${runId}`) ?? undefined;
  } catch {
    return undefined;
  }
}

export function setHostToken(runId: string, token: string): void {
  if (!token) return;
  try {
    storage()?.setItem(`${PREFIX}${runId}`, token);
  } catch {
    // Storage can be disabled; the run remains available in viewer mode.
  }
}

/**
 * The proofs a browser can show for an action on a run: the signed-in session, and the host token if this tab
 * launched the run. The server accepts either (the session only of the run's owner or of an admin), and says in
 * `can_control` of the run record whether what was shown lets this visitor act. No page decides it itself.
 */
export interface RunAuth { bearer?: string; hostToken?: string }

export function runAuth(runId: string, sessionToken: string | undefined): RunAuth {
  const auth: RunAuth = {};
  if (sessionToken) auth.bearer = sessionToken;
  const hostToken = getHostToken(runId);
  if (hostToken) auth.hostToken = hostToken;
  return auth;
}
