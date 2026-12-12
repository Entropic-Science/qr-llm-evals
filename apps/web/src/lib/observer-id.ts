const TOKEN_KEY = "qr-evals.observer-token.v1";
const NAME_KEY = "qr-evals.observer-name.v1";
/** The token of a visit in a browser that keeps nothing. */
let visitToken = "";

/** This browser's storage, or null where reading `window.localStorage` itself throws (all site data blocked). */
function browserStorage(): Storage | null {
  try { return window.localStorage; } catch { return null; }
}

/**
 * What this browser remembers of the observer: the token the server issued at their first join, and the name
 * they gave. There is no token before the first join. The observer's ID is derived from the token by the server
 * and is never chosen here, so nobody who reads an ID can act as that observer.
 */
export function getObserverIdentity(storage: Storage | null = browserStorage()): { observerToken: string | undefined; displayName: string } {
  let observerToken = "";
  let displayName = "";
  try { observerToken = storage?.getItem(TOKEN_KEY) ?? ""; displayName = storage?.getItem(NAME_KEY) ?? ""; } catch { /* Private browsing may block storage. */ }
  return { observerToken: observerToken || visitToken || undefined, displayName };
}

/** Keeps the token the server issued, so that a reload or the next sitting joins as the same observer. */
export function saveObserverToken(token: string, storage: Storage | null = browserStorage()): void {
  let kept = false;
  try { if (storage) { storage.setItem(TOKEN_KEY, token); kept = true; } } catch { /* The token still works for this visit. */ }
  visitToken = kept ? "" : token;
}

export function saveObserverName(displayName: string, storage: Storage | null = browserStorage()): void {
  try { storage?.setItem(NAME_KEY, displayName.trim()); } catch { /* Storage is optional. */ }
}
