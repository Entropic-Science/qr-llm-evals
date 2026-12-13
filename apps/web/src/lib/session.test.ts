import { memoryStorage } from "../components/study/study-test-kit";
import { authResponse } from "./session-fixture";
import { clearSession, getSession, nextPath, SESSION_STORAGE_KEY, setSession, updateSessionUser } from "./session";

/** A session as the store writes it, with the given expiry. */
function stored(expiresAt: string): string {
  const auth = authResponse();
  return JSON.stringify({ token: auth.session_token, expiresAt, user: auth.user });
}

beforeEach(() => { Object.defineProperty(window, "localStorage", { configurable: true, value: memoryStorage() }); clearSession(); });

describe("session store", () => {
  it("round-trips a session and clears it", () => {
    expect(getSession()).toBeNull();
    const session = setSession(authResponse());
    expect(getSession()).toEqual(session);
    expect(getSession()?.user.username).toBe("alice");
    clearSession();
    expect(getSession()).toBeNull();
    expect(window.localStorage.getItem(SESSION_STORAGE_KEY)).toBeNull();
  });

  it.each([
    ["expired", stored(new Date(Date.now() - 1000).toISOString())],
    ["not JSON", "{not json"],
    ["of the wrong shape", JSON.stringify({ token: 5 })],
    ["with an unreadable expiry", stored("not a date")],
  ])("treats a session %s as signed out and removes it from storage", (_name, raw) => {
    // Written straight to storage: setSession would already drop an expired session itself.
    window.localStorage.setItem(SESSION_STORAGE_KEY, raw);
    expect(window.localStorage.getItem(SESSION_STORAGE_KEY)).not.toBeNull();
    expect(getSession()).toBeNull();
    expect(window.localStorage.getItem(SESSION_STORAGE_KEY)).toBeNull();
  });

  it("stays signed in for the page when localStorage refuses writes", () => {
    const blocked = memoryStorage();
    blocked.setItem = () => { throw new DOMException("blocked", "SecurityError"); };
    Object.defineProperty(window, "localStorage", { configurable: true, value: blocked });
    const session = setSession(authResponse());
    expect(getSession()).toEqual(session);
    clearSession();
    expect(getSession()).toBeNull();
  });

  it("only follows a same-site next path", () => {
    expect(nextPath("?next=/admin")).toBe("/admin");
    expect(nextPath("?next=/")).toBe("/");
    expect(nextPath("")).toBe("/account");
    for (const bad of ["https://evil.example", "//evil.example", "/\\evil.example", "javascript:alert(1)", "admin"]) {
      expect(nextPath(`?next=${encodeURIComponent(bad)}`)).toBe("/account");
    }
  });

  it("updates the stored user without touching the token", () => {
    const before = setSession(authResponse());
    updateSessionUser({ ...before.user, key_name: "new-key" });
    expect(getSession()?.user.key_name).toBe("new-key");
    expect(getSession()?.token).toBe(before.token);
  });

  it("stores nothing but the session token and the public account fields", () => {
    setSession(authResponse());
    const stored = JSON.parse(window.localStorage.getItem(SESSION_STORAGE_KEY) ?? "{}") as Record<string, unknown>;
    expect(Object.keys(stored).sort()).toEqual(["expiresAt", "token", "user"]);
    expect(Object.keys(stored.user as object).sort()).toEqual(["created_at", "is_admin", "key_fingerprint", "key_linked_at", "key_name", "user_id", "username"]);
  });
});
