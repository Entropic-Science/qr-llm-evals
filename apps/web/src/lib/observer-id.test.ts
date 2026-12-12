import { afterEach } from "vitest";
import { getObserverIdentity, saveObserverName, saveObserverToken } from "./observer-id";

function memoryStorage(): Storage {
  const values = new Map<string, string>();
  return { get length() { return values.size; }, clear: () => values.clear(), getItem: (key) => values.get(key) ?? null, key: (index) => [...values.keys()][index] ?? null, removeItem: (key) => { values.delete(key); }, setItem: (key, value) => { values.set(key, value); } };
}

const TOKEN = `obst_${"a".repeat(43)}`;

describe("observer identity", () => {
  const own = Object.getOwnPropertyDescriptor(window, "localStorage");
  afterEach(() => { if (own) Object.defineProperty(window, "localStorage", own); else Reflect.deleteProperty(window, "localStorage"); });

  it("has no token before the first join, and never makes an ID of its own", () => {
    const storage = memoryStorage();
    expect(getObserverIdentity(storage)).toEqual({ observerToken: undefined, displayName: "" });
    expect(storage.length).toBe(0);
  });

  it("remembers the token the server issued, with the name the observer gave", () => {
    const storage = memoryStorage();
    saveObserverToken(TOKEN, storage);
    saveObserverName("  Ada  ", storage);
    expect(getObserverIdentity(storage)).toEqual({ observerToken: TOKEN, displayName: "Ada" });
  });

  it("keeps the token for the visit where the browser refuses access to its storage altogether", () => {
    // With all site data blocked, reading `window.localStorage` is itself what throws: the pages that hold an
    // identity (joining a session, the live view) must work all the same.
    Object.defineProperty(window, "localStorage", { configurable: true, get: () => { throw new DOMException("The operation is insecure.", "SecurityError"); } });
    expect(() => saveObserverToken(TOKEN)).not.toThrow();
    expect(getObserverIdentity().observerToken).toBe(TOKEN);
    expect(() => saveObserverName("Ada")).not.toThrow();
  });

  it("keeps the token for the visit where storage can be reached and refuses every read and write", () => {
    const refusing = { ...memoryStorage(), getItem: () => { throw new DOMException("Denied.", "SecurityError"); }, setItem: () => { throw new DOMException("Full.", "QuotaExceededError"); } };
    saveObserverToken(TOKEN, refusing);
    expect(getObserverIdentity(refusing).observerToken).toBe(TOKEN);
    expect(() => saveObserverName("Ada", refusing)).not.toThrow();
    // A token a browser could keep replaces the one held for the visit.
    const keeping = memoryStorage();
    saveObserverToken(`obst_${"b".repeat(43)}`, keeping);
    expect(getObserverIdentity(memoryStorage()).observerToken).toBeUndefined();
  });
});
