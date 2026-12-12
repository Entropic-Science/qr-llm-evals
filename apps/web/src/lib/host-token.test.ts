import { afterEach } from "vitest";
import { getHostToken, setHostToken } from "./host-token";

describe("host token storage", () => {
  const own = Object.getOwnPropertyDescriptor(window, "sessionStorage");
  afterEach(() => { try { window.sessionStorage.clear(); } catch { /* The test that blocks storage restores it below. */ } if (own) Object.defineProperty(window, "sessionStorage", own); else Reflect.deleteProperty(window, "sessionStorage"); });

  it("uses sessionStorage scoped to the run", () => {
    setHostToken("run_a", "secret-a");
    setHostToken("run_b", "secret-b");
    expect(getHostToken("run_a")).toBe("secret-a");
    expect(getHostToken("run_b")).toBe("secret-b");
    expect(getHostToken("run_c")).toBeUndefined();
    // An empty token is not one, and does not take the place of the token that is there.
    setHostToken("run_a", "");
    expect(getHostToken("run_a")).toBe("secret-a");
  });

  it("reads as no token, and never throws, where the browser refuses access to its storage altogether", () => {
    // With all site data blocked, reading `window.sessionStorage` is itself what throws. The run page then
    // opens as a viewer; it must not fail to draw.
    Object.defineProperty(window, "sessionStorage", { configurable: true, get: () => { throw new DOMException("The operation is insecure.", "SecurityError"); } });
    expect(() => setHostToken("run_a", "secret-a")).not.toThrow();
    expect(getHostToken("run_a")).toBeUndefined();
  });
});
