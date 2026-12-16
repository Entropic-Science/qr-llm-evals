import { describe, expect, it } from "vitest";
import { apiBase } from "./api";

describe("apiBase", () => {
  it("sends a dev build to its own origin, which Vite proxies to the local backend", () => {
    expect(apiBase({ DEV: true })).toBe("");
  });
  it("sends a production build to the public API", () => {
    expect(apiBase({ DEV: false })).toBe("https://evals-api.entropic.science");
  });
  it("takes VITE_API_BASE over both, without its trailing slash", () => {
    expect(apiBase({ DEV: true, VITE_API_BASE: "http://127.0.0.1:8831/" })).toBe("http://127.0.0.1:8831");
  });
});
