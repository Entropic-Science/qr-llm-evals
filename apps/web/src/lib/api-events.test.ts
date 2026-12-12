import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SUMMARIES } from "../components/run/checks-fixture";
import { api, ApiError, openEvents, RECONNECT_MAX_MS, RECONNECT_MIN_MS, RUN_EVENT_TYPES, TERMINAL_RUN_STATES, type RunEvent } from "./api";

afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

describe("the run event vocabulary", () => {
  it("listens for a stop by a check", () => {
    expect(RUN_EVENT_TYPES).toContain("check.stopped");
  });

  it("listens for every event the backend can send", () => {
    // The browser only hears the names it subscribes to; one the backend adds and this list lacks is lost.
    const source = readFileSync(resolve(process.cwd(), "../../backend/src/qr_llm_evals/runner/events.py"), "utf-8");
    const block = /EVENT_TYPES: Final\[frozenset\[str\]\] = frozenset\(\s*\{([^}]*)\}/.exec(source)?.[1] ?? "";
    const backend = [...block.matchAll(/"([^"]+)"/g)].map((match) => match[1]!);
    expect(backend).toContain("run.state");
    expect(backend.filter((type) => !(RUN_EVENT_TYPES as readonly string[]).includes(type))).toEqual([]);
  });

  it("ends a stream on the states the backend ends it on", () => {
    const source = readFileSync(resolve(process.cwd(), "../../backend/src/qr_llm_evals/api/registry.py"), "utf-8");
    const block = /TERMINAL_STATES: frozenset\[str\] = frozenset\(\{([^}]*)\}\)/.exec(source)?.[1] ?? "";
    const backend = [...block.matchAll(/"([^"]+)"/g)].map((match) => match[1]!);
    expect(backend.length).toBeGreaterThan(0);
    expect([...TERMINAL_RUN_STATES].sort()).toEqual(backend.sort());
  });
});

/** Stands in for the browser's EventSource: the test opens it, sends on it and breaks it. */
class FakeEventSource {
  static instances: FakeEventSource[] = [];
  readyState = 0;
  closed = false;
  private listeners = new Map<string, ((event: unknown) => void)[]>();
  constructor(readonly url: string | URL) { FakeEventSource.instances.push(this); }
  addEventListener(type: string, listener: (event: unknown) => void) { this.listeners.set(type, [...(this.listeners.get(type) ?? []), listener]); }
  close() { this.closed = true; this.readyState = 2; }
  private fire(type: string, event: unknown) { for (const listener of this.listeners.get(type) ?? []) listener(event); }
  open() { this.readyState = 1; this.fire("open", {}); }
  send(type: string, data: unknown) { this.fire(type, { data: JSON.stringify(data), lastEventId: "7" }); }
  /** A lost connection: the browser connects again by itself, unless the server refused (`gaveUp`). */
  fail(gaveUp = false) { this.readyState = gaveUp ? 2 : 0; this.fire("error", {}); }
}

describe("openEvents", () => {
  const latest = () => FakeEventSource.instances.at(-1)!;
  function open() {
    const seen: RunEvent[] = [];
    const calls = { open: [] as boolean[], error: 0, end: 0, resync: 0 };
    const close = openEvents("run 1", {
      onEvent: (event) => seen.push(event), onResync: () => { calls.resync += 1; },
      onOpen: (again) => calls.open.push(again), onError: () => { calls.error += 1; }, onEnd: () => { calls.end += 1; },
    });
    return { seen, calls, close };
  }
  beforeEach(() => { FakeEventSource.instances = []; vi.stubGlobal("EventSource", FakeEventSource); vi.useFakeTimers(); });
  afterEach(() => { vi.useRealTimers(); });

  it("asks for the stream of the run with nothing in the address but the run", () => {
    open();
    const url = String(latest().url);
    expect(url).toMatch(/\/api\/runs\/run%201\/events$/);
    expect(url).not.toContain("?");
    expect(url).not.toContain("token");
  });

  it("passes events on, with their id, and a resync apart", () => {
    const { seen, calls } = open();
    latest().open();
    latest().send("run.progress", { done: 1 });
    latest().send("resync", { dropped: 3 });
    expect(seen).toEqual([{ type: "run.progress", data: { done: 1 }, id: "7" }]);
    expect(calls).toMatchObject({ open: [false], resync: 1, end: 0 });
  });

  it.each(["complete", "aborted"])("closes for good when the run is %s", (state) => {
    const { seen, calls } = open();
    latest().open();
    latest().send("run.state", { state });
    expect(seen).toHaveLength(1);
    expect(latest().closed).toBe(true);
    expect(calls.end).toBe(1);
    // The server ends the stream next. Nothing is reported and nothing connects again.
    latest().fail(true);
    vi.advanceTimersByTime(10 * RECONNECT_MAX_MS);
    expect(calls.error).toBe(0);
    expect(FakeEventSource.instances).toHaveLength(1);
  });

  it("stays open through the states a run can leave", () => {
    const { calls } = open();
    latest().open();
    for (const state of ["created", "ready", "running", "paused", "needs_keys", "analysing"]) latest().send("run.state", { state });
    expect(latest().closed).toBe(false);
    expect(calls.end).toBe(0);
  });

  it("reports a lost connection once per loss and says when the stream is back", () => {
    const { seen, calls } = open();
    latest().open();
    latest().fail();
    // The browser connects again on the same object; a lost connection is not an event of the runner.
    expect(seen).toEqual([]);
    expect(calls.error).toBe(1);
    expect(FakeEventSource.instances).toHaveLength(1);
    latest().open();
    expect(calls.open).toEqual([false, true]);
    latest().open();
    expect(calls.open).toEqual([false, true, false]);
  });

  it("still passes on the runner's own error event", () => {
    const { seen, calls } = open();
    latest().open();
    latest().send("error", { message: "engine refused the request" });
    expect(seen).toEqual([{ type: "error", data: { message: "engine refused the request" }, id: "7" }]);
    expect(calls.error).toBe(0);
  });

  it("connects again itself, waiting longer each time, when the browser has given up", () => {
    const { calls } = open();
    latest().fail(true);
    expect(FakeEventSource.instances).toHaveLength(1);
    vi.advanceTimersByTime(RECONNECT_MIN_MS - 1);
    expect(FakeEventSource.instances).toHaveLength(1);
    vi.advanceTimersByTime(1);
    expect(FakeEventSource.instances).toHaveLength(2);
    latest().fail(true);
    vi.advanceTimersByTime(RECONNECT_MIN_MS);
    expect(FakeEventSource.instances).toHaveLength(2);
    vi.advanceTimersByTime(RECONNECT_MIN_MS);
    expect(FakeEventSource.instances).toHaveLength(3);
    // The wait never grows past the longest.
    for (let attempt = 0; attempt < 8; attempt += 1) { latest().fail(true); vi.advanceTimersByTime(RECONNECT_MAX_MS); }
    expect(FakeEventSource.instances).toHaveLength(11);
    // Once connected, the next loss starts from the shortest wait again.
    latest().open();
    expect(calls.open).toEqual([true]);
    latest().fail(true);
    vi.advanceTimersByTime(RECONNECT_MIN_MS);
    expect(FakeEventSource.instances).toHaveLength(12);
  });

  it("makes no further attempt once it is closed", () => {
    const { seen, close } = open();
    latest().fail(true);
    close();
    vi.advanceTimersByTime(10 * RECONNECT_MAX_MS);
    expect(FakeEventSource.instances).toHaveLength(1);
    expect(latest().closed).toBe(true);
    latest().send("run.progress", { done: 1 });
    expect(seen).toEqual([]);
  });
});

describe("api.health", () => {
  it("asks for the health of one run and gives the summary back", async () => {
    const fetcher = vi.fn(async (_input: RequestInfo | URL) => new Response(JSON.stringify(SUMMARIES.complete)));
    vi.stubGlobal("fetch", fetcher);
    await expect(api.health("run 1")).resolves.toEqual(SUMMARIES.complete);
    expect(String(fetcher.mock.calls[0]?.[0])).toMatch(/\/api\/runs\/run%201\/health$/);
  });

  it("refuses an answer that is not a health summary", async () => {
    const partial: Record<string, unknown> = { ...SUMMARIES.complete };
    delete partial.cautions;
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(partial))));
    const failure = await api.health("run-1").catch((error: unknown) => error);
    expect(failure).toBeInstanceOf(ApiError);
    expect((failure as ApiError).code).toBe("contract_mismatch");
    expect((failure as ApiError).message).toBe("The run service answered with a health summary this page cannot read.");
  });

  it("passes the service's own refusal on", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ error: { message: "run not found" } }), { status: 404 })));
    await expect(api.health("gone")).rejects.toMatchObject({ status: 404, message: "run not found" });
  });
});
