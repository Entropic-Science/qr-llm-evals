import type { RunView, SessionView } from "@qr-evals/contracts";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { halt, runView } from "../components/run/checks-fixture";
import { setHostToken } from "../lib/host-token";
import { Live } from "./Live";

const RUN_ID = "run-fixture";
const SESSION_KEY = `qr-evals.live-session.v1.${RUN_ID}`;
const OBSERVER_TOKEN = `obst_${"h".repeat(43)}`;
/** What the page keeps of a session: not the observer token, which has its own place in storage. */
const session: Omit<SessionView, "observer_token"> = {
  session: { session_id: "ses-1", run_id: RUN_ID, index: 0, display: "single", target_s: 600, host_observer_id: "obs-host", target: null },
  state: "running",
  join_code: "JOIN42",
  questionnaires_hash: "q".repeat(64),
  target_pool_hash: "t".repeat(64),
};

class FakeEventSource {
  static instances: FakeEventSource[] = [];
  private listeners = new Map<string, ((event: unknown) => void)[]>();
  constructor(readonly url: string | URL) { FakeEventSource.instances.push(this); }
  addEventListener(type: string, listener: (event: unknown) => void) { this.listeners.set(type, [...(this.listeners.get(type) ?? []), listener]); }
  close() { /* nothing to release */ }
  emit(type: string, data: unknown) { for (const listener of this.listeners.get(type) ?? []) listener({ data: JSON.stringify(data), lastEventId: "" }); }
}

/** The page keeps its session in local storage, which this test environment does not provide. */
function memoryStorage(): Storage {
  const items = new Map<string, string>();
  return { get length() { return items.size; }, clear: () => items.clear(), getItem: (key) => items.get(key) ?? null, key: (index) => [...items.keys()][index] ?? null, removeItem: (key) => { items.delete(key); }, setItem: (key, value) => { items.set(key, value); } };
}

let view: RunView;
let present: { observer_id: string; name: string }[];
/** The requests the page made to the presence route, with the headers that say who asked. */
function presenceCalls() {
  return vi.mocked(fetch).mock.calls.filter(([input]) => String(input).includes("/presence")).map(([, init]) => ({ headers: new Headers(init?.headers), body: JSON.parse(String(init?.body)) as unknown }));
}
function renderLive() {
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><Live params={{ runId: RUN_ID }} /></QueryClientProvider>);
}
const line = () => screen.queryByRole("alert");

beforeEach(() => {
  FakeEventSource.instances = [];
  view = runView({ state: "running" }, { live: true });
  present = [];
  setHostToken(RUN_ID, "host-token");
  vi.stubGlobal("localStorage", memoryStorage());
  localStorage.setItem(SESSION_KEY, JSON.stringify(session));
  vi.stubGlobal("EventSource", FakeEventSource);
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => String(input).includes("/presence") ? new Response(JSON.stringify({ session_id: "ses-1", present })) : new Response(JSON.stringify(view))));
});
afterEach(() => { cleanup(); window.sessionStorage.clear(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

describe("Live page: the event stream", () => {
  it("asks for the stream without the host token, which would be logged with the address", async () => {
    renderLive();
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const url = String(FakeEventSource.instances[0]!.url);
    expect(url).toMatch(new RegExp(`/api/runs/${RUN_ID}/events$`));
    expect(url).not.toContain("host-token");
    expect(url).not.toContain("?");
  });

  it("keeps the one stream open when the host answers the questionnaire, and marks the host's answer in the list", async () => {
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => new Response(JSON.stringify(String(input).includes("/presence") ? { session_id: "ses-1", present } : String(input).includes("/questionnaire") ? { phase: "pre", answers: {} } : view))));
    localStorage.setItem("qr-evals.observer-token.v1", OBSERVER_TOKEN);
    present = [{ observer_id: "obs-host", name: "Host" }, { observer_id: "obs-guest", name: "Guest" }];
    renderLive();
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    expect(await screen.findAllByText("pre missing")).toHaveLength(2);
    for (const name of ["influence_belief", "calmness", "focus"]) fireEvent.click(document.querySelector(`input[name="${name}"]`) as HTMLInputElement);
    fireEvent.click(screen.getByRole("button", { name: "Submit pre-session responses" }));
    await waitFor(() => expect(screen.queryByRole("button", { name: "Submit pre-session responses" })).not.toBeInTheDocument());
    expect(FakeEventSource.instances).toHaveLength(1);
    expect(screen.getAllByText("pre received")).toHaveLength(1);
    expect(screen.getAllByText("pre missing")).toHaveLength(1);
  });
});

describe("Live page: a stop by a check", () => {
  it("says nothing while no check has stopped the run", async () => {
    renderLive();
    expect(await screen.findByRole("heading", { name: "Live observatory" })).toBeInTheDocument();
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    expect(line()).not.toBeInTheDocument();
  });

  it("shows one line with the stop's sentence and the way to the run page when the event arrives", async () => {
    renderLive();
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const stop = halt("entropy_degraded/tainted");
    act(() => FakeEventSource.instances[0]!.emit("check.stopped", { run_id: RUN_ID, ...stop }));
    const notice = await screen.findByRole("alert");
    expect(within(notice).getByText("Stopped by a check")).toBeInTheDocument();
    expect(notice).toHaveTextContent(stop.sentence);
    expect(notice).toHaveTextContent("The run takes no new work: requests already under way finish, and the run then stays paused until it is resumed.");
    expect(within(notice).getByRole("link", { name: "Open the run record" })).toHaveAttribute("href", `/runs/${RUN_ID}`);
    // What Resume recovers is the run page's to say; the line does not repeat it.
    expect(notice).not.toHaveTextContent(stop.recovery);
    // A host resume is the only way back to running; the line goes when the run says it is running again.
    act(() => FakeEventSource.instances[0]!.emit("run.state", { run_id: RUN_ID, state: "running", at: "2026-11-22T13:00:00Z" }));
    await waitFor(() => expect(line()).not.toBeInTheDocument());
  });

  it("shows the line for a stop that is already in the run record when the page opens", async () => {
    const stop = halt("unfinished/generation");
    view = runView({ state: "paused", halts: [halt("generation_errors/arm", { resumed_at: "2026-11-22T12:20:00Z" }), stop] });
    renderLive();
    const notice = await screen.findByRole("alert");
    expect(notice).toHaveTextContent(stop.sentence);
    expect(notice).not.toHaveTextContent(halt("generation_errors/arm").sentence);
  });

  it("says paused, with the way to resume, only while the run is paused", async () => {
    view = runView({ state: "paused", halts: [halt("unfinished/generation")] });
    renderLive();
    const notice = await screen.findByRole("alert");
    expect(notice).toHaveTextContent("The run is paused and stays paused until it is resumed. Open the run record to read what Resume recovers and to resume or abort the run.");
  });

  it("promises no Resume once the run was aborted, at load and when the abort arrives as an event", async () => {
    const stop = halt("unfinished/generation");
    view = runView({ state: "aborted", halts: [stop] });
    renderLive();
    const loaded = await screen.findByRole("alert");
    expect(loaded).toHaveTextContent(`${stop.sentence} The run was aborted after this stop and before it was resumed. It cannot be resumed. What was stored is kept. Open the run record to read what the stop saw.`);
    expect(loaded).not.toHaveTextContent(/stays paused|to resume|Resume recovers/);
    cleanup();
    FakeEventSource.instances = [];
    view = runView({ state: "paused", halts: [stop] });
    renderLive();
    expect(await screen.findByRole("alert")).toHaveTextContent("stays paused until it is resumed");
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    act(() => FakeEventSource.instances[0]!.emit("run.state", { run_id: RUN_ID, state: "aborted", at: "2026-11-22T13:00:00Z" }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("It cannot be resumed."));
    expect(screen.getByRole("alert")).not.toHaveTextContent(/stays paused|to resume|Resume recovers/);
  });

  it.each(["complete", "analysing"])("says only what the record says for a run in the state %s with an open stop", async (state) => {
    view = runView({ state, halts: [halt("unfinished/generation")] } as Parameters<typeof runView>[0]);
    renderLive();
    const notice = await screen.findByRole("alert");
    expect(notice).toHaveTextContent(`The run is now in the state ${state}. Its record still lists this stop as not resumed.`);
    expect(notice).not.toHaveTextContent(/stays paused|to resume|Resume recovers/);
  });

  it("says the keys come first for a run that needs them again", async () => {
    view = runView({ state: "needs_keys", halts: [halt("unfinished/generation")] });
    renderLive();
    expect(await screen.findByRole("alert")).toHaveTextContent("The server restarted after this stop, so the run needs its provider keys again before it can be resumed. Open the run record to supply them and resume the run.");
  });

  it("shows no line for a run whose stops were all resumed, or for a payload that is not a halt", async () => {
    view = runView({ state: "running", halts: [halt("generation_errors/arm", { resumed_at: "2026-11-22T12:20:00Z" })] });
    renderLive();
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    await screen.findByRole("heading", { name: "Live observatory" });
    expect(line()).not.toBeInTheDocument();
    act(() => FakeEventSource.instances[0]!.emit("check.stopped", { run_id: RUN_ID, rule: "generation_errors" }));
    expect(line()).not.toBeInTheDocument();
  });
});

// Audit S-03: the event stream is open to anybody, so it says how many observers are present and not who. The
// host's page asks with the host's own observer token, and acts for another observer only to mark them as gone.
describe("Live page: who is present", () => {
  beforeEach(() => { localStorage.setItem("qr-evals.observer-token.v1", OBSERVER_TOKEN); });

  it("asks who is present when the stream says the number changed, and takes no name from the stream", async () => {
    renderLive();
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    await waitFor(() => expect(presenceCalls().length).toBeGreaterThan(0));
    expect(presenceCalls()[0]!.headers.get("X-Observer-Token")).toBe(OBSERVER_TOKEN);
    expect(presenceCalls()[0]!.headers.get("X-Observer-Id")).toBeNull();
    expect(screen.getByText("0 present")).toBeInTheDocument();

    const before = presenceCalls().length;
    present = [{ observer_id: "obs-host", name: "Host" }, { observer_id: "obs-ada", name: "Ada" }];
    act(() => FakeEventSource.instances[0]!.emit("observer.presence", { session_id: "ses-1", count: 2, present: [{ observer_id: "obs-eve", name: "Eve" }] }));
    expect(await screen.findByText("Ada")).toBeInTheDocument();
    expect(screen.getByText("2 present")).toBeInTheDocument();
    expect(screen.queryByText("Eve")).not.toBeInTheDocument();
    expect(presenceCalls().length).toBe(before + 1);
    // An event of another session changes nothing here.
    act(() => FakeEventSource.instances[0]!.emit("observer.presence", { session_id: "ses-other", count: 9 }));
    expect(presenceCalls().length).toBe(before + 1);
  });

  it("marks an observer as having left with the host token, never with that observer's token", async () => {
    present = [{ observer_id: "obs-host", name: "Host" }, { observer_id: "obs-ada", name: "Ada" }];
    renderLive();
    const row = (await screen.findByText("Ada")).closest("li")!;
    fireEvent.click(within(row).getByRole("button", { name: "Mark left" }));
    await waitFor(() => expect(presenceCalls().some((call) => call.headers.get("X-Observer-Id") === "obs-ada")).toBe(true));
    const marked = presenceCalls().find((call) => call.headers.get("X-Observer-Id") === "obs-ada")!;
    expect(marked.headers.get("X-Host-Token")).toBe("host-token");
    expect(marked.headers.get("X-Observer-Token")).toBeNull();
    expect(marked.body).toEqual({ left: true });
  });
});
