import type { HealthSummary, RunView } from "@qr-evals/contracts";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SUMMARIES, halt, runView } from "../components/run/checks-fixture";
import { RECONNECT_MAX_MS } from "../lib/api";
import { setHostToken } from "../lib/host-token";
import { clearSession, setSession } from "../lib/session";
import { eventSummary, Run } from "./Run";

const RUN_ID = "run-fixture";
/** The session token of the account that launched the fixture run. */
const OWNER_SESSION = "qrs_owner-session";

/** Stands in for the browser's EventSource: the test fires the events the server would send. */
class FakeEventSource {
  static instances: FakeEventSource[] = [];
  private listeners = new Map<string, ((event: unknown) => void)[]>();
  constructor(readonly url: string | URL) { FakeEventSource.instances.push(this); }
  addEventListener(type: string, listener: (event: unknown) => void) { this.listeners.set(type, [...(this.listeners.get(type) ?? []), listener]); }
  closed = false;
  readyState = 1;
  close() { this.closed = true; }
  /** The connection is there (again), or lost with the browser trying again by itself. */
  open() { for (const listener of this.listeners.get("open") ?? []) listener({}); }
  fail() { for (const listener of this.listeners.get("error") ?? []) listener({}); }
  /** True when the page listens for this event type at all. */
  listensFor(type: string) { return (this.listeners.get(type) ?? []).length > 0; }
  emit(type: string, data: unknown) { for (const listener of this.listeners.get(type) ?? []) listener({ data: JSON.stringify(data), lastEventId: "" }); }
}

interface Served { view: RunView; health: HealthSummary | number; holdRunAfterFirst?: boolean }
let served: Served;
let controls: unknown[];
let analyses: unknown[];

function mockApi() {
  let runReads = 0;
  const mock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/health")) return typeof served.health === "number" ? new Response(JSON.stringify({ error: { message: "run health is not available" } }), { status: served.health }) : new Response(JSON.stringify(served.health));
    if (url.endsWith("/analyse")) { analyses.push({ method: init?.method, token: new Headers(init?.headers).get("X-Host-Token") }); const complete = served.view.run.state === "complete"; return new Response(JSON.stringify({ run_id: RUN_ID, study_id: "study", analysis_id: complete ? "a_1" : "p_1", state: complete ? "analysing" : served.view.run.state, partial: !complete }), { status: 202 }); }
    if (url.endsWith("/control")) { controls.push(JSON.parse(String(init?.body))); return new Response(JSON.stringify({ run_id: RUN_ID, action: "resume", state: "running" })); }
    runReads += 1;
    // The record as it was before the stop is never served again, so only the event can bring the stop to the page.
    if (served.holdRunAfterFirst && runReads > 1) return new Promise<Response>(() => undefined);
    // As the server does: the run's host token or the owner's session lets this visitor act, nothing else does.
    const headers = new Headers(init?.headers);
    const proof = headers.get("X-Host-Token") === "host-token" || headers.get("Authorization") === `Bearer ${OWNER_SESSION}`;
    return new Response(JSON.stringify({ ...served.view, can_control: proof }));
  });
  vi.stubGlobal("fetch", mock);
  return mock;
}

function renderRun() {
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><Run params={{ runId: RUN_ID }} /></QueryClientProvider>);
}
const source = () => FakeEventSource.instances.at(-1)!;
/**
 * Lets fake time pass well beyond the longest wait the page could schedule after an event: the back-off of a
 * reconnect, at most RECONNECT_MAX_MS. Fake timers are installed after the first read, so the page's poll of the
 * record (every 30 s, on a timer set before) stays on real time and cannot fire within a test.
 */
async function passTime() {
  await act(() => vi.advanceTimersByTimeAsync(RECONNECT_MAX_MS * 2));
}
const notices = () => screen.queryAllByRole("alert", { name: "Stopped by a check" });

beforeEach(() => {
  FakeEventSource.instances = [];
  controls = [];
  analyses = [];
  served = { view: runView({ state: "running" }, { live: true }), health: SUMMARIES.fresh };
  vi.stubGlobal("EventSource", FakeEventSource);
  mockApi();
});
afterEach(() => { vi.useRealTimers(); cleanup(); clearSession(); window.sessionStorage.clear(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

describe("Run page: who may act", () => {
  function signInAsOwner() {
    setSession({
      session_token: OWNER_SESSION,
      expires_at: new Date(Date.now() + 3_600_000).toISOString(),
      user: { user_id: "usr_owner", username: "taran", key_name: null, key_fingerprint: "0123abcd", key_linked_at: "2026-12-01T00:00:00Z", is_admin: false, created_at: "2026-12-01T00:00:00Z" },
    });
  }

  it("gives the signed-in owner the controls in a tab that never held the host token, and sends the session", async () => {
    signInAsOwner();
    served.view = runView({ state: "paused" });
    renderRun();
    const bar = await screen.findByRole("region", { name: "Host run controls" });
    fireEvent.click(within(bar).getByRole("button", { name: "Resume" }));
    await waitFor(() => expect(controls).toEqual([{ action: "resume" }]));
    const sent = vi.mocked(fetch).mock.calls.find(([url]) => String(url).endsWith("/control"));
    expect(new Headers(sent?.[1]?.headers).get("Authorization")).toBe(`Bearer ${OWNER_SESSION}`);
    expect(new Headers(sent?.[1]?.headers).get("X-Host-Token")).toBeNull();
  });

  it("says the run is pausing while the record is running and the control is paused, and offers only Abort", async () => {
    setHostToken(RUN_ID, "host-token");
    served.view = runView({ state: "running" }, { live: true, control_state: "paused" });
    renderRun();
    const bar = await screen.findByRole("region", { name: "Host run controls" });
    expect(within(bar).getAllByRole("button").map((button) => button.textContent)).toEqual(["Abort"]);
    expect(screen.getByText("Run state").nextSibling).toHaveTextContent("Pausing…");
  });

  it("asks a signed-out visitor to sign in as the launching account, and shows no controls", async () => {
    served.view = runView({ state: "paused" });
    renderRun();
    const hint = await screen.findByText(/as the account that launched this run to pause, resume or analyse it\./);
    expect(within(hint).getByRole("link", { name: "Sign in" })).toHaveAttribute("href", `/login?next=${encodeURIComponent(`/runs/${RUN_ID}`)}`);
    expect(screen.queryByRole("region", { name: "Host run controls" })).not.toBeInTheDocument();
  });
});

describe("Run page: stopped by a check", () => {
  it("shows the notice of an open stop beside the run controls", async () => {
    setHostToken(RUN_ID, "host-token");
    const stop = halt("generation_errors/arm");
    served.view = runView({ state: "paused", halts: [stop] });
    served.health = SUMMARIES.stopped;
    renderRun();
    const notice = await screen.findByRole("alert", { name: "Stopped by a check" });
    expect(within(notice).getByText(stop.sentence)).toBeInTheDocument();
    expect(within(notice).getByText(stop.recovery)).toBeInTheDocument();
    const controlBar = screen.getByRole("region", { name: "Host run controls" });
    expect(within(controlBar).getByRole("button", { name: "Resume" })).toBeInTheDocument();
    expect(within(controlBar).getByRole("button", { name: "Abort" })).toBeInTheDocument();
    // The notice comes before the controls it speaks of as "below".
    expect(notice.compareDocumentPosition(controlBar) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    fireEvent.click(within(controlBar).getByRole("button", { name: "Resume" }));
    await waitFor(() => expect(controls).toEqual([{ action: "resume" }]));
    // The answer names the state the record had when the request was taken, so the page does not repeat it as the state now.
    await waitFor(() => expect(controlBar).toHaveTextContent("Resume accepted. The run state above changes to running when the run has taken up its work again."));
    expect(controlBar).not.toHaveTextContent("Run is paused.");
    // Once the run is running, the note about the request is out of date and goes.
    act(() => source().emit("run.state", { run_id: RUN_ID, state: "running", at: "2026-11-22T13:00:00Z" }));
    await waitFor(() => expect(controlBar).not.toHaveTextContent("Resume accepted."));
  });

  it("follows the open stop, not the run's state", async () => {
    // Paused for another reason, with a stop that was resumed long ago: no notice.
    served.view = runView({ state: "paused", halts: [halt("generation_errors/arm", { resumed_at: "2026-11-22T12:20:00Z" })] }, { owner_quota_exhausted: true });
    renderRun();
    expect(await screen.findByText("Token quota used up")).toBeInTheDocument();
    expect(notices()).toHaveLength(0);
    cleanup();
    // A paused run from before halts existed has no notice either.
    const legacy = { ...runView({ state: "paused" }).run };
    delete legacy.halts;
    delete legacy.checks_version;
    served.view = { live: false, run: legacy };
    renderRun();
    expect(await screen.findByText("paused")).toBeInTheDocument();
    expect(notices()).toHaveLength(0);
    cleanup();
    // An open stop on a run whose state is not paused is still shown, without a promise about Resume.
    served.view = runView({ state: "aborted", halts: [halt("empty_outputs/card")] });
    renderRun();
    const notice = await screen.findByRole("alert", { name: "Stopped by a check" });
    expect(notice).toHaveTextContent("The run was aborted after this stop and before it was resumed.");
    expect(within(notice).queryByText("What Resume recovers")).not.toBeInTheDocument();
  });

  // The words of every halt are StopNotice.test.tsx's; here one stop with a tally of causes and one without.
  it.each(["generation_errors/arm", "empty_outputs/card"])("shows a %s stop as soon as its event arrives, without reading the run again", async (key) => {
    const stop = halt(key);
    served.holdRunAfterFirst = true;
    renderRun();
    expect(await screen.findByText("running")).toBeInTheDocument();
    expect(notices()).toHaveLength(0);
    expect(source().listensFor("check.stopped")).toBe(true);
    act(() => source().emit("check.stopped", { run_id: RUN_ID, ...stop }));
    const notice = await screen.findByRole("alert", { name: "Stopped by a check" });
    expect(notice).toHaveAttribute("data-rule", stop.rule);
    expect(within(notice).getByText(stop.sentence)).toBeInTheDocument();
    const causes = [...notice.querySelectorAll(".stop-notice__tally li")].map((item) => item.textContent);
    // The tally of causes, most frequent first; the second row has none and draws no list.
    const tally = Object.entries(stop.causes ?? {}).map(([cause, count]) => [cause, count ?? 0] as const);
    expect(causes).toEqual(tally.sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).map(([cause, count]) => `${cause} × ${count}`));
    expect(causes.length > 0).toBe(key === "generation_errors/arm");
    // The same event sent twice is one stop.
    act(() => source().emit("check.stopped", { run_id: RUN_ID, ...stop }));
    expect(notices()).toHaveLength(1);
    // Both events are in the activity list, in the harness's words.
    expect(screen.getAllByText(`stopped by a check · ${stop.sentence}`)).toHaveLength(2);
  });

  it("reads the stored record again after a stop and lets it decide", async () => {
    const fetchMock = mockApi();
    renderRun();
    expect(await screen.findByText("running")).toBeInTheDocument();
    const before = fetchMock.mock.calls.length;
    // The server has stored the stop and paused the run before it sends the event.
    served.view = runView({ state: "paused", halts: [halt("judge_unusable/streak")] });
    served.health = SUMMARIES.stopped;
    act(() => source().emit("check.stopped", { run_id: RUN_ID, ...halt("judge_unusable/streak") }));
    await waitFor(() => expect(fetchMock.mock.calls.length).toBeGreaterThanOrEqual(before + 2));
    expect(await screen.findByText("paused")).toBeInTheDocument();
    expect(notices()).toHaveLength(1);
    // The health summary was read again too: it now lists the stops.
    expect(await screen.findByText(/A check stopped this run 2 times\./)).toBeInTheDocument();
    // After a resume the record has no open stop, and the notice goes with the next state event.
    served.view = runView({ state: "running", halts: [halt("judge_unusable/streak", { resumed_at: "2026-11-22T13:00:00Z" })] });
    act(() => source().emit("run.state", { run_id: RUN_ID, state: "running", at: "2026-11-22T13:00:00Z" }));
    await waitFor(() => expect(notices()).toHaveLength(0));
  });

  it("ignores a check.stopped event that does not carry a halt", async () => {
    served.holdRunAfterFirst = true;
    renderRun();
    expect(await screen.findByText("running")).toBeInTheDocument();
    act(() => source().emit("check.stopped", { run_id: RUN_ID, rule: "generation_errors" }));
    expect(notices()).toHaveLength(0);
  });

  it("offers the key form in the notice when the judge refused requests, to the host only", async () => {
    setHostToken(RUN_ID, "host-token");
    served.view = runView({ state: "paused", halts: [halt("judge_rejected/judge")] });
    renderRun();
    const notice = await screen.findByRole("alert", { name: "Stopped by a check" });
    expect(within(notice).getByText("Supply a judge key")).toBeInTheDocument();
    expect(screen.getAllByLabelText("Provider key")).toHaveLength(1);
    cleanup();
    window.sessionStorage.clear();
    renderRun();
    const viewed = await screen.findByRole("alert", { name: "Stopped by a check" });
    expect(screen.queryByLabelText("Provider key")).not.toBeInTheDocument();
    expect(viewed).toHaveTextContent("Only the account that launched the run, or an admin, can resume or abort it. Sign in as that account to see the controls.");
    expect(screen.queryByRole("region", { name: "Host run controls" })).not.toBeInTheDocument();
  });

  it("shows one key form, the run's own, when the server restarted on a stopped run", async () => {
    setHostToken(RUN_ID, "host-token");
    served.view = runView({ state: "needs_keys", needs_keys: true, halts: [halt("judge_rejected/judge")] });
    renderRun();
    const notice = await screen.findByRole("alert", { name: "Stopped by a check" });
    expect(notice).toHaveTextContent("The server restarted after this stop, so the run first needs its provider keys again.");
    expect(screen.getAllByLabelText("Provider key")).toHaveLength(1);
    expect(within(notice).queryByLabelText("Provider key")).not.toBeInTheDocument();
    expect(screen.getByText("Provider keys required")).toBeInTheDocument();
  });
});

describe("Run page: the event stream", () => {
  const status = () => within(screen.getByRole("region", { name: "Recent activity" })).getByRole("status");
  const runReads = (mock: ReturnType<typeof mockApi>) => mock.mock.calls.filter(([url]) => String(url).endsWith(`/runs/${RUN_ID}`)).length;
  const cell = () => screen.getByRole("table", { name: "Progress by arm and evaluation card" }).querySelector(".progress-cell__count")?.textContent;
  const counts = (done: number) => ({ by_arm: { qrng: { by_card: { poetry: { done, total: 8, aborted: 0 } } } } });

  it.each(["complete", "aborted"] as const)("opens no stream for a run that is %s, and says the stream has ended", async (state) => {
    served.view = runView({ state });
    renderRun();
    expect(await screen.findByText(`This run is ${state}, so it sends no more events. The run record above is what was stored.`)).toBeInTheDocument();
    expect(status()).toHaveTextContent("ended");
    expect(FakeEventSource.instances).toHaveLength(0);
  });

  it("closes the stream when the run ends and opens no other", async () => {
    renderRun();
    expect(await screen.findByText("running")).toBeInTheDocument();
    act(() => source().open());
    expect(status()).toHaveTextContent("live");
    served.view = runView({ state: "complete", study_id: "study" });
    act(() => source().emit("run.state", { run_id: RUN_ID, state: "complete", at: "2026-11-22T13:00:00Z" }));
    expect(await screen.findByText("Keep your own copy")).toBeInTheDocument();
    expect(source().closed).toBe(true);
    expect(status()).toHaveTextContent("ended");
    // The server ends the stream after that state. The page does not take it for a lost connection.
    act(() => source().fail());
    expect(status()).toHaveTextContent("ended");
    expect(FakeEventSource.instances).toHaveLength(1);
  });

  it("opens the stream again when a finished run is analysed", async () => {
    setHostToken(RUN_ID, "host-token");
    served.view = runView({ state: "complete", study_id: "study" });
    renderRun();
    const analyse = await screen.findByRole("button", { name: "Analyse on the server" });
    expect(FakeEventSource.instances).toHaveLength(0);
    served.view = runView({ state: "analysing", study_id: "study" });
    fireEvent.click(analyse);
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    expect(await screen.findByText("analysing")).toBeInTheDocument();
  });

  it("does not read the record again for a lost connection, and reads it once when the stream is back", async () => {
    const fetchMock = mockApi();
    renderRun();
    expect(await screen.findByText("running")).toBeInTheDocument();
    act(() => source().open());
    const before = runReads(fetchMock);
    vi.useFakeTimers();
    for (let attempt = 0; attempt < 5; attempt += 1) act(() => source().fail());
    expect(status()).toHaveTextContent("reconnecting");
    // A lost connection is not an event of the runner, so the list has nothing for it.
    expect(screen.queryByText("runner error")).not.toBeInTheDocument();
    await passTime();
    expect(runReads(fetchMock)).toBe(before);
    vi.useRealTimers();
    act(() => source().open());
    expect(status()).toHaveTextContent("live");
    await waitFor(() => expect(runReads(fetchMock)).toBe(before + 1));
  });

  it("keeps the counts of the stream when the record read again has none", async () => {
    // The record of a run under way holds the counts of its last change of state: none yet.
    const fetchMock = mockApi();
    renderRun();
    expect(await screen.findByText("Progress is unavailable until the runner reports its first work unit.")).toBeInTheDocument();
    act(() => source().emit("run.progress", { done: 3, total: 8, ...counts(3) }));
    expect(cell()).toBe("3 / 8");
    const before = runReads(fetchMock);
    // A state event has the record read again, and the record still has no counts.
    vi.useFakeTimers();
    act(() => source().emit("run.state", { run_id: RUN_ID, state: "running", at: "2026-11-22T13:00:00Z" }));
    await passTime();
    expect(runReads(fetchMock)).toBeGreaterThan(before);
    expect(cell()).toBe("3 / 8");
    vi.useRealTimers();
    // A record that is further along is taken.
    served.view = runView({ state: "paused", progress: counts(5) });
    act(() => source().emit("run.state", { run_id: RUN_ID, state: "paused", at: "2026-11-22T13:05:00Z" }));
    await waitFor(() => expect(cell()).toBe("5 / 8"));
  });

  it("keeps a sample's taint listed after the record is read again", async () => {
    const fetchMock = mockApi();
    renderRun();
    expect(await screen.findByText("running")).toBeInTheDocument();
    act(() => source().emit("taint", { kind: "engine_fallback", sample_ref: "qrng/poetry/p1/0", detail: "2 of 300 tokens fell back", at: "2026-11-22T13:00:00Z" }));
    expect(await screen.findByText("1 taint recorded")).toBeInTheDocument();
    const before = runReads(fetchMock);
    vi.useFakeTimers();
    act(() => source().emit("run.state", { run_id: RUN_ID, state: "running", at: "2026-11-22T13:00:01Z" }));
    await passTime();
    expect(runReads(fetchMock)).toBeGreaterThan(before);
    expect(screen.getByText("1 taint recorded")).toBeInTheDocument();
    expect(screen.getByText("2 of 300 tokens fell back")).toBeInTheDocument();
  });

  it("starts afresh for another run in the address: nothing the stream said of the first one stays", async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const page = (runId: string) => <QueryClientProvider client={client}><Run params={{ runId }} /></QueryClientProvider>;
    const view = render(page(RUN_ID));
    expect(await screen.findByText("running")).toBeInTheDocument();
    act(() => source().emit("run.progress", { done: 3, total: 8, ...counts(3) }));
    act(() => source().emit("taint", { kind: "engine_fallback", sample_ref: "qrng/poetry/p1/0", detail: "2 of 300 tokens fell back", at: "2026-11-22T13:00:00Z" }));
    expect(cell()).toBe("3 / 8");
    const first = source();
    served.view = runView({ run_id: "run-other", state: "paused" });
    view.rerender(page("run-other"));
    expect(await screen.findByText("run-other")).toBeInTheDocument();
    expect(first.closed).toBe(true);
    await waitFor(() => expect(String(source().url)).toContain("/runs/run-other/events"));
    expect(screen.getByText("Progress is unavailable until the runner reports its first work unit.")).toBeInTheDocument();
    expect(screen.queryByText("1 taint recorded")).not.toBeInTheDocument();
    expect(within(screen.getByRole("region", { name: "Recent activity" })).queryAllByRole("listitem")).toHaveLength(0);
  });

  it("lists no reply text under way among the recent activity", async () => {
    renderRun();
    expect(await screen.findByText("running")).toBeInTheDocument();
    act(() => { for (let token = 0; token < 100; token += 1) source().emit("sample.delta", { sample_ref: "qrng/poetry/p1/0", text: "word " }); });
    act(() => source().emit("sample.started", { sample_ref: "qrng/poetry/p1/1", arm_id: "qrng", card_id: "poetry" }));
    const activity = screen.getByRole("region", { name: "Recent activity" });
    expect(within(activity).getAllByRole("listitem")).toHaveLength(1);
    expect(within(activity).getByText("qrng · poetry")).toBeInTheDocument();
  });
});

describe("Run page: after a key is supplied", () => {
  it("reads the run and its health summary again, and then offers Resume", async () => {
    setHostToken(RUN_ID, "host-token");
    const fetchMock = mockApi();
    const reads = (ending: string) => fetchMock.mock.calls.filter(([url]) => String(url).endsWith(ending)).length;
    served.view = runView({ state: "needs_keys", needs_keys: true, halts: [halt("judge_rejected/judge")] });
    served.health = SUMMARIES.stopped;
    renderRun();
    expect(await screen.findByText("Provider keys required")).toBeInTheDocument();
    await waitFor(() => expect(reads("/health")).toBe(1));
    expect(screen.queryByRole("button", { name: "Resume" })).not.toBeInTheDocument();
    // The server accepts the key and the run is paused again.
    served.view = runView({ state: "paused", halts: [halt("judge_rejected/judge")] });
    fireEvent.change(screen.getByLabelText("Provider key"), { target: { value: "a-made-up-test-key" } });
    fireEvent.click(screen.getByRole("button", { name: "Supply key" }));
    await waitFor(() => expect(reads("/keys")).toBe(1));
    // The summary names the run's state, so it is read again with the record.
    await waitFor(() => expect(reads("/health")).toBe(2));
    expect(await screen.findByRole("button", { name: "Resume" })).toBeInTheDocument();
    expect(screen.getByText("Supply a judge key")).toBeInTheDocument();
    expect(screen.queryByText("Provider keys required")).not.toBeInTheDocument();
  });
});

describe("Run page: the stored record", () => {
  it("shows the hashes the run froze and a restart that interrupted it, and no source it cannot know", async () => {
    served.view = runView({ state: "paused", config_hash: "c".repeat(64), prereg_hash: "p".repeat(64), interrupted_at: "2026-12-14T10:00:00Z" });
    served.health = SUMMARIES.complete;
    renderRun();
    const record = await screen.findByRole("region", { name: "Run record" });
    expect(within(record).getByText("c".repeat(64))).toBeInTheDocument();
    expect(within(record).getByText("p".repeat(64))).toBeInTheDocument();
    expect(record).toHaveTextContent(`A restart of the server interrupted this run at ${new Date("2026-12-14T10:00:00Z").toLocaleString()}. Nothing resumes by itself.`);
    expect(screen.queryByText("Source unavailable")).toBeNull();
  });
});

describe("Run page: output health", () => {
  it("draws the table, the cautions and the stops from the run's health summary", async () => {
    served.view = runView({ state: "complete", halts: SUMMARIES.complete.halts });
    served.health = SUMMARIES.complete;
    renderRun();
    const section = await screen.findByRole("region", { name: "Output health" });
    await within(section).findByRole("table");
    expect(within(section).getAllByRole("row")).toHaveLength(SUMMARIES.complete.cells.length + 1);
    expect(within(within(section).getByRole("list", { name: "Cautions" })).getAllByRole("listitem").map((item) => item.textContent)).toEqual(SUMMARIES.complete.cautions.map((caution) => caution.text));
    expect(section).toHaveTextContent("A check stopped this run 2 times. The host resumed it each time.");
    // Both stops were resumed, so there is no notice.
    expect(notices()).toHaveLength(0);
  });

  it("says a run was made before result checks", async () => {
    served.view = runView({ state: "complete", checks_version: null });
    served.health = SUMMARIES.legacy;
    renderRun();
    const section = await screen.findByRole("region", { name: "Output health" });
    expect(await within(section).findByText("This run was made before result checks, so no flags were recorded for it.")).toBeInTheDocument();
    expect(section.querySelectorAll('td[data-label="Flagged"] b')).toHaveLength(0);
  });

  it("shows no counts when the run service has no summary to give", async () => {
    served.health = 404;
    renderRun();
    const section = await screen.findByRole("region", { name: "Output health" });
    expect(await within(section).findByText(/The health summary of this run could not be loaded, so no counts are shown\. run health is not available/)).toBeInTheDocument();
    expect(within(section).queryByRole("table")).not.toBeInTheDocument();
  });

  it("refuses a summary that does not match the contract", async () => {
    served.health = { ...SUMMARIES.complete, cells: "none" } as unknown as HealthSummary;
    renderRun();
    const section = await screen.findByRole("region", { name: "Output health" });
    expect(await within(section).findByText(/The run service answered with a health summary this page cannot read\./)).toBeInTheDocument();
    expect(within(section).queryByRole("table")).not.toBeInTheDocument();
  });

  it("names the flags of a finished sample in the activity list with the catalogue's labels", async () => {
    served.health = SUMMARIES.complete;
    renderRun();
    await within(await screen.findByRole("region", { name: "Output health" })).findByRole("table");
    act(() => source().emit("sample.finished", { sample_ref: "qrng/eval_awareness/p1/0", finish_reason: "length", tokens: 64, flags: [{ kind: "truncated", detail: "finish reason length", count: null }, { kind: "empty_output", detail: "", count: null }] }));
    expect(await screen.findByText("length · 64 tokens · flagged: ended at the token limit, empty reply")).toBeInTheDocument();
  });
});

describe("eventSummary", () => {
  it("adds the flags of a finished sample and leaves an unflagged one as it was", () => {
    expect(eventSummary({ type: "sample.finished", data: { finish_reason: "stop", tokens: 12 } })).toBe("stop · 12 tokens");
    expect(eventSummary({ type: "sample.finished", data: { finish_reason: "stop", tokens: 12, flags: [] } })).toBe("stop · 12 tokens");
    // Without the summary's legend the kind is printed as it is stored, with spaces.
    expect(eventSummary({ type: "sample.finished", data: { finish_reason: "stop", tokens: 0, flags: [{ kind: "empty_output" }] } })).toBe("stop · 0 tokens · flagged: empty output");
  });

  it("prints a stop in the harness's sentence", () => {
    const stop = halt("nothing_parsed/first");
    expect(eventSummary({ type: "check.stopped", data: { run_id: RUN_ID, ...stop } })).toBe(`stopped by a check · ${stop.sentence}`);
    expect(eventSummary({ type: "check.stopped", data: {} })).toBe("stopped by a check · see the notice above");
  });
});

describe("Run page: a complete run", () => {
  it("offers both downloads to everyone and the analysis on the server to the host", async () => {
    served = { view: runView({ state: "complete", study_id: "study" }), health: SUMMARIES.fresh };
    renderRun();
    const slim = await screen.findByRole("link", { name: "the same without its token records" });
    expect(slim).toHaveAttribute("href", expect.stringContaining("/api/studies/study/bundle.tar.zst?parts=slim"));
    expect(screen.getByRole("link", { name: "Download its data" })).toHaveAttribute("href", expect.stringMatching(/bundle\.tar\.zst$/));
    expect(screen.queryByRole("button", { name: "Analyse on the server" })).toBeNull();
  });

  it("starts the analysis with the host token and says where the tables appear", async () => {
    setHostToken(RUN_ID, "host-token");
    served = { view: runView({ state: "complete", study_id: "study" }), health: SUMMARIES.fresh };
    renderRun();
    fireEvent.click(await screen.findByRole("button", { name: "Analyse on the server" }));
    await waitFor(() => expect(analyses).toEqual([{ method: "POST", token: "host-token" }]));
    expect(await screen.findByText(/Analysis started on the server/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "study page" })).toHaveAttribute("href", "/studies/study");
  });
});

describe("Run page: a run that did not complete", () => {
  it.each(["paused", "aborted"] as const)("offers the host a partial analysis of a run that is %s and says that it is not a result", async (state) => {
    setHostToken(RUN_ID, "host-token");
    served = { view: runView({ state, study_id: "study" }), health: SUMMARIES.fresh };
    renderRun();
    const button = await screen.findByRole("button", { name: "Analyse what is stored (partial)" });
    const note = button.closest("[role=note]")!;
    expect(note).toHaveTextContent(`This run is ${state} and did not complete.`);
    expect(note).toHaveTextContent("A partial analysis is not a result of the study: every table and figure of it says so, it confirms nothing, and no summary is written for it.");
    expect(screen.queryByRole("button", { name: "Analyse on the server" })).toBeNull();
    fireEvent.click(button);
    await waitFor(() => expect(analyses).toEqual([{ method: "POST", token: "host-token" }]));
    expect(await screen.findByText(/Partial analysis started on the server\. The run keeps its state\./)).toBeInTheDocument();
  });

  it("offers it to nobody but the host, and not while the run is going", async () => {
    served = { view: runView({ state: "paused", study_id: "study" }), health: SUMMARIES.fresh };
    renderRun();
    await screen.findByText("Live run record");
    expect(screen.queryByRole("button", { name: "Analyse what is stored (partial)" })).toBeNull();
  });
});
