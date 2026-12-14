import type { LaunchResponse, PreregRenderResponse, ReadinessReport, ReadinessResponse, StudyConfig } from "@qr-evals/contracts";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, vi } from "vitest";
import { api, ApiError } from "../../lib/api";
import { studyTemplate } from "../../lib/config-store";
import { clearSession, getSession, setSession } from "../../lib/session";
import { authResponse } from "../../lib/session-fixture";
import { LaunchDialog } from "./LaunchDialog";

// The durations the dialog states are the backend's (constants.json); another value shows that they are read.
vi.mock("@qr-evals/contracts", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  durations: { approvalValidHours: 72, readinessMaxAgeMinutes: 45 },
}));

function memoryStorage(): Storage {
  const values = new Map<string, string>();
  return { get length() { return values.size; }, clear: () => values.clear(), getItem: (key) => values.get(key) ?? null, key: (index) => [...values.keys()][index] ?? null, removeItem: (key) => { values.delete(key); }, setItem: (key, value) => { values.set(key, value); } };
}

const config = studyTemplate() as StudyConfig;
const launched: LaunchResponse = { run_id: "run_1", study_id: "study_1", host_token: "host_" + "token", join_code: null, prereg_stale: false };
/** What the readiness route answers: the report, the id a launch names it by, and why the server would refuse. */
function issued(report: Partial<ReadinessReport> = {}, blocking: string[] = []): ReadinessResponse {
  return { report_id: "rdy_" + "0".repeat(32), expires_at: "2026-11-22T12:30:00Z", report: report as ReadinessReport, blocking };
}

function open(handlers: { onClearKeys?: () => void; onLaunched?: (runId: string) => void } = {}) {
  return render(<LaunchDialog open config={config} providerKeys={{ anthropic: "sk-typed" }} onClose={() => undefined} onClearKeys={handlers.onClearKeys ?? (() => undefined)} onLaunched={handlers.onLaunched ?? (() => undefined)} />);
}

beforeEach(() => {
  Object.defineProperty(window, "localStorage", { configurable: true, value: memoryStorage() });
  Object.defineProperty(window, "sessionStorage", { configurable: true, value: memoryStorage() });
  clearSession();
  vi.spyOn(api, "prereg").mockResolvedValue({ prereg_hash: "a".repeat(64) } as PreregRenderResponse);
});
afterEach(() => { cleanup(); vi.restoreAllMocks(); });

describe("launch dialog", () => {
  it("launches with the session token and clears the provider keys", async () => {
    const session = setSession(authResponse());
    const readiness = vi.spyOn(api, "readiness").mockResolvedValue(issued());
    const launch = vi.spyOn(api, "launch").mockResolvedValue(launched);
    const onClearKeys = vi.fn();
    const onLaunched = vi.fn();
    open({ onClearKeys, onLaunched });
    fireEvent.click(screen.getByRole("button", { name: "Check readiness & launch" }));
    await waitFor(() => expect(onLaunched).toHaveBeenCalledWith("run_1"));
    expect(readiness.mock.calls[0]?.[1]).toBe(session.token);
    expect(launch.mock.calls[0]?.[1]).toBe(session.token);
    expect(launch.mock.calls[0]?.[0].provider_keys).toEqual({ anthropic: "sk-typed" });
    expect(onClearKeys).toHaveBeenCalled();
  });

  it("lists what the server lacks and launches only when the host says so", async () => {
    setSession(authResponse());
    const report = { prerequisites: [{ card: "aime2026", kind: "dataset", name: "aime2026", needed_for: "prompts", fix: "Run `python -m qr_llm_evals.assets fetch aime2026` on this machine." }] } as ReadinessReport;
    const readiness = vi.spyOn(api, "readiness").mockResolvedValue(issued(report));
    const launch = vi.spyOn(api, "launch").mockResolvedValue(launched);
    const onLaunched = vi.fn();
    open({ onLaunched });
    fireEvent.click(screen.getByRole("button", { name: "Check readiness & launch" }));
    const list = await screen.findByRole("list", { name: "Missing on the server" });
    expect(list).toHaveTextContent("aime2026: dataset file aime2026 is missing (the run stops at this eval). Run `python -m qr_llm_evals.assets fetch aime2026` on this machine.");
    expect(screen.getByRole("status")).toHaveTextContent("Nothing has been created.");
    expect(launch).not.toHaveBeenCalled();
    // the second press launches with the report the host has just read; readiness is not run again
    fireEvent.click(screen.getByRole("button", { name: "Launch anyway" }));
    await waitFor(() => expect(onLaunched).toHaveBeenCalledWith("run_1"));
    expect(readiness).toHaveBeenCalledTimes(1);
    expect(launch.mock.calls[0]?.[0].readiness_id).toBe(issued().report_id);
  });

  it("names the server's report in the launch and sends no report of its own", async () => {
    setSession(authResponse());
    vi.spyOn(api, "readiness").mockResolvedValue(issued({ tier0_source: "engine_log" }));
    const launch = vi.spyOn(api, "launch").mockResolvedValue(launched);
    const onLaunched = vi.fn();
    open({ onLaunched });
    fireEvent.click(screen.getByRole("button", { name: "Check readiness & launch" }));
    await waitFor(() => expect(onLaunched).toHaveBeenCalled());
    const body = launch.mock.calls[0]?.[0] ?? {};
    expect(body).toMatchObject({ readiness_id: issued().report_id });
    // a report in the request could say anything, so the server takes none and the page sends none
    expect(body).not.toHaveProperty("readiness");
  });

  it("shows why the server would refuse the study and creates nothing", async () => {
    setSession(authResponse());
    const reasons = ["arm 'qrng' is not available: entropy source unreachable", "the engine's token log is not available (tier0_source is 'api_logprobs')"];
    const readiness = vi.spyOn(api, "readiness").mockResolvedValue(issued({}, reasons));
    const prereg = vi.spyOn(api, "prereg");
    const launch = vi.spyOn(api, "launch");
    open();
    fireEvent.click(screen.getByRole("button", { name: "Check readiness & launch" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("The readiness check does not let this study start. Nothing has been created.");
    const list = screen.getByRole("list", { name: "Why the study cannot start" });
    for (const reason of reasons) expect(list).toHaveTextContent(reason);
    expect(prereg).not.toHaveBeenCalled();
    expect(launch).not.toHaveBeenCalled();
    // nothing overrides a refusal: the button checks again, it does not launch
    expect(screen.queryByRole("button", { name: "Launch anyway" })).not.toBeInTheDocument();
    readiness.mockResolvedValue(issued());
    launch.mockResolvedValue(launched);
    fireEvent.click(screen.getByRole("button", { name: "Check readiness & launch" }));
    await waitFor(() => expect(launch).toHaveBeenCalled());
    expect(readiness).toHaveBeenCalledTimes(2);
    expect(screen.queryByRole("list", { name: "Why the study cannot start" })).not.toBeInTheDocument();
  });

  it("sends the pre-registration hash and the chosen run size", async () => {
    setSession(authResponse());
    const report = { tier0_source: "engine_log" } as ReadinessReport;
    vi.spyOn(api, "readiness").mockResolvedValue(issued(report));
    const prereg = vi.spyOn(api, "prereg").mockResolvedValue({ prereg_hash: "b".repeat(64) } as PreregRenderResponse);
    const launch = vi.spyOn(api, "launch").mockResolvedValue(launched);
    const onLaunched = vi.fn();
    open({ onLaunched });
    // the dialog starts on what the study file says; the host can change it
    expect(screen.getByRole("radio", { name: config.pilot?.enabled ? /Pilot/ : /Full run/ })).toBeChecked();
    fireEvent.click(screen.getByRole("radio", { name: /Full run/ }));
    fireEvent.click(screen.getByRole("button", { name: "Check readiness & launch" }));
    await waitFor(() => expect(onLaunched).toHaveBeenCalled());
    // The hash is of this configuration rendered without a report. The report is not sent back: its
    // seeds are 63-bit numbers, which a browser reads rounded, so a document rendered from the
    // browser's copy has another hash than the one the server freezes.
    expect(prereg).toHaveBeenCalledWith({ config });
    expect(Object.keys(prereg.mock.calls[0]![0])).toEqual(["config"]);
    // A seed of a real readiness report, read the way a browser reads the report.
    expect(String(JSON.parse("6400198858539025071"))).not.toBe("6400198858539025071");
    expect(launch.mock.calls[0]?.[0]).toMatchObject({ kind: "full", prereg_hash: "b".repeat(64), readiness_id: issued().report_id });
  });

  it("starts on the kind the study's pilot setting names, and on a pilot for a study that says nothing about one", () => {
    const startsOn = (study: StudyConfig) => {
      const view = render(<LaunchDialog open config={study} providerKeys={{}} onClose={() => undefined} onClearKeys={() => undefined} onLaunched={() => undefined} />);
      const kind = (screen.getByRole("radio", { name: /^Pilot/ }) as HTMLInputElement).checked ? "pilot" : "full";
      expect((screen.getByRole("radio", { name: /^Full run/ }) as HTMLInputElement).checked).toBe(kind === "full");
      view.unmount();
      return kind;
    };
    expect(startsOn({ ...config, pilot: { enabled: true, prompts: 200 } })).toBe("pilot");
    expect(startsOn({ ...config, pilot: { enabled: false, prompts: 200 } })).toBe("full");
    // The server's default for a pilot that is not mentioned is "enabled", and the settings show it ticked.
    const silent: Partial<StudyConfig> = { ...config };
    delete silent.pilot;
    expect(startsOn(silent as StudyConfig)).toBe("pilot");
    expect(startsOn({ ...config, pilot: { prompts: 50 } })).toBe("pilot");
  });

  it("says what a pilot of a designed study is: the whole study, labelled non-confirmatory", () => {
    expect(config.design).toBeTruthy();
    open();
    expect(screen.getByRole("group", { name: "Kind of run" })).toBeVisible();
    expect(screen.getByRole("radio", { name: "Pilot: runs the study as configured and is labelled non-confirmatory. It does not set margins." })).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: "Full run: runs the study as configured. Only the first full run of a study can be confirmatory." })).toBeInTheDocument();
    // Nothing subsamples a pilot, so nothing here may say it is smaller.
    expect(document.body.textContent).not.toMatch(/a few prompts|subsample|base rates|smaller|size of this run/i);
  });

  it("promises no confirmatory run to a study on the fixed Study 1 plan", () => {
    render(<LaunchDialog open config={{ ...config, design: null }} providerKeys={{}} onClose={() => undefined} onClearKeys={() => undefined} onLaunched={() => undefined} />);
    expect(screen.getByRole("radio", { name: "Pilot: runs the study as configured. Its results are labelled as a pilot. It does not set margins." })).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: "Full run: runs the study as configured." })).toBeInTheDocument();
    expect(document.body.textContent).not.toMatch(/confirmatory|a few prompts|base rates/i);
  });

  it("states how long the readiness check holds, as the backend sets it, and that runs and studies are public by id", () => {
    open();
    expect(screen.getByText(/Start goes by this check for 45 minutes and makes a new one after that/)).toBeInTheDocument();
    expect(screen.getByText("Anyone who has the id of a run can open its page, and anyone who has the id of its study can download the study's data. Put nothing private in the study.")).toBeInTheDocument();
  });

  it("refuses without a session and never calls the API", async () => {
    const readiness = vi.spyOn(api, "readiness");
    open();
    fireEvent.click(screen.getByRole("button", { name: "Check readiness & launch" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Your session has ended");
    expect(screen.getByRole("link", { name: "Sign in" })).toHaveAttribute("href", "/login?next=/");
    expect(readiness).not.toHaveBeenCalled();
  });

  it("signs out and offers sign-in when the server rejects the session", async () => {
    setSession(authResponse());
    vi.spyOn(api, "readiness").mockRejectedValue(new ApiError("session is invalid or has expired; sign in again", 401));
    const launch = vi.spyOn(api, "launch");
    open();
    fireEvent.click(screen.getByRole("button", { name: "Check readiness & launch" }));
    expect(await screen.findByRole("link", { name: "Sign in" })).toBeInTheDocument();
    expect(getSession()).toBeNull();
    expect(launch).not.toHaveBeenCalled();
  });

  it("shows the server's quota refusal and keeps the session", async () => {
    setSession(authResponse());
    vi.spyOn(api, "readiness").mockResolvedValue(issued());
    vi.spyOn(api, "launch").mockRejectedValue(new ApiError("this account's token quota is used up (2,000,100 of 2,000,000 qr-server generation tokens); ask an admin to raise it", 403));
    const onLaunched = vi.fn();
    open({ onLaunched });
    fireEvent.click(screen.getByRole("button", { name: "Check readiness & launch" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("token quota is used up");
    expect(getSession()).not.toBeNull();
    expect(onLaunched).not.toHaveBeenCalled();
    expect(screen.queryByRole("link", { name: "Sign in" })).not.toBeInTheDocument();
  });
});
