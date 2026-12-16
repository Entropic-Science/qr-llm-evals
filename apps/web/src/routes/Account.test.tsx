import type { AdminUsersResponse, SavedKeysResponse, StorageResponse, UsageResponse } from "@qr-evals/contracts";
import { cleanup, within, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeAll, vi } from "vitest";
import { App } from "../App";
import { api, ApiError } from "../lib/api";
import { REQUESTS_REFRESH_MS } from "../components/approvals/AdminRequests";
import { clearSession, getSession, SESSION_STORAGE_KEY, setSession } from "../lib/session";
import { authResponse } from "../lib/session-fixture";
import { preloadPages } from "./page-test-kit";

function memoryStorage(): Storage {
  const values = new Map<string, string>();
  return { get length() { return values.size; }, clear: () => values.clear(), getItem: (key) => values.get(key) ?? null, key: (index) => [...values.keys()][index] ?? null, removeItem: (key) => { values.delete(key); }, setItem: (key, value) => { values.set(key, value); } };
}
const PRICES = { qrng_input: 20, qrng_output: 80, prng_input: 5, prng_output: 20 };
/** Totals priced the way the server prices them, so the fixtures stay consistent. */
const totals = (calls: number, qrngIn: number, qrngOut: number, prngIn: number, prngOut: number, ownKey = 0) => ({ calls, qrng_input: qrngIn, qrng_output: qrngOut, prng_input: prngIn, prng_output: prngOut, own_key_tokens: ownKey, cost_microusd: qrngIn * 20 + qrngOut * 80 + prngIn * 5 + prngOut * 20 });
const all = totals(30, 500_000, 120_000, 494_567, 120_000, 5433);
const usage: UsageResponse = {
  quota: { limit: 2_000_000, used: 1_234_567, remaining: 765_433, exhausted: false },
  billing: { outstanding_microusd: all.cost_microusd - 4_000_000, paid_microusd: 4_000_000, prices: PRICES, settlements: [{ amount_microusd: 4_000_000, settled_at: "2026-11-19T10:00:00Z", note: "invoice 7" }] },
  totals: all,
  by_kind: [{ key: "generation", totals: totals(24, 500_000, 120_000, 494_567, 120_000) }, { key: "judge", totals: totals(6, 0, 0, 0, 0, 5433) }],
  by_source: [{ key: "quantum", totals: totals(12, 500_000, 120_000, 0, 0) }, { key: "seeded_prng", totals: totals(12, 0, 0, 494_567, 120_000) }],
  by_day: [{ key: "2026-11-18", totals: all }],
  by_run: [{ key: "run_abc", totals: all }],
};
const storage: StorageResponse = { total_bytes: 3 * 1024 ** 3, runs: [{ run_id: "run_abc", study_id: "s_0123456789ab", state: "complete", created_at: "2026-11-18T09:00:00Z", size_bytes: 3 * 1024 ** 3 }] };

// Every page but the setup is fetched when it is opened: load them once, so each is there when it is opened.
beforeAll(preloadPages, 30_000);

/** The app at an address, once the page of that address is there. */
async function renderAt(path: string) {
  window.history.pushState({}, "", path);
  const view = render(<App />);
  await waitFor(() => expect(document.querySelector(".page-loading")).toBeNull());
  return view;
}

beforeEach(() => {
  Object.defineProperty(window, "localStorage", { configurable: true, value: memoryStorage() });
  Object.defineProperty(window, "sessionStorage", { configurable: true, value: memoryStorage() });
  clearSession();
  vi.spyOn(api, "me").mockImplementation(() => Promise.resolve(getSession()!.user));
  vi.spyOn(api, "storage").mockResolvedValue(storage);
  vi.spyOn(api, "myRuns").mockResolvedValue({ runs: [] });
  vi.spyOn(api, "approvals").mockResolvedValue({ approvals: [] });
});
afterEach(() => { cleanup(); vi.restoreAllMocks(); window.history.pushState({}, "", "/"); });

describe("saved judge key", () => {
  const withKey: SavedKeysResponse = { enabled: true, keys: [{ provider: "anthropic", fingerprint: "0a1b2c3d", last4: "6789", saved_at: "2026-12-16T10:00:00Z" }] };

  it("shows the saved key by its fingerprint and deletes it", async () => {
    setSession(authResponse());
    vi.spyOn(api, "usage").mockResolvedValue(usage);
    vi.spyOn(api, "savedKeys").mockResolvedValue(withKey);
    const remove = vi.spyOn(api, "deleteSavedKey").mockResolvedValue({ enabled: true, keys: [] });
    await renderAt("/account");
    const panel = await screen.findByRole("region", { name: "Saved judge key" });
    expect(within(panel).getByText("0a1b2c3d (…6789)")).toBeInTheDocument();
    fireEvent.click(within(panel).getByRole("button", { name: "Delete" }));
    expect(await within(panel).findByText("Key deleted.")).toBeInTheDocument();
    expect(remove).toHaveBeenCalledWith(getSession()!.token);
    expect(within(panel).getByText(/^No key is saved\./)).toBeInTheDocument();
  });

  it("replaces the saved key with the one typed", async () => {
    setSession(authResponse());
    vi.spyOn(api, "usage").mockResolvedValue(usage);
    vi.spyOn(api, "savedKeys").mockResolvedValue(withKey);
    const save = vi.spyOn(api, "saveKey").mockResolvedValue({ enabled: true, keys: [{ ...withKey.keys[0]!, last4: "wxyz" }] });
    await renderAt("/account");
    const panel = await screen.findByRole("region", { name: "Saved judge key" });
    fireEvent.click(within(panel).getByRole("button", { name: "Replace" }));
    fireEvent.change(within(panel).getByLabelText("Anthropic judge key"), { target: { value: "  sk-ant-new-wxyz " } });
    fireEvent.click(within(panel).getByRole("button", { name: "Save key" }));
    expect(await within(panel).findByText("0a1b2c3d (…wxyz)")).toBeInTheDocument();
    expect(save).toHaveBeenCalledWith({ api_key: "sk-ant-new-wxyz" }, getSession()!.token);
  });

  it("is not shown where the server saves no keys", async () => {
    setSession(authResponse());
    vi.spyOn(api, "usage").mockResolvedValue(usage);
    const asked = vi.spyOn(api, "savedKeys").mockResolvedValue({ enabled: false, keys: [] });
    await renderAt("/account");
    await waitFor(() => expect(asked).toHaveBeenCalled());
    expect(await screen.findByRole("region", { name: "Notices by mail" })).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Saved judge key" })).not.toBeInTheDocument();
  });
});

describe("sign in and sign up", () => {
  it("signs in, stores the session, and shows the account", async () => {
    const login = vi.spyOn(api, "login").mockResolvedValue(authResponse());
    vi.spyOn(api, "usage").mockResolvedValue(usage);
    await renderAt("/login");
    expect(screen.getByRole("link", { name: "Sign in" })).toHaveAttribute("href", "/login");
    fireEvent.change(screen.getByLabelText("Username"), { target: { value: "alice" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "correct horse battery" } });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    // The account page is a lazy route: its first import can take seconds under a full parallel run.
    expect(await screen.findByRole("heading", { level: 1, name: "alice" }, { timeout: 10_000 })).toBeInTheDocument();
    expect(login).toHaveBeenCalledWith({ username: "alice", password: "correct horse battery" });
    expect(getSession()?.user.username).toBe("alice");
    expect(screen.getByRole("link", { name: "alice" })).toHaveAttribute("href", "/account");
  });

  it("shows the server's reason when sign-in fails and stores nothing", async () => {
    vi.spyOn(api, "login").mockRejectedValue(new ApiError("wrong username or password", 401));
    await renderAt("/login");
    fireEvent.change(screen.getByLabelText("Username"), { target: { value: "alice" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "nope" } });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("wrong username or password");
    expect(getSession()).toBeNull();
  });

  it("sends the key once at sign-up and never stores it", async () => {
    const signup = vi.spyOn(api, "signup").mockResolvedValue(authResponse());
    vi.spyOn(api, "usage").mockResolvedValue(usage);
    await renderAt("/signup?next=/account");
    fireEvent.change(screen.getByLabelText("Username"), { target: { value: "alice" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "correct horse battery" } });
    fireEvent.change(screen.getByLabelText("api.entropic.science key"), { target: { value: "qrk_typed-once" } });
    fireEvent.click(screen.getByRole("button", { name: "Create account" }));
    await screen.findByRole("heading", { level: 1, name: "alice" });
    expect(signup).toHaveBeenCalledWith({ username: "alice", password: "correct horse battery", api_key: "qrk_typed-once" });
    const stored = window.localStorage.getItem(SESSION_STORAGE_KEY) ?? "";
    expect(stored).not.toContain("qrk_typed-once");
    expect(stored).not.toContain("correct horse battery");
  });
});

describe("account page", () => {
  it("asks a signed-out visitor to sign in", async () => {
    await renderAt("/account");
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("You are signed out");
  });

  it("lists the account's runs first, each with its study, state and stops, and links to both", async () => {
    setSession(authResponse());
    vi.spyOn(api, "usage").mockResolvedValue(usage);
    vi.spyOn(api, "myRuns").mockResolvedValue({ runs: [
      { run_id: "run_new", study_id: "s_thesis", study_title: "Prompt or physics: smoke", kind: "full", state: "paused", created_at: "2026-12-14T09:00:00Z", withdrawn: false, open_stops: 1 },
      { run_id: "run_old", study_id: "s_old", study_title: null, kind: "pilot", state: "complete", created_at: "2026-12-01T09:00:00Z", withdrawn: true, open_stops: 0 },
    ] });
    await renderAt("/account");
    const table = (await screen.findByRole("heading", { name: "Your runs" })).closest("section")!;
    const rows = [...table.querySelectorAll("tbody tr")].map((row) => [...row.querySelectorAll("td")].map((cell) => cell.textContent));
    expect(rows.map((cells) => [cells[0], cells[1], cells[2], cells[4]])).toEqual([
      ["Prompt or physics: smoke", "full", "pausedstopped by a check", "run_new"],
      ["s_old", "pilot", "completewithdrawn", "run_old"],
    ]);
    expect(within(table).getByRole("link", { name: "run_new" })).toHaveAttribute("href", "/runs/run_new");
    expect(within(table).getByRole("link", { name: "Prompt or physics: smoke" })).toHaveAttribute("href", "/studies/s_thesis");
    expect(screen.getByRole("link", { name: "Runs" })).toHaveAttribute("href", "/account#runs");
  });

  it("shows the quota and the usage tables", async () => {
    setSession(authResponse());
    vi.spyOn(api, "usage").mockResolvedValue(usage);
    await renderAt("/account");
    const meter = await screen.findByRole("progressbar", { name: "Token quota used" });
    expect(meter).toHaveAttribute("aria-valuenow", "1234567");
    expect(screen.getByText(/of 2,000,000 tokens used/)).toBeInTheDocument();
    expect(screen.getByRole("rowheader", { name: "Quantum (QRNG)" })).toBeInTheDocument();
    expect(screen.getByRole("rowheader", { name: "Seeded PRNG" })).toBeInTheDocument();
    expect(screen.getByRole("rowheader", { name: "Judge" })).toBeInTheDocument();
    expect(screen.getAllByRole("link", { name: "run_abc" })[0]).toHaveAttribute("href", "/runs/run_abc");
    expect(screen.queryByRole("link", { name: "All accounts" })).not.toBeInTheDocument();
  });

  it("splits tokens into QRNG and PRNG, input and output, and prices them", async () => {
    setSession(authResponse());
    vi.spyOn(api, "usage").mockResolvedValue(usage);
    await renderAt("/account");
    const quantum = (await screen.findByRole("rowheader", { name: "Quantum (QRNG)" })).closest("tr")!;
    // 500,000 in at $20 and 120,000 out at $80 per million
    expect([...quantum.querySelectorAll("td")].map((cell) => cell.textContent)).toEqual(["500,000", "120,000", "0", "0", "$19.60"]);
    expect(screen.getAllByRole("columnheader", { name: "QRNG in" }).length).toBeGreaterThan(0);
    expect(screen.queryByRole("columnheader", { name: /Counted/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("columnheader", { name: "Completion" })).not.toBeInTheDocument();
    // judge calls ran on the user's own key: shown, not priced
    expect(screen.getAllByText(/5,433 tokens on your own provider key/).length).toBeGreaterThan(0);
  });

  it("shows what is owed and the payments already recorded", async () => {
    setSession(authResponse());
    vi.spyOn(api, "usage").mockResolvedValue(usage);
    await renderAt("/account");
    // $10.00 + $9.60 + $2.47 + $2.40 of usage, less the $4.00 already paid
    expect(await screen.findByText("$20.47")).toBeInTheDocument();
    expect(screen.getByText(/QRNG \$20 in and \$80 out, PRNG \$5 in and \$20 out/)).toBeInTheDocument();
    expect(screen.getByRole("list", { name: "Payments recorded" })).toHaveTextContent("$4.00 paid (invoice 7)");
  });

  it("lists stored runs and asks for a download", async () => {
    setSession(authResponse());
    vi.spyOn(api, "usage").mockResolvedValue(usage);
    await renderAt("/account");
    expect(await screen.findByText(/Download your finished runs/)).toBeInTheDocument();
    expect(screen.getByText("3.0 GB", { selector: "strong" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Download the data of run_abc" })).toHaveAttribute("href", expect.stringContaining("/studies/s_0123456789ab/bundle.tar.zst"));
  });

  it("says so when the quota is used up", async () => {
    setSession(authResponse());
    vi.spyOn(api, "usage").mockResolvedValue({ ...usage, quota: { limit: 100, used: 140, remaining: 0, exhausted: true } });
    await renderAt("/account");
    expect(await screen.findByText(/The quota is used up/)).toBeInTheDocument();
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "100");
  });

  it("links a different key and shows the new name", async () => {
    const session = setSession(authResponse());
    vi.spyOn(api, "usage").mockResolvedValue(usage);
    const linkKey = vi.spyOn(api, "linkKey").mockResolvedValue({ ...session.user, key_name: "second-key" });
    await renderAt("/account");
    await screen.findByRole("progressbar");
    fireEvent.change(screen.getByLabelText("Link a different api.entropic.science key"), { target: { value: "qrk_another" } });
    fireEvent.click(screen.getByRole("button", { name: "Link key" }));
    expect(await screen.findByText("second-key")).toBeInTheDocument();
    expect(linkKey).toHaveBeenCalledWith({ api_key: "qrk_another" }, session.token);
    expect(screen.getByLabelText("Link a different api.entropic.science key")).toHaveValue("");
  });

  it("changes the password, keeps the new session, and shows the server's refusal", async () => {
    const session = setSession(authResponse());
    vi.spyOn(api, "usage").mockResolvedValue(usage);
    const change = vi.spyOn(api, "changePassword")
      .mockRejectedValueOnce(new ApiError("the current password is wrong", 401))
      .mockResolvedValueOnce({ ...authResponse(), session_token: "qrs_fresh_session" });
    await renderAt("/account");
    await screen.findByRole("progressbar");
    fireEvent.change(screen.getByLabelText("Current password"), { target: { value: "old one" } });
    fireEvent.change(screen.getByLabelText("New password"), { target: { value: "a new long password" } });
    fireEvent.click(screen.getByRole("button", { name: "Change password" }));
    expect(await screen.findByText("the current password is wrong")).toBeInTheDocument();
    expect(getSession()?.token).toBe(session.token);
    fireEvent.click(screen.getByRole("button", { name: "Change password" }));
    expect(await screen.findByText("Password changed. You were signed out everywhere else.")).toBeInTheDocument();
    expect(change).toHaveBeenLastCalledWith({ current_password: "old one", new_password: "a new long password" }, session.token);
    expect(getSession()?.token).toBe("qrs_fresh_session");
  });

  it("saves the address notices go to, shows the server's refusal, and removes the address again", async () => {
    const session = setSession(authResponse());
    vi.spyOn(api, "usage").mockResolvedValue(usage);
    const setEmail = vi.spyOn(api, "setEmail").mockImplementation((body) => body.email === "nonsense@x"
      ? Promise.reject(new ApiError("not an email address", 400))
      : Promise.resolve({ ...session.user, email: body.email }));
    renderAt("/account");
    await screen.findByRole("progressbar");
    const field = screen.getByLabelText("Email address for notices");
    expect(field).toHaveValue("");
    expect(screen.getByRole("button", { name: "Save address" })).toBeDisabled();
    expect(screen.queryByRole("button", { name: "Remove address" })).toBeNull();

    fireEvent.change(field, { target: { value: "nonsense@x" } });
    fireEvent.click(screen.getByRole("button", { name: "Save address" }));
    expect(await screen.findByText("not an email address")).toBeInTheDocument();
    expect(getSession()?.user.email ?? null).toBeNull();

    fireEvent.change(field, { target: { value: " alice@example.org " } });
    fireEvent.click(screen.getByRole("button", { name: "Save address" }));
    expect(await screen.findByText("Notices about your runs go to alice@example.org.")).toBeInTheDocument();
    expect(setEmail).toHaveBeenLastCalledWith({ email: "alice@example.org" }, session.token);
    expect(getSession()?.user.email).toBe("alice@example.org");

    fireEvent.click(screen.getByRole("button", { name: "Remove address" }));
    expect(await screen.findByText("Address removed. No notices are sent to you.")).toBeInTheDocument();
    expect(setEmail).toHaveBeenLastCalledWith({ email: null }, session.token);
    await waitFor(() => expect(screen.getByLabelText("Email address for notices")).toHaveValue(""));
  });

  it("signs out when the server no longer accepts the session", async () => {
    setSession(authResponse());
    vi.spyOn(api, "usage").mockRejectedValue(new ApiError("session is invalid or has expired; sign in again", 401));
    await renderAt("/account");
    expect(await screen.findByRole("heading", { level: 1, name: "You are signed out" })).toBeInTheDocument();
    expect(getSession()).toBeNull();
  });

  it("signs out on request", async () => {
    setSession(authResponse());
    vi.spyOn(api, "usage").mockResolvedValue(usage);
    const logout = vi.spyOn(api, "logout").mockResolvedValue({ ok: true });
    await renderAt("/account");
    fireEvent.click(await screen.findByRole("button", { name: "Sign out" }));
    await waitFor(() => expect(getSession()).toBeNull());
    expect(logout).toHaveBeenCalled();
  });
});

describe("admin page", () => {
  const admin = authResponse({ is_admin: true });
  const listing: AdminUsersResponse = {
    prices: PRICES,
    disk_free_bytes: 1600 * 1024 ** 3,
    disk_total_bytes: 1900 * 1024 ** 3,
    users: [
      { user: admin.user, disabled: false, token_quota: null, quota: { limit: null, used: 0, remaining: null, exhausted: false }, totals: totals(0, 0, 0, 0, 0), outstanding_microusd: 0, storage_bytes: 0 },
      { user: { ...admin.user, user_id: "usr_2", username: "bob", is_admin: false, key_name: "bob-key" }, disabled: false, token_quota: 500, quota: { limit: 500, used: 640, remaining: 0, exhausted: true }, totals: totals(8, 1_000_000, 500_000, 0, 0), outstanding_microusd: 60_000_000, storage_bytes: 5 * 1024 ** 2 },
    ],
  };

  it("picks up an admin flag granted after sign-in", async () => {
    setSession(authResponse());
    vi.spyOn(api, "me").mockResolvedValue(admin.user);
    vi.spyOn(api, "adminUsers").mockResolvedValue(listing);
    await renderAt("/admin");
    expect(await screen.findByRole("heading", { level: 1, name: "All accounts" })).toBeInTheDocument();
    expect(getSession()?.user.is_admin).toBe(true);
  });

  it("signs out everywhere when the server has revoked the session", async () => {
    setSession(authResponse());
    vi.spyOn(api, "me").mockRejectedValue(new ApiError("session is invalid or has expired; sign in again", 401));
    await renderAt("/");
    await waitFor(() => expect(getSession()).toBeNull());
    expect(screen.getByRole("link", { name: "Sign in" })).toBeInTheDocument();
  });

  it("is closed to accounts that are not admins", async () => {
    setSession(authResponse());
    const adminUsers = vi.spyOn(api, "adminUsers");
    await renderAt("/admin");
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Admins only");
    expect(adminUsers).not.toHaveBeenCalled();
  });

  it("lists accounts and saves a new quota", async () => {
    setSession(admin);
    vi.spyOn(api, "adminUsers").mockResolvedValue(listing);
    const update = vi.spyOn(api, "adminUpdateUser").mockResolvedValue(listing.users[1]!);
    await renderAt("/admin");
    expect(await screen.findByRole("rowheader", { name: /bob/ })).toBeInTheDocument();
    expect(screen.getByText("used up")).toBeInTheDocument();
    // No default budget: an account without a limit an admin set says so, not a number.
    const alice = screen.getByRole("rowheader", { name: /alice/ }).closest("tr")!;
    expect(within(alice).getByText("No limit")).toBeInTheDocument();
    expect(screen.getByText("An account has no token limit unless you set one here. Enter a number of tokens to set a limit; leave it empty for no limit.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Disable alice" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Disable bob" }));
    await waitFor(() => expect(update).toHaveBeenCalledWith("usr_2", { disabled: true }, admin.session_token));

    const input = screen.getByLabelText(/Token quota for bob/);
    expect(input).toHaveValue("500");
    fireEvent.change(input, { target: { value: "9000" } });
    fireEvent.submit(input.closest("form")!);
    await waitFor(() => expect(update).toHaveBeenCalledWith("usr_2", { token_quota: 9000 }, admin.session_token));

    fireEvent.change(input, { target: { value: "" } });
    fireEvent.submit(input.closest("form")!);
    await waitFor(() => expect(update).toHaveBeenCalledWith("usr_2", { token_quota: null }, admin.session_token));

    update.mockClear();
    for (const value of ["lots", "0"]) {
      fireEvent.change(input, { target: { value } });
      fireEvent.submit(input.closest("form")!);
      expect(await screen.findByText("A whole number of at least 1, or empty for no limit")).toBeInTheDocument();
    }
    expect(update).not.toHaveBeenCalled();
  });

  it("shows what each account owes and records a payment after a confirm", async () => {
    setSession(admin);
    vi.spyOn(api, "adminUsers").mockResolvedValue(listing);
    const settle = vi.spyOn(api, "adminSettle").mockResolvedValue(listing.users[1]!);
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    await renderAt("/admin");
    const bob = (await screen.findByRole("rowheader", { name: /bob/ })).closest("tr")!;
    expect(bob).toHaveTextContent("$60.00");
    expect(bob).toHaveTextContent("5.0 MB");
    expect(screen.getByText(/1\.6 TB free of 1\.9 TB/)).toBeInTheDocument();
    // an account that owes nothing has no button
    expect(screen.queryByRole("button", { name: "Mark alice as paid" })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Mark bob as paid" }));
    expect(confirm).toHaveBeenCalledWith(expect.stringContaining("bob has paid $60.00"));
    expect(settle).not.toHaveBeenCalled();

    confirm.mockReturnValue(true);
    fireEvent.click(screen.getByRole("button", { name: "Mark bob as paid" }));
    await waitFor(() => expect(settle).toHaveBeenCalledWith("usr_2", {}, admin.session_token));
  });

  it("lists the requests that wait, with their facts, and answers one", async () => {
    setSession(admin);
    vi.spyOn(api, "adminUsers").mockResolvedValue(listing);
    const waiting = { approval_id: "apr_1", action: "start" as const, run_id: "run_big", study_id: "s_1", study_title: "Full study", requester: "taran", note: "the smoke passed", state: "pending" as const, requested_at: "2026-12-14T09:00:00Z", usable: false, estimate_tokens: 10_240_000, stops: [] };
    vi.spyOn(api, "approvals").mockClear().mockResolvedValue({ approvals: [waiting] });
    const decide = vi.spyOn(api, "decideApproval").mockResolvedValue({ ...waiting, state: "approved", usable: true });
    await renderAt("/admin");
    const section = (await screen.findByRole("heading", { name: "Requests" })).closest("section")!;
    const item = await within(section).findByText("the smoke passed");
    const facts = item.closest("li")!;
    expect(facts).toHaveTextContent("taran");
    expect(facts).toHaveTextContent("10,240,000 generated tokens");
    expect(within(facts).getByRole("link", { name: "run_big" })).toHaveAttribute("href", "/runs/run_big");
    fireEvent.change(within(facts).getByLabelText("Your answer to taran"), { target: { value: " go ahead " } });
    fireEvent.click(within(facts).getByRole("button", { name: "Approve" }));
    await waitFor(() => expect(decide).toHaveBeenCalledWith("apr_1", { decision: "approve", note: "go ahead" }, admin.session_token));
    expect(await screen.findByRole("link", { name: /Requests/ })).toHaveAttribute("href", "/admin#requests");
  });

  it("asks for the requests again while the page is open, so a new one shows without a reload", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      setSession(admin);
      vi.spyOn(api, "adminUsers").mockResolvedValue(listing);
      const waiting = { approval_id: "apr_2", action: "resume" as const, run_id: "run_1", study_id: "s_1", study_title: "Smoke", requester: "taran", note: "the engine is back", state: "pending" as const, requested_at: "2026-12-15T09:00:00Z", usable: false, estimate_tokens: null, stops: [] };
      const asked = vi.spyOn(api, "approvals").mockClear().mockResolvedValue({ approvals: [] });
      await renderAt("/admin");
      const section = (await screen.findByRole("heading", { name: "Requests" })).closest("section")!;
      expect(await within(section).findByText("No request is waiting.")).toBeInTheDocument();
      asked.mockResolvedValue({ approvals: [waiting] });
      await vi.advanceTimersByTimeAsync(REQUESTS_REFRESH_MS);
      expect(await within(section).findByText("the engine is back")).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("signs out when an admin change is rejected as unauthenticated", async () => {
    setSession(admin);
    vi.spyOn(api, "me").mockResolvedValue(admin.user);
    vi.spyOn(api, "adminUsers").mockResolvedValue(listing);
    vi.spyOn(api, "adminUpdateUser").mockRejectedValue(new ApiError("session is invalid or has expired; sign in again", 401));
    await renderAt("/admin");
    fireEvent.click(await screen.findByRole("button", { name: "Disable bob" }));
    await waitFor(() => expect(getSession()).toBeNull());
  });
});
