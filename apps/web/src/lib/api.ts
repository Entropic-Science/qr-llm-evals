import type {
  AnalyseResponse, AdminPasswordReset, AdminUsersResponse, AdminUserUpdate, AdminUserView, AuthResponse, LinkKeyRequest, LoginRequest,
  PasswordChangeRequest, SavedKeysResponse, SaveKeyRequest, SettleRequest, SignupRequest, StorageResponse, UsageResponse, UserView,
  CardsResponse, ConfigParseRequest, ConfigParseResponse, CreateSessionRequest, JudgeCheckRequest, JudgeCheckResponse, EstimatesResponse, LaunchRequest, LaunchResponse,
  ModelsResponse, PreregRenderRequest, PreregRenderResponse, ReadinessRequest, ReadinessResponse,
  RunControlRequest, RunControlResponse, RunKeysRequest, RunKeysResponse, RunView,
  SessionControlRequest, SessionControlResponse, SessionJoinRequest, SessionJoinResponse,
  Questionnaire, SessionPresenceRequest, SessionPresenceResponse, SessionQuestionnaireRequest, SessionView,
  StudyConfig, CardItemsResponse, HealthSummary, MyRunsResponse, WithdrawRequest, WithdrawResponse,
  ApprovalDecision, ApprovalRequest, ApprovalView, ApprovalsResponse,
} from "@qr-evals/contracts";
import { CardItemsResponseSchema, HealthSummarySchema } from "@qr-evals/contracts";
import type { RunAuth } from "./host-token";

/**
 * Where the API is. VITE_API_BASE wins; otherwise a dev server sends /api to its own origin, which Vite
 * proxies to the local backend (vite.config.ts), and only a production build defaults to the public API.
 */
export function apiBase(env: { VITE_API_BASE?: string; DEV?: boolean }): string {
  if (env.VITE_API_BASE) return env.VITE_API_BASE.replace(/\/$/, "");
  return env.DEV ? "" : "https://evals-api.entropic.science";
}
export const API_BASE = apiBase(import.meta.env as { VITE_API_BASE?: string; DEV?: boolean });
export class ApiError extends Error {
  constructor(message: string, readonly status: number, readonly code?: string | null, readonly type?: string | null, readonly param?: string | null) { super(message); this.name = "ApiError"; }
}
type Headers = { bearer?: string; hostToken?: string; observerToken?: string | undefined; observerId?: string };
type ErrorEnvelope = { error?: { message?: string; code?: string | null; type?: string | null; param?: string | null } };

export async function apiFetch<Response, Body = never>(path: string, options: { method?: "GET" | "POST" | "PUT" | "DELETE"; body?: Body; auth?: Headers; signal?: AbortSignal } = {}): Promise<Response> {
  const headers = new globalThis.Headers({ Accept: "application/json" });
  if (options.body !== undefined) headers.set("Content-Type", "application/json");
  if (options.auth?.bearer) headers.set("Authorization", `Bearer ${options.auth.bearer}`);
  if (options.auth?.hostToken) headers.set("X-Host-Token", options.auth.hostToken);
  if (options.auth?.observerToken) headers.set("X-Observer-Token", options.auth.observerToken);
  if (options.auth?.observerId) headers.set("X-Observer-Id", options.auth.observerId);
  const init: RequestInit = { method: options.method ?? (options.body === undefined ? "GET" : "POST"), headers };
  if (options.body !== undefined) init.body = JSON.stringify(options.body);
  if (options.signal) init.signal = options.signal;
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) { let envelope: ErrorEnvelope = {}; try { envelope = await response.json() as ErrorEnvelope; } catch { /* Non-JSON upstream response. */ } throw new ApiError(envelope.error?.message ?? `Request failed with status ${response.status}`, response.status, envelope.error?.code, envelope.error?.type, envelope.error?.param); }
  return await response.json() as Response;
}

export const api = {
  signup: (body: SignupRequest) => apiFetch<AuthResponse, SignupRequest>("/api/auth/signup", { body }),
  login: (body: LoginRequest) => apiFetch<AuthResponse, LoginRequest>("/api/auth/login", { body }),
  logout: (bearer: string) => apiFetch<{ ok: boolean }>("/api/auth/logout", { method: "POST", auth: { bearer } }),
  me: (bearer: string) => apiFetch<UserView>("/api/me", { auth: { bearer } }),
  linkKey: (body: LinkKeyRequest, bearer: string) => apiFetch<UserView, LinkKeyRequest>("/api/me/key", { body, auth: { bearer } }),
  /** Sets, or with `null` removes, the address notices about the account's runs are sent to. */
  changePassword: (body: PasswordChangeRequest, bearer: string) => apiFetch<AuthResponse, PasswordChangeRequest>("/api/me/password", { body, auth: { bearer } }),
  adminResetPassword: (userId: string, body: AdminPasswordReset, bearer: string) => apiFetch<AdminUserView, AdminPasswordReset>(`/api/admin/users/${encodeURIComponent(userId)}/password`, { body, auth: { bearer } }),
  setEmail: (body: { email: string | null }, bearer: string) => apiFetch<UserView, { email: string | null }>("/api/me/email", { body, auth: { bearer } }),
  usage: (bearer: string) => apiFetch<UsageResponse>("/api/me/usage", { auth: { bearer } }),
  /** The judge key the account saved, by fingerprint and last four characters; `enabled` is false where the server saves none. */
  savedKeys: (bearer: string) => apiFetch<SavedKeysResponse>("/api/me/saved-keys", { auth: { bearer } }),
  saveKey: (body: SaveKeyRequest, bearer: string) => apiFetch<SavedKeysResponse, SaveKeyRequest>("/api/me/saved-keys/anthropic", { method: "PUT", body, auth: { bearer } }),
  deleteSavedKey: (bearer: string) => apiFetch<SavedKeysResponse>("/api/me/saved-keys/anthropic", { method: "DELETE", auth: { bearer } }),
  storage: (bearer: string) => apiFetch<StorageResponse>("/api/me/storage", { auth: { bearer } }),
  /** The account's runs, newest first: where a user who closed the tab that launched a run finds it again. */
  myRuns: (bearer: string) => apiFetch<MyRunsResponse>("/api/me/runs", { auth: { bearer } }),
  adminSettle: (userId: string, body: SettleRequest, bearer: string) => apiFetch<AdminUserView, SettleRequest>(`/api/admin/users/${encodeURIComponent(userId)}/settle`, { body, auth: { bearer } }),
  adminUsers: (bearer: string) => apiFetch<AdminUsersResponse>("/api/admin/users", { auth: { bearer } }),
  adminUpdateUser: (userId: string, body: AdminUserUpdate, bearer: string) => apiFetch<AdminUserView, AdminUserUpdate>(`/api/admin/users/${encodeURIComponent(userId)}`, { body, auth: { bearer } }),
  judgeCheck: (body: JudgeCheckRequest, bearer: string) => apiFetch<JudgeCheckResponse, JudgeCheckRequest>("/api/judge/check", { body, auth: { bearer } }),
  parseConfig: (body: ConfigParseRequest, signal?: AbortSignal) => apiFetch<ConfigParseResponse, ConfigParseRequest>("/api/config/parse", signal ? { body, signal } : { body }),
  cards: () => apiFetch<CardsResponse>("/api/cards"),
  /** One page of an eval's prompts as the target model receives them, or why they cannot be listed. The answer is checked against its contract. */
  cardItems: async (cardId: string, page: { offset?: number; limit?: number; told?: CardItemsResponse["told"] } = {}, signal?: AbortSignal): Promise<CardItemsResponse> => {
    const query = new URLSearchParams({ offset: String(page.offset ?? 0), limit: String(page.limit ?? 50) });
    if (page.told) query.set("told", page.told);
    const options = signal ? { signal } : {};
    const parsed = CardItemsResponseSchema.safeParse(await apiFetch<unknown>(`/api/cards/${encodeURIComponent(cardId)}/items?${query.toString()}`, options));
    if (!parsed.success) throw new ApiError("The run service answered with a prompt list this page cannot read.", 502, "contract_mismatch");
    return parsed.data;
  },
  models: () => apiFetch<ModelsResponse>("/api/models"),
  estimates: (body: StudyConfig) => apiFetch<EstimatesResponse, StudyConfig>("/api/estimates", { body }),
  prereg: (body: PreregRenderRequest) => apiFetch<PreregRenderResponse, PreregRenderRequest>("/api/prereg/render", { body }),
  /** The server's readiness check of a study. The answer names the report (`report_id`), and a launch names it back: the server takes no report from a request. */
  readiness: (body: ReadinessRequest, bearer: string) => apiFetch<ReadinessResponse, ReadinessRequest>("/api/readiness", { body, auth: { bearer } }),
  launch: (body: LaunchRequest, bearer: string) => apiFetch<LaunchResponse, LaunchRequest>("/api/runs", { body, auth: { bearer } }),
  /** The run record. With the proofs this browser holds, `can_control` says whether it may act on the run. */
  run: (runId: string, auth: RunAuth = {}) => apiFetch<RunView>(`/api/runs/${encodeURIComponent(runId)}`, { auth }),
  /** What a run folder holds per arm and eval, its stops by a check and the cautions. The answer is checked against its contract. */
  health: async (runId: string, signal?: AbortSignal): Promise<HealthSummary> => {
    const parsed = HealthSummarySchema.safeParse(await apiFetch<unknown>(`/api/runs/${encodeURIComponent(runId)}/health`, signal ? { signal } : {}));
    if (!parsed.success) throw new ApiError("The run service answered with a health summary this page cannot read.", 502, "contract_mismatch");
    return parsed.data;
  },
  /**
   * Starts the analysis of a run on the server; the tables are computed there, from every stored file. A complete
   * run gets its analysis. A paused or aborted run gets a partial one (`partial` in the reply), which is not a result.
   */
  analyseRun: (runId: string, auth: RunAuth) => apiFetch<AnalyseResponse>(`/api/runs/${encodeURIComponent(runId)}/analyse`, { method: "POST", auth }),
  controlRun: (runId: string, body: RunControlRequest, auth: RunAuth) => apiFetch<RunControlResponse, RunControlRequest>(`/api/runs/${encodeURIComponent(runId)}/control`, { body, auth }),
  supplyKeys: (runId: string, body: RunKeysRequest, auth: RunAuth) => apiFetch<RunKeysResponse, RunKeysRequest>(`/api/runs/${encodeURIComponent(runId)}/keys`, { body, auth }),
  /** Asks an admin to allow one action on the signed-in account's own run. */
  requestApproval: (body: ApprovalRequest, bearer: string) => apiFetch<ApprovalView, ApprovalRequest>("/api/approvals", { body, auth: { bearer } }),
  /** The account's own requests; for an admin, everybody's. */
  approvals: (bearer: string, filter: { runId?: string; state?: ApprovalView["state"] } = {}) => {
    const query = new URLSearchParams();
    if (filter.runId) query.set("run_id", filter.runId);
    if (filter.state) query.set("state", filter.state);
    const suffix = query.size ? `?${query.toString()}` : "";
    return apiFetch<ApprovalsResponse>(`/api/approvals${suffix}`, { auth: { bearer } });
  },
  decideApproval: (approvalId: string, body: ApprovalDecision, bearer: string) => apiFetch<ApprovalView, ApprovalDecision>(`/api/approvals/${encodeURIComponent(approvalId)}/decision`, { body, auth: { bearer } }),
  cancelApproval: (approvalId: string, bearer: string) => apiFetch<ApprovalView>(`/api/approvals/${encodeURIComponent(approvalId)}/cancel`, { method: "POST", auth: { bearer } }),
  /** Withdraws a run from its study: it stays stored and listed, marked withdrawn, and is never analysed again. */
  withdraw: (studyId: string, body: WithdrawRequest, auth: RunAuth) => apiFetch<WithdrawResponse, WithdrawRequest>(`/api/studies/${encodeURIComponent(studyId)}/withdraw`, { body, auth }),
  /** The host observes too: with the observer token this browser already holds, the host keeps the observer ID of the earlier sitting. */
  createSession: (runId: string, body: CreateSessionRequest, hostToken: string, observerToken?: string) => apiFetch<SessionView, CreateSessionRequest>(`/api/runs/${encodeURIComponent(runId)}/sessions`, { body, auth: { hostToken, observerToken } }),
  controlSession: (sessionId: string, body: SessionControlRequest, hostToken: string) => apiFetch<SessionControlResponse, SessionControlRequest>(`/api/sessions/${encodeURIComponent(sessionId)}/control`, { body, auth: { hostToken } }),
  /** Joins a session. The answer carries the observer token every later request of this observer presents. */
  joinSession: (sessionId: string, body: SessionJoinRequest, observerToken?: string) => apiFetch<SessionJoinResponse, SessionJoinRequest>(`/api/sessions/${encodeURIComponent(sessionId)}/join`, { body, auth: { observerToken } }),
  /** An observer's own heartbeat or departure; the answer lists who is present. */
  presence: (sessionId: string, body: SessionPresenceRequest, observerToken: string) => apiFetch<SessionPresenceResponse, SessionPresenceRequest>(`/api/sessions/${encodeURIComponent(sessionId)}/presence`, { body, auth: { observerToken } }),
  /** The host marks an observer as having left. The host can do nothing else in an observer's name. */
  markObserverLeft: (sessionId: string, observerId: string, hostToken: string) => apiFetch<SessionPresenceResponse, SessionPresenceRequest>(`/api/sessions/${encodeURIComponent(sessionId)}/presence`, { body: { left: true }, auth: { hostToken, observerId } }),
  questionnaire: (sessionId: string, body: SessionQuestionnaireRequest, observerToken: string) => apiFetch<Questionnaire, SessionQuestionnaireRequest>(`/api/sessions/${encodeURIComponent(sessionId)}/questionnaire`, { body, auth: { observerToken } }),
};

export const RUN_EVENT_TYPES = ["run.state", "run.progress", "sample.started", "sample.delta", "sample.finished", "taint", "session.state", "session.timer", "observer.presence", "analysis.progress", "quota.exhausted", "check.stopped", "error", "resync"] as const;
export type RunEventType = typeof RUN_EVENT_TYPES[number];
export interface RunEvent<T = unknown> { id?: string; type: RunEventType; data: T }
export interface ResyncData { reason?: string; dropped?: number }
/** The states that end a run's event stream: the server sends the state and closes (`TERMINAL_STATES` in `api/registry.py`). */
export const TERMINAL_RUN_STATES: readonly string[] = ["complete", "aborted"];
export function isTerminalRunState(state: unknown): boolean { return typeof state === "string" && TERMINAL_RUN_STATES.includes(state); }

export interface OpenEventsOptions {
  onEvent: (event: RunEvent) => void;
  onResync: (event: RunEvent<ResyncData>) => void;
  /** The stream is connected. `again` is true after an interruption: what was sent meanwhile was not received. */
  onOpen?: (again: boolean) => void;
  /** The connection was lost. The next attempt follows by itself. */
  onError?: () => void;
  /** The run reached a state that ends its stream. Nothing more is sent and nothing connects again. */
  onEnd?: () => void;
}

/** The first wait before this module connects again, doubled after every failure up to the longest. */
export const RECONNECT_MIN_MS = 3_000;
export const RECONNECT_MAX_MS = 30_000;
/** `EventSource.CLOSED`: the browser has given up on the connection. */
const SOURCE_CLOSED = 2;

/**
 * The event stream of a run, until the returned function is called or the run ends.
 *
 * The route is open and takes no token: nothing that identifies the host is put in the address, where every proxy
 * would log it. A run that is complete or aborted gets its state and then the end of the stream, which a browser
 * takes for a lost connection and answers by connecting again, for ever. So the stream is closed here when that
 * state arrives. A browser also gives up for good when the server answers with an HTTP error (the tunnel does
 * while the backend restarts), and then the next attempt is made here.
 */
export function openEvents(runId: string, options: OpenEventsOptions): () => void {
  const url = `${API_BASE}/api/runs/${encodeURIComponent(runId)}/events`;
  let source: EventSource | undefined;
  let retry: ReturnType<typeof setTimeout> | undefined;
  let wait = RECONNECT_MIN_MS;
  let interrupted = false;
  let stopped = false;
  const stop = () => { stopped = true; if (retry !== undefined) clearTimeout(retry); source?.close(); };
  const connect = () => {
    retry = undefined;
    const current = new EventSource(url);
    source = current;
    current.addEventListener("open", () => { if (stopped) return; wait = RECONNECT_MIN_MS; options.onOpen?.(interrupted); interrupted = false; });
    for (const type of RUN_EVENT_TYPES) current.addEventListener(type, (raw) => {
      const message = raw as MessageEvent<string>;
      // The runner's own event is named "error", as the browser's event for a lost connection is. Only the first has data.
      if (stopped || typeof message.data !== "string") return;
      let data: unknown = message.data;
      try { data = JSON.parse(message.data) as unknown; } catch { /* Plain text events remain plain text. */ }
      const event: RunEvent = { type, data };
      if (message.lastEventId) event.id = message.lastEventId;
      if (type === "resync") options.onResync(event as RunEvent<ResyncData>); else options.onEvent(event);
      if (type === "run.state" && typeof data === "object" && data !== null && isTerminalRunState((data as { state?: unknown }).state)) { stop(); options.onEnd?.(); }
    });
    current.addEventListener("error", (raw) => {
      if (stopped || typeof (raw as MessageEvent).data === "string") return;
      interrupted = true;
      options.onError?.();
      if (current.readyState !== SOURCE_CLOSED) return;
      retry = setTimeout(connect, wait);
      wait = Math.min(wait * 2, RECONNECT_MAX_MS);
    });
  };
  connect();
  return stop;
}
