import type {
  AnalyzeResult,
  ArenaEvent,
  ArenaNegotiationRow,
  ArenaPersona,
  ArenaStrategy,
  ArenaSummaryResponse,
  CustomerExplainResponse,
  CustomerSummary,
  DashboardOverview,
  DriftReport,
  InboxItem,
  ModelDiagnostics,
  PlaybookDoc,
  RetentionLogItem,
  TargetingPlan,
  TargetingSimulation,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

const API_KEY_STORAGE = "retentionos_api_key";

function getApiKey(): string {
  return localStorage.getItem(API_KEY_STORAGE) ?? "";
}

function promptForApiKey(): boolean {
  const key = window.prompt("This action requires the RetentionOS API key:");
  if (!key) return false;
  localStorage.setItem(API_KEY_STORAGE, key.trim());
  return true;
}

function withApiKey(init?: RequestInit): RequestInit {
  const key = getApiKey();
  if (!key) return init ?? {};
  return { ...init, headers: { ...(init?.headers ?? {}), "X-API-Key": key } };
}

export interface AuthStatus {
  auth_required: boolean;
  demo_mode: boolean;
  demo_runs_left?: number;
  demo_runs_per_hour?: number;
}

/** EventSource hides HTTP status codes, so ask the server why a stream failed. */
async function explainStreamFailure(fallback: string): Promise<string> {
  try {
    const s: AuthStatus = await (await fetch(`${API_BASE}/auth/status`)).json();
    if (s.demo_mode && s.demo_runs_left === 0) {
      return `Public demo limit reached (${s.demo_runs_per_hour} agent runs per hour per visitor, plus a daily cap). Recorded runs and all other pages stay available.`;
    }
    if (s.auth_required && !getApiKey()) {
      promptForApiKey();
      return "API key required: key saved, please run the agents again.";
    }
  } catch {
    // keep fallback
  }
  return fallback;
}

async function requestJson<T>(path: string, init?: RequestInit, retried = false): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, withApiKey(init));
  if (res.status === 401 && !retried) {
    localStorage.removeItem(API_KEY_STORAGE);
    if (promptForApiKey()) return requestJson<T>(path, init, true);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      // ignore non-JSON body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => requestJson<{ status: string }>("/health"),
  authStatus: () => requestJson<AuthStatus>("/auth/status"),
  overview: () => requestJson<DashboardOverview>("/dashboard/overview"),
  queue: (params: {
    limit?: number;
    offset?: number;
    min_churn_prob?: number;
    min_ltv?: number;
    search?: string;
    contract?: string;
    internet_service?: string;
    ltv_tier?: string;
    retention_status?: string;
  }) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") qs.set(k, String(v));
    });
    return requestJson<{ total: number; items: CustomerSummary[] }>(
      `/customers/queue?${qs.toString()}`
    );
  },
  explainCustomer: (customerId: string) =>
    requestJson<CustomerExplainResponse>(
      `/customers/${encodeURIComponent(customerId)}/explain`
    ),
  inbox: () => requestJson<InboxItem[]>("/retention/inbox"),
  logs: (limit = 50) =>
    requestJson<RetentionLogItem[]>(`/retention/logs?limit=${limit}`),
  playbooks: () => requestJson<PlaybookDoc[]>("/playbook"),
  modelDiagnostics: () => requestJson<ModelDiagnostics>("/models/diagnostics"),
  drift: (scenario: "current" | "price_shock" = "current") =>
    requestJson<DriftReport>(`/models/drift?scenario=${scenario}`),
  targetingPlan: (budget: number, limit = 50) =>
    requestJson<TargetingPlan>(`/targeting/plan?budget=${budget}&limit=${limit}`),
  targetingSimulation: () => requestJson<TargetingSimulation>("/targeting/simulation"),
  arenaPersonas: () => requestJson<ArenaPersona[]>("/arena/personas"),
  arenaSummary: () => requestJson<ArenaSummaryResponse>("/arena/summary"),
  arenaNegotiations: (strategy: ArenaStrategy) =>
    requestJson<ArenaNegotiationRow[]>(`/arena/negotiations?strategy=${strategy}`),
  arenaNegotiation: (customerId: string, strategy: ArenaStrategy) =>
    requestJson<{ customer_id: string; archetype: string; events: ArenaEvent[]; latency_s: number }>(
      `/arena/negotiations/${encodeURIComponent(customerId)}?strategy=${strategy}`
    ),
  streamArena: (
    customerId: string,
    persona: string,
    strategy: ArenaStrategy,
    onEvent: (event: ArenaEvent) => void,
    onError: (detail: string) => void
  ): (() => void) => {
    const key = getApiKey();
    const qs = new URLSearchParams({ persona, strategy });
    if (key) qs.set("api_key", key);
    const source = new EventSource(
      `${API_BASE}/arena/live/${encodeURIComponent(customerId)}?${qs.toString()}`
    );
    for (const type of ["start", "customer", "agent", "blocked"]) {
      source.addEventListener(type, (ev) => onEvent(JSON.parse((ev as MessageEvent).data)));
    }
    source.addEventListener("end", (ev) => {
      onEvent(JSON.parse((ev as MessageEvent).data));
      source.close();
    });
    source.addEventListener("error", (ev) => {
      const data = (ev as MessageEvent).data;
      let detail = "Connection to the negotiation stream failed (check the customer id and API key).";
      if (data) {
        try {
          detail = JSON.parse(data).detail ?? detail;
        } catch {
          // keep default
        }
        source.close();
        onError(detail);
        return;
      }
      source.close();
      explainStreamFailure(detail).then(onError);
    });
    return () => source.close();
  },
  approveThread: (
    threadId: string,
    payload: { approved: boolean; edited_email?: string }
  ) =>
    requestJson<{
      thread_id: string;
      customer_id: string;
      action_id: number;
      approval_status: string;
      final_email: string;
      receipts: import("../types/api").ExecutionReceipt[];
    }>(`/retention/approve/${encodeURIComponent(threadId)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  streamAnalyze: (
    customerId: string,
    handlers: {
      onStarted?: (data: { thread_id: string }) => void;
      onNodeComplete?: (node: string, update: Record<string, unknown>) => void;
      onDone?: (result: AnalyzeResult) => void;
      onError?: (detail: string) => void;
    }
  ): (() => void) => {
    // EventSource cannot send headers, so the key travels as a query parameter.
    const key = getApiKey();
    const qs = key ? `?api_key=${encodeURIComponent(key)}` : "";
    const url = `${API_BASE}/retention/analyze/${encodeURIComponent(customerId)}/stream${qs}`;
    const source = new EventSource(url);

    source.addEventListener("started", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      handlers.onStarted?.(data);
    });
    source.addEventListener("node_complete", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      handlers.onNodeComplete?.(data.node, data.update);
    });
    source.addEventListener("done", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data) as AnalyzeResult;
      source.close();
      handlers.onDone?.(data);
    });
    source.addEventListener("error", (ev) => {
      const msgEvent = ev as MessageEvent;
      if (msgEvent.data) {
        try {
          const parsed = JSON.parse(msgEvent.data);
          handlers.onError?.(parsed.detail || "Stream execution failed.");
        } catch {
          handlers.onError?.("Stream execution failed.");
        }
      } else {
        explainStreamFailure("Connection to the agent stream was interrupted.").then((d) =>
          handlers.onError?.(d)
        );
      }
      source.close();
    });

    return () => source.close();
  },
};
