import { useEffect, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  CheckSquare,
  Coins,
  History,
  LayoutDashboard,
  Loader2,
  Radio,
  SearchCheck,
  Swords,
  Users,
} from "lucide-react";
import { api } from "./lib/api";
import InboxPage from "./pages/InboxPage";
import InvestigatePage from "./pages/InvestigatePage";
import LogsPage from "./pages/LogsPage";
import ModelMetricsPage from "./pages/ModelMetricsPage";
import OverviewPage from "./pages/OverviewPage";
import PlaybooksPage from "./pages/PlaybooksPage";
import QueuePage from "./pages/QueuePage";
import TargetingPage from "./pages/TargetingPage";
import ArenaPage from "./pages/ArenaPage";
import type { AgentRunSession, NavTab } from "./types/api";

const NAV_ITEMS: Array<{ id: NavTab; label: string; icon: typeof LayoutDashboard }> = [
  { id: "overview", label: "Executive Overview", icon: LayoutDashboard },
  { id: "queue", label: "High-Risk Queue", icon: Users },
  { id: "targeting", label: "Budget Planner", icon: Coins },
  { id: "investigate", label: "Customer Investigation", icon: SearchCheck },
  { id: "inbox", label: "Approval Inbox", icon: CheckSquare },
  { id: "arena", label: "Negotiation Arena", icon: Swords },
  { id: "logs", label: "Audit Logs", icon: History },
  { id: "models", label: "ML Model Metrics", icon: BarChart3 },
  { id: "playbooks", label: "Retention Playbooks", icon: BookOpen },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("overview");
  const [selectedCustomerId, setSelectedCustomerId] = useState<string>("3606-TWKGI");
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [pendingCount, setPendingCount] = useState<number>(0);

  // Persistent per-customer SSE runs & state (survives tab switches)
  const [agentRuns, setAgentRuns] = useState<Record<string, AgentRunSession>>({});
  const activeStreamsRef = useRef<Record<string, () => void>>({});

  const refreshGlobalStatus = async () => {
    try {
      await api.health();
      setBackendOnline(true);
      const inbox = await api.inbox();
      setPendingCount(inbox.length);
    } catch {
      setBackendOnline(false);
    }
  };

  const loadNextUnactioned = async () => {
    try {
      const q = await api.queue({ retention_status: "unactioned", limit: 1 });
      if (q.items.length > 0) {
        setSelectedCustomerId(q.items[0].customer_id);
      }
    } catch {
      // ignore if backend offline
    }
  };

  useEffect(() => {
    void loadNextUnactioned();
    return () => {
      Object.values(activeStreamsRef.current).forEach((close) => close());
    };
  }, []);

  useEffect(() => {
    void refreshGlobalStatus();
  }, [activeTab]);

  const updateRun = (
    customerId: string,
    updater: (prev: AgentRunSession) => AgentRunSession
  ) => {
    setAgentRuns((prev) => {
      const base: AgentRunSession = prev[customerId] ?? {
        streaming: false,
        streamError: null,
        stepStatus: { analyst: "idle", strategist: "idle", critic: "idle" },
        liveState: null,
        finalResult: null,
        editedEmail: "",
      };
      return { ...prev, [customerId]: updater(base) };
    });
  };

  const startAgentStream = (customerId: string) => {
    activeStreamsRef.current[customerId]?.();

    setAgentRuns((prev) => ({
      ...prev,
      [customerId]: {
        streaming: true,
        streamError: null,
        stepStatus: { analyst: "running", strategist: "idle", critic: "idle" },
        liveState: {},
        finalResult: null,
        editedEmail: "",
      },
    }));

    activeStreamsRef.current[customerId] = api.streamAnalyze(customerId, {
      onNodeComplete: (node, update) => {
        updateRun(customerId, (curr) => {
          const nextStepStatus = { ...curr.stepStatus };
          if (node === "behavioral_analyst") {
            nextStepStatus.analyst = "done";
            nextStepStatus.strategist = "running";
          } else if (node === "retention_strategist") {
            nextStepStatus.analyst = "done";
            nextStepStatus.strategist = "done";
            nextStepStatus.critic = "running";
          } else if (node === "critic_guardrail") {
            const passed = Boolean(update.guardrail_passed);
            const retries = Number(update.retry_count ?? 0);
            if (!passed && retries < 2) {
              nextStepStatus.strategist = "running";
              nextStepStatus.critic = "idle";
            } else {
              nextStepStatus.critic = "done";
            }
          }
          return {
            ...curr,
            liveState: { ...(curr.liveState ?? {}), ...update },
            stepStatus: nextStepStatus,
            editedEmail:
              typeof update.email_draft === "string"
                ? update.email_draft
                : curr.editedEmail,
          };
        });
      },
      onDone: (result) => {
        delete activeStreamsRef.current[customerId];
        updateRun(customerId, (curr) => ({
          ...curr,
          streaming: false,
          finalResult: result,
          liveState: result.state,
          editedEmail: result.state.final_email || result.state.email_draft || "",
          stepStatus: { analyst: "done", strategist: "done", critic: "done" },
        }));
        void refreshGlobalStatus();
      },
      onError: (detail) => {
        delete activeStreamsRef.current[customerId];
        updateRun(customerId, (curr) => ({
          ...curr,
          streaming: false,
          streamError: detail,
          stepStatus: {
            analyst: curr.stepStatus.analyst === "running" ? "error" : curr.stepStatus.analyst,
            strategist:
              curr.stepStatus.strategist === "running" ? "error" : curr.stepStatus.strategist,
            critic: curr.stepStatus.critic === "running" ? "error" : curr.stepStatus.critic,
          },
        }));
      },
    });
  };

  const submitHitlDecision = async (customerId: string, approved: boolean) => {
    const session = agentRuns[customerId];
    if (!session?.finalResult) return;
    const res = await api.approveThread(session.finalResult.thread_id, {
      approved,
      edited_email: session.editedEmail,
    });
    updateRun(customerId, (curr) => ({
      ...curr,
      finalResult: curr.finalResult
        ? {
            ...curr.finalResult,
            paused_for_approval: false,
            action_id: res.action_id,
            receipts: res.receipts,
            state: {
              ...curr.finalResult.state,
              approval_status: res.approval_status,
              final_email: res.final_email,
            },
          }
        : null,
      liveState: {
        ...(curr.liveState ?? {}),
        approval_status: res.approval_status,
        final_email: res.final_email,
      },
    }));
    await refreshGlobalStatus();
  };

  const activeRunCount = Object.values(agentRuns).filter((r) => r.streaming).length;

  return (
    <div className="flex min-h-screen bg-slate-950 text-slate-100">
      {/* Persistent Left Navigation */}
      <aside className="flex w-64 shrink-0 flex-col border-r border-slate-800 bg-slate-900/70">
        <div className="flex items-center gap-3 border-b border-slate-800 px-5 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-600 text-white shadow-sm">
            <Radio className="h-5 w-5" />
          </div>
          <div>
            <p className="text-sm font-semibold tracking-tight text-white">RetentionOS</p>
            <p className="text-xs text-slate-400">ML + LangGraph Platform</p>
          </div>
        </div>

        <nav className="flex-1 space-y-1 p-3">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`flex w-full items-center justify-between rounded-lg px-3 py-2.5 text-sm font-medium transition ${
                  active
                    ? "bg-indigo-600/20 text-indigo-300 ring-1 ring-indigo-500/40"
                    : "text-slate-400 hover:bg-slate-800/70 hover:text-slate-200"
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="h-4 w-4" />
                  {item.label}
                </span>
                {item.id === "investigate" && activeRunCount > 0 && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-indigo-500/20 px-2 py-0.5 text-xs font-semibold text-indigo-300">
                    <Loader2 className="h-3 w-3 animate-spin" />
                    {activeRunCount}
                  </span>
                )}
                {item.id === "inbox" && pendingCount > 0 && (
                  <span className="rounded-full bg-amber-500/20 px-2 py-0.5 text-xs font-semibold text-amber-300 ring-1 ring-amber-500/40">
                    {pendingCount}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="border-t border-slate-800 p-4">
          <div className="flex items-center justify-between rounded-lg bg-slate-950/70 px-3 py-2 text-xs">
            <span className="flex items-center gap-2 text-slate-400">
              <Activity className="h-3.5 w-3.5" />
              FastAPI Engine
            </span>
            <span
              className={`font-medium ${
                backendOnline === true
                  ? "text-emerald-400"
                  : backendOnline === false
                    ? "text-rose-400"
                    : "text-slate-400"
              }`}
            >
              {backendOnline === true ? "Online" : backendOnline === false ? "Offline" : "..."}
            </span>
          </div>
        </div>
      </aside>

      {/* Main Content Shell */}
      <main className="flex-1 overflow-y-auto p-6 lg:p-8">
        <div className="mx-auto max-w-7xl">
          <DemoBanner />
          {activeTab === "overview" && <OverviewPage onNavigate={setActiveTab} />}
          {activeTab === "queue" && (
            <QueuePage
              onInvestigate={(cid) => {
                setSelectedCustomerId(cid);
                setActiveTab("investigate");
              }}
            />
          )}
          {activeTab === "investigate" && (
            <InvestigatePage
              customerId={selectedCustomerId}
              runSession={agentRuns[selectedCustomerId]}
              onSelectCustomer={setSelectedCustomerId}
              onStartRun={() => startAgentStream(selectedCustomerId)}
              onUpdateEditedEmail={(text) =>
                updateRun(selectedCustomerId, (curr) => ({ ...curr, editedEmail: text }))
              }
              onSubmitHitl={(approved) => submitHitlDecision(selectedCustomerId, approved)}
              onNextUnactioned={() => void loadNextUnactioned()}
            />
          )}
          {activeTab === "inbox" && (
            <InboxPage
              onInvestigate={(cid) => {
                setSelectedCustomerId(cid);
                setActiveTab("investigate");
              }}
              onRefreshStatus={() => void refreshGlobalStatus()}
            />
          )}
          {activeTab === "logs" && <LogsPage />}
          {activeTab === "targeting" && (
            <TargetingPage
              onInvestigate={(cid) => {
                setSelectedCustomerId(cid);
                setActiveTab("investigate");
              }}
            />
          )}
          {activeTab === "arena" && <ArenaPage />}
          {activeTab === "models" && <ModelMetricsPage />}
          {activeTab === "playbooks" && <PlaybooksPage />}
        </div>
      </main>
    </div>
  );
}

function DemoBanner() {
  const [status, setStatus] = useState<{ demo_mode: boolean; demo_runs_per_hour?: number } | null>(null);
  const [hidden, setHidden] = useState(false);
  useEffect(() => {
    api.authStatus().then(setStatus).catch(() => setStatus(null));
  }, []);
  if (!status?.demo_mode || hidden) return null;
  return (
    <div className="mb-6 flex items-start justify-between gap-4 rounded-xl border border-indigo-500/30 bg-indigo-500/10 px-4 py-3 text-sm text-indigo-100">
      <p>
        <span className="font-semibold">Live public demo.</span> Pick a customer in the Risk Queue and run the
        agents, or start a live negotiation in the Arena ({status.demo_runs_per_hour} runs per hour per
        visitor). Customers are synthetic, and approvals only produce dry-run receipts: no real email is sent.
      </p>
      <button onClick={() => setHidden(true)} className="text-indigo-300 hover:text-white" aria-label="Dismiss">
        &times;
      </button>
    </div>
  );
}
