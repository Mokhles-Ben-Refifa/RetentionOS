import { useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Loader2,
  Play,
  ShieldAlert,
  ShieldCheck,
  Ticket,
  Wrench,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { RiskBadge, StatusBadge } from "../components/Badges";
import { api } from "../lib/api";
import type { AgentRunSession, CustomerExplainResponse } from "../types/api";

interface InvestigatePageProps {
  customerId: string;
  runSession?: AgentRunSession;
  onSelectCustomer: (customerId: string) => void;
  onStartRun: () => void;
  onUpdateEditedEmail: (text: string) => void;
  onSubmitHitl: (approved: boolean) => Promise<void>;
  onNextUnactioned: () => void;
}

const DEFAULT_SESSION: AgentRunSession = {
  streaming: false,
  streamError: null,
  stepStatus: { analyst: "idle", strategist: "idle", critic: "idle" },
  liveState: null,
  finalResult: null,
  editedEmail: "",
};

export default function InvestigatePage({
  customerId,
  runSession,
  onSelectCustomer,
  onStartRun,
  onUpdateEditedEmail,
  onSubmitHitl,
  onNextUnactioned,
}: InvestigatePageProps) {
  const [lookupInput, setLookupInput] = useState<string>(customerId);
  const [explain, setExplain] = useState<CustomerExplainResponse | null>(null);
  const [loadingExplain, setLoadingExplain] = useState<boolean>(true);
  const [explainError, setExplainError] = useState<string | null>(null);

  const [showPolicies, setShowPolicies] = useState<boolean>(false);
  const [submittingHitl, setSubmittingHitl] = useState<boolean>(false);
  const [hitlError, setHitlError] = useState<string | null>(null);

  const session = runSession ?? DEFAULT_SESSION;
  const { streaming, streamError, stepStatus, liveState, finalResult, editedEmail } = session;

  const refreshExplain = () => {
    setLoadingExplain(true);
    setExplainError(null);
    api
      .explainCustomer(customerId)
      .then((res) => setExplain(res))
      .catch((e: Error) => {
        setExplain(null);
        setExplainError(e.message);
      })
      .finally(() => setLoadingExplain(false));
  };

  useEffect(() => {
    setLookupInput(customerId);
    setHitlError(null);
    refreshExplain();
  }, [customerId]);

  useEffect(() => {
    if (finalResult && !finalResult.paused_for_approval) {
      api
        .explainCustomer(customerId)
        .then((res) => setExplain(res))
        .catch(() => {});
    }
  }, [customerId, finalResult?.action_id, finalResult?.paused_for_approval]);

  const handleHitlDecision = async (approved: boolean) => {
    setSubmittingHitl(true);
    setHitlError(null);
    try {
      await onSubmitHitl(approved);
    } catch (e) {
      setHitlError((e as Error).message);
    } finally {
      setSubmittingHitl(false);
    }
  };

  const shapChartData = (explain?.all_drivers ?? [])
    .slice(0, 10)
    .map((d) => ({
      label: `${d.feature} = ${d.value}`,
      impact: d.shap_impact,
    }))
    .reverse();

  return (
    <div className="space-y-6">
      {/* Header & Quick Customer Lookup */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-white">
            Customer Investigation &amp; Live Agent Stream
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Inspect SHAP churn attributions, support tickets, and real-time LangGraph retention execution.
          </p>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (lookupInput.trim()) onSelectCustomer(lookupInput.trim());
          }}
          className="flex items-center gap-2"
        >
          <input
            type="text"
            value={lookupInput}
            onChange={(e) => setLookupInput(e.target.value)}
            placeholder="Customer ID (e.g. 3606-TWKGI)"
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-sm text-white focus:border-indigo-500 focus:outline-none"
          />
          <button
            type="submit"
            className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-sm font-medium text-slate-200 hover:bg-slate-700"
          >
            Load
          </button>
        </form>
      </div>

      {explainError && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-300">
          {explainError}
        </div>
      )}

      {loadingExplain ? (
        <div className="h-64 animate-pulse rounded-xl border border-slate-800 bg-slate-900/60" />
      ) : (
        explain && (
          <>
            {explain.latest_retention && (
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 text-sm text-amber-200">
                <div>
                  <span className="font-semibold">
                    Already Actioned ({explain.latest_retention.status.replace(/_/g, " ").toUpperCase()}):
                  </span>{" "}
                  {explain.latest_retention.recommended_action} ($
                  {explain.latest_retention.discount_cost.toFixed(2)}) logged on{" "}
                  {new Date(explain.latest_retention.created_at).toLocaleString()}.
                </div>
                <button
                  onClick={onNextUnactioned}
                  className="rounded-lg bg-amber-500/20 px-3 py-1.5 text-xs font-semibold text-amber-100 ring-1 ring-amber-400/40 hover:bg-amber-500/30"
                >
                  Next Unactioned Customer &rarr;
                </button>
              </div>
            )}

            {/* Customer Profile & KPI Row */}
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium uppercase text-slate-400">
                    Predicted Churn Risk
                  </span>
                  <RiskBadge prob={explain.churn_probability} />
                </div>
                <p className="mt-2 text-3xl font-bold text-white">
                  {(explain.churn_probability * 100).toFixed(1)}%
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  {String(explain.profile.contract)} &bull; {String(explain.profile.tenure_months)} mo tenure
                </p>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
                <span className="text-xs font-medium uppercase text-slate-400">
                  Predicted 12m Realized LTV
                </span>
                <p className="mt-2 text-3xl font-bold text-sky-300">
                  ${explain.predicted_ltv.toFixed(2)}
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  Monthly bill: ${Number(explain.profile.monthly_charges).toFixed(2)}/mo &bull;{" "}
                  {String(explain.profile.internet_service)}
                </p>
                {explain.active_adjustment && (
                  <p className="mt-1.5 text-xs font-medium text-emerald-300">
                    Active Offer: ${explain.active_adjustment.effective_monthly_charges.toFixed(2)}/mo
                    {explain.active_adjustment.credit_amount > 0
                      ? ` ($${explain.active_adjustment.credit_amount.toFixed(2)} credit)`
                      : explain.active_adjustment.monthly_savings > 0
                        ? ` (-$${explain.active_adjustment.monthly_savings.toFixed(2)}/mo for ${explain.active_adjustment.promo_months}m)`
                        : ""}
                  </p>
                )}
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
                <span className="text-xs font-medium uppercase text-slate-400">
                  Max Allowed Retention Budget (25% LTV)
                </span>
                <p className="mt-2 text-3xl font-bold text-emerald-300">
                  ${explain.max_retention_budget.toFixed(2)}
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  Payment: {String(explain.profile.payment_method)}
                </p>
              </div>
            </div>

            {/* SHAP Chart & Support Tickets */}
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 lg:col-span-2">
                <h2 className="text-sm font-semibold text-white">
                  Top 10 SHAP Feature Attributions
                </h2>
                <p className="mb-3 text-xs text-slate-400">
                  Red bars push risk higher; blue bars protect retention.
                </p>
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={shapChartData}
                      layout="vertical"
                      margin={{ top: 5, right: 24, left: 10, bottom: 5 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                      <YAxis
                        type="category"
                        dataKey="label"
                        width={195}
                        stroke="#cbd5e1"
                        fontSize={11}
                      />
                      <ReferenceLine x={0} stroke="#475569" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#0f172a",
                          borderColor: "#334155",
                          borderRadius: "8px",
                          color: "#f8fafc",
                        }}
                      />
                      <Bar dataKey="impact" name="SHAP Impact" radius={[0, 4, 4, 0]}>
                        {shapChartData.map((entry, idx) => (
                          <Cell
                            key={idx}
                            fill={entry.impact >= 0 ? "#f43f5e" : "#38bdf8"}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
                    <Ticket className="h-4 w-4 text-indigo-400" />
                    Support Tickets ({explain.tickets.length})
                  </h2>
                </div>
                {explain.tickets.length === 0 ? (
                  <p className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 text-xs text-slate-400">
                    No support tickets recorded for this subscriber.
                  </p>
                ) : (
                  <div className="space-y-3">
                    {explain.tickets.map((t) => (
                      <div
                        key={t.ticket_id}
                        className="rounded-lg border border-slate-800 bg-slate-950/70 p-3.5 text-xs"
                      >
                        <div className="mb-2 flex items-center justify-between gap-2">
                          <StatusBadge status={t.status} />
                          <span className="font-mono text-slate-400">
                            {t.category} &bull; {t.hours_open}h open
                          </span>
                        </div>
                        <p className="leading-relaxed text-slate-200">{t.description}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* Live Multi-Agent Execution Panel */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6">
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
                <div>
                  <h2 className="text-lg font-semibold text-white">
                    Multi-Agent Retention Pipeline (Live SSE)
                  </h2>
                  <p className="text-xs text-slate-400">
                    Streams each LangGraph node in real time: Analyst &rarr; Strategist (RAG) &rarr; Critic Guardrail.
                  </p>
                </div>
                <button
                  onClick={onStartRun}
                  disabled={streaming}
                  className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-indigo-500 disabled:opacity-50"
                >
                  {streaming ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Running Agents...
                    </>
                  ) : (
                    <>
                      <Play className="h-4 w-4" />
                      Run Retention Agents
                    </>
                  )}
                </button>
              </div>

              {/* Live Step Progress Indicators */}
              <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-3">
                {[
                  { key: "analyst" as const, title: "1. Behavioral Analyst" },
                  { key: "strategist" as const, title: "2. Retention Strategist (RAG)" },
                  { key: "critic" as const, title: "3. Copywriter & Guardrail" },
                ].map((step) => {
                  const st = stepStatus[step.key];
                  return (
                    <div
                      key={step.key}
                      className={`flex items-center gap-2.5 rounded-lg border px-3.5 py-2.5 text-xs font-medium ${
                        st === "done"
                          ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                          : st === "running"
                            ? "border-indigo-500/50 bg-indigo-500/15 text-indigo-200"
                            : st === "error"
                              ? "border-rose-500/40 bg-rose-500/10 text-rose-300"
                              : "border-slate-800 bg-slate-950/60 text-slate-400"
                      }`}
                    >
                      {st === "running" ? (
                        <Loader2 className="h-4 w-4 animate-spin" />
                      ) : st === "done" ? (
                        <CheckCircle2 className="h-4 w-4" />
                      ) : st === "error" ? (
                        <AlertCircle className="h-4 w-4" />
                      ) : (
                        <span className="h-2 w-2 rounded-full bg-slate-600" />
                      )}
                      {step.title}
                    </div>
                  );
                })}
              </div>

              {(streamError || hitlError) && (
                <div className="mt-4 rounded-lg border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-300">
                  {streamError || hitlError}
                </div>
              )}

              {/* Live Streamed Agent Results */}
              {liveState && Object.keys(liveState).length > 0 && (
                <div className="mt-6 space-y-5">
                  {liveState.analyst_summary && (
                    <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-indigo-300">
                        Analyst Root-Cause Diagnosis
                      </h3>
                      <div className="mt-2 whitespace-pre-line text-sm leading-relaxed text-slate-200">
                        {liveState.analyst_summary}
                      </div>
                    </div>
                  )}

                  {liveState.proposed_action && (
                    <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 space-y-3">
                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <div>
                          <span className="text-xs font-semibold uppercase tracking-wider text-indigo-300">
                            Proposed Retention Intervention
                          </span>
                          <p className="mt-1 text-lg font-semibold text-white">
                            {liveState.proposed_action}
                          </p>
                        </div>
                        <div className="flex flex-wrap gap-4 text-sm">
                          <div>
                            <span className="text-xs text-slate-400">Discount</span>
                            <p className="font-mono font-semibold text-slate-100">
                              {Math.round((liveState.discount_pct ?? 0) * 100)}% &times;{" "}
                              {liveState.promo_months ?? 0}m
                            </p>
                          </div>
                          <div>
                            <span className="text-xs text-slate-400">Concession Cost</span>
                            <p className="font-mono font-semibold text-amber-300">
                              ${(liveState.discount_cost ?? 0).toFixed(2)}
                            </p>
                          </div>
                          <div>
                            <span className="text-xs text-slate-400">Tier-2 Escalation</span>
                            <p className="font-mono font-semibold text-slate-100">
                              {liveState.escalate_engineering ? "YES" : "NO"}
                            </p>
                          </div>
                        </div>
                      </div>

                      {liveState.strategist_reasoning && (
                        <p className="text-sm leading-relaxed text-slate-300">
                          <span className="font-semibold text-slate-100">Reasoning: </span>
                          {liveState.strategist_reasoning}
                        </p>
                      )}

                      {liveState.escalation_note && (
                        <div className="flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200">
                          <Wrench className="mt-0.5 h-4 w-4 shrink-0" />
                          <div>
                            <span className="font-semibold">Engineering Escalation Note: </span>
                            {liveState.escalation_note}
                          </div>
                        </div>
                      )}

                      {liveState.retrieved_policies && liveState.retrieved_policies.length > 0 && (
                        <div>
                          <button
                            onClick={() => setShowPolicies((s) => !s)}
                            className="inline-flex items-center gap-1.5 text-xs font-medium text-indigo-300 hover:text-indigo-200"
                          >
                            {showPolicies ? (
                              <ChevronUp className="h-3.5 w-3.5" />
                            ) : (
                              <ChevronDown className="h-3.5 w-3.5" />
                            )}
                            {showPolicies ? "Hide" : "View"} Retrieved Playbook Citations (
                            {liveState.retrieved_policies.length})
                          </button>
                          {showPolicies && (
                            <div className="mt-2 space-y-2">
                              {liveState.retrieved_policies.map((p, idx) => (
                                <pre
                                  key={idx}
                                  className="whitespace-pre-wrap rounded-lg border border-slate-800 bg-slate-900 p-3 font-sans text-xs text-slate-300"
                                >
                                  {p}
                                </pre>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )}

                  {liveState.guardrail_feedback && (
                    <div
                      className={`flex items-center justify-between rounded-lg border p-3.5 text-sm ${
                        liveState.guardrail_passed
                          ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
                          : "border-rose-500/40 bg-rose-500/10 text-rose-200"
                      }`}
                    >
                      <span className="flex items-center gap-2 font-medium">
                        {liveState.guardrail_passed ? (
                          <ShieldCheck className="h-4 w-4" />
                        ) : (
                          <ShieldAlert className="h-4 w-4" />
                        )}
                        Guardrail: {liveState.guardrail_feedback}
                      </span>
                      <span className="font-mono text-xs">
                        Retries: {liveState.retry_count ?? 0}
                      </span>
                    </div>
                  )}

                  {finalResult && (
                    <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 space-y-3">
                      <div className="flex items-center justify-between">
                        <h3 className="text-sm font-semibold text-white">
                          Customer Email &amp; Execution Gate
                        </h3>
                        {finalResult.paused_for_approval ? (
                          <StatusBadge status="pending_approval" />
                        ) : (
                          <StatusBadge
                            status={finalResult.state.approval_status ?? "auto_approved"}
                          />
                        )}
                      </div>

                      <textarea
                        rows={7}
                        value={editedEmail}
                        onChange={(e) => onUpdateEditedEmail(e.target.value)}
                        readOnly={!finalResult.paused_for_approval}
                        className="w-full rounded-lg border border-slate-700 bg-slate-900 p-3 text-sm leading-relaxed text-slate-100 focus:border-indigo-500 focus:outline-none read-only:opacity-80"
                      />

                      {finalResult.paused_for_approval ? (
                        <div className="flex flex-wrap items-center justify-between gap-3">
                          <p className="text-xs text-amber-300">
                            Paused at Human-in-the-Loop Gate (concession &gt; $35 or Tier-2 engineering escalation). Also saved in your Approval Inbox.
                          </p>
                          <div className="flex items-center gap-2">
                            <button
                              disabled={submittingHitl}
                              onClick={() => void handleHitlDecision(false)}
                              className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2 text-sm font-medium text-rose-300 hover:bg-rose-500/20 disabled:opacity-50"
                            >
                              Reject
                            </button>
                            <button
                              disabled={submittingHitl}
                              onClick={() => void handleHitlDecision(true)}
                              className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
                            >
                              {submittingHitl ? "Executing..." : "Approve & Execute Action"}
                            </button>
                          </div>
                        </div>
                      ) : (
                        <div className="space-y-3">
                          <div className="flex flex-wrap items-center justify-between gap-3">
                            <p className="text-xs text-emerald-300">
                              Decision finalized and persisted to Retention Audit Logs (Action #{finalResult.action_id}).
                            </p>
                            <button
                              onClick={onNextUnactioned}
                              className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
                            >
                              Next Unactioned Customer &rarr;
                            </button>
                          </div>
                          {finalResult.receipts && finalResult.receipts.length > 0 && (
                            <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3 space-y-2">
                              <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                                Execution Receipts
                              </p>
                              <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
                                {finalResult.receipts.map((rec) => (
                                  <div
                                    key={rec.receipt_id}
                                    className="rounded border border-slate-800 bg-slate-950/70 p-2.5 text-xs"
                                  >
                                    <div className="flex items-center justify-between gap-2">
                                      <span className="font-mono font-semibold text-indigo-300">
                                        {rec.channel}
                                      </span>
                                      <StatusBadge status={rec.status} />
                                    </div>
                                    <p className="mt-1 text-slate-300">{rec.details}</p>
                                  </div>
                                ))}
                              </div>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          </>
        )
      )}
    </div>
  );
}
