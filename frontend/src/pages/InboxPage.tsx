import { useEffect, useState } from "react";
import { ArrowUpRight, CheckCircle2, Inbox, ShieldCheck, Wrench, XCircle } from "lucide-react";
import { RiskBadge, StatusBadge } from "../components/Badges";
import { api } from "../lib/api";
import type { InboxItem } from "../types/api";

interface InboxPageProps {
  onInvestigate: (customerId: string) => void;
  onRefreshStatus: () => void;
}

export default function InboxPage({ onInvestigate, onRefreshStatus }: InboxPageProps) {
  const [items, setItems] = useState<InboxItem[]>([]);
  const [selectedThreadId, setSelectedThreadId] = useState<string>("");
  const [editedEmail, setEditedEmail] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(true);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [banner, setBanner] = useState<string | null>(null);

  const loadInbox = async () => {
    setLoading(true);
    try {
      const res = await api.inbox();
      setItems(res);
      if (res.length > 0) {
        const current = res.find((r) => r.thread_id === selectedThreadId) ?? res[0];
        setSelectedThreadId(current.thread_id);
        setEditedEmail(current.state.email_draft || "");
      } else {
        setSelectedThreadId("");
        setEditedEmail("");
      }
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadInbox();
  }, []);

  const selected = items.find((i) => i.thread_id === selectedThreadId);

  const handleSelect = (item: InboxItem) => {
    setSelectedThreadId(item.thread_id);
    setEditedEmail(item.state.email_draft || "");
    setBanner(null);
  };

  const handleDecision = async (approved: boolean) => {
    if (!selected) return;
    setSubmitting(true);
    setError(null);
    try {
      const res = await api.approveThread(selected.thread_id, {
        approved,
        edited_email: editedEmail,
      });
      setBanner(
        `Thread ${selected.thread_id} (${selected.customer_id}) marked ${res.approval_status.toUpperCase()} — Audit Action #${res.action_id}.`
      );
      await loadInbox();
      onRefreshStatus();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-white">
          Manager Approval Inbox (HITL)
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Persistent queue of paused LangGraph proposals requiring sign-off (concession &gt; $35 or Tier-2 engineering escalation).
        </p>
      </div>

      {banner && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-4 text-sm text-emerald-200">
          {banner}
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-300">
          {error}
        </div>
      )}

      {loading ? (
        <div className="h-64 animate-pulse rounded-xl border border-slate-800 bg-slate-900/60" />
      ) : items.length === 0 ? (
        <div className="flex flex-col items-center justify-center rounded-xl border border-slate-800 bg-slate-900/60 py-16 text-center">
          <Inbox className="h-10 w-10 text-slate-500" />
          <p className="mt-3 text-base font-medium text-slate-200">Approval Inbox is Clear</p>
          <p className="mt-1 max-w-md text-xs text-slate-400">
            Run the multi-agent workflow on a high-risk customer in Customer Investigation; any offer exceeding $35 or requiring engineering escalation will appear here.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          {/* Left Queue */}
          <div className="space-y-2.5">
            {items.map((item) => {
              const active = item.thread_id === selectedThreadId;
              return (
                <button
                  key={item.thread_id}
                  onClick={() => handleSelect(item)}
                  className={`w-full rounded-xl border p-4 text-left transition ${
                    active
                      ? "border-indigo-500/50 bg-indigo-600/15"
                      : "border-slate-800 bg-slate-900/60 hover:bg-slate-800/60"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-sm font-semibold text-white">
                      {item.customer_id}
                    </span>
                    <RiskBadge prob={item.churn_prob} />
                  </div>
                  <p className="mt-1.5 text-xs font-medium text-indigo-300">
                    {item.proposed_action}
                  </p>
                  <div className="mt-2 flex items-center justify-between text-xs text-slate-400">
                    <span>Cost: ${item.discount_cost.toFixed(2)}</span>
                    {item.escalate_engineering && (
                      <span className="inline-flex items-center gap-1 text-amber-300">
                        <Wrench className="h-3 w-3" /> Tier-2
                      </span>
                    )}
                  </div>
                </button>
              );
            })}
          </div>

          {/* Right Review Workspace */}
          {selected && (
            <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/60 p-6 lg:col-span-2">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
                <div>
                  <div className="flex items-center gap-2.5">
                    <h2 className="font-mono text-lg font-bold text-white">
                      {selected.customer_id}
                    </h2>
                    <StatusBadge status={selected.status} />
                  </div>
                  <p className="mt-0.5 text-xs text-slate-400">
                    Thread <span className="font-mono">{selected.thread_id}</span> &bull; LTV $
                    {selected.predicted_ltv.toFixed(2)}
                  </p>
                </div>
                <button
                  onClick={() => onInvestigate(selected.customer_id)}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
                >
                  Open Full SHAP Profile
                  <ArrowUpRight className="h-3.5 w-3.5" />
                </button>
              </div>

              {selected.state.analyst_summary && (
                <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3.5">
                  <h3 className="text-xs font-semibold uppercase text-slate-400">
                    Analyst Root Causes
                  </h3>
                  <p className="mt-1.5 whitespace-pre-line text-xs leading-relaxed text-slate-200">
                    {selected.state.analyst_summary}
                  </p>
                </div>
              )}

              <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3.5 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-sm font-semibold text-white">
                    {selected.proposed_action}
                  </span>
                  <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-300">
                    <ShieldCheck className="h-3.5 w-3.5" />
                    {selected.state.guardrail_feedback || "PASSED"}
                  </span>
                </div>
                {selected.state.strategist_reasoning && (
                  <p className="text-xs leading-relaxed text-slate-300">
                    {selected.state.strategist_reasoning}
                  </p>
                )}
                {selected.state.escalation_note && (
                  <p className="rounded border border-amber-500/30 bg-amber-500/10 p-2 text-xs text-amber-200">
                    <strong>Engineering Note:</strong> {selected.state.escalation_note}
                  </p>
                )}
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-semibold uppercase text-slate-400">
                  Editable Customer Email
                </label>
                <textarea
                  rows={7}
                  value={editedEmail}
                  onChange={(e) => setEditedEmail(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 p-3 text-sm text-slate-100 focus:border-indigo-500 focus:outline-none"
                />
              </div>

              <div className="flex justify-end gap-3">
                <button
                  disabled={submitting}
                  onClick={() => void handleDecision(false)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2 text-sm font-medium text-rose-300 hover:bg-rose-500/20 disabled:opacity-50"
                >
                  <XCircle className="h-4 w-4" />
                  Reject
                </button>
                <button
                  disabled={submitting}
                  onClick={() => void handleDecision(true)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
                >
                  <CheckCircle2 className="h-4 w-4" />
                  {submitting ? "Executing..." : "Approve & Execute"}
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
