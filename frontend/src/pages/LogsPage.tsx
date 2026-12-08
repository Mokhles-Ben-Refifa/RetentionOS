import { Fragment, useEffect, useState } from "react";
import { Mail, Search } from "lucide-react";
import { RiskBadge, StatusBadge } from "../components/Badges";
import { api } from "../lib/api";
import type { RetentionLogItem } from "../types/api";

export default function LogsPage() {
  const [logs, setLogs] = useState<RetentionLogItem[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [search, setSearch] = useState<string>("");
  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [expandedId, setExpandedId] = useState<number | null>(null);

  useEffect(() => {
    api
      .logs(100)
      .then(setLogs)
      .catch((e: Error) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  const filtered = logs.filter((l) => {
    const matchStatus = statusFilter === "all" || l.approval_status === statusFilter;
    const q = search.trim().toLowerCase();
    const matchQuery =
      !q ||
      l.customer_id.toLowerCase().includes(q) ||
      l.recommended_action.toLowerCase().includes(q);
    return matchStatus && matchQuery;
  });

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-white">Retention Audit Logs</h1>
        <p className="mt-1 text-sm text-slate-400">
          Immutable log of auto-approved, manager-approved, and rejected customer retention actions.
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-3 rounded-xl border border-slate-800 bg-slate-900/60 p-4">
        <div className="relative min-w-[240px] flex-1">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter by Customer ID or action..."
            className="w-full rounded-lg border border-slate-700 bg-slate-950 py-2 pl-9 pr-3 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
          />
        </div>
        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-200 focus:border-indigo-500 focus:outline-none"
        >
          <option value="all">All Statuses</option>
          <option value="approved">Approved</option>
          <option value="auto_approved">Auto-Approved</option>
          <option value="rejected">Rejected</option>
        </select>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-300">
          {error}
        </div>
      )}

      <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/60">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-800 bg-slate-950/70 text-xs uppercase text-slate-400">
              <tr>
                <th className="px-4 py-3">Action #</th>
                <th className="px-4 py-3">Customer</th>
                <th className="px-4 py-3">Risk / LTV</th>
                <th className="px-4 py-3">Recommended Action</th>
                <th className="px-4 py-3">Cost</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3 text-right">Email</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {loading ? (
                <tr>
                  <td colSpan={7} className="px-4 py-10 text-center text-slate-400">
                    Loading audit logs...
                  </td>
                </tr>
              ) : filtered.length === 0 ? (
                <tr>
                  <td colSpan={7} className="px-4 py-10 text-center text-slate-400">
                    No retention actions logged yet.
                  </td>
                </tr>
              ) : (
                filtered.map((l) => (
                  <Fragment key={l.action_id}>
                    <tr className="hover:bg-slate-800/40">
                      <td className="px-4 py-3 font-mono text-xs text-slate-400">#{l.action_id}</td>
                      <td className="px-4 py-3 font-mono font-medium text-white">
                        {l.customer_id}
                        <div className="text-xs font-sans text-slate-500">
                          {new Date(l.created_at).toLocaleString()}
                        </div>
                      </td>
                      <td className="px-4 py-3">
                        <RiskBadge prob={l.churn_prob} />
                        <div className="mt-1 font-mono text-xs text-slate-400">
                          LTV ${l.predicted_ltv.toFixed(0)}
                        </div>
                      </td>
                      <td className="px-4 py-3 text-slate-200">
                        {l.recommended_action}
                        {l.escalate_engineering && (
                          <span className="ml-2 rounded bg-amber-500/15 px-1.5 py-0.5 text-xs text-amber-300">
                            Tier-2
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-3 font-mono text-slate-200">
                        ${l.discount_cost.toFixed(2)}
                      </td>
                      <td className="px-4 py-3">
                        <StatusBadge status={l.approval_status} />
                      </td>
                      <td className="px-4 py-3 text-right">
                        <button
                          onClick={() =>
                            setExpandedId(expandedId === l.action_id ? null : l.action_id)
                          }
                          className="inline-flex items-center gap-1 rounded-md border border-slate-700 px-2.5 py-1 text-xs text-slate-300 hover:bg-slate-800"
                        >
                          <Mail className="h-3.5 w-3.5" />
                          {expandedId === l.action_id ? "Hide" : "View"}
                        </button>
                      </td>
                    </tr>
                    {expandedId === l.action_id && (
                      <tr className="bg-slate-950/60">
                        <td colSpan={7} className="space-y-4 px-6 py-4">
                          {l.receipts && l.receipts.length > 0 && (
                            <div>
                              <p className="mb-2 text-xs font-semibold uppercase text-slate-400">
                                Execution Receipts
                              </p>
                              <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
                                {l.receipts.map((rec) => (
                                  <div
                                    key={rec.receipt_id}
                                    className="rounded border border-slate-800 bg-slate-900/80 p-2.5 text-xs"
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
                          <div>
                            <p className="mb-1 text-xs font-semibold uppercase text-slate-400">
                              Logged Customer Email (Thread {l.thread_id})
                            </p>
                            <pre className="whitespace-pre-wrap font-sans text-xs leading-relaxed text-slate-200">
                              {l.final_email || "(No email stored)"}
                            </pre>
                          </div>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
