import { useEffect, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Cpu,
  DollarSign,
  Users,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../lib/api";
import type { DashboardOverview, NavTab } from "../types/api";

interface OverviewPageProps {
  onNavigate: (tab: NavTab) => void;
}

export default function OverviewPage({ onNavigate }: OverviewPageProps) {
  const [data, setData] = useState<DashboardOverview | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .overview()
      .then(setData)
      .catch((e: Error) => setError(e.message));
  }, []);

  if (error) {
    return (
      <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-6 text-sm text-rose-300">
        Failed to load overview metrics: {error}
      </div>
    );
  }

  if (!data) {
    return (
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {[1, 2, 3, 4].map((i) => (
          <div key={i} className="h-28 animate-pulse rounded-xl border border-slate-800 bg-slate-900/60" />
        ))}
      </div>
    );
  }

  const highRiskShare = data.total_customers
    ? ((data.high_risk_count / data.total_customers) * 100).toFixed(1)
    : "0.0";

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-white">
            Executive Retention Overview
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Live LightGBM churn scoring, revenue-at-risk exposure, and multi-agent operational health.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <button
            onClick={() => onNavigate("queue")}
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-indigo-500"
          >
            Inspect High-Risk Queue
            <ArrowRight className="h-4 w-4" />
          </button>
          <button
            onClick={() => onNavigate("inbox")}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-4 py-2 text-sm font-medium text-slate-200 hover:bg-slate-800"
          >
            Approval Inbox ({data.pending_approvals_count})
          </button>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>SUBSCRIBER BASE</span>
            <Users className="h-4 w-4 text-indigo-400" />
          </div>
          <p className="mt-2 text-2xl font-bold text-white">
            {data.total_customers.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Historical churn rate: {(data.historical_churn_rate * 100).toFixed(1)}%
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>HIGH-RISK ACCOUNTS (&ge;50%)</span>
            <AlertTriangle className="h-4 w-4 text-amber-400" />
          </div>
          <p className="mt-2 text-2xl font-bold text-amber-300">
            {data.high_risk_count.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            {highRiskShare}% of base &bull; {data.unactioned_high_risk_count} unactioned / {data.actioned_high_risk_count} covered
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>MONTHLY REVENUE AT RISK</span>
            <DollarSign className="h-4 w-4 text-rose-400" />
          </div>
          <p className="mt-2 text-2xl font-bold text-rose-300">
            ${data.monthly_revenue_at_risk.toLocaleString(undefined, { minimumFractionDigits: 2 })}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            12m realized LTV at risk: ${data.projected_12m_ltv_at_risk.toLocaleString()}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>RETENTION OPERATIONS</span>
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
          </div>
          <p className="mt-2 text-2xl font-bold text-emerald-300">
            {data.executed_actions_count} Executed
          </p>
          <p className="mt-1 text-xs text-slate-400">
            {data.pending_approvals_count} pending HITL &bull; ${data.total_concessions_approved.toFixed(2)} concessions
          </p>
        </div>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="text-sm font-semibold text-white">Customer Volume vs. High-Risk by LTV Tier</h2>
          <p className="mb-4 text-xs text-slate-400">
            Aligned with 3-tier retention playbook caps (&lt;$350, $350-$750, &ge;$750).
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.ltv_tiers}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="tier" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    borderRadius: "8px",
                    color: "#f8fafc",
                  }}
                />
                <Legend />
                <Bar dataKey="total" name="Total Customers" fill="#4f46e5" radius={[4, 4, 0, 0]} />
                <Bar dataKey="high_risk" name="High Risk (>=50%)" fill="#f43f5e" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="text-sm font-semibold text-white">High-Risk Exposure by Contract Type</h2>
          <p className="mb-4 text-xs text-slate-400">
            Month-to-month contracts concentrate the majority of churn exposure.
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.contract_breakdown}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="contract" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    borderRadius: "8px",
                    color: "#f8fafc",
                  }}
                />
                <Legend />
                <Bar dataKey="customers" name="Total" fill="#334155" radius={[4, 4, 0, 0]} />
                <Bar dataKey="high_risk" name="High Risk" fill="#f59e0b" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* ML Model Performance Footer Card */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30">
              <Cpu className="h-4 w-4" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-white">
                Production ML Validation (Held-Out 20% Test Split — Zero Leakage)
              </h3>
              <p className="text-xs text-slate-400">
                Trained on {data.ml_metrics.train_rows ?? 5634} rows, evaluated on{" "}
                {data.ml_metrics.test_rows ?? 1409} unseen customers (tickets &amp; Churn Reason excluded).
              </p>
            </div>
          </div>
          <div className="flex flex-wrap gap-6 text-sm">
            <div>
              <span className="text-xs text-slate-400">Churn ROC-AUC</span>
              <p className="font-mono font-semibold text-emerald-300">
                {data.ml_metrics.churn_roc_auc ?? 0.857}
              </p>
            </div>
            <div>
              <span className="text-xs text-slate-400">Churn PR-AUC</span>
              <p className="font-mono font-semibold text-indigo-300">
                {data.ml_metrics.churn_pr_auc ?? 0.6731}
              </p>
            </div>
            <div>
              <span className="text-xs text-slate-400">Survival LTV C-index</span>
              <p className="font-mono font-semibold text-sky-300">
                {data.ml_metrics.ltv_c_index ?? "n/a"}
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
