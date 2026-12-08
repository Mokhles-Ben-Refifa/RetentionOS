import { useEffect, useState } from "react";
import { Coins, FlaskConical, Loader2, Target, Users } from "lucide-react";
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
import type { TargetingPlan, TargetingSimulation } from "../types/api";

const POLICY_COLORS: Record<string, string> = {
  random: "#475569",
  churn_probability: "#38bdf8",
  "churn_prob_x_ltv (previous)": "#f59e0b",
  "expected_value_uplift (new)": "#6366f1",
  "oracle (true uplift)": "#10b981",
};

const usd = (v: number) => `$${Math.round(v).toLocaleString()}`;

interface Props {
  onInvestigate: (customerId: string) => void;
}

export default function TargetingPage({ onInvestigate }: Props) {
  const [budget, setBudget] = useState(5000);
  const [plan, setPlan] = useState<TargetingPlan | null>(null);
  const [sim, setSim] = useState<TargetingSimulation | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadPlan = (b: number) => {
    setLoading(true);
    setError(null);
    api
      .targetingPlan(b, 25)
      .then(setPlan)
      .catch((e: Error) => setError(e.message))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadPlan(budget);
    api.targetingSimulation().then(setSim).catch(() => setSim(null));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const simChart =
    sim?.budgets.map((b) => ({
      budget: `${Math.round(b.budget_fraction * 100)}% budget`,
      ...Object.fromEntries(
        Object.entries(b.policies).map(([name, r]) => [name, Math.round(r.true_net_value)])
      ),
    })) ?? [];

  const lift =
    plan && plan.previous_ranking_expected_net_value > 0
      ? (100 * (plan.expected_net_value - plan.previous_ranking_expected_net_value)) /
        plan.previous_ranking_expected_net_value
      : null;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-white">Retention Budget Planner</h1>
        <p className="mt-1 text-sm text-slate-400">
          Allocates a discount budget by <span className="text-slate-200">expected net value</span> =
          estimated uplift &times; survival LTV &minus; discount paid. Skips customers who would stay anyway
          or cannot be saved, instead of ranking by churn risk alone.
        </p>
      </div>

      <div className="flex flex-wrap items-end gap-3 rounded-xl border border-slate-800 bg-slate-900/60 p-4">
        <label className="text-xs text-slate-400">
          Offer budget (nominal discount liability, USD)
          <input
            type="number"
            min={100}
            step={500}
            value={budget}
            onChange={(e) => setBudget(Number(e.target.value))}
            className="mt-1 block w-48 rounded-md border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-white"
          />
        </label>
        <button
          onClick={() => loadPlan(budget)}
          disabled={loading || budget <= 0}
          className="flex items-center gap-2 rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
        >
          {loading && <Loader2 className="h-4 w-4 animate-spin" />}
          Build plan
        </button>
        {plan && <span className="text-xs text-slate-500">Offer: {plan.offer} &bull; unactioned customers only</span>}
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-300">{error}</div>
      )}

      {plan && (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <Kpi icon={Users} label="CUSTOMERS TARGETED" value={plan.selected_count.toLocaleString()}
            sub={`${plan.negative_value_customers_skipped.toLocaleString()} negative-value customers skipped`} />
          <Kpi icon={Coins} label="OFFER LIABILITY" value={usd(plan.committed_offer_liability)}
            sub={`of ${usd(plan.budget)} budget`} />
          <Kpi icon={Target} label="EXPECTED NET VALUE" value={usd(plan.expected_net_value)}
            sub={`~${plan.expected_customers_saved} customers saved`} />
          <Kpi icon={FlaskConical} label="VS. CHURN x LTV RANKING"
            value={lift === null ? "n/a" : `${lift >= 0 ? "+" : ""}${lift.toFixed(1)}%`}
            sub={`previous: ${usd(plan.previous_ranking_expected_net_value)} (${plan.previous_ranking_selected_count} customers), same model estimates`} />
        </div>
      )}

      {plan && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="text-sm font-semibold text-white">Top targeted customers</h2>
          <p className="mb-3 text-xs text-amber-300/80">{plan.uplift_model_note}</p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="text-slate-400">
                <tr className="border-b border-slate-800">
                  <th className="py-2 pr-3">Customer</th>
                  <th className="pr-3">Contract</th>
                  <th className="pr-3 text-right">Churn</th>
                  <th className="pr-3 text-right">Uplift</th>
                  <th className="pr-3 text-right">12m LTV</th>
                  <th className="pr-3 text-right">Offer cost</th>
                  <th className="pr-3 text-right">Net value</th>
                  <th />
                </tr>
              </thead>
              <tbody className="font-mono text-slate-200">
                {plan.items.map((r) => (
                  <tr key={r.customer_id} className="border-b border-slate-800/60">
                    <td className="py-2 pr-3">{r.customer_id}</td>
                    <td className="pr-3 font-sans text-slate-400">{r.contract}</td>
                    <td className="pr-3 text-right">{(r.churn_probability * 100).toFixed(0)}%</td>
                    <td className="pr-3 text-right text-indigo-300">{(r.estimated_uplift * 100).toFixed(1)}pp</td>
                    <td className="pr-3 text-right">{usd(r.predicted_ltv)}</td>
                    <td className="pr-3 text-right">{usd(r.offer_cost)}</td>
                    <td className="pr-3 text-right text-emerald-300">{usd(r.expected_net_value)}</td>
                    <td className="text-right">
                      <button onClick={() => onInvestigate(r.customer_id)}
                        className="font-sans text-indigo-300 hover:text-indigo-200">Investigate &rarr;</button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {sim && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="text-sm font-semibold text-white">Policy benchmark (semi-synthetic)</h2>
          <p className="mb-3 text-xs text-slate-400">
            {sim.test_customers.toLocaleString()} held-out customers. Offer effect simulated with a known
            ground truth; policies scored on true net value. Uplift model: {sim.uplift_model} (chosen by
            validation Qini), Spearman vs. truth {sim.uplift_spearman_vs_truth.toFixed(2)}. Illustrates the
            method under stated assumptions, not a measured business result.
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={simChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="budget" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} tickFormatter={(v) => `$${Math.round(v / 1000)}k`} />
                <Tooltip
                  contentStyle={{ background: "#0f172a", border: "1px solid #334155", fontSize: 12 }}
                  formatter={(v: number) => usd(v)}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                {Object.keys(POLICY_COLORS).map((name) => (
                  <Bar key={name} dataKey={name} fill={POLICY_COLORS[name]} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  );
}

function Kpi({ icon: Icon, label, value, sub }: { icon: typeof Users; label: string; value: string; sub: string }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
      <div className="flex items-center justify-between text-xs text-slate-400">
        <span>{label}</span>
        <Icon className="h-4 w-4 text-indigo-400" />
      </div>
      <p className="mt-2 font-mono text-2xl font-bold text-white">{value}</p>
      <p className="mt-1 text-xs text-slate-400">{sub}</p>
    </div>
  );
}
