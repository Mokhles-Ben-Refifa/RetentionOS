import { useEffect, useState } from "react";
import { BarChart3, CheckCircle2, Cpu, Gauge, Target } from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../lib/api";
import type { DriftReport, ModelDiagnostics } from "../types/api";

const DRIFT_STYLES: Record<string, string> = {
  stable: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  moderate: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  significant: "bg-rose-500/15 text-rose-300 border-rose-500/30",
};

function DriftPanel() {
  const [scenario, setScenario] = useState<"current" | "price_shock">("current");
  const [drift, setDrift] = useState<DriftReport | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setDrift(null);
    api
      .drift(scenario)
      .then(setDrift)
      .catch((e: Error) => setError(e.message));
  }, [scenario]);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-white">Feature Drift Monitor (PSI)</h2>
          <p className="text-xs text-slate-400">
            Population Stability Index of the customer base vs. the training reference. &lt;0.10 stable,
            0.10&ndash;0.25 moderate, &gt;0.25 significant (retrain).
          </p>
        </div>
        <div className="flex gap-2 text-xs">
          {(["current", "price_shock"] as const).map((s) => (
            <button
              key={s}
              onClick={() => setScenario(s)}
              className={`rounded-md border px-3 py-1.5 ${
                scenario === s
                  ? "border-indigo-500 bg-indigo-500/20 text-indigo-200"
                  : "border-slate-700 text-slate-400 hover:text-white"
              }`}
            >
              {s === "current" ? "Live customer base" : "Demo: +15% price shock"}
            </button>
          ))}
        </div>
      </div>
      {error && <p className="mt-3 text-xs text-rose-300">{error}</p>}
      {drift && (
        <>
          <div className="mt-4 flex flex-wrap items-center gap-3 text-xs">
            <span className={`rounded-md border px-2 py-1 font-semibold uppercase ${DRIFT_STYLES[drift.overall_status]}`}>
              {drift.overall_status}
            </span>
            <span className="text-slate-400">
              max PSI <span className="font-mono text-white">{drift.max_psi.toFixed(4)}</span> &bull;{" "}
              {drift.n_significant} significant &bull; {drift.n_moderate} moderate &bull;{" "}
              {drift.current_rows.toLocaleString()} customers vs {drift.reference_rows.toLocaleString()} training rows
            </span>
          </div>
          <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-3">
            {drift.features.slice(0, 9).map((f) => (
              <div key={f.feature} className="flex items-center justify-between rounded-md border border-slate-800 bg-slate-950/50 px-3 py-2 text-xs">
                <span className="truncate text-slate-300">{f.feature}</span>
                <span className={`ml-2 rounded border px-1.5 py-0.5 font-mono ${DRIFT_STYLES[f.status]}`}>
                  {f.psi.toFixed(3)}
                </span>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
}

export default function ModelMetricsPage() {
  const [data, setData] = useState<ModelDiagnostics | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [importanceModel, setImportanceModel] = useState<"churn" | "ltv">("churn");

  useEffect(() => {
    api
      .modelDiagnostics()
      .then(setData)
      .catch((e: Error) => setError(e.message));
  }, []);

  if (error) {
    return (
      <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-6 text-sm text-rose-300">
        Failed to load ML diagnostics: {error}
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

  const { metrics, confusion_matrix: cm } = data;
  const totalTest = cm.tn + cm.fp + cm.fn + cm.tp;
  const importances =
    importanceModel === "churn"
      ? [...data.feature_importance_churn].reverse()
      : [...data.feature_importance_ltv].reverse();

  const rocWithBaseline = data.roc_curve.map((p) => ({
    ...p,
    baseline: p.fpr,
  }));

  const calibrationPct = data.calibration_quintiles.map((c) => ({
    bucket: c.bucket,
    predicted_pct: Number((c.predicted_avg * 100).toFixed(1)),
    actual_pct: Number((c.actual_rate * 100).toFixed(1)),
  }));

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-white">
          ML Model Metrics &amp; Diagnostics
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Leak-free LightGBM evaluation on the held-out 20% stratified test set ({metrics.test_rows.toLocaleString()} unseen customers; trained on {metrics.train_rows.toLocaleString()}).
        </p>
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-5">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>CHURN ROC-AUC</span>
            <Target className="h-4 w-4 text-emerald-400" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-emerald-300">
            {metrics.churn_roc_auc.toFixed(4)}
          </p>
          <p className="mt-1 text-xs text-slate-400">PR-AUC: {metrics.churn_pr_auc.toFixed(4)}</p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>ACCURACY (@0.50)</span>
            <CheckCircle2 className="h-4 w-4 text-indigo-400" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-white">
            {(metrics.accuracy * 100).toFixed(1)}%
          </p>
          <p className="mt-1 text-xs text-slate-400">Brier score: {metrics.brier_score.toFixed(4)}</p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>F1-SCORE</span>
            <BarChart3 className="h-4 w-4 text-sky-400" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-sky-300">
            {metrics.f1_score.toFixed(4)}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Prec {(metrics.precision * 100).toFixed(1)}% &bull; Rec {(metrics.recall * 100).toFixed(1)}%
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>SURVIVAL LTV C-INDEX</span>
            <Gauge className="h-4 w-4 text-amber-400" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-amber-300">
            {metrics.ltv_c_index.toFixed(4)}
          </p>
          <p className="mt-1 text-xs text-slate-400">Cox PH on tenure &amp; churn events</p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>EXPECTED ACTIVE MONTHS</span>
            <Cpu className="h-4 w-4 text-indigo-400" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-indigo-300">
            {metrics.ltv_mean_expected_months.toFixed(2)} / 12
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Mean 12m LTV ${metrics.ltv_mean_12m.toFixed(0)} &bull; calibration: {metrics.calibration}
          </p>
        </div>
      </div>

      {/* ROC Curve + Confusion Matrix */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 lg:col-span-2">
          <h2 className="text-sm font-semibold text-white">
            ROC Curve — Model A (Churn Classifier)
          </h2>
          <p className="mb-3 text-xs text-slate-400">
            True Positive Rate vs False Positive Rate compared to random baseline (AUC = {metrics.churn_roc_auc.toFixed(4)}).
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={rocWithBaseline}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="fpr"
                  type="number"
                  domain={[0, 1]}
                  stroke="#94a3b8"
                  fontSize={11}
                  label={{ value: "False Positive Rate", position: "insideBottom", offset: -3, fill: "#94a3b8", fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  stroke="#94a3b8"
                  fontSize={11}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    borderRadius: "8px",
                    color: "#f8fafc",
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="tpr"
                  name="LightGBM ROC"
                  stroke="#6366f1"
                  fill="#6366f1"
                  fillOpacity={0.2}
                  strokeWidth={2}
                />
                <Line
                  type="linear"
                  dataKey="baseline"
                  name="Random Baseline"
                  stroke="#64748b"
                  strokeDasharray="4 4"
                  dot={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Confusion Matrix */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="text-sm font-semibold text-white">
            Confusion Matrix (Threshold = {cm.threshold})
          </h2>
          <p className="mb-4 text-xs text-slate-400">
            Held-out test set ({totalTest.toLocaleString()} customers).
          </p>

          <div className="grid grid-cols-2 gap-3 text-center">
            <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-4">
              <p className="text-xs font-medium text-emerald-300">True Negative (Retained)</p>
              <p className="mt-1 font-mono text-2xl font-bold text-white">{cm.tn}</p>
              <p className="mt-0.5 text-xs text-slate-400">
                {((100 * cm.tn) / totalTest).toFixed(1)}%
              </p>
            </div>
            <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-4">
              <p className="text-xs font-medium text-amber-300">False Positive</p>
              <p className="mt-1 font-mono text-2xl font-bold text-white">{cm.fp}</p>
              <p className="mt-0.5 text-xs text-slate-400">
                {((100 * cm.fp) / totalTest).toFixed(1)}%
              </p>
            </div>
            <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-4">
              <p className="text-xs font-medium text-rose-300">False Negative</p>
              <p className="mt-1 font-mono text-2xl font-bold text-white">{cm.fn}</p>
              <p className="mt-0.5 text-xs text-slate-400">
                {((100 * cm.fn) / totalTest).toFixed(1)}%
              </p>
            </div>
            <div className="rounded-lg border border-indigo-500/30 bg-indigo-500/15 p-4">
              <p className="text-xs font-medium text-indigo-300">True Positive (Caught)</p>
              <p className="mt-1 font-mono text-2xl font-bold text-white">{cm.tp}</p>
              <p className="mt-0.5 text-xs text-slate-400">
                {((100 * cm.tp) / totalTest).toFixed(1)}%
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Calibration Quintiles + Global Feature Importances */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="text-sm font-semibold text-white">
            Probability Calibration by Risk Quintile
          </h2>
          <p className="mb-3 text-xs text-slate-400">
            Predicted churn probability vs. actual observed churn rate across test quintiles.
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={calibrationPct}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="bucket" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    borderRadius: "8px",
                    color: "#f8fafc",
                  }}
                />
                <Legend />
                <Line
                  type="monotone"
                  dataKey="predicted_pct"
                  name="Predicted Churn %"
                  stroke="#38bdf8"
                  strokeWidth={2}
                />
                <Line
                  type="monotone"
                  dataKey="actual_pct"
                  name="Actual Churn %"
                  stroke="#f43f5e"
                  strokeWidth={2}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-white">
                Global Top 12 LightGBM Feature Importances (% Gain)
              </h2>
              <p className="text-xs text-slate-400">
                Key predictors driving global model splits.
              </p>
            </div>
            <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-xs">
              <button
                onClick={() => setImportanceModel("churn")}
                className={`rounded-md px-2.5 py-1 font-medium ${
                  importanceModel === "churn"
                    ? "bg-indigo-600 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Churn Model
              </button>
              <button
                onClick={() => setImportanceModel("ltv")}
                className={`rounded-md px-2.5 py-1 font-medium ${
                  importanceModel === "ltv"
                    ? "bg-indigo-600 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Survival LTV (Cox)
              </button>
            </div>
          </div>

          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={importances}
                layout="vertical"
                margin={{ top: 5, right: 20, left: 10, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#94a3b8" fontSize={11} unit="%" />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={165}
                  stroke="#cbd5e1"
                  fontSize={11}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    borderRadius: "8px",
                    color: "#f8fafc",
                  }}
                />
                <Bar
                  dataKey="importance_pct"
                  name="Gain Share %"
                  fill={importanceModel === "churn" ? "#6366f1" : "#10b981"}
                  radius={[0, 4, 4, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <DriftPanel />
    </div>
  );
}
