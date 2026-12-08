export function RiskBadge({ prob }: { prob: number }) {
  const pct = (prob * 100).toFixed(1);
  const cls =
    prob >= 0.7
      ? "bg-rose-500/15 text-rose-300 ring-rose-500/40"
      : prob >= 0.5
        ? "bg-amber-500/15 text-amber-300 ring-amber-500/40"
        : "bg-emerald-500/15 text-emerald-300 ring-emerald-500/40";
  return (
    <span className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold ring-1 ${cls}`}>
      {pct}%
    </span>
  );
}

export function LtvTierBadge({ tier }: { tier: string }) {
  const cls =
    tier === "High"
      ? "bg-indigo-500/15 text-indigo-300 ring-indigo-500/40"
      : tier === "Mid"
        ? "bg-sky-500/15 text-sky-300 ring-sky-500/40"
        : "bg-slate-700/60 text-slate-300 ring-slate-600";
  return (
    <span className={`inline-flex items-center rounded-md px-2 py-0.5 text-xs font-medium ring-1 ${cls}`}>
      {tier} LTV
    </span>
  );
}

export function StatusBadge({ status }: { status: string }) {
  const normalized = status.toLowerCase();
  const cls =
    normalized === "approved" ||
    normalized === "auto_approved" ||
    normalized === "resolved" ||
    normalized === "executed" ||
    normalized === "sent"
      ? "bg-emerald-500/15 text-emerald-300 ring-emerald-500/40"
      : normalized === "pending_approval" ||
          normalized === "pending" ||
          normalized === "open" ||
          normalized === "dry_run"
        ? "bg-amber-500/15 text-amber-300 ring-amber-500/40"
        : normalized === "in_progress"
          ? "bg-sky-500/15 text-sky-300 ring-sky-500/40"
          : normalized === "unactioned" || normalized === "skipped"
            ? "bg-slate-800 text-slate-300 ring-slate-700"
            : "bg-rose-500/15 text-rose-300 ring-rose-500/40";

  return (
    <span className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold uppercase tracking-wide ring-1 ${cls}`}>
      {status.replace(/_/g, " ")}
    </span>
  );
}
