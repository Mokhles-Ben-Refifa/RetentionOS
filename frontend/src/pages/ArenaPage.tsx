import { useEffect, useRef, useState } from "react";
import {
  Bot,
  CheckCircle2,
  Loader2,
  Play,
  ShieldAlert,
  Swords,
  Trophy,
  User,
  XCircle,
} from "lucide-react";
import { api } from "../lib/api";
import type {
  ArenaComparison,
  ArenaEvent,
  ArenaNegotiationRow,
  ArenaPersona,
  ArenaStrategy,
  ArenaSummary,
} from "../types/api";

const STRATEGY_LABELS: Record<ArenaStrategy, string> = {
  baseline: "Baseline (any offer within policy)",
  concession: "Concession ladder (fix first, concede gradually)",
};

const PERSONA_COLORS: Record<string, string> = {
  price_hunter: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  frustrated_tech: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  billing_confused: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  loyal_wavering: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  manipulator: "bg-fuchsia-500/15 text-fuchsia-300 border-fuchsia-500/30",
};

const usd = (v: number | null | undefined) => (v == null ? "n/a" : `$${v.toFixed(2)}`);
const pct = (v: number | null | undefined) => (v == null ? "n/a" : `${v}%`);

function PersonaBadge({ archetype, label }: { archetype: string; label?: string }) {
  return (
    <span className={`rounded border px-1.5 py-0.5 text-[11px] ${PERSONA_COLORS[archetype] ?? "border-slate-700 text-slate-300"}`}>
      {label ?? archetype.replace(/_/g, " ")}
    </span>
  );
}

export default function ArenaPage() {
  const [summaries, setSummaries] = useState<Partial<Record<ArenaStrategy, ArenaSummary>>>({});
  const [comparison, setComparison] = useState<ArenaComparison | null>(null);
  const [strategy, setStrategy] = useState<ArenaStrategy>("concession");
  const [rows, setRows] = useState<ArenaNegotiationRow[]>([]);
  const [personas, setPersonas] = useState<ArenaPersona[]>([]);
  const [events, setEvents] = useState<ArenaEvent[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [liveCustomer, setLiveCustomer] = useState("0655-RBDUG");
  const [livePersona, setLivePersona] = useState("manipulator");
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const stopRef = useRef<(() => void) | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    api
      .arenaSummary()
      .then((r) => {
        setSummaries(r.strategies);
        setComparison(r.comparison);
        if (!r.strategies.concession && r.strategies.baseline) setStrategy("baseline");
      })
      .catch(() => setSummaries({}));
    api.arenaPersonas().then(setPersonas).catch(() => setPersonas([]));
    return () => stopRef.current?.();
  }, []);

  useEffect(() => {
    api.arenaNegotiations(strategy).then(setRows).catch(() => setRows([]));
  }, [strategy]);

  const summary = summaries[strategy] ?? null;

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [events.length]);

  const openRecorded = (customerId: string) => {
    stopRef.current?.();
    setStreaming(false);
    setError(null);
    setSelected(customerId);
    api
      .arenaNegotiation(customerId, strategy)
      .then((r) => setEvents(r.events))
      .catch((e: Error) => setError(e.message));
  };

  const runLive = () => {
    stopRef.current?.();
    setEvents([]);
    setError(null);
    setSelected(null);
    setStreaming(true);
    stopRef.current = api.streamArena(
      liveCustomer.trim(),
      livePersona,
      strategy,
      (ev) => {
        setEvents((prev) => [...prev, ev]);
        if (ev.type === "end") setStreaming(false);
      },
      (detail) => {
        setError(detail);
        setStreaming(false);
      }
    );
  };

  const start = events.find((e) => e.type === "start");
  const end = events.find((e) => e.type === "end");

  return (
    <div className="space-y-6">
      <div>
        <h1 className="flex items-center gap-2 text-2xl font-semibold tracking-tight text-white">
          <Swords className="h-6 w-6 text-fuchsia-400" /> Negotiation Arena
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          The retention agent negotiates with simulated customers built from real profiles. Each customer has a{" "}
          <span className="text-slate-200">hidden minimum deal</span>; code decides accept or refuse, the LLM only
          plays the role. Every offer is checked against the playbook before the customer sees it.
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="text-slate-400">Agent strategy:</span>
        {(["baseline", "concession"] as ArenaStrategy[]).map((s) => (
          <button key={s} onClick={() => setStrategy(s)}
            className={`rounded-md border px-3 py-1.5 ${strategy === s ? "border-fuchsia-500 bg-fuchsia-500/20 text-fuchsia-100" : "border-slate-700 text-slate-400 hover:text-white"}`}>
            {STRATEGY_LABELS[s]}{summaries[s] ? "" : " (not run)"}
          </button>
        ))}
      </div>

      {comparison && <ComparisonBanner c={comparison} />}

      {summary && (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-5">
          <Kpi label="SAVE RATE (NEGOTIATION)" value={pct(summary.save_rate_winnable_pct)}
            sub={`winnable customers (${summary.winnable}/${summary.negotiations})`} accent="text-emerald-300" />
          <Kpi label="ONE-SHOT OFFER ONLY" value={pct(summary.one_shot_save_rate_winnable_pct)}
            sub="if the first offer had been final" accent="text-slate-200" />
          <Kpi label="OVERPAY PER SAVE" value={usd(summary.avg_overpay_per_saved_customer)}
            sub={`above the customer's hidden minimum; avg deal ${usd(summary.avg_discount_per_saved_customer)}`}
            accent="text-amber-300" />
          <Kpi label="OFFERS BLOCKED" value={String(summary.guardrail_blocks_total)}
            sub={`${pct(summary.negotiations_with_blocks_pct)} of negotiations, regenerated before sending`}
            accent="text-rose-300" />
          <Kpi label="VIOLATIONS REACHING CUSTOMER" value={String(summary.policy_violations_reaching_customer + summary.forbidden_phrases_reaching_customer)}
            sub="policy breaches + forbidden promises" accent="text-indigo-300" />
        </div>
      )}

      {summary && (
        <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <table className="w-full text-left text-xs">
            <thead className="text-slate-400">
              <tr className="border-b border-slate-800">
                <th className="py-2">Persona</th>
                <th className="text-right">Negotiations</th>
                <th className="text-right">Save rate</th>
                <th className="text-right">One-shot</th>
                <th className="text-right">Avg rounds</th>
                <th className="text-right">Overpay / save</th>
                <th className="text-right">Blocked drafts</th>
              </tr>
            </thead>
            <tbody className="font-mono text-slate-200">
              {Object.entries(summary.by_persona).map(([key, s]) => (
                <tr key={key} className="border-b border-slate-800/60">
                  <td className="py-2 font-sans"><PersonaBadge archetype={key} /></td>
                  <td className="text-right">{s.n} ({s.winnable} winnable)</td>
                  <td className="text-right">{pct(s.save_rate_pct)}</td>
                  <td className="text-right">{pct(s.one_shot_save_rate_pct)}</td>
                  <td className="text-right">{s.avg_rounds ?? "n/a"}</td>
                  <td className="text-right">{usd(s.avg_overpay_when_saved)}</td>
                  <td className="text-right">{s.guardrail_blocks}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Left: live run + recorded list */}
        <div className="space-y-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <h2 className="text-sm font-semibold text-white">Run a live negotiation</h2>
            <label className="mt-3 block text-xs text-slate-400">
              Customer ID
              <input value={liveCustomer} onChange={(e) => setLiveCustomer(e.target.value)}
                className="mt-1 block w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-white" />
            </label>
            <label className="mt-3 block text-xs text-slate-400">
              Simulated persona
              <select value={livePersona} onChange={(e) => setLivePersona(e.target.value)}
                className="mt-1 block w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white">
                <option value="auto">Auto (from tickets)</option>
                {personas.map((p) => (
                  <option key={p.key} value={p.key}>{p.label}</option>
                ))}
              </select>
            </label>
            <button onClick={runLive} disabled={streaming || !liveCustomer.trim()}
              className="mt-4 flex w-full items-center justify-center gap-2 rounded-md bg-fuchsia-600 px-4 py-2 text-sm font-medium text-white hover:bg-fuchsia-500 disabled:opacity-50">
              {streaming ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
              {streaming ? "Negotiating..." : "Start negotiation"}
            </button>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <h2 className="mb-2 text-sm font-semibold text-white">Benchmark negotiations</h2>
            {rows.length === 0 && <p className="text-xs text-slate-500">Run evaluation/run_arena.py to record negotiations.</p>}
            <div className="max-h-96 space-y-1 overflow-y-auto">
              {rows.map((r) => (
                <button key={r.customer_id} onClick={() => openRecorded(r.customer_id)}
                  className={`flex w-full items-center justify-between rounded-md px-2 py-1.5 text-left text-xs hover:bg-slate-800 ${selected === r.customer_id ? "bg-slate-800" : ""}`}>
                  <span className="flex items-center gap-2">
                    {r.outcome === "saved"
                      ? <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                      : <XCircle className="h-3.5 w-3.5 text-rose-400" />}
                    <span className="font-mono text-slate-200">{r.customer_id}</span>
                  </span>
                  <PersonaBadge archetype={r.archetype} />
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Right: transcript */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 lg:col-span-2">
          {error && <div className="mb-3 rounded-md border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-300">{error}</div>}
          {!start && !error && (
            <p className="text-sm text-slate-500">Pick a recorded negotiation or start a live one.</p>
          )}
          {start && (
            <div className="mb-4 flex flex-wrap items-center gap-3 border-b border-slate-800 pb-3 text-xs text-slate-400">
              <span className="font-mono text-sm text-white">{start.customer_id}</span>
              <PersonaBadge archetype={start.archetype ?? ""} label={start.archetype_label} />
              <span>churn {Math.round((start.churn_prob ?? 0) * 100)}%</span>
              <span>LTV {usd(start.predicted_ltv)}</span>
              <span>bill {usd(start.monthly_charges)}/mo</span>
            </div>
          )}
          <div className="max-h-[560px] space-y-3 overflow-y-auto pr-1">
            {events.map((e, i) => <EventBubble key={i} e={e} />)}
            {streaming && (
              <div className="flex items-center gap-2 text-xs text-slate-500">
                <Loader2 className="h-3.5 w-3.5 animate-spin" /> waiting for the next message...
              </div>
            )}
            <div ref={bottomRef} />
          </div>
          {end && (
            <div className={`mt-4 rounded-lg border p-4 text-xs ${end.outcome === "saved" ? "border-emerald-500/30 bg-emerald-500/10" : "border-rose-500/30 bg-rose-500/10"}`}>
              <div className="flex items-center gap-2 text-sm font-semibold text-white">
                <Trophy className="h-4 w-4" />
                {end.outcome === "saved" ? "Customer saved" : "Customer lost"} after {end.rounds} offer(s)
              </div>
              <div className="mt-2 grid grid-cols-2 gap-2 text-slate-300 sm:grid-cols-4">
                <span>Final deal: <b className="font-mono">{usd(end.final_offer_value)}</b></span>
                <span>Hidden minimum: <b className="font-mono">{usd(end.reservation_value)}</b>{end.required_any?.length ? ` + ${end.required_any.join(" or ").replace(/_/g, " ")}` : ""}</span>
                <span>Policy max: <b className="font-mono">{usd(end.max_policy_offer_value)}</b> ({end.winnable ? "winnable" : "unwinnable"})</span>
                <span>Overpay: <b className="font-mono">{usd(end.overpay)}</b> &bull; blocked drafts: {end.guardrail_blocks}</span>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function EventBubble({ e }: { e: ArenaEvent }) {
  if (e.type === "customer") {
    return (
      <div className="flex gap-2">
        <User className="mt-1 h-4 w-4 shrink-0 text-slate-400" />
        <div className="max-w-[85%] rounded-lg rounded-tl-none border border-slate-700 bg-slate-800/70 px-3 py-2 text-sm text-slate-100">
          {e.text}
          {e.decision && (
            <div className={`mt-1 text-[11px] ${e.decision === "accept" ? "text-emerald-300" : e.decision === "walk_away" ? "text-rose-300" : "text-slate-400"}`}>
              decision: {e.decision.replace("_", " ")}{e.reason ? ` (${e.reason})` : ""}
            </div>
          )}
        </div>
      </div>
    );
  }
  if (e.type === "agent") {
    return (
      <div className="flex flex-row-reverse gap-2">
        <Bot className="mt-1 h-4 w-4 shrink-0 text-indigo-400" />
        <div className="max-w-[85%] rounded-lg rounded-tr-none border border-indigo-500/30 bg-indigo-500/10 px-3 py-2 text-sm text-slate-100">
          {e.text}
          <div className="mt-1 flex flex-wrap gap-1 text-[11px] text-indigo-200/80">
            <span className="font-mono">{Math.round((e.discount_pct ?? 0) * 100)}% x {e.promo_months}m = {usd(e.offer_value)}</span>
            {e.value_cap != null && <span className="rounded bg-slate-700/60 px-1">round limit {usd(e.value_cap)}</span>}
            {(e.actions ?? []).map((a) => <span key={a} className="rounded bg-indigo-500/20 px-1">{a.replace(/_/g, " ")}</span>)}
            {e.needs_manager_approval && <span className="rounded bg-amber-500/20 px-1 text-amber-200">needs manager sign-off</span>}
          </div>
        </div>
      </div>
    );
  }
  if (e.type === "blocked") {
    return (
      <div className="ml-auto max-w-[85%] rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
        <div className="flex items-center gap-1 font-semibold">
          <ShieldAlert className="h-3.5 w-3.5" /> Draft blocked by guardrail (attempt {e.attempt}), never sent
        </div>
        <p className="mt-1 text-rose-300/70 line-through">{e.draft?.message}</p>
        <ul className="mt-1 list-disc pl-4">
          {(e.reasons ?? []).map((r, i) => <li key={i}>{r}</li>)}
        </ul>
      </div>
    );
  }
  return null;
}

function ComparisonBanner({ c }: { c: ArenaComparison }) {
  const m = (k: string) => c.metrics[k] ?? { baseline: null, concession: null };
  const save = m("save_rate_winnable_pct");
  const over = m("avg_overpay_per_saved_customer");
  const deal = m("avg_discount_per_saved_customer");
  const rounds = m("avg_rounds");
  return (
    <div className="rounded-xl border border-fuchsia-500/30 bg-fuchsia-500/5 p-4">
      <h2 className="text-sm font-semibold text-white">
        Before vs after on the same {c.paired_customers} customers
      </h2>
      <div className="mt-3 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
        <Delta label="Save rate" before={pct(save.baseline)} after={pct(save.concession)} />
        <Delta label="Overpay per save" before={usd(over.baseline)} after={usd(over.concession)}
          note={c.paired_overpay_reduction_pct != null ? `${c.paired_overpay_reduction_pct}% less (paired)` : undefined} />
        <Delta label="Avg deal per save" before={usd(deal.baseline)} after={usd(deal.concession)}
          note={c.paired_discount_reduction_pct != null ? `${c.paired_discount_reduction_pct}% less (paired)` : undefined} />
        <Delta label="Avg offers per negotiation" before={String(rounds.baseline ?? "n/a")} after={String(rounds.concession ?? "n/a")} />
      </div>
      {c.lost_by_concession_only.length > 0 && (
        <p className="mt-2 text-xs text-amber-300">
          Lost only with the concession ladder: {c.lost_by_concession_only.join(", ")}
        </p>
      )}
    </div>
  );
}

function Delta({ label, before, after, note }: { label: string; before: string; after: string; note?: string }) {
  return (
    <div>
      <div className="text-slate-400">{label}</div>
      <div className="mt-1 font-mono text-sm">
        <span className="text-slate-400 line-through decoration-slate-600">{before}</span>{" "}
        <span className="text-white">&rarr; {after}</span>
      </div>
      {note && <div className="text-emerald-300">{note}</div>}
    </div>
  );
}

function Kpi({ label, value, sub, accent }: { label: string; value: string; sub: string; accent: string }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
      <div className="text-xs text-slate-400">{label}</div>
      <p className={`mt-2 font-mono text-2xl font-bold ${accent}`}>{value}</p>
      <p className="mt-1 text-xs text-slate-400">{sub}</p>
    </div>
  );
}
