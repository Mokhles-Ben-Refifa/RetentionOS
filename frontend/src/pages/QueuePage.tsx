import { useEffect, useState } from "react";
import { ArrowUpRight, ChevronLeft, ChevronRight, Search } from "lucide-react";
import { LtvTierBadge, RiskBadge, StatusBadge } from "../components/Badges";
import { api } from "../lib/api";
import type { CustomerSummary } from "../types/api";

interface QueuePageProps {
  onInvestigate: (customerId: string) => void;
}

const PAGE_SIZE = 20;

export default function QueuePage({ onInvestigate }: QueuePageProps) {
  const [items, setItems] = useState<CustomerSummary[]>([]);
  const [total, setTotal] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const [search, setSearch] = useState<string>("");
  const [minChurn, setMinChurn] = useState<number>(0.5);
  const [contract, setContract] = useState<string>("All");
  const [internetService, setInternetService] = useState<string>("All");
  const [ltvTier, setLtvTier] = useState<string>("all");
  const [retentionStatus, setRetentionStatus] = useState<string>("unactioned");
  const [page, setPage] = useState<number>(0);

  useEffect(() => {
    let active = true;
    setLoading(true);
    api
      .queue({
        limit: PAGE_SIZE,
        offset: page * PAGE_SIZE,
        min_churn_prob: minChurn,
        search,
        contract,
        internet_service: internetService,
        ltv_tier: ltvTier,
        retention_status: retentionStatus,
      })
      .then((res) => {
        if (!active) return;
        setItems(res.items);
        setTotal(res.total);
        setError(null);
      })
      .catch((e: Error) => {
        if (active) setError(e.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [search, minChurn, contract, internetService, ltvTier, retentionStatus, page]);

  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-white">High-Risk Customer Queue</h1>
        <p className="mt-1 text-sm text-slate-400">
          Customers prioritized by expected revenue risk (<code className="text-indigo-300">churn_prob &times; predicted_ltv</code>).
        </p>
      </div>

      {/* Filter Bar */}
      <div className="grid grid-cols-1 gap-3 rounded-xl border border-slate-800 bg-slate-900/60 p-4 md:grid-cols-2 lg:grid-cols-6">
        <div className="relative">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
          <input
            type="text"
            value={search}
            onChange={(e) => {
              setPage(0);
              setSearch(e.target.value);
            }}
            placeholder="Search Customer ID..."
            className="w-full rounded-lg border border-slate-700 bg-slate-950 py-2 pl-9 pr-3 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
          />
        </div>

        <div>
          <label className="mb-1 flex justify-between text-xs text-slate-400">
            <span>Min Churn Risk</span>
            <span className="font-mono text-indigo-300">{Math.round(minChurn * 100)}%</span>
          </label>
          <input
            type="range"
            min={0}
            max={0.9}
            step={0.05}
            value={minChurn}
            onChange={(e) => {
              setPage(0);
              setMinChurn(Number(e.target.value));
            }}
            className="w-full accent-indigo-500"
          />
        </div>

        <select
          value={contract}
          onChange={(e) => {
            setPage(0);
            setContract(e.target.value);
          }}
          className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-200 focus:border-indigo-500 focus:outline-none"
        >
          <option value="All">All Contracts</option>
          <option value="Month-to-month">Month-to-month</option>
          <option value="One year">One year</option>
          <option value="Two year">Two year</option>
        </select>

        <select
          value={internetService}
          onChange={(e) => {
            setPage(0);
            setInternetService(e.target.value);
          }}
          className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-200 focus:border-indigo-500 focus:outline-none"
        >
          <option value="All">All Internet Tiers</option>
          <option value="Fiber optic">Fiber optic</option>
          <option value="DSL">DSL</option>
          <option value="No">No internet service</option>
        </select>

        <select
          value={ltvTier}
          onChange={(e) => {
            setPage(0);
            setLtvTier(e.target.value);
          }}
          className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-200 focus:border-indigo-500 focus:outline-none"
        >
          <option value="all">All LTV Tiers</option>
          <option value="high">High LTV (&ge;$750)</option>
          <option value="mid">Mid LTV ($350-$750)</option>
          <option value="low">Low LTV (&lt;$350)</option>
        </select>

        <select
          value={retentionStatus}
          onChange={(e) => {
            setPage(0);
            setRetentionStatus(e.target.value);
          }}
          className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-200 focus:border-indigo-500 focus:outline-none"
        >
          <option value="unactioned">Unactioned Only</option>
          <option value="all">All Statuses</option>
          <option value="pending_approval">Pending Approval</option>
          <option value="actioned">Already Actioned</option>
        </select>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-300">
          {error}
        </div>
      )}

      {/* Data Table */}
      <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/60">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-800 bg-slate-950/70 text-xs uppercase text-slate-400">
              <tr>
                <th className="px-4 py-3">Customer</th>
                <th className="px-4 py-3">Churn Risk</th>
                <th className="px-4 py-3">12m LTV</th>
                <th className="px-4 py-3">Max Budget</th>
                <th className="px-4 py-3">Monthly Bill</th>
                <th className="px-4 py-3">Contract / Service</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {loading ? (
                <tr>
                  <td colSpan={8} className="px-4 py-10 text-center text-slate-400">
                    Scoring queue with LightGBM...
                  </td>
                </tr>
              ) : items.length === 0 ? (
                <tr>
                  <td colSpan={8} className="px-4 py-10 text-center text-slate-400">
                    No customers match the current filters.
                  </td>
                </tr>
              ) : (
                items.map((row) => (
                  <tr key={row.customer_id} className="hover:bg-slate-800/40">
                    <td className="px-4 py-3 font-mono font-medium text-white">
                      {row.customer_id}
                      <div className="text-xs font-sans text-slate-400">
                        {row.tenure_months} mo tenure
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <RiskBadge prob={row.churn_probability} />
                    </td>
                    <td className="px-4 py-3">
                      <div className="font-mono text-slate-200">${row.predicted_ltv.toFixed(2)}</div>
                      <div className="mt-0.5">
                        <LtvTierBadge tier={row.ltv_tier} />
                      </div>
                    </td>
                    <td className="px-4 py-3 font-mono text-emerald-300">
                      ${row.max_retention_budget.toFixed(2)}
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-300">
                      ${row.monthly_charges.toFixed(2)}/mo
                    </td>
                    <td className="px-4 py-3 text-xs text-slate-300">
                      <div>{row.contract}</div>
                      <div className="text-slate-400">
                        {row.internet_service} &bull; {row.payment_method}
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <StatusBadge status={row.retention_status} />
                    </td>
                    <td className="px-4 py-3 text-right">
                      <button
                        onClick={() => onInvestigate(row.customer_id)}
                        className="inline-flex items-center gap-1 rounded-lg bg-indigo-600/20 px-3 py-1.5 text-xs font-semibold text-indigo-300 ring-1 ring-indigo-500/40 hover:bg-indigo-600 hover:text-white"
                      >
                        Investigate
                        <ArrowUpRight className="h-3.5 w-3.5" />
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination Footer */}
        <div className="flex items-center justify-between border-t border-slate-800 px-4 py-3 text-xs text-slate-400">
          <span>
            Showing {items.length} of {total.toLocaleString()} matching accounts (Page {page + 1} /{" "}
            {totalPages})
          </span>
          <div className="flex items-center gap-2">
            <button
              disabled={page === 0}
              onClick={() => setPage((p) => Math.max(0, p - 1))}
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 px-2.5 py-1 text-slate-300 hover:bg-slate-800 disabled:opacity-40"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              Prev
            </button>
            <button
              disabled={page + 1 >= totalPages}
              onClick={() => setPage((p) => p + 1)}
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 px-2.5 py-1 text-slate-300 hover:bg-slate-800 disabled:opacity-40"
            >
              Next
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
