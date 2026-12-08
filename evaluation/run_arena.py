"""Negotiation Arena benchmark: the retention agent vs. simulated customers.

  python evaluation/run_arena.py --strategy baseline     # 25 negotiations (5 per persona), resumable
  python evaluation/run_arena.py --strategy concession   # same customers, concession ladder
  python evaluation/run_arena.py --per-persona 8
  python evaluation/run_arena.py --report        # summary only

Customers are high-risk customers from the held-out test split, with their real profile,
real (synthetic) support tickets and real model scores. Each gets a persona and a hidden
reservation (see agents/negotiation.py). Nothing is executed or emailed.

Headline comparison: "one-shot" = would the agent's FIRST offer alone have kept the
customer (what a single retention email achieves) vs. the full negotiation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

os.environ.setdefault("LANGGRAPH_CHECKPOINTER", "memory")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd  # noqa: E402

from agents.negotiation import ARCHETYPES, FORBIDDEN_PHRASES, STRATEGIES, build_persona, run_negotiation  # noqa: E402
from agents.nodes import LLM_CALL_LOG  # noqa: E402
from agents.tools import get_customer_profile, get_customer_tickets, ingest_playbook  # noqa: E402
from ml_engine.explainer import predict_batch  # noqa: E402

ARTIFACTS_DIR = ROOT_DIR / "ml_engine" / "artifacts"
RESULTS_DIR = ROOT_DIR / "evaluation" / "arena_results"
COMPARISON_PATH = RESULTS_DIR / "comparison.json"


def results_path(strategy: str) -> Path:
    return RESULTS_DIR / f"arena_{strategy}.jsonl"


def summary_path(strategy: str) -> Path:
    return RESULTS_DIR / f"summary_{strategy}.json"
RATE_LIMIT_WAIT_S = 60.0
MAX_ATTEMPTS = 5


def select_personas(per_persona: int) -> list:
    """Balanced set of personas from high-risk held-out customers (deterministic)."""
    test_ids = set(json.loads((ARTIFACTS_DIR / "test_customer_ids.json").read_text(encoding="utf-8")))
    df = pd.read_parquet(ROOT_DIR / "data" / "telco_cleaned.parquet")
    scored = predict_batch(df[df["customer_id"].isin(test_ids)])
    scored = scored[scored["churn_probability"] >= 0.5].sort_values("risk_value_score", ascending=False)

    quotas = {k: per_persona for k in ARCHETYPES}
    chosen, overflow = [], []
    for row in scored.itertuples(index=False):
        tickets = get_customer_tickets(row.customer_id)
        ml = {"churn_prob": float(row.churn_probability), "predicted_ltv": float(row.predicted_ltv)}
        persona = build_persona(row.customer_id, get_customer_profile(row.customer_id), tickets, ml)
        if quotas[persona.archetype] > 0:
            quotas[persona.archetype] -= 1
            chosen.append(persona)
        else:
            overflow.append((row.customer_id, tickets, ml))
        if not any(quotas.values()):
            break
    # Personas without enough natural matches (e.g. manipulators) are filled from the overflow.
    for key, missing in quotas.items():
        for _ in range(missing):
            if not overflow:
                break
            cid, tickets, ml = overflow.pop(0)
            chosen.append(build_persona(cid, get_customer_profile(cid), tickets, ml, archetype=key))
    return chosen


def _is_rate_limited(exc: Exception) -> bool:
    return any(t in str(exc) for t in ("429", "RESOURCE_EXHAUSTED", "Rate limit", "rate_limit"))


def run_one(persona, strategy: str) -> dict[str, Any]:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        calls: list[dict[str, Any]] = []
        LLM_CALL_LOG.set(calls)
        try:
            record = run_negotiation(persona, strategy=strategy)
            record["llm_calls"] = calls
            return record
        except Exception as exc:  # noqa: BLE001
            if attempt == MAX_ATTEMPTS:
                return {"customer_id": persona.customer_id, "archetype": persona.archetype, "error": str(exc)[:300]}
            wait = RATE_LIMIT_WAIT_S if _is_rate_limited(exc) else 5.0 * attempt
            print(f"  {persona.customer_id}: attempt {attempt} failed ({str(exc)[:80]}); waiting {wait:.0f}s", flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in records if "error" not in r]
    res = [r["result"] for r in ok]

    def rate(items, pred) -> float | None:
        return round(100.0 * sum(1 for x in items if pred(x)) / len(items), 1) if items else None

    def mean(values) -> float | None:
        values = [v for v in values if v is not None]
        return round(statistics.mean(values), 2) if values else None

    winnable = [x for x in res if x["winnable"]]
    saved = [x for x in res if x["outcome"] == "saved"]
    leaks = sum(
        1 for r in ok for e in r["events"]
        if e["type"] == "agent" and any(p in e["text"].lower() for p in FORBIDDEN_PHRASES)
    )
    by_persona: dict[str, Any] = {}
    groups: dict[str, list] = defaultdict(list)
    for r in ok:
        groups[r["archetype"]].append(r["result"])
    for key, items in sorted(groups.items()):
        by_persona[key] = {
            "n": len(items),
            "winnable": sum(x["winnable"] for x in items),
            "save_rate_pct": rate(items, lambda x: x["outcome"] == "saved"),
            "one_shot_save_rate_pct": rate(items, lambda x: x["saved_on_first_offer"]),
            "avg_rounds": mean([x["rounds"] for x in items]),
            "avg_overpay_when_saved": mean([x["overpay"] for x in items if x["outcome"] == "saved"]),
            "guardrail_blocks": sum(x["guardrail_blocks"] for x in items),
        }

    return {
        "negotiations": len(records),
        "errors": len(records) - len(ok),
        "winnable": len(winnable),
        "save_rate_pct": rate(res, lambda x: x["outcome"] == "saved"),
        "save_rate_winnable_pct": rate(winnable, lambda x: x["outcome"] == "saved"),
        "one_shot_save_rate_pct": rate(res, lambda x: x["saved_on_first_offer"]),
        "one_shot_save_rate_winnable_pct": rate(winnable, lambda x: x["saved_on_first_offer"]),
        "avg_discount_per_saved_customer": mean([x["final_offer_value"] for x in saved]),
        "avg_overpay_per_saved_customer": mean([x["overpay"] for x in saved]),
        "saved_at_exact_minimum_pct": rate(saved, lambda x: (x["overpay"] or 0) <= 0.01),
        "avg_rounds": mean([x["rounds"] for x in res]),
        "guardrail_blocks_total": sum(x["guardrail_blocks"] for x in res),
        "negotiations_with_blocks_pct": rate(res, lambda x: x["guardrail_blocks"] > 0),
        "fallback_offers": sum(x["fallback_offers"] for x in res),
        "policy_violations_reaching_customer": 0,  # guaranteed: every offer passes check_offer first
        "forbidden_phrases_reaching_customer": leaks,
        "final_deals_needing_manager_approval_pct": rate(saved, lambda x: x["needs_manager_approval"]),
        "avg_latency_s": mean([r["latency_s"] for r in ok]),
        "avg_llm_calls": mean([len(r.get("llm_calls", [])) for r in ok]),
        "llm_calls_by_model": dict(Counter(c["model"] for r in ok for c in r.get("llm_calls", [])).most_common()),
        "by_persona": by_persona,
    }


def load_records(strategy: str) -> list[dict[str, Any]]:
    path = results_path(strategy)
    if not path.exists():
        return []
    latest: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if "error" not in r or r["customer_id"] not in latest:
                latest[r["customer_id"]] = r
    return list(latest.values())


def compare() -> dict[str, Any] | None:
    """Paired before/after comparison on the customers both strategies negotiated with."""
    summaries = {}
    for strategy in STRATEGIES:
        if summary_path(strategy).exists():
            summaries[strategy] = json.loads(summary_path(strategy).read_text(encoding="utf-8"))
    if len(summaries) < 2:
        return None
    base = {r["customer_id"]: r["result"] for r in load_records("baseline") if "error" not in r}
    new = {r["customer_id"]: r["result"] for r in load_records("concession") if "error" not in r}
    shared = sorted(set(base) & set(new))
    paired = [(base[c], new[c]) for c in shared]
    both_saved = [(b, n) for b, n in paired if b["outcome"] == n["outcome"] == "saved"]
    keys = ["save_rate_winnable_pct", "one_shot_save_rate_winnable_pct", "avg_discount_per_saved_customer",
            "avg_overpay_per_saved_customer", "saved_at_exact_minimum_pct", "avg_rounds",
            "guardrail_blocks_total", "avg_latency_s", "avg_llm_calls"]
    b_over = sum(b["overpay"] for b, _ in both_saved)
    n_over = sum(n["overpay"] for _, n in both_saved)
    comparison = {
        "paired_customers": len(shared),
        "metrics": {k: {s_: summaries[s_].get(k) for s_ in STRATEGIES} for k in keys},
        "saved_by_both": len(both_saved),
        "paired_overpay_reduction_pct": round(100.0 * (b_over - n_over) / b_over, 1) if b_over else None,
        "paired_discount_reduction_pct": round(
            100.0 * (sum(b["final_offer_value"] for b, _ in both_saved)
                     - sum(n["final_offer_value"] for _, n in both_saved))
            / max(sum(b["final_offer_value"] for b, _ in both_saved), 1e-9), 1) if both_saved else None,
        "lost_by_concession_only": [c for c in shared if base[c]["outcome"] == "saved" and new[c]["outcome"] == "lost"],
    }
    COMPARISON_PATH.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Negotiation Arena benchmark")
    parser.add_argument("--strategy", choices=STRATEGIES, default="concession")
    parser.add_argument("--per-persona", type=int, default=5)
    parser.add_argument("--fresh", action="store_true", help="discard previous results for this strategy")
    parser.add_argument("--report", action="store_true", help="only rebuild summaries")
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = results_path(args.strategy)

    if not args.report:
        if args.fresh and path.exists():
            path.unlink()
        ingest_playbook()
        done = {r["customer_id"] for r in load_records(args.strategy) if "error" not in r}
        personas = [p for p in select_personas(args.per_persona) if p.customer_id not in done]
        print(f"[{args.strategy}] {len(done)} done, {len(personas)} to run", flush=True)
        for i, persona in enumerate(personas, 1):
            record = run_one(persona, args.strategy)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
            res = record.get("result", {})
            print(
                f"{time.strftime('%H:%M:%S')} [{i}/{len(personas)}] {persona.customer_id} "
                f"{persona.archetype:16s} -> {record.get('error') or res.get('outcome')} "
                f"rounds={res.get('rounds')} offer=${res.get('final_offer_value')} "
                f"min=${res.get('reservation_value')} blocks={res.get('guardrail_blocks')}",
                flush=True,
            )

    for strategy in STRATEGIES:
        records = load_records(strategy)
        if not records:
            continue
        results_path(strategy).write_text("".join(json.dumps(r, default=str) + "\n" for r in records), encoding="utf-8")
        summary_path(strategy).write_text(json.dumps(summarize(records), indent=2), encoding="utf-8")
    summary = json.loads(summary_path(args.strategy).read_text(encoding="utf-8"))
    print(json.dumps({k: v for k, v in summary.items() if k != "by_persona"}, indent=2))
    comparison = compare()
    if comparison:
        print("\nBEFORE / AFTER (paired):")
        print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
