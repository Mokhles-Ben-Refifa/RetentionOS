"""Evaluate ML metrics on the held-out test split and multi-agent compliance on 50 high-risk users."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
import statistics
from pathlib import Path
import sys
import time
from typing import Any
import uuid

import pandas as pd

import os

# Benchmark threads never need to survive a restart: keep checkpoints in memory.
os.environ.setdefault("LANGGRAPH_CHECKPOINTER", "memory")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.graph import get_retention_graph
from agents.nodes import LLM_CALL_LOG, evaluate_policy_guardrails
from agents.tools import get_gemini_api_key, get_langfuse_callbacks, ingest_playbook
from ml_engine.explainer import explain_customer, predict_batch

ARTIFACTS_DIR = ROOT_DIR / "ml_engine" / "artifacts"
PARQUET_PATH = ROOT_DIR / "data" / "telco_cleaned.parquet"
RESULTS_PATH = ROOT_DIR / "evaluation" / "benchmark_results.json"

# Groq free tier limits tokens per minute; one full window is enough to recover.
RATE_LIMIT_WAIT_S = 60.0
_PROGRESS = {"done": 0, "total": 0}


def _progress(customer_id: str, message: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    print(f"{stamp} [{_PROGRESS['done']}/{_PROGRESS['total']}] {customer_id}: {message}", flush=True)


def _is_rate_limited(exc: Exception) -> bool:
    msg = str(exc)
    return any(tok in msg for tok in ("429", "RESOURCE_EXHAUSTED", "Rate limit", "rate_limit"))


def _select_high_risk_test_customers(sample_size: int = 50) -> list[dict[str, Any]]:
    """Sample top high-risk customers strictly from the 20% held-out test split."""
    test_ids = set(
        json.loads((ARTIFACTS_DIR / "test_customer_ids.json").read_text(encoding="utf-8"))
    )
    df = pd.read_parquet(PARQUET_PATH)
    test_df = df[df["customer_id"].isin(test_ids)]
    scored = predict_batch(test_df)
    high_risk = scored[scored["churn_probability"] >= 0.50].sort_values(
        "risk_value_score", ascending=False
    )
    return high_risk.head(sample_size).to_dict(orient="records")


async def _evaluate_single_customer(
    record: dict[str, Any],
    semaphore: asyncio.Semaphore,
    max_attempts: int = 6,
) -> dict[str, Any]:
    """Run LangGraph workflow with bounded concurrency and exponential backoff on rate limits."""
    customer_id = record["customer_id"]
    explanation = explain_customer(record, top_k=4)
    graph = get_retention_graph()

    initial_state = {
        "customer_id": customer_id,
        "ml_prediction": {
            "churn_prob": explanation["churn_probability"],
            "predicted_ltv": explanation["predicted_ltv"],
            "shap_drivers": explanation["top_drivers"],
        },
        "retry_count": 0,
    }

    rate_limit_wait_s = 0.0
    async with semaphore:
        delay = 2.0
        for attempt in range(1, max_attempts + 1):
            t0 = time.perf_counter()
            thread_id = f"bench-{customer_id}-{uuid.uuid4().hex[:6]}"
            config = {
                "configurable": {"thread_id": thread_id},
                "callbacks": get_langfuse_callbacks(),
            }
            llm_calls: list[dict[str, Any]] = []
            LLM_CALL_LOG.set(llm_calls)  # copied into the worker thread's context
            try:
                state = await asyncio.to_thread(graph.invoke, initial_state, config)
                latency = time.perf_counter() - t0
                _PROGRESS["done"] += 1
                _progress(customer_id, f"ok in {latency:.1f}s ({len(llm_calls)} LLM calls)")
                break
            except Exception as exc:
                if attempt == max_attempts:
                    _progress(customer_id, f"ERROR after {attempt} attempts: {str(exc)[:120]}")
                    return {
                        "customer_id": customer_id,
                        "error": str(exc),
                        "compliant": False,
                        "self_corrected": False,
                        "had_retry": False,
                        "latency_s": 0.0,
                    }
                if _is_rate_limited(exc):
                    # Free-tier limits are tokens-per-minute: wait for the window to reset
                    # instead of burning attempts on short backoffs.
                    wait = RATE_LIMIT_WAIT_S
                    _progress(customer_id, f"all models rate-limited, waiting {wait:.0f}s (attempt {attempt})")
                else:
                    wait = delay
                    delay *= 2.0
                rate_limit_wait_s += wait
                await asyncio.sleep(wait)

    # Deterministic policy compliance verification (independent of LLM judge)
    profile = state.get("customer_profile", record)
    tickets = state.get("ticket_history", [])
    det_ok, det_reasons, discount_cost, _ = evaluate_policy_guardrails(
        monthly_charges=float(profile["monthly_charges"]),
        predicted_ltv=float(explanation["predicted_ltv"]),
        discount_pct=float(state.get("discount_pct", 0.0)),
        promo_months=int(state.get("promo_months", 0)),
        escalate_engineering=bool(state.get("escalate_engineering", False)),
        ticket_history=tickets,
    )

    retries = int(state.get("retry_count", 0))
    had_retry = retries > 0
    self_corrected = had_retry and bool(state.get("guardrail_passed", False)) and det_ok
    first_attempt_compliant = bool(state.get("first_attempt_compliant", det_ok and not had_retry))

    return {
        "customer_id": customer_id,
        "churn_prob": explanation["churn_probability"],
        "predicted_ltv": explanation["predicted_ltv"],
        "proposed_action": state.get("proposed_action"),
        "discount_cost": discount_cost,
        "escalate_engineering": bool(state.get("escalate_engineering", False)),
        "compliant": det_ok,
        "first_attempt_compliant": first_attempt_compliant,
        "violation_reasons": det_reasons,
        "had_retry": had_retry,
        "retries": retries,
        "self_corrected": self_corrected,
        "sent_to_human": bool(state.get("requires_human_approval", False)),
        "latency_s": round(latency, 3),
        "rate_limit_wait_s": round(rate_limit_wait_s, 1),
        "llm_calls": llm_calls,
    }


async def run_benchmark(
    sample_size: int = 50, ml_only: bool = False, concurrency: int = 1
) -> dict[str, Any]:
    """Execute held-out ML summary and optional multi-agent benchmark."""
    schema = json.loads((ARTIFACTS_DIR / "feature_schema.json").read_text(encoding="utf-8"))
    ml_metrics = schema["metrics"]
    sample = _select_high_risk_test_customers(sample_size=sample_size)

    summary: dict[str, Any] = {
        "ml_metrics": ml_metrics,
        "agent_sample_size": len(sample),
        "mode": "ml_only" if ml_only else "full_pipeline",
    }

    if ml_only:
        RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("ML Benchmark Summary (held-out 20% test split):")
        print(json.dumps(summary, indent=2))
        return summary

    # Fail fast before spawning 50 concurrent tasks if GEMINI_API_KEY is unset
    get_gemini_api_key()
    ingest_playbook()
    semaphore = asyncio.Semaphore(max(1, concurrency))
    _PROGRESS.update(done=0, total=len(sample))
    tasks = [_evaluate_single_customer(rec, semaphore) for rec in sample]
    cases = await asyncio.gather(*tasks)

    valid_cases = [c for c in cases if "error" not in c]
    n_valid = max(len(valid_cases), 1)
    compliant_count = sum(1 for c in valid_cases if c["compliant"])
    first_ok_count = sum(1 for c in valid_cases if c["first_attempt_compliant"])
    retry_cases = [c for c in valid_cases if c["had_retry"]]
    corrected_count = sum(1 for c in retry_cases if c["self_corrected"])
    latencies = sorted(c["latency_s"] for c in valid_cases)
    all_calls = [call for c in valid_cases for call in c["llm_calls"]]
    model_counts = Counter(call["model"] for call in all_calls)

    summary["concurrency"] = concurrency
    summary["agent_metrics"] = {
        "evaluated_cases": len(valid_cases),
        "errors": len(cases) - len(valid_cases),
        # Strategist's first offer, before any guardrail feedback: the real agent quality signal.
        "first_attempt_compliance_rate_pct": round(100.0 * first_ok_count / n_valid, 2),
        # Final offer after the self-correction loop (deterministic check is in-loop, so near 100% by design).
        "final_policy_compliance_rate_pct": round(100.0 * compliant_count / n_valid, 2),
        "retry_triggered_count": len(retry_cases),
        # None when no case needed a retry (nothing to self-correct).
        "guardrail_self_correction_rate_pct": round(100.0 * corrected_count / len(retry_cases), 2)
        if retry_cases
        else None,
        "sent_to_human_review_pct": round(
            100.0 * sum(1 for c in valid_cases if c["sent_to_human"]) / n_valid, 2
        ),
        "avg_latency_seconds": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "p50_latency_seconds": round(statistics.median(latencies), 2) if latencies else 0.0,
        "max_latency_seconds": round(latencies[-1], 2) if latencies else 0.0,
        "avg_llm_calls_per_case": round(len(all_calls) / n_valid, 2),
        # Time spent waiting out provider rate limits (excluded from latency above).
        "total_rate_limit_wait_seconds": round(sum(c["rate_limit_wait_s"] for c in valid_cases), 1),
        "llm_calls_by_model": dict(model_counts.most_common()),
    }
    summary["cases"] = cases

    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Churn & Retention Engine benchmark.")
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Customers evaluated in parallel. Keep at 1 on free-tier keys: higher values hit "
        "rate limits and inflate latency with fallback-model calls.",
    )
    parser.add_argument(
        "--ml-only",
        action="store_true",
        help="Run only held-out ML verification without calling Gemini API.",
    )
    args = parser.parse_args()
    asyncio.run(
        run_benchmark(
            sample_size=args.sample_size, ml_only=args.ml_only, concurrency=args.concurrency
        )
    )


if __name__ == "__main__":
    main()
