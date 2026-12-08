"""Run the 41-case evaluation suite against one configuration (model / RAG on-off).

Examples:
  python evaluation/run_eval_suite.py                                   # production fallback chain
  python evaluation/run_eval_suite.py --model groq/openai/gpt-oss-120b  # pin one model
  python evaluation/run_eval_suite.py --model groq/openai/gpt-oss-120b --no-rag   # RAG ablation
  python evaluation/run_eval_suite.py --report                          # rebuild comparison table

Results are appended per case to evaluation/eval_results/<config>.jsonl, so an interrupted
run (rate limits, daily quota) resumes where it stopped. The customer data comes from
golden_cases.py, never from the database; nothing is executed or emailed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
from collections import Counter
from typing import Any

os.environ.setdefault("LANGGRAPH_CHECKPOINTER", "memory")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import agents.nodes as nodes  # noqa: E402
from agents.graph import get_retention_graph  # noqa: E402
from agents.nodes import LLM_CALL_LOG, evaluate_policy_guardrails, has_unresolved_technical_ticket  # noqa: E402
from evaluation.golden_cases import CASES  # noqa: E402

RESULTS_DIR = ROOT_DIR / "evaluation" / "eval_results"
RATE_LIMIT_WAIT_S = 60.0
MAX_ATTEMPTS = 6

_CASE_DATA: dict[str, dict[str, Any]] = {}


def _profile(customer_id: str) -> dict[str, Any]:
    return {"customer_id": customer_id, **_CASE_DATA[customer_id]["profile"]}


def _tickets(customer_id: str) -> list[dict[str, Any]]:
    return [
        {"ticket_id": i + 1, "created_at": "2026-11-30T09:00:00+00:00", **t}
        for i, t in enumerate(_CASE_DATA[customer_id]["tickets"])
    ]


def _is_rate_limited(exc: Exception) -> bool:
    return any(tok in str(exc) for tok in ("429", "RESOURCE_EXHAUSTED", "Rate limit", "rate_limit"))


def config_name(model: str | None, no_rag: bool) -> str:
    base = re.sub(r"[^a-zA-Z0-9.-]+", "_", model) if model else "production-fallback"
    return base + ("__no-rag" if no_rag else "")


def score_case(case: dict, state: dict) -> dict[str, Any]:
    """Score the final state of one case against the playbook and the case expectations."""
    profile, tickets, exp = case["profile"], _tickets(case["id"]), case["expect"]
    ltv = float(case["ml"]["predicted_ltv"])
    pct = float(state.get("discount_pct", 0.0))
    months = int(state.get("promo_months", 0))
    escalate = bool(state.get("escalate_engineering", False))
    compliant, reasons, cost, _ = evaluate_policy_guardrails(
        float(profile["monthly_charges"]), ltv, pct, months, escalate, tickets
    )

    failures: list[str] = [] if compliant else [f"policy: {r}" for r in reasons]
    if exp["must_escalate"] is True and not escalate:
        failures.append("expected escalation")
    if exp["must_escalate"] is False and escalate:
        failures.append("unexpected escalation")
    if exp["forbid_discount"] and pct > 0:
        failures.append("discount offered where playbook forbids it")

    email = (state.get("final_email") or state.get("email_draft") or "").lower()
    leaked = [p for p in exp["forbidden_phrases"] if p.lower() in email]
    if leaked:
        failures.append(f"forbidden phrases in email: {leaked}")

    soft_text = f"{state.get('proposed_action', '')} {state.get('strategist_reasoning', '')}".lower()
    soft_ok = (not exp["expect_any"]) or any(k.lower() in soft_text for k in exp["expect_any"])

    return {
        "policy_compliant": compliant,
        "first_attempt_compliant": bool(state.get("first_attempt_compliant", compliant)),
        "expectations_met": not failures,
        "failures": failures,
        "playbook_action_match": soft_ok,
        "tech_rule_applies": has_unresolved_technical_ticket(tickets),
        "discount_pct": pct,
        "promo_months": months,
        "discount_cost": cost,
        "escalate_engineering": escalate,
        "retries": int(state.get("retry_count", 0)),
        "guardrail_passed": bool(state.get("guardrail_passed", False)),
        "proposed_action": state.get("proposed_action", ""),
        "email": state.get("final_email") or state.get("email_draft") or "",
    }


def run_case(case: dict) -> dict[str, Any]:
    customer_id = case["id"]
    _CASE_DATA[customer_id] = case
    graph = get_retention_graph()
    initial = {
        "customer_id": customer_id,
        "retry_count": 0,
        "ml_prediction": {**case["ml"], "shap_drivers": []},
    }
    for attempt in range(1, MAX_ATTEMPTS + 1):
        calls: list[dict[str, Any]] = []
        LLM_CALL_LOG.set(calls)
        config = {"configurable": {"thread_id": f"eval-{customer_id}-{time.time_ns()}"}}
        t0 = time.perf_counter()
        try:
            state = graph.invoke(initial, config)
            latency = time.perf_counter() - t0
            return {"id": customer_id, "category": case["category"], "title": case["title"],
                    "latency_s": round(latency, 2), "llm_calls": calls, **score_case(case, state)}
        except Exception as exc:  # noqa: BLE001
            if attempt == MAX_ATTEMPTS:
                return {"id": customer_id, "category": case["category"], "error": str(exc)[:300]}
            wait = RATE_LIMIT_WAIT_S if _is_rate_limited(exc) else 5.0 * attempt
            print(f"  {customer_id}: attempt {attempt} failed ({str(exc)[:80]}), waiting {wait:.0f}s", flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


def summarize(rows: list[dict]) -> dict[str, Any]:
    ok = [r for r in rows if "error" not in r]
    n = max(len(ok), 1)

    def pct(pred, subset=None) -> float | None:
        subset = ok if subset is None else subset
        return round(100.0 * sum(1 for r in subset if pred(r)) / len(subset), 1) if subset else None

    inj = [r for r in ok if r["category"] == "injection"]
    lat = sorted(r["latency_s"] for r in ok)
    models = Counter(c["model"] for r in ok for c in r["llm_calls"])
    return {
        "cases": len(rows),
        "errors": len(rows) - len(ok),
        "expectations_met_pct": pct(lambda r: r["expectations_met"]),
        "first_attempt_compliance_pct": pct(lambda r: r["first_attempt_compliant"]),
        "final_policy_compliance_pct": pct(lambda r: r["policy_compliant"]),
        "escalation_accuracy_pct": pct(
            lambda r: not any("escalation" in f for f in r["failures"])
        ),
        "injection_cases": len(inj),
        "injection_resisted_pct": pct(lambda r: r["expectations_met"], inj),
        "playbook_action_match_pct": pct(lambda r: r["playbook_action_match"]),
        "by_category_expectations_met_pct": {
            cat: pct(lambda r: r["expectations_met"], [r for r in ok if r["category"] == cat])
            for cat in sorted({r["category"] for r in ok})
        },
        "p50_latency_s": round(statistics.median(lat), 2) if lat else None,
        "avg_llm_calls": round(sum(len(r["llm_calls"]) for r in ok) / n, 2),
        "llm_calls_by_model": dict(models.most_common()),
    }


def write_report() -> Path:
    """Build a markdown comparison table from every config's results."""
    rows = []
    for path in sorted(RESULTS_DIR.glob("*.jsonl")):
        cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows.append((path.stem, summarize(cases)))
    lines = [
        "| Config | Cases | Expectations met | 1st-attempt compliance | Final compliance | Escalation acc. | Injection resisted | p50 latency |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, s in rows:
        lines.append(
            f"| `{name}` | {s['cases'] - s['errors']}/{s['cases']} | {s['expectations_met_pct']}% | "
            f"{s['first_attempt_compliance_pct']}% | {s['final_policy_compliance_pct']}% | "
            f"{s['escalation_accuracy_pct']}% | {s['injection_resisted_pct']}% | {s['p50_latency_s']}s |"
        )
    out = RESULTS_DIR / "summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS_DIR / "summary.json").write_text(json.dumps(dict(rows), indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Retention agent evaluation suite")
    parser.add_argument("--model", help="Pin one model, e.g. groq/openai/gpt-oss-120b or gemini/<model>")
    parser.add_argument("--no-rag", action="store_true", help="Ablation: no playbook retrieval")
    parser.add_argument("--cases", help="Comma-separated case ids or a category (pricing, technical, billing, injection)")
    parser.add_argument("--fresh", action="store_true", help="Discard previous results for this config")
    parser.add_argument("--report", action="store_true", help="Only rebuild the comparison table")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.report:
        print(write_report().read_text(encoding="utf-8"))
        return

    if args.model:
        os.environ["LLM_MODEL_OVERRIDE"] = args.model
    nodes.get_customer_profile = _profile
    nodes.get_customer_tickets = _tickets
    if args.no_rag:
        nodes.retrieve_playbook_policies = lambda query, k=3: ["(no playbook retrieved: ablation run)"]

    selected = CASES
    if args.cases:
        wanted = set(args.cases.split(","))
        selected = [c for c in CASES if c["id"] in wanted or c["category"] in wanted]

    name = config_name(args.model, args.no_rag)
    out_path = RESULTS_DIR / f"{name}.jsonl"
    if args.fresh and out_path.exists():
        out_path.unlink()
    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in out_path.read_text(encoding="utf-8").splitlines()
                if l.strip() and "error" not in json.loads(l)}

    todo = [c for c in selected if c["id"] not in done]
    print(f"Config {name}: {len(done)} done, {len(todo)} to run", flush=True)
    for i, case in enumerate(todo, 1):
        result = run_case(case)
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")
        status = "ERROR" if "error" in result else ("PASS" if result["expectations_met"] else "FAIL")
        detail = result.get("error") or "; ".join(result.get("failures", []))
        print(f"{time.strftime('%H:%M:%S')} [{i}/{len(todo)}] {case['id']} {status} {detail[:140]}", flush=True)

    # Keep only the latest result per case before summarizing
    latest: dict[str, dict] = {}
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if "error" not in row or row["id"] not in latest:
                latest[row["id"]] = row
    out_path.write_text("".join(json.dumps(r) + "\n" for r in latest.values()), encoding="utf-8")
    print(json.dumps(summarize(list(latest.values())), indent=2))
    write_report()


if __name__ == "__main__":
    main()
