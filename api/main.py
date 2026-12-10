"""FastAPI service exposing ML churn/LTV scoring, SHAP explainability, SSE streaming, and HITL Inbox."""

from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import secrets
import sys
from typing import Any, Iterator, Optional
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import joblib
import pandas as pd
from pydantic import BaseModel
from sqlalchemy.orm import Session

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.executor import execute_retention_action
from api.demo import DemoRateLimiter, client_ip, demo_mode
from agents.offer_text import check_terms_consistency, normalize_email_text
from agents.negotiation import ARCHETYPES, STRATEGIES, build_persona, negotiate
from agents.graph import get_retention_graph
from agents.nodes import human_approval_gate_node
from agents.tools import (
    get_customer_profile,
    get_customer_tickets,
    get_langfuse_callbacks,
    ingest_playbook,
)
from database import (
    AccountAdjustment,
    Customer,
    ExecutionReceipt,
    RetentionLog,
    RetentionRun,
    SessionLocal,
    get_db,
    init_db,
)
from ml_engine.drift import compute_drift, simulate_price_shock
from ml_engine.explainer import explain_customer, predict_batch
from ml_engine.features import FEATURE_COLS
from ml_engine.targeting import allocate_greedy, plan_budget

logger = logging.getLogger(__name__)

PLAYBOOK_DIR = ROOT_DIR / "data" / "playbook"
SCHEMA_PATH = ROOT_DIR / "ml_engine" / "artifacts" / "feature_schema.json"
DIAGNOSTICS_PATH = ROOT_DIR / "ml_engine" / "artifacts" / "model_diagnostics.json"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
ARTIFACTS_DIR = ROOT_DIR / "ml_engine" / "artifacts"
UPLIFT_SIM_PATH = ARTIFACTS_DIR / "uplift_simulation.json"
ARENA_DIR = ROOT_DIR / "evaluation" / "arena_results"
DRIFT_REF_PATH = ARTIFACTS_DIR / "drift_reference.json"

# Shared secret for endpoints that spend LLM budget or change customer accounts.
# Unset = open (local development only); always set it for any public deployment.
API_KEY = os.getenv("API_KEY", "").strip()
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if o.strip()
]


DEMO_LIMITER = DemoRateLimiter.from_env()


def _valid_key(supplied: str) -> bool:
    return bool(API_KEY) and secrets.compare_digest(supplied.encode(), API_KEY.encode())


def require_api_key(
    x_api_key: Optional[str] = Header(default=None),
    api_key: Optional[str] = Query(default=None, include_in_schema=False),
) -> None:
    """Check X-API-Key (or ?api_key= for EventSource/SSE, which cannot send headers).

    In demo mode no key is needed: every side effect is a dry run there.
    """
    if not API_KEY or demo_mode():
        return
    if not _valid_key(x_api_key or api_key or ""):
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")


def require_run_access(
    request: Request,
    x_api_key: Optional[str] = Header(default=None),
    api_key: Optional[str] = Query(default=None, include_in_schema=False),
) -> None:
    """For endpoints that spend LLM budget: the key, or a demo-mode run within the limits."""
    if _valid_key(x_api_key or api_key or ""):
        return
    if demo_mode():
        DEMO_LIMITER.consume(client_ip(request))
        return
    if API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")


class ApprovalRequest(BaseModel):
    """Payload for resuming a paused LangGraph thread at human_approval_gate."""

    approved: bool
    edited_email: Optional[str] = None


def _customer_row_to_dict(row: Customer) -> dict[str, Any]:
    """Convert a SQLAlchemy Customer row into a plain feature + metadata dict."""
    data = {col: getattr(row, col) for col in FEATURE_COLS}
    data["customer_id"] = row.customer_id
    return data


def _build_initial_state(row: Customer) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute ML + SHAP explanation and construct the initial LangGraph state."""
    explanation = explain_customer(_customer_row_to_dict(row), top_k=4)
    initial_state = {
        "customer_id": row.customer_id,
        "ml_prediction": {
            "churn_prob": explanation["churn_probability"],
            "predicted_ltv": explanation["predicted_ltv"],
            "shap_drivers": explanation["top_drivers"],
        },
        "retry_count": 0,
    }
    return explanation, initial_state


def _log_retention_action(
    db: Session,
    thread_id: str,
    customer_id: str,
    state: dict[str, Any],
) -> int:
    """Persist final or auto-approved retention decision into retention_logs."""
    ml_pred = state.get("ml_prediction", {})
    log_entry = RetentionLog(
        thread_id=thread_id,
        customer_id=customer_id,
        churn_prob=float(ml_pred.get("churn_prob", 0.0)),
        predicted_ltv=float(ml_pred.get("predicted_ltv", 0.0)),
        recommended_action=str(state.get("proposed_action", "")),
        discount_pct=float(state.get("discount_pct", 0.0)),
        promo_months=int(state.get("promo_months", 0)),
        discount_cost=float(state.get("discount_cost", 0.0)),
        escalate_engineering=bool(state.get("escalate_engineering", False)),
        approval_status=str(state.get("approval_status", "auto_approved")),
        final_email=state.get("final_email") or state.get("email_draft", ""),
    )
    db.add(log_entry)
    db.commit()
    db.refresh(log_entry)
    return log_entry.action_id


def _save_run_snapshot(
    db: Session,
    thread_id: str,
    customer_id: str,
    state: dict[str, Any],
    status: str,
) -> None:
    """Upsert full graph state snapshot into retention_runs for persistent HITL Inbox."""
    ml_pred = state.get("ml_prediction", {})
    existing = db.query(RetentionRun).filter(RetentionRun.thread_id == thread_id).first()
    payload = json.dumps(state, default=str)
    if existing is None:
        existing = RetentionRun(
            thread_id=thread_id,
            customer_id=customer_id,
            status=status,
            churn_prob=float(ml_pred.get("churn_prob", 0.0)),
            predicted_ltv=float(ml_pred.get("predicted_ltv", 0.0)),
            proposed_action=str(state.get("proposed_action", "")),
            discount_cost=float(state.get("discount_cost", 0.0)),
            escalate_engineering=bool(state.get("escalate_engineering", False)),
            state_json=payload,
        )
        db.add(existing)
    else:
        existing.status = status
        existing.proposed_action = str(state.get("proposed_action", ""))
        existing.discount_cost = float(state.get("discount_cost", 0.0))
        existing.escalate_engineering = bool(state.get("escalate_engineering", False))
        existing.state_json = payload
        existing.updated_at = datetime.now(timezone.utc)
    db.commit()


def _format_sse(event: str, data: dict[str, Any]) -> str:
    """Serialize a Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _get_customer_retention_statuses(db: Session) -> dict[str, dict[str, Any]]:
    """Map each customer_id to its latest retention status from retention_runs & retention_logs."""
    status_map: dict[str, dict[str, Any]] = {}

    logs = db.query(RetentionLog).order_by(RetentionLog.created_at.asc()).all()
    for log in logs:
        status_map[log.customer_id] = {
            "status": log.approval_status,
            "action_id": log.action_id,
            "thread_id": log.thread_id,
            "recommended_action": log.recommended_action,
            "discount_cost": float(log.discount_cost),
            "created_at": log.created_at.isoformat(),
        }

    pending_runs = (
        db.query(RetentionRun)
        .filter(RetentionRun.status == "pending_approval")
        .order_by(RetentionRun.created_at.asc())
        .all()
    )
    for run in pending_runs:
        status_map[run.customer_id] = {
            "status": "pending_approval",
            "action_id": None,
            "thread_id": run.thread_id,
            "recommended_action": run.proposed_action,
            "discount_cost": float(run.discount_cost),
            "created_at": run.created_at.isoformat(),
        }

    return status_map


def _score_filtered_customers(
    db: Session,
    min_churn_prob: float = 0.0,
    min_ltv: float = 0.0,
    search: str = "",
    contract: str = "",
    internet_service: str = "",
    ltv_tier: str = "",
    retention_status: str = "all",
    status_map: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Load customers, run batch LightGBM scoring, and apply platform filters."""
    rows = db.query(Customer).all()
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame([_customer_row_to_dict(r) for r in rows])
    scored = predict_batch(df)

    if status_map is not None:
        scored["retention_status"] = scored["customer_id"].map(
            lambda cid: status_map.get(cid, {}).get("status", "unactioned")
        )
    else:
        scored["retention_status"] = "unactioned"

    mask = (scored["churn_probability"] >= min_churn_prob) & (
        scored["predicted_ltv"] >= min_ltv
    )
    if search.strip():
        mask &= scored["customer_id"].str.contains(search.strip(), case=False, na=False)
    if contract.strip() and contract != "All":
        mask &= scored["contract"] == contract
    if internet_service.strip() and internet_service != "All":
        mask &= scored["internet_service"] == internet_service
    if ltv_tier == "low":
        mask &= scored["predicted_ltv"] < 350.0
    elif ltv_tier == "mid":
        mask &= (scored["predicted_ltv"] >= 350.0) & (scored["predicted_ltv"] < 750.0)
    elif ltv_tier == "high":
        mask &= scored["predicted_ltv"] >= 750.0

    if retention_status == "unactioned":
        mask &= scored["retention_status"] == "unactioned"
    elif retention_status == "pending_approval":
        mask &= scored["retention_status"] == "pending_approval"
    elif retention_status == "actioned":
        mask &= scored["retention_status"].isin(["approved", "auto_approved", "rejected"])

    return scored[mask].sort_values("risk_value_score", ascending=False)


def _serialize_customer_summary(row: pd.Series) -> dict[str, Any]:
    """Serialize a scored customer DataFrame row into a clean API dict."""
    ltv = float(row["predicted_ltv"])
    tier = "Low" if ltv < 350.0 else ("Mid" if ltv < 750.0 else "High")
    return {
        "customer_id": row["customer_id"],
        "monthly_charges": float(row["monthly_charges"]),
        "tenure_months": int(row["tenure_months"]),
        "contract": row["contract"],
        "internet_service": row["internet_service"],
        "payment_method": row["payment_method"],
        "churn_probability": float(row["churn_probability"]),
        "predicted_ltv": ltv,
        "ltv_tier": tier,
        "max_retention_budget": round(0.25 * ltv, 2),
        "risk_value_score": float(row["risk_value_score"]),
        "retention_status": str(row.get("retention_status", "unactioned")),
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize DB tables and idempotently ingest playbook docs into ChromaDB."""
    init_db()
    ingest_playbook()
    if demo_mode():
        logger.info("DEMO_MODE on: agent runs are rate-limited per visitor; all actions are dry runs.")
    elif not API_KEY:
        logger.warning("API_KEY is not set: agent and approval endpoints are unauthenticated.")
    yield


app = FastAPI(
    title="RetentionOS | Autonomous Churn & Retention Engine",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/auth/status")
def auth_status(request: Request) -> dict[str, Any]:
    """Tell the UI whether protected endpoints need an API key (and the demo quota left)."""
    if demo_mode():
        return {
            "auth_required": False,
            "demo_mode": True,
            "demo_runs_left": DEMO_LIMITER.remaining(client_ip(request)),
            "demo_runs_per_hour": DEMO_LIMITER.per_hour,
        }
    return {"auth_required": bool(API_KEY), "demo_mode": False}


@app.get("/dashboard/overview")
def dashboard_overview(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Return executive KPIs, risk distributions, and operational counts."""
    rows = db.query(Customer).all()
    if not rows:
        return {"total_customers": 0}

    df = pd.DataFrame([_customer_row_to_dict(r) for r in rows])
    churned_series = pd.Series([r.churned for r in rows])
    scored = predict_batch(df)
    status_map = _get_customer_retention_statuses(db)

    high_risk = scored[scored["churn_probability"] >= 0.50]
    high_risk_actioned = sum(
        1
        for cid in high_risk["customer_id"]
        if status_map.get(cid, {}).get("status") in ("approved", "auto_approved", "pending_approval", "rejected")
    )
    pending_count = (
        db.query(RetentionRun)
        .filter(RetentionRun.status == "pending_approval")
        .count()
    )
    executed_logs = (
        db.query(RetentionLog)
        .filter(RetentionLog.approval_status.in_(["approved", "auto_approved"]))
        .all()
    )

    ltv_tiers = [
        {
            "tier": "Low (<$350)",
            "total": int((scored["predicted_ltv"] < 350.0).sum()),
            "high_risk": int((high_risk["predicted_ltv"] < 350.0).sum()),
        },
        {
            "tier": "Mid ($350-$750)",
            "total": int(
                ((scored["predicted_ltv"] >= 350.0) & (scored["predicted_ltv"] < 750.0)).sum()
            ),
            "high_risk": int(
                (
                    (high_risk["predicted_ltv"] >= 350.0)
                    & (high_risk["predicted_ltv"] < 750.0)
                ).sum()
            ),
        },
        {
            "tier": "High (>=$750)",
            "total": int((scored["predicted_ltv"] >= 750.0).sum()),
            "high_risk": int((high_risk["predicted_ltv"] >= 750.0).sum()),
        },
    ]

    contract_breakdown = []
    for contract_type, grp in scored.groupby("contract"):
        contract_breakdown.append(
            {
                "contract": str(contract_type),
                "customers": int(len(grp)),
                "high_risk": int((grp["churn_probability"] >= 0.50).sum()),
                "avg_churn_prob": round(float(grp["churn_probability"].mean()), 4),
            }
        )

    ml_metrics = {}
    if SCHEMA_PATH.exists():
        ml_metrics = json.loads(SCHEMA_PATH.read_text(encoding="utf-8")).get("metrics", {})

    return {
        "total_customers": int(len(scored)),
        "historical_churn_rate": round(float(churned_series.mean()), 4),
        "high_risk_count": int(len(high_risk)),
        "actioned_high_risk_count": int(high_risk_actioned),
        "unactioned_high_risk_count": int(len(high_risk) - high_risk_actioned),
        "monthly_revenue_at_risk": round(float(high_risk["monthly_charges"].sum()), 2),
        "projected_12m_ltv_at_risk": round(float(high_risk["predicted_ltv"].sum()), 2),
        "pending_approvals_count": int(pending_count),
        "executed_actions_count": int(len(executed_logs)),
        "total_concessions_approved": round(
            sum(float(l.discount_cost) for l in executed_logs), 2
        ),
        "ltv_tiers": ltv_tiers,
        "contract_breakdown": contract_breakdown,
        "ml_metrics": ml_metrics,
    }


@app.get("/customers/high-risk")
@app.get("/users/high-risk")
def get_high_risk_customers(
    limit: int = Query(default=20, ge=1, le=200),
    min_churn_prob: float = Query(default=0.0, ge=0.0, le=1.0),
    min_ltv: float = Query(default=0.0, ge=0.0),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return top customers ranked by churn_probability * predicted_ltv."""
    filtered = _score_filtered_customers(
        db, min_churn_prob=min_churn_prob, min_ltv=min_ltv
    )
    if filtered.empty:
        return []
    return [
        _serialize_customer_summary(row) for _, row in filtered.head(limit).iterrows()
    ]


@app.get("/customers/queue")
def get_customer_queue(
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    min_churn_prob: float = Query(default=0.0, ge=0.0, le=1.0),
    min_ltv: float = Query(default=0.0, ge=0.0),
    search: str = Query(default=""),
    contract: str = Query(default="All"),
    internet_service: str = Query(default="All"),
    ltv_tier: str = Query(default="all"),
    retention_status: str = Query(default="all"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Paginated, filterable customer risk queue for the React platform table."""
    status_map = _get_customer_retention_statuses(db)
    filtered = _score_filtered_customers(
        db,
        min_churn_prob=min_churn_prob,
        min_ltv=min_ltv,
        search=search,
        contract=contract,
        internet_service=internet_service,
        ltv_tier="" if ltv_tier == "all" else ltv_tier,
        retention_status=retention_status,
        status_map=status_map,
    )
    if filtered.empty:
        return {"total": 0, "items": []}
    page = filtered.iloc[offset : offset + limit]
    return {
        "total": int(len(filtered)),
        "items": [_serialize_customer_summary(row) for _, row in page.iterrows()],
    }


@app.get("/customers/{customer_id}/explain")
@app.get("/users/{customer_id}/explain")
def explain_customer_endpoint(
    customer_id: str,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Fetch customer feature row + tickets from DB and compute LightGBM + SHAP on the fly."""
    row = db.query(Customer).filter(Customer.customer_id == customer_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found.")

    record = _customer_row_to_dict(row)
    explanation = explain_customer(record, top_k=4)
    explanation["profile"] = record
    explanation["tickets"] = get_customer_tickets(customer_id)
    explanation["latest_retention"] = _get_customer_retention_statuses(db).get(customer_id)
    adj = (
        db.query(AccountAdjustment)
        .filter(
            AccountAdjustment.customer_id == customer_id,
            AccountAdjustment.status == "active",
        )
        .order_by(AccountAdjustment.applied_at.desc())
        .first()
    )
    explanation["active_adjustment"] = (
        {
            "adjustment_id": adj.adjustment_id,
            "discount_pct": adj.discount_pct,
            "promo_months": adj.promo_months,
            "monthly_savings": adj.monthly_savings,
            "effective_monthly_charges": adj.effective_monthly_charges,
            "credit_amount": adj.credit_amount,
            "note": adj.note,
            "applied_at": adj.applied_at.isoformat(),
        }
        if adj
        else None
    )
    return explanation


@app.post("/retention/analyze/{customer_id}", dependencies=[Depends(require_run_access)])
def analyze_retention(
    customer_id: str,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Run LangGraph multi-agent workflow up to HITL interrupt or END."""
    row = db.query(Customer).filter(Customer.customer_id == customer_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found.")

    _, initial_state = _build_initial_state(row)
    thread_id = f"{customer_id}-{uuid.uuid4().hex[:8]}"

    graph = get_retention_graph()
    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": get_langfuse_callbacks(),
    }

    try:
        result_state = graph.invoke(initial_state, config=config)
    except RuntimeError as exc:
        code = 503 if "unavailable" in str(exc).lower() or "503" in str(exc) else 400
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Agent/LLM execution error: {exc}") from exc

    snapshot = graph.get_state(config)
    paused_for_approval = bool(snapshot.next)

    status = "pending_approval" if paused_for_approval else str(
        result_state.get("approval_status", "auto_approved")
    )
    _save_run_snapshot(db, thread_id, customer_id, result_state, status)

    action_id = None
    receipts: list[dict[str, Any]] = []
    if not paused_for_approval:
        action_id = _log_retention_action(db, thread_id, customer_id, result_state)
        receipts = execute_retention_action(db, action_id, customer_id, result_state)

    return {
        "thread_id": thread_id,
        "customer_id": customer_id,
        "paused_for_approval": paused_for_approval,
        "action_id": action_id,
        "receipts": receipts,
        "state": result_state,
    }


@app.get("/retention/analyze/{customer_id}/stream", dependencies=[Depends(require_run_access)])
def stream_analyze_retention(customer_id: str) -> StreamingResponse:
    """Stream real-time LangGraph node progress via Server-Sent Events (SSE)."""
    with SessionLocal() as db:
        row = db.query(Customer).filter(Customer.customer_id == customer_id).first()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found.")
        explanation, initial_state = _build_initial_state(row)

    thread_id = f"{customer_id}-{uuid.uuid4().hex[:8]}"
    graph = get_retention_graph()
    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": get_langfuse_callbacks(),
    }

    def event_generator() -> Iterator[str]:
        yield _format_sse(
            "started",
            {
                "thread_id": thread_id,
                "customer_id": customer_id,
                "ml_prediction": initial_state["ml_prediction"],
                "explanation": explanation,
            },
        )
        try:
            for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
                for node_name, update in chunk.items():
                    if node_name == "__interrupt__":
                        continue
                    yield _format_sse(
                        "node_complete",
                        {
                            "node": node_name,
                            "update": update,
                        },
                    )

            snapshot = graph.get_state(config)
            final_state = dict(snapshot.values)
            paused_for_approval = bool(snapshot.next)
            status = "pending_approval" if paused_for_approval else str(
                final_state.get("approval_status", "auto_approved")
            )

            with SessionLocal() as db_write:
                _save_run_snapshot(db_write, thread_id, customer_id, final_state, status)
                action_id = None
                receipts: list[dict[str, Any]] = []
                if not paused_for_approval:
                    action_id = _log_retention_action(
                        db_write, thread_id, customer_id, final_state
                    )
                    receipts = execute_retention_action(
                        db_write, action_id, customer_id, final_state
                    )

            yield _format_sse(
                "done",
                {
                    "thread_id": thread_id,
                    "customer_id": customer_id,
                    "paused_for_approval": paused_for_approval,
                    "action_id": action_id,
                    "receipts": receipts,
                    "state": final_state,
                },
            )
        except Exception as exc:
            yield _format_sse("error", {"detail": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/retention/inbox")
def get_approval_inbox(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    """Return all paused retention proposals awaiting human approval (survives restarts)."""
    runs = (
        db.query(RetentionRun)
        .filter(RetentionRun.status == "pending_approval")
        .order_by(RetentionRun.created_at.desc())
        .all()
    )
    items = []
    for r in runs:
        state = json.loads(r.state_json)
        items.append(
            {
                "thread_id": r.thread_id,
                "customer_id": r.customer_id,
                "status": r.status,
                "churn_prob": r.churn_prob,
                "predicted_ltv": r.predicted_ltv,
                "proposed_action": r.proposed_action,
                "discount_cost": r.discount_cost,
                "escalate_engineering": r.escalate_engineering,
                "created_at": r.created_at.isoformat(),
                "state": state,
            }
        )
    return items


@app.post("/retention/approve/{thread_id}", dependencies=[Depends(require_api_key)])
def approve_retention(
    thread_id: str,
    body: ApprovalRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Resume a paused LangGraph thread (or restore from DB if restarted) and log approval."""
    graph = get_retention_graph()
    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": get_langfuse_callbacks(),
    }

    db_run = db.query(RetentionRun).filter(RetentionRun.thread_id == thread_id).first()
    if db_run is None:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    if body.approved:
        # The email the customer receives must state exactly what is applied to the account,
        # including any edits the manager made. Checked before the run is claimed.
        state_for_check = json.loads(db_run.state_json)
        email = normalize_email_text(body.edited_email or state_for_check.get("email_draft", ""))
        mismatches = check_terms_consistency(
            email,
            float(state_for_check.get("discount_pct", 0.0)),
            int(state_for_check.get("promo_months", 0)),
            bool(state_for_check.get("escalate_engineering", False)),
        )
        if mismatches:
            raise HTTPException(
                status_code=422,
                detail="The email does not match the approved offer: " + "; ".join(mismatches)
                + ". Edit the email or reject the offer.",
            )
        body.edited_email = email

    # Atomically claim the run so a double-click or concurrent request cannot execute twice.
    claimed = (
        db.query(RetentionRun)
        .filter(
            RetentionRun.thread_id == thread_id,
            RetentionRun.status == "pending_approval",
        )
        .update({"status": "processing"}, synchronize_session=False)
    )
    db.commit()
    if not claimed:
        db.refresh(db_run)
        raise HTTPException(
            status_code=409,
            detail=f"Thread '{thread_id}' is not awaiting approval (status: {db_run.status}).",
        )

    new_status = "approved" if body.approved else "rejected"

    try:
        snapshot = graph.get_state(config)
        if snapshot and snapshot.values and snapshot.next:
            current_draft = snapshot.values.get("email_draft", "")
            final_email = body.edited_email if body.edited_email else current_draft
            graph.update_state(
                config,
                {"approval_status": new_status, "final_email": final_email},
            )
            final_state = graph.invoke(None, config=config)
        else:
            # DB-backed fallback if server restarted after pause
            restored_state = json.loads(db_run.state_json)
            current_draft = restored_state.get("email_draft", "")
            restored_state["approval_status"] = new_status
            restored_state["final_email"] = (
                body.edited_email if body.edited_email else current_draft
            )
            restored_state.update(human_approval_gate_node(restored_state))
            final_state = restored_state
    except Exception as exc:
        # Release the claim so the manager can retry.
        db.query(RetentionRun).filter(RetentionRun.thread_id == thread_id).update(
            {"status": "pending_approval"}, synchronize_session=False
        )
        db.commit()
        raise HTTPException(status_code=502, detail=f"Failed to resume thread: {exc}") from exc

    customer_id = str(final_state.get("customer_id", ""))
    _save_run_snapshot(db, thread_id, customer_id, final_state, new_status)
    action_id = _log_retention_action(db, thread_id, customer_id, final_state)
    receipts = execute_retention_action(db, action_id, customer_id, final_state)

    return {
        "thread_id": thread_id,
        "customer_id": customer_id,
        "action_id": action_id,
        "approval_status": final_state.get("approval_status"),
        "final_email": final_state.get("final_email"),
        "receipts": receipts,
        "state": final_state,
    }


@app.get("/retention/logs")
def get_retention_logs(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return recent retention audit log entries with channel execution receipts."""
    logs = (
        db.query(RetentionLog)
        .order_by(RetentionLog.created_at.desc())
        .limit(limit)
        .all()
    )
    action_ids = [l.action_id for l in logs]
    receipts_by_action: dict[int, list[dict[str, Any]]] = {}
    if action_ids:
        all_receipts = (
            db.query(ExecutionReceipt)
            .filter(ExecutionReceipt.action_id.in_(action_ids))
            .order_by(ExecutionReceipt.receipt_id.asc())
            .all()
        )
        for rec in all_receipts:
            receipts_by_action.setdefault(rec.action_id, []).append(
                {
                    "receipt_id": rec.receipt_id,
                    "channel": rec.channel,
                    "status": rec.status,
                    "details": rec.details,
                    "external_ref": rec.external_ref,
                    "created_at": rec.created_at.isoformat(),
                }
            )
    return [
        {
            "action_id": l.action_id,
            "thread_id": l.thread_id,
            "customer_id": l.customer_id,
            "churn_prob": l.churn_prob,
            "predicted_ltv": l.predicted_ltv,
            "recommended_action": l.recommended_action,
            "discount_pct": l.discount_pct,
            "promo_months": l.promo_months,
            "discount_cost": l.discount_cost,
            "escalate_engineering": l.escalate_engineering,
            "approval_status": l.approval_status,
            "final_email": l.final_email,
            "receipts": receipts_by_action.get(l.action_id, []),
            "created_at": l.created_at.isoformat(),
        }
        for l in logs
    ]


@app.get("/playbook")
def get_playbook_documents() -> list[dict[str, str]]:
    """Return Telecom retention policy Markdown files for the Playbooks UI view."""
    docs = []
    for path in sorted(PLAYBOOK_DIR.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        first_line = content.splitlines()[0].lstrip("# ").strip() if content else path.stem
        docs.append(
            {
                "filename": path.name,
                "title": first_line,
                "content": content,
            }
        )
    return docs


@app.get("/models/diagnostics")
def get_model_diagnostics() -> dict[str, Any]:
    """Return held-out LightGBM validation curves, confusion matrix, and feature importances."""
    if not DIAGNOSTICS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="model_diagnostics.json not found. Run ml_engine/train_models.py first.",
        )
    return json.loads(DIAGNOSTICS_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_uplift_learner():
    path = ARTIFACTS_DIR / "uplift_model.joblib"
    if not path.exists():
        raise HTTPException(
            status_code=404, detail="Uplift model not found. Run ml_engine/uplift_simulation.py."
        )
    return joblib.load(path)


@app.get("/targeting/simulation")
def get_targeting_simulation() -> dict[str, Any]:
    """Semi-synthetic benchmark comparing targeting policies against a known ground truth."""
    if not UPLIFT_SIM_PATH.exists():
        raise HTTPException(
            status_code=404, detail="Run ml_engine/uplift_simulation.py to create the benchmark."
        )
    return json.loads(UPLIFT_SIM_PATH.read_text(encoding="utf-8"))


@app.get("/targeting/plan")
def get_targeting_plan(
    budget: float = Query(default=5000.0, gt=0.0, le=1_000_000.0),
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Allocate a retention budget by expected net value (uplift x LTV - discount cost)."""
    status_map = _get_customer_retention_statuses(db)
    scored = _score_filtered_customers(db, retention_status="unactioned", status_map=status_map)
    if scored.empty:
        return {"budget": budget, "selected_count": 0, "items": []}
    scored = scored.reset_index(drop=True)
    tau_hat = _load_uplift_learner().predict_uplift(scored)
    plan = plan_budget(scored, tau_hat, budget)

    chosen = plan[plan["selected"]].sort_values("expected_net_value", ascending=False)
    # What the previous ranking (churn x LTV) would buy with the same budget, scored the same way.
    prev_alloc = allocate_greedy(
        plan["risk_value_score"].to_numpy(dtype=float), plan["offer_cost"].to_numpy(dtype=float), budget
    )
    prev_selected = plan[prev_alloc.selected]

    return {
        "budget": budget,
        "offer": "20% off for 3 months",
        "uplift_model_note": "Uplift model trained on a semi-synthetic campaign (see /targeting/simulation).",
        "selected_count": int(len(chosen)),
        "committed_offer_liability": round(float(chosen["offer_cost"].sum()), 2),
        "expected_net_value": round(float(chosen["expected_net_value"].sum()), 2),
        "expected_customers_saved": round(float(chosen["estimated_uplift"].sum()), 1),
        "previous_ranking_expected_net_value": round(float(prev_selected["expected_net_value"].sum()), 2),
        "previous_ranking_selected_count": int(len(prev_selected)),
        "negative_value_customers_skipped": int((plan["expected_net_value"] <= 0).sum()),
        "items": [
            {
                "customer_id": r["customer_id"],
                "contract": r["contract"],
                "monthly_charges": float(r["monthly_charges"]),
                "churn_probability": float(r["churn_probability"]),
                "predicted_ltv": float(r["predicted_ltv"]),
                "estimated_uplift": float(r["estimated_uplift"]),
                "offer_cost": float(r["offer_cost"]),
                "expected_net_value": float(r["expected_net_value"]),
            }
            for _, r in chosen.head(limit).iterrows()
        ],
    }


@app.get("/models/drift")
def get_model_drift(
    scenario: str = Query(default="current", pattern="^(current|price_shock)$"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """PSI drift of the live customer base vs. the training reference (or a demo shock)."""
    if not DRIFT_REF_PATH.exists():
        raise HTTPException(status_code=404, detail="Run ml_engine/train_models.py first.")
    reference = json.loads(DRIFT_REF_PATH.read_text(encoding="utf-8"))
    rows = db.query(Customer).all()
    current = pd.DataFrame([_customer_row_to_dict(r) for r in rows])
    if scenario == "price_shock":
        current = simulate_price_shock(current)
    result = compute_drift(reference, current)
    result["scenario"] = scenario
    return result


STRATEGY_PATTERN = "^(" + "|".join(STRATEGIES) + ")$"


def _load_arena_records(strategy: str) -> list[dict[str, Any]]:
    path = ARENA_DIR / f"arena_{strategy}.jsonl"
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


@app.get("/arena/personas")
def get_arena_personas() -> list[dict[str, str]]:
    """Simulated customer archetypes available in the Negotiation Arena."""
    return [{"key": a.key, "label": a.label, "style": a.style} for a in ARCHETYPES.values()]


@app.get("/arena/summary")
def get_arena_summary() -> dict[str, Any]:
    """Per-strategy benchmark summaries and the paired before/after comparison."""
    out: dict[str, Any] = {"strategies": {}, "comparison": None}
    for strategy in STRATEGIES:
        path = ARENA_DIR / f"summary_{strategy}.json"
        if path.exists():
            out["strategies"][strategy] = json.loads(path.read_text(encoding="utf-8"))
    comparison = ARENA_DIR / "comparison.json"
    if comparison.exists():
        out["comparison"] = json.loads(comparison.read_text(encoding="utf-8"))
    if not out["strategies"]:
        raise HTTPException(status_code=404, detail="Run evaluation/run_arena.py first.")
    return out


@app.get("/arena/negotiations")
def list_arena_negotiations(
    strategy: str = Query(default="concession", pattern=STRATEGY_PATTERN),
) -> list[dict[str, Any]]:
    """One row per benchmark negotiation (transcripts via /arena/negotiations/{id})."""
    rows = []
    for r in _load_arena_records(strategy):
        if "error" in r:
            continue
        res = r["result"]
        rows.append({
            "customer_id": r["customer_id"],
            "archetype": r["archetype"],
            "outcome": res["outcome"],
            "rounds": res["rounds"],
            "final_offer_value": res["final_offer_value"],
            "reservation_value": res["reservation_value"],
            "overpay": res["overpay"],
            "winnable": res["winnable"],
            "guardrail_blocks": res["guardrail_blocks"],
        })
    return rows


@app.get("/arena/negotiations/{customer_id}")
def get_arena_negotiation(
    customer_id: str,
    strategy: str = Query(default="concession", pattern=STRATEGY_PATTERN),
) -> dict[str, Any]:
    for r in _load_arena_records(strategy):
        if r["customer_id"] == customer_id and "error" not in r:
            return r
    raise HTTPException(status_code=404, detail=f"No arena negotiation for '{customer_id}'.")


@app.get("/arena/live/{customer_id}", dependencies=[Depends(require_run_access)])
def stream_live_negotiation(
    customer_id: str,
    persona: str = Query(default="auto"),
    strategy: str = Query(default="concession", pattern=STRATEGY_PATTERN),
) -> StreamingResponse:
    """Run a live negotiation against a simulated customer, streamed as Server-Sent Events."""
    if persona != "auto" and persona not in ARCHETYPES:
        raise HTTPException(status_code=400, detail=f"Unknown persona '{persona}'.")
    with SessionLocal() as db:
        row = db.query(Customer).filter(Customer.customer_id == customer_id).first()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found.")
        explanation = explain_customer(_customer_row_to_dict(row), top_k=4)
    sim = build_persona(
        customer_id,
        get_customer_profile(customer_id),
        get_customer_tickets(customer_id),
        {"churn_prob": explanation["churn_probability"], "predicted_ltv": explanation["predicted_ltv"]},
        archetype=None if persona == "auto" else persona,
    )

    def event_generator() -> Iterator[str]:
        try:
            for event in negotiate(sim, strategy=strategy):
                yield _format_sse(event["type"], event)
        except Exception as exc:  # noqa: BLE001
            yield _format_sse("error", {"detail": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


if (FRONTEND_DIST / "assets").exists():
    app.mount(
        "/assets",
        StaticFiles(directory=str(FRONTEND_DIST / "assets")),
        name="frontend-assets",
    )


@app.get("/", include_in_schema=False)
@app.get("/{full_path:path}", include_in_schema=False)
def serve_spa(full_path: str = ""):
    """Serve the built React SPA when frontend/dist exists."""
    index_file = FRONTEND_DIST / "index.html"
    if not index_file.exists():
        return {
            "message": "Frontend not built yet. Run 'npm --prefix frontend run build' or start Vite dev server on :5173."
        }
    if full_path:
        candidate = (FRONTEND_DIST / full_path).resolve()
        if candidate.is_file() and candidate.is_relative_to(FRONTEND_DIST.resolve()):
            return FileResponse(candidate)
    return FileResponse(index_file)
