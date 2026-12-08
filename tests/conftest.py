"""Test isolation: temp SQLite DB, in-memory checkpointer, no real API keys, stubbed LLMs.

Environment variables are set before any project module is imported (database.py builds
its engine at import time). Empty values also stop python-dotenv from loading real keys
from .env, because load_dotenv() never overrides variables that already exist.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

_TMP = Path(tempfile.mkdtemp(prefix="retention_tests_"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_TMP / 'test.db').as_posix()}"
os.environ["LANGGRAPH_CHECKPOINTER"] = "memory"
for key in ("API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
            "RESEND_API_KEY", "SMTP_HOST", "ESCALATION_WEBHOOK_URL"):
    os.environ[key] = ""

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

import agents.nodes as nodes  # noqa: E402
from database import Customer, SessionLocal, init_db  # noqa: E402

init_db()

PROFILE = {
    "customer_id": "TEST-0001",
    "gender": "Female", "senior_citizen": "No", "partner": "No", "dependents": "No",
    "tenure_months": 4, "contract": "Month-to-month", "paperless_billing": "Yes",
    "payment_method": "Electronic check", "phone_service": "Yes", "multiple_lines": "No",
    "internet_service": "Fiber optic", "online_security": "No", "online_backup": "No",
    "device_protection": "No", "tech_support": "No", "streaming_tv": "No",
    "streaming_movies": "No", "monthly_charges": 100.0, "total_charges": 400.0,
    "active_addon_count": 0, "charge_per_service": 100.0, "avg_monthly_spend_ratio": 1.0,
    "is_month_to_month": 1, "has_tech_protection": 0, "autopay_enabled": 0,
}


@pytest.fixture(scope="session", autouse=True)
def seeded_customer():
    with SessionLocal() as db:
        if db.get(Customer, PROFILE["customer_id"]) is None:
            db.add(Customer(**PROFILE, churned=1, projected_12m_ltv=1200.0, realized_12m_ltv=300.0))
            db.commit()
    return PROFILE


class FakeLLM:
    """Scripted stand-in for _invoke_structured: one StrategyDecision per strategist call."""

    def __init__(self, decisions: list[dict], audit_passed: bool = True, bad_emails: int = 0) -> None:
        self.decisions = decisions
        self.audit_passed = audit_passed
        self.bad_emails = bad_emails  # first N emails contradict the offer (like the real incident)
        self.last_decision: dict = {}
        self.calls = {"analyst": 0, "strategist": 0, "copywriter": 0}

    def _email(self) -> str:
        """An email that states exactly the last strategist decision."""
        d = self.last_decision
        pct, months = d.get("discount_pct", 0.0), d.get("promo_months", 0)
        if pct >= 0.999:
            terms = "We have added one free month of service to your account."
        elif pct > 0:
            terms = f"We will apply {round(pct * 100)}% off your bill for {months} month{'s' if months != 1 else ''}."
        else:
            terms = "We have reviewed your account."
        if d.get("escalate_engineering"):
            terms += " Our Tier-2 engineers are now working on your connection."
        return f"Hello,\n\n{terms}\n\nRetention Team"

    def __call__(self, schema, prompt, temperature=0.1):
        if schema is nodes.AnalystOutput:
            self.calls["analyst"] += 1
            return nodes.AnalystOutput(root_cause_bullets=["price", "contract", "billing"])
        if schema is nodes.StrategyDecision:
            idx = min(self.calls["strategist"], len(self.decisions) - 1)
            self.calls["strategist"] += 1
            d = {"proposed_action": "Offer", "escalate_engineering": False,
                 "escalation_note": "", "reasoning": "per playbook", **self.decisions[idx]}
            self.last_decision = d
            return nodes.StrategyDecision(**d)
        self.calls["copywriter"] += 1
        bad = self.calls["copywriter"] <= self.bad_emails
        return nodes.CopywriterAndAudit(
            email_draft=("Depending on your account, we can offer a discount of up to 10% for three months."
                         if bad else self._email()),
            llm_audit_passed=self.audit_passed,
            llm_audit_notes="ok" if self.audit_passed else "unauthorized promise",
        )


@pytest.fixture
def stub_agents(monkeypatch):
    """Patch DB/RAG/LLM access in the agent nodes; returns a factory for a scripted FakeLLM."""
    tickets: list[dict] = []
    monkeypatch.setattr(nodes, "get_customer_profile", lambda cid: dict(PROFILE, customer_id=cid))
    monkeypatch.setattr(nodes, "get_customer_tickets", lambda cid: list(tickets))
    monkeypatch.setattr(nodes, "retrieve_playbook_policies", lambda q, k=3: ["[discount_rules.md] caps"])

    def factory(decisions: list[dict], audit_passed: bool = True, ticket_list: list[dict] | None = None,
                bad_emails: int = 0):
        tickets.clear()
        tickets.extend(ticket_list or [])
        fake = FakeLLM(decisions, audit_passed, bad_emails)
        monkeypatch.setattr(nodes, "_invoke_structured", fake)
        return fake

    return factory


def initial_state(customer_id: str = "TEST-0001", ltv: float = 600.0, churn: float = 0.8) -> dict:
    return {
        "customer_id": customer_id,
        "retry_count": 0,
        "ml_prediction": {"churn_prob": churn, "predicted_ltv": ltv, "shap_drivers": []},
    }
