"""LangGraph TypedDict state schema for the autonomous retention workflow."""

from typing import Any, Optional, TypedDict


class RetentionState(TypedDict, total=False):
    """Shared state passed across Analyst, Strategist, Critic/Guardrail, and HITL nodes."""

    customer_id: str
    ml_prediction: dict[str, Any]  # churn_prob, predicted_ltv, shap_drivers
    customer_profile: dict[str, Any]
    ticket_history: list[dict[str, Any]]
    analyst_summary: str

    retrieved_policies: list[str]
    proposed_action: str
    discount_pct: float
    promo_months: int
    discount_cost: float
    escalate_engineering: bool
    escalation_note: str
    strategist_reasoning: str

    email_draft: str
    final_email: Optional[str]

    guardrail_passed: bool
    first_attempt_compliant: bool  # deterministic policy result of the strategist's 1st offer
    guardrail_feedback: str
    retry_count: int
    requires_human_approval: bool
    approval_status: str  # pending | auto_approved | approved | rejected
