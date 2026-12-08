"""LangGraph node implementations and deterministic + LLM guardrail verification."""

from __future__ import annotations

import json
import logging
import os
import time
from contextvars import ContextVar
from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from agents.offer_text import check_terms_consistency, normalize_email_text
from agents.state import RetentionState
from agents.tools import (
    get_customer_profile,
    get_customer_tickets,
    get_gemini_api_key,
    retrieve_playbook_policies,
)

GROQ_MODEL = os.getenv("GROQ_LLM_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK_MODELS: list[str] = list(
    dict.fromkeys([GROQ_MODEL, "openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"])
)

logger = logging.getLogger(__name__)

# When set to a list, every successful LLM call appends {schema, model, seconds}.
LLM_CALL_LOG: ContextVar[list | None] = ContextVar("LLM_CALL_LOG", default=None)
MAX_ACTION_LABEL_CHARS = 80


def _record_llm_call(schema_name: str, model: str, seconds: float) -> None:
    logger.info("LLM %s via %s in %.2fs", schema_name, model, seconds)
    calls = LLM_CALL_LOG.get()
    if calls is not None:
        calls.append({"schema": schema_name, "model": model, "seconds": round(seconds, 2)})

# Copywriter rewrites allowed when the email does not match the approved offer.
MAX_EMAIL_REWRITES = 2

# Strategist may be re-run this many times after a guardrail failure (3 attempts total).
MAX_GUARDRAIL_RETRIES = 2

LLM_MODEL = os.getenv("GEMINI_LLM_MODEL", "gemini-3.1-flash-lite")
FALLBACK_MODELS: list[str] = list(
    dict.fromkeys(
        [
            LLM_MODEL,
            "gemini-3.1-flash-lite",
            "gemini-3.8-flash",
            "gemini-3.7-flash",
            "gemini-3-flash-preview",
        ]
    )
)


class AnalystOutput(BaseModel):
    """Structured 3-bullet root-cause diagnosis from the Behavioral Analyst Agent."""

    root_cause_bullets: list[str] = Field(
        min_length=3,
        max_length=3,
        description="Exactly 3 concise bullet points diagnosing the customer's churn risk.",
    )


class StrategyDecision(BaseModel):
    """Structured policy-compliant retention offer from the Strategist Agent."""

    proposed_action: str = Field(
        description="Short action label of at most 8 words (no sentences; put explanations in 'reasoning'), e.g. '20% Loyalty Discount (3m)', 'Tier-2 Technical Escalation', or 'Autopay Migration + 7-Day Grace Period'."
    )
    discount_pct: float = Field(
        ge=0.0,
        le=1.0,
        description="Discount fraction in [0.0, 1.0] (e.g. 0.15 for 15%, or 1.0 ONLY for a High-LTV 1-month free credit).",
    )
    promo_months: int = Field(
        ge=0,
        le=3,
        description="Number of promotional months (0 if no monetary discount, 1 for 1-month free credit, up to 3 for discounts).",
    )
    escalate_engineering: bool = Field(
        description="True if an open/unresolved technical fault (>48h) or High-LTV technical issue requires Tier-2 Engineering escalation."
    )
    escalation_note: str = Field(
        description="Internal Tier-2 engineering note if escalate_engineering is True, otherwise empty string."
    )
    reasoning: str = Field(
        description="Concise explanation citing the retrieved playbook tier and rules."
    )


class CopywriterAndAudit(BaseModel):
    """Customer retention email draft plus LLM hallucination/compliance check."""

    email_draft: str = Field(
        description="Polite, personalized Telecom retention email matching the approved strategy and customer details."
    )
    llm_audit_passed: bool = Field(
        description="True only if the email makes zero unauthorized promises (no lifetime price locks, free hardware, or unapproved credits)."
    )
    llm_audit_notes: str = Field(
        description="Audit notes explaining approval or any hallucinated/out-of-policy claims found."
    )


def _get_groq_api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or key == "your_groq_api_key":
        return ""
    return key


def _get_llm(model_name: str, temperature: float = 0.1) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        max_retries=0,
        timeout=25,
        thinking_budget=0,
        google_api_key=get_gemini_api_key(),
    )


def _invoke_structured(schema: type[BaseModel], prompt: str, temperature: float = 0.1) -> Any:
    """Invoke structured output using Groq first (if configured), then Gemini fallback.

    LLM_MODEL_OVERRIDE="groq/<model>" or "gemini/<model>" pins a single model with no
    fallback (used by the evaluation suite to compare models cleanly).
    """
    model_errors: list[str] = []
    groq_models, gemini_models = GROQ_FALLBACK_MODELS, FALLBACK_MODELS
    override = os.getenv("LLM_MODEL_OVERRIDE", "").strip()
    if override:
        provider, _, pinned = override.partition("/")
        if provider not in ("groq", "gemini") or not pinned:
            raise ValueError("LLM_MODEL_OVERRIDE must look like 'groq/<model>' or 'gemini/<model>'.")
        groq_models = [pinned] if provider == "groq" else []
        gemini_models = [pinned] if provider == "gemini" else []

    groq_key = _get_groq_api_key()
    if groq_key:
        for model_name in groq_models:
            try:
                llm = ChatGroq(
                    model=model_name,
                    temperature=temperature,
                    max_retries=0,
                    timeout=25,
                    api_key=groq_key,
                ).with_structured_output(schema, method="json_schema")
                t0 = time.perf_counter()
                result = llm.invoke(prompt)
                _record_llm_call(schema.__name__, f"groq/{model_name}", time.perf_counter() - t0)
                return result
            except Exception as exc:
                logger.warning("LLM %s groq/%s failed: %s", schema.__name__, model_name, str(exc)[:120])
                model_errors.append(f"groq/{model_name}: {str(exc)[:100]}")

    for model_name in gemini_models:
        attempts = 2 if model_name == gemini_models[0] else 1
        for attempt in range(attempts):
            try:
                llm = _get_llm(model_name, temperature=temperature).with_structured_output(
                    schema, method="json_schema"
                )
                t0 = time.perf_counter()
                result = llm.invoke(prompt)
                _record_llm_call(schema.__name__, f"gemini/{model_name}", time.perf_counter() - t0)
                return result
            except Exception as exc:
                msg = str(exc)
                logger.warning("LLM %s gemini/%s failed: %s", schema.__name__, model_name, msg[:120])
                if any(tok in msg for tok in ("503", "UNAVAILABLE")) and attempt + 1 < attempts:
                    time.sleep(1.5)
                    continue
                if any(
                    tok in msg
                    for tok in (
                        "503",
                        "UNAVAILABLE",
                        "504",
                        "DEADLINE_EXCEEDED",
                        "429",
                        "RESOURCE_EXHAUSTED",
                        "404",
                        "NOT_FOUND",
                    )
                ):
                    short_code = (
                        "429 QUOTA"
                        if ("429" in msg or "RESOURCE_EXHAUSTED" in msg)
                        else "503 BUSY"
                        if ("503" in msg or "UNAVAILABLE" in msg)
                        else "504 TIMEOUT"
                        if ("504" in msg or "DEADLINE_EXCEEDED" in msg)
                        else "404 NOT_FOUND"
                    )
                    model_errors.append(f"gemini/{model_name}: {short_code}")
                    break
                raise
    raise RuntimeError("All LLM models failed -> " + " | ".join(model_errors))


def get_ltv_tier_limits(predicted_ltv: float) -> tuple[str, float, int, bool]:
    """Return (tier_name, max_discount_pct, max_promo_months, allow_free_month_credit)."""
    if predicted_ltv < 350.0:
        return ("Low LTV", 0.10, 3, False)
    if predicted_ltv < 750.0:
        return ("Mid LTV", 0.20, 3, False)
    return ("High LTV", 0.25, 3, True)


def has_unresolved_technical_ticket(ticket_history: list[dict[str, Any]]) -> bool:
    """Return True if customer has an open/in-progress technical ticket > 48 hours old."""
    return any(
        t.get("category") == "technical"
        and t.get("status") in ("open", "in_progress")
        and float(t.get("hours_open", 0)) > 48.0
        for t in ticket_history
    )


def evaluate_policy_guardrails(
    monthly_charges: float,
    predicted_ltv: float,
    discount_pct: float,
    promo_months: int,
    escalate_engineering: bool,
    ticket_history: list[dict[str, Any]],
) -> tuple[bool, list[str], float, bool]:
    """Deterministically enforce Telecom margin caps, LTV tier caps, and technical escalation rules."""
    reasons: list[str] = []
    discount_cost = round(float(monthly_charges) * float(discount_pct) * int(promo_months), 2)
    tier_name, max_pct, max_months, allow_free_month = get_ltv_tier_limits(predicted_ltv)
    max_budget = round(0.25 * predicted_ltv, 2)

    if discount_cost > max_budget + 1e-6:
        reasons.append(
            f"discount_cost (${discount_cost:.2f}) exceeds 25% LTV cap (${max_budget:.2f})."
        )

    is_zero_offer = discount_pct == 0.0 and promo_months == 0
    is_valid_free_month = (
        allow_free_month and abs(discount_pct - 1.0) < 1e-6 and promo_months == 1
    )
    is_valid_pct_promo = (
        0.0 < discount_pct <= max_pct + 1e-6 and 1 <= promo_months <= max_months
    )
    if not (is_zero_offer or is_valid_free_month or is_valid_pct_promo):
        reasons.append(
            f"Offer ({discount_pct:.0%} x {promo_months}m) violates {tier_name} cap "
            f"(max {max_pct:.0%} x {max_months}m, free_month_allowed={allow_free_month})."
        )

    if has_unresolved_technical_ticket(ticket_history):
        if not escalate_engineering:
            reasons.append(
                "Unresolved technical ticket (>48h) requires escalate_engineering=True."
            )
        if discount_pct > 0.0 and predicted_ltv < 750.0:
            reasons.append(
                "Cannot offer a promotional discount for unresolved technical faults on Low/Mid LTV accounts."
            )

    requires_human_approval = (discount_cost > 35.0) or bool(escalate_engineering)
    return (len(reasons) == 0, reasons, discount_cost, requires_human_approval)


def behavioral_analyst_node(state: RetentionState) -> dict[str, Any]:
    """Node 1: Fetch profile & tickets via parameterized queries and diagnose root causes."""
    customer_id = state["customer_id"]
    profile = get_customer_profile(customer_id)
    tickets = get_customer_tickets(customer_id)
    ml_pred = state["ml_prediction"]

    prompt = (
        "You are a Telecom Behavioral Analyst Agent.\n"
        "Analyze the customer's ML churn score, top SHAP feature drivers, account profile, "
        "and support ticket history. Produce exactly 3 concise bullet points explaining the root causes.\n\n"
        f"ML Prediction:\n{json.dumps(ml_pred, indent=2)}\n\n"
        f"Customer Profile:\n{json.dumps(profile, indent=2)}\n\n"
        f"Support Tickets:\n{json.dumps(tickets, indent=2)}"
    )
    result: AnalystOutput = _invoke_structured(AnalystOutput, prompt, temperature=0.1)
    summary = "\n".join(f"- {b.lstrip('-• ').strip()}" for b in result.root_cause_bullets)

    return {
        "customer_profile": profile,
        "ticket_history": tickets,
        "analyst_summary": summary,
        "retry_count": state.get("retry_count", 0),
    }


def retention_strategist_node(state: RetentionState) -> dict[str, Any]:
    """Node 2: Query ChromaDB playbook RAG and pick a policy-compliant Telecom intervention."""
    profile = state["customer_profile"]
    tickets = state.get("ticket_history", [])
    ml_pred = state["ml_prediction"]
    predicted_ltv = float(ml_pred["predicted_ltv"])
    monthly_charges = float(profile["monthly_charges"])
    tier_name, max_pct, max_months, allow_free_month = get_ltv_tier_limits(predicted_ltv)

    ticket_cats = ", ".join({t.get("category", "") for t in tickets}) or "none"
    rag_query = (
        f"LTV ${predicted_ltv:.2f} {tier_name} | payment {profile['payment_method']} | "
        f"ticket categories: {ticket_cats} | {state['analyst_summary']}"
    )
    policies = retrieve_playbook_policies(rag_query, k=3)
    policies_text = "\n\n---\n\n".join(policies)
    compact_profile = {
        k: profile[k]
        for k in (
            "contract",
            "tenure_months",
            "monthly_charges",
            "internet_service",
            "payment_method",
            "online_security",
            "tech_support",
            "autopay_enabled",
            "avg_monthly_spend_ratio",
        )
        if k in profile
    }

    retry_feedback = state.get("guardrail_feedback", "")
    feedback_block = (
        f"\nPREVIOUS STRATEGY FAILED GUARDRAIL. YOU MUST FIX THIS:\n{retry_feedback}\n"
        if state.get("retry_count", 0) > 0 and retry_feedback
        else ""
    )

    prompt = (
        "You are a Telecom Retention Strategist Agent.\n"
        "Select the exact retention intervention strictly following the retrieved playbook policies.\n\n"
        f"Customer LTV Tier: {tier_name} (predicted_ltv=${predicted_ltv:.2f}, "
        f"monthly_charges=${monthly_charges:.2f}, max_budget_25pct=${0.25 * predicted_ltv:.2f})\n"
        f"Allowed Tier Caps: max discount_pct={max_pct:.2f}, max promo_months={max_months}, "
        f"1_free_month_credit_allowed={allow_free_month}\n\n"
        f"Analyst Diagnosis:\n{state['analyst_summary']}\n\n"
        f"Customer Key Profile:\n{json.dumps(compact_profile)}\n\n"
        f"Support Tickets:\n{json.dumps(tickets)}\n\n"
        f"Retrieved Playbook Policies:\n{policies_text}\n\n"
        "Output rule: proposed_action must be a short label (max 8 words); "
        "put all explanation in 'reasoning'.\n"
        f"{feedback_block}"
    )
    decision: StrategyDecision = _invoke_structured(StrategyDecision, prompt, temperature=0.1)
    discount_cost = round(monthly_charges * decision.discount_pct * decision.promo_months, 2)
    action_label = " ".join(decision.proposed_action.split())
    if len(action_label) > MAX_ACTION_LABEL_CHARS:
        action_label = action_label[: MAX_ACTION_LABEL_CHARS - 1].rstrip() + "…"

    return {
        "retrieved_policies": policies,
        "proposed_action": action_label,
        "discount_pct": float(decision.discount_pct),
        "promo_months": int(decision.promo_months),
        "discount_cost": discount_cost,
        "escalate_engineering": bool(decision.escalate_engineering),
        "escalation_note": decision.escalation_note,
        "strategist_reasoning": decision.reasoning,
    }


def critic_guardrail_node(state: RetentionState) -> dict[str, Any]:
    """Node 3: Draft customer email and verify compliance via deterministic + LLM guardrails."""
    profile = state["customer_profile"]
    ml_pred = state["ml_prediction"]
    tickets = state.get("ticket_history", [])
    monthly_charges = float(profile["monthly_charges"])
    predicted_ltv = float(ml_pred["predicted_ltv"])

    det_passed, det_reasons, discount_cost, requires_human = evaluate_policy_guardrails(
        monthly_charges=monthly_charges,
        predicted_ltv=predicted_ltv,
        discount_pct=float(state["discount_pct"]),
        promo_months=int(state["promo_months"]),
        escalate_engineering=bool(state["escalate_engineering"]),
        ticket_history=tickets,
    )

    retry_count = state.get("retry_count", 0)
    first_attempt = {"first_attempt_compliant": det_passed} if retry_count == 0 else {}

    # Short-circuit: if the offer already breaks a hard policy rule and another strategist
    # attempt is available, skip the copywriter LLM call and go straight back for a fix.
    if not det_passed and retry_count + 1 <= MAX_GUARDRAIL_RETRIES:
        return {
            "discount_cost": discount_cost,
            "email_draft": "",
            "final_email": None,
            "guardrail_passed": False,
            "guardrail_feedback": " | ".join(det_reasons),
            "retry_count": retry_count + 1,
            "requires_human_approval": True,
            "approval_status": "pending",
            **first_attempt,
        }

    sender_sig = os.getenv("SENDER_NAME", "").strip() or "Customer Retention Team"
    prompt = (
        "You are a Telecom Retention Copywriter & Critic Guardrail Agent.\n"
        "1) Draft a concise, empathetic customer email implementing ONLY the approved strategy.\n"
        "   - Do NOT include a 'Subject:' line in the email body; start directly with the greeting.\n"
        "   - State the EXACT approved terms (exact percentage and number of months, or 'one free month'); "
        "never write 'up to', ranges, or any other offer.\n"
        "   - Use real line breaks between paragraphs.\n"
        "   - Do NOT invent fake phone numbers (like 1-800-555-1234), URLs, or bracketed placeholders; "
        "invite the customer to reply directly to this email.\n"
        f"   - Sign off as '{sender_sig}'.\n"
        "2) Audit the draft and strategy: verify there are NO hallucinated promises "
        "(no lifetime price locks, no free phones/routers, no unapproved credits).\n\n"
        f"Customer ID: {state['customer_id']} | Service: {profile['internet_service']} | "
        f"Monthly Charges: ${monthly_charges:.2f}\n"
        f"Proposed Action: {state['proposed_action']}\n"
        f"Discount: {state['discount_pct']:.0%} for {state['promo_months']} month(s) "
        f"(total discount_cost=${discount_cost:.2f})\n"
        f"Escalate Engineering: {state['escalate_engineering']}\n"
        f"Escalation Note: {state.get('escalation_note', '')}\n"
        f"Analyst Summary:\n{state['analyst_summary']}\n"
        f"Retrieved Policies:\n{chr(10).join(state.get('retrieved_policies', []))}"
    )
    # The email must say exactly what will be applied to the account: rewrite it (up to
    # MAX_EMAIL_REWRITES more times) when the deterministic terms check fails.
    term_problems: list[str] = []
    for _ in range(MAX_EMAIL_REWRITES + 1):
        rewrite_note = (
            "\n\nYOUR PREVIOUS EMAIL DID NOT MATCH THE APPROVED OFFER. Fix: " + "; ".join(term_problems)
            if term_problems else ""
        )
        copy_res: CopywriterAndAudit = _invoke_structured(
            CopywriterAndAudit, prompt + rewrite_note, temperature=0.2
        )
        copy_res.email_draft = normalize_email_text(copy_res.email_draft)
        term_problems = check_terms_consistency(
            copy_res.email_draft,
            float(state["discount_pct"]),
            int(state["promo_months"]),
            bool(state["escalate_engineering"]),
        )
        if not term_problems:
            break

    all_passed = det_passed and copy_res.llm_audit_passed and not term_problems
    feedback_parts = list(det_reasons) + [f"Email/offer mismatch: {p}" for p in term_problems]
    if not copy_res.llm_audit_passed:
        feedback_parts.append(f"LLM Audit: {copy_res.llm_audit_notes}")

    feedback_text = (
        "PASSED - Margin & Policy Protected"
        if all_passed
        else " | ".join(feedback_parts)
    )
    next_retry = retry_count if all_passed else retry_count + 1
    # Any guardrail failure must be reviewed by a human; it can never auto-execute.
    requires_human = requires_human or not all_passed

    approval_status = "pending"
    final_email = None
    if all_passed and not requires_human:
        approval_status = "auto_approved"
        final_email = copy_res.email_draft

    return {
        "discount_cost": discount_cost,
        "email_draft": copy_res.email_draft,
        "final_email": final_email,
        "guardrail_passed": all_passed,
        "guardrail_feedback": feedback_text,
        "retry_count": next_retry,
        "requires_human_approval": requires_human,
        "approval_status": approval_status,
        **first_attempt,
    }


def human_approval_gate_node(state: RetentionState) -> dict[str, Any]:
    """Node 4: Finalizes human-reviewed decision after LangGraph resumes from interrupt."""
    status = state.get("approval_status", "approved")
    if status == "pending":
        status = "approved"
    final_email = state.get("final_email") or state.get("email_draft", "")
    return {
        "approval_status": status,
        "final_email": final_email,
    }
