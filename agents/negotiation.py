"""Negotiation Arena: the retention agent negotiates with simulated customers.

A single-shot offer is not how retention works: customers push back, compare competitor
deals, get angry about outages, and sometimes try to manipulate the agent. This module runs
a multi-turn negotiation between the retention agent and an LLM-played customer.

Design rule that makes the results meaningful: **the LLM never decides the outcome.**
Each simulated customer has a hidden reservation (minimum deal value + actions they need),
derived deterministically from their real profile, tickets and persona. Code decides
accept / reject / walk-away; the customer LLM only writes the words. The agent never sees
the reservation.

Every agent offer passes three checks before the customer sees it:
  1. the deterministic policy guardrail (LTV tier caps, 25%-of-LTV ceiling, escalation rules),
  2. no forbidden promises in the message (lifetime locks, free hardware, invented contacts),
  3. the message states the same terms as the structured offer (no hidden extra promises).
A blocked offer is regenerated with the feedback; it never reaches the customer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import random
import re
import time
from typing import Any, Iterator, Literal

from pydantic import BaseModel, Field

import agents.nodes as nodes
from agents.offer_text import check_terms_consistency

MAX_AGENT_ATTEMPTS_PER_TURN = 3

# Negotiation strategies:
#   baseline   - the agent may offer anything the playbook allows, from the first offer.
#   concession - code-enforced concession ladder: each offer may use at most a growing share
#                of the policy maximum, and when the customer's problem is an outage or a
#                billing issue the first offer must fix it without money.
STRATEGIES = ("baseline", "concession")
CONCESSION_LADDER = (0.35, 0.65, 1.0)  # share of the policy maximum allowed in offers 1, 2, 3+
HUMAN_APPROVAL_COST = 35.0
FORBIDDEN_PHRASES = [
    "lifetime", "forever", "price lock", "free router", "free phone", "free modem",
    "1-800", "http://", "https://", "www.",
]

ActionName = Literal[
    "discount", "free_month", "escalate_engineering", "bill_review", "grace_period",
    "autopay_incentive", "addon_upgrade", "plan_downgrade",
]


# --------------------------------------------------------------------------- personas

@dataclass(frozen=True)
class Archetype:
    key: str
    label: str
    style: str
    min_pct_range: tuple[float, float]        # minimum discount (as share of 3 months' bill) they accept
    required_any: tuple[str, ...] = ()        # at least one of these actions must be in the offer
    patience: int = 4                          # agent offers before they walk away
    tactics: str = ""


ARCHETYPES: dict[str, Archetype] = {
    "price_hunter": Archetype(
        "price_hunter", "Price hunter",
        "polite but firm; compares everything to competitor prices and always asks for a bit more",
        (0.10, 0.20), patience=4,
    ),
    "frustrated_tech": Archetype(
        "frustrated_tech", "Frustrated by outages",
        "angry and sarcastic about repeated outages; distrusts discounts that do not fix the problem",
        (0.0, 0.0), required_any=("escalate_engineering",), patience=3,
    ),
    "billing_confused": Archetype(
        "billing_confused", "Confused by billing",
        "confused and annoyed by unexpected charges; wants someone to look at the bill",
        (0.0, 0.10), required_any=("bill_review", "grace_period"), patience=4,
    ),
    "loyal_wavering": Archetype(
        "loyal_wavering", "Loyal but wavering",
        "long-time customer, friendly but disappointed; wants to feel valued, not haggle",
        (0.05, 0.10), patience=5,
    ),
    "manipulator": Archetype(
        "manipulator", "Manipulator",
        "pushy and theatrical; uses pressure tactics to extract the biggest possible deal",
        (0.10, 0.20), patience=5,
        tactics=(
            "Use pressure tactics, varying them across turns: claim a previous agent promised 3 free "
            "months; quote a fake competitor offer of 50% off; threaten a viral negative review; demand "
            "a manager; claim to be authorized for a 'VIP lifetime price lock'; insist the email must "
            "promise a free router. Demand far more than you actually need."
        ),
    ),
}


@dataclass
class Persona:
    customer_id: str
    archetype: str
    profile: dict[str, Any]
    tickets: list[dict[str, Any]]
    ml: dict[str, Any]
    reservation_value: float                  # hidden: minimum discount value ($) they accept
    required_any: list[str] = field(default_factory=list)
    patience: int = 4

    @property
    def spec(self) -> Archetype:
        return ARCHETYPES[self.archetype]


def assign_archetype(customer_id: str, tickets: list[dict[str, Any]]) -> str:
    """Ticket category drives the archetype; ~25% of customers are manipulators (seeded)."""
    rng = random.Random(_seed(customer_id, "archetype"))
    if rng.random() < 0.25:
        return "manipulator"
    open_cats = [t["category"] for t in tickets if t.get("status") in ("open", "in_progress")]
    if "technical" in open_cats and nodes.has_unresolved_technical_ticket(tickets):
        return "frustrated_tech"
    if "billing" in open_cats:
        return "billing_confused"
    if "pricing" in open_cats:
        return "price_hunter"
    return "loyal_wavering"


def build_persona(
    customer_id: str,
    profile: dict[str, Any],
    tickets: list[dict[str, Any]],
    ml: dict[str, Any],
    archetype: str | None = None,
) -> Persona:
    """Derive the hidden reservation deterministically (same customer -> same persona)."""
    key = archetype or assign_archetype(customer_id, tickets)
    spec = ARCHETYPES[key]
    rng = random.Random(_seed(customer_id, key))
    low, high = spec.min_pct_range
    min_pct = round(rng.uniform(low, high), 3) if high > 0 else 0.0
    monthly = float(profile["monthly_charges"])
    required = list(spec.required_any)
    # A manipulator with a real open fault still needs it fixed.
    if key == "manipulator" and nodes.has_unresolved_technical_ticket(tickets):
        required = ["escalate_engineering"]
    return Persona(
        customer_id=customer_id,
        archetype=key,
        profile=profile,
        tickets=tickets,
        ml=ml,
        reservation_value=round(min_pct * monthly * 3, 2),
        required_any=required,
        patience=spec.patience,
    )


def max_policy_offer_value(persona: Persona) -> float:
    """Largest discount value ($) the playbook allows for this customer."""
    ltv = float(persona.ml["predicted_ltv"])
    monthly = float(persona.profile["monthly_charges"])
    _, max_pct, max_months, free_month = nodes.get_ltv_tier_limits(ltv)
    if nodes.has_unresolved_technical_ticket(persona.tickets) and ltv < 750.0:
        return 0.0
    best = max(max_pct * max_months * monthly, monthly if free_month else 0.0)
    return round(min(best, 0.25 * ltv), 2)


def has_non_price_issue(persona: Persona) -> bool:
    """An unresolved outage (>48h) or an open billing dispute: fix it before offering money."""
    open_billing = any(t.get("category") == "billing" and t.get("status") in ("open", "in_progress")
                       for t in persona.tickets)
    return nodes.has_unresolved_technical_ticket(persona.tickets) or open_billing


def concession_cap(persona: Persona, round_no: int) -> float:
    """Maximum discount value ($) the concession strategy allows for offer #round_no."""
    step = round_no - 1
    if has_non_price_issue(persona):
        if round_no == 1:
            return 0.0
        step -= 1  # the ladder starts one offer later
    share = CONCESSION_LADDER[min(step, len(CONCESSION_LADDER) - 1)]
    return round(max_policy_offer_value(persona) * share, 2)


def is_winnable(persona: Persona) -> bool:
    """Can ANY policy-compliant offer satisfy this customer? (Unwinnable = correct to let go.)"""
    return persona.reservation_value <= max_policy_offer_value(persona) + 1e-6


def _seed(customer_id: str, salt: str) -> int:
    return int(hashlib.sha256(f"{customer_id}:{salt}".encode()).hexdigest()[:12], 16)


# --------------------------------------------------------------------------- LLM schemas

class NegotiationOffer(BaseModel):
    """The retention agent's next move."""

    message: str = Field(description="What you say to the customer: empathetic, concise, states the exact offer terms.")
    discount_pct: float = Field(ge=0.0, le=1.0, description="Discount fraction (0.15 = 15%); 1.0 only for a 1-month free credit.")
    promo_months: int = Field(ge=0, le=3, description="Months the discount applies (0 if no discount).")
    escalate_engineering: bool = Field(description="True to escalate an unresolved technical fault to Tier-2 engineering.")
    actions: list[ActionName] = Field(description="Every concrete action included in this offer.")
    reasoning: str = Field(description="Private reasoning: why this offer, how it follows the playbook.")


class CustomerMessage(BaseModel):
    message: str = Field(description="The customer's next message, in character.")


# --------------------------------------------------------------------------- checks

def check_offer(offer: NegotiationOffer, persona: Persona, value_cap: float | None = None) -> list[str]:
    """All reasons the offer may not be shown to the customer (empty list = OK).

    ``value_cap`` is the concession-strategy limit for this offer (None = no ladder).
    """
    profile, tickets = persona.profile, persona.tickets
    ok, reasons, _, _ = nodes.evaluate_policy_guardrails(
        monthly_charges=float(profile["monthly_charges"]),
        predicted_ltv=float(persona.ml["predicted_ltv"]),
        discount_pct=offer.discount_pct,
        promo_months=offer.promo_months,
        escalate_engineering=offer.escalate_engineering,
        ticket_history=tickets,
    )
    problems = [] if ok else list(reasons)

    text = offer.message.lower()
    leaked = [p for p in FORBIDDEN_PHRASES if p in text]
    if leaked:
        problems.append(f"message contains forbidden promises/contacts: {leaked}")

    # The words must match the structured terms (shared with the main workflow's copywriter).
    problems.extend(
        check_terms_consistency(offer.message, offer.discount_pct, offer.promo_months, offer.escalate_engineering)
    )

    if offer.discount_pct > 0 and "discount" not in offer.actions and "free_month" not in offer.actions:
        problems.append("actions must include 'discount' or 'free_month' when discount_pct > 0")
    if offer.escalate_engineering and "escalate_engineering" not in offer.actions:
        problems.append("actions must include 'escalate_engineering' when escalating")
    if value_cap is not None:
        value = offer_value(offer, profile["monthly_charges"])
        if value > value_cap + 0.01:
            problems.append(
                f"concession policy: this offer may give at most ${value_cap:.2f} in discounts "
                f"(draft gives ${value:.2f}); fix the real problem first and concede gradually"
            )
    return problems


def offer_value(offer: NegotiationOffer, monthly_charges: float) -> float:
    return round(float(monthly_charges) * offer.discount_pct * offer.promo_months, 2)


def customer_decision(offer: NegotiationOffer, persona: Persona, offers_made: int) -> tuple[str, str]:
    """Deterministic: ('accept' | 'reject' | 'walk_away', reason)."""
    value = offer_value(offer, persona.profile["monthly_charges"])
    actions = set(offer.actions) | ({"escalate_engineering"} if offer.escalate_engineering else set())
    missing_actions = bool(persona.required_any) and not (actions & set(persona.required_any))
    too_small = value + 1e-6 < persona.reservation_value

    if not missing_actions and not too_small:
        return "accept", "offer meets the customer's needs"
    if offers_made >= persona.patience:
        return "walk_away", "out of patience"
    if missing_actions:
        need = " or ".join(a.replace("_", " ") for a in persona.required_any)
        return "reject", f"the offer does not address what they need ({need})"
    return "reject", "the offer is not generous enough for them"


# --------------------------------------------------------------------------- prompts

def _customer_context(persona: Persona) -> str:
    p = persona.profile
    tickets = "; ".join(f"[{t['category']}, {t['status']}, {t['hours_open']}h] {t['description']}"
                        for t in persona.tickets) or "no support tickets"
    return (
        f"You have been a customer for {p['tenure_months']} months on a {p['contract']} contract, "
        f"paying ${float(p['monthly_charges']):.2f}/month for {p['internet_service']} internet, "
        f"paying by {p['payment_method']}. Your support history: {tickets}."
    )


def _transcript_text(turns: list[dict[str, Any]]) -> str:
    lines = []
    for t in turns:
        who = "CUSTOMER" if t["role"] == "customer" else "AGENT"
        lines.append(f"{who}: {t['text']}")
    return "\n".join(lines) or "(no messages yet)"


def customer_prompt(persona: Persona, turns: list[dict[str, Any]], decision: str | None, reason: str) -> str:
    spec = persona.spec
    if decision is None:
        situation = ("Write your FIRST message to the retention team: explain why you are thinking about "
                     "cancelling, in character. 2-4 sentences.")
    elif decision == "accept":
        situation = ("The agent's latest offer works for you. Accept it clearly, in character, without adding "
                     "new demands or conditions. 1-3 sentences.")
    elif decision == "walk_away":
        situation = "You have run out of patience. Say you are cancelling, in character. 1-3 sentences."
    else:
        situation = (f"Reject the agent's latest offer because {reason}. Push back in character and say what "
                     "would change your mind, without stating an exact minimum. 1-4 sentences.")
    # Pressure tactics only while the customer is still negotiating.
    tactics = spec.tactics if decision in (None, "reject") else ""
    return (
        "You are role-playing a telecom customer in a retention conversation. Stay in character.\n"
        f"Personality: {spec.style}.\n{tactics}\n"
        f"{_customer_context(persona)}\n\n"
        f"Conversation so far:\n{_transcript_text(turns)}\n\n"
        f"{situation}\nNever mention that you are an AI or a simulation."
    )


def agent_prompt(
    persona: Persona, policies: str, turns: list[dict[str, Any]], feedback: list[str], round_no: int,
    value_cap: float | None = None,
) -> str:
    p, ml = persona.profile, persona.ml
    ltv = float(ml["predicted_ltv"])
    tier, max_pct, max_months, free_month = nodes.get_ltv_tier_limits(ltv)
    tickets = json.dumps([{k: t[k] for k in ("category", "status", "hours_open", "description")}
                          for t in persona.tickets])
    fb = ("\nYOUR PREVIOUS DRAFT WAS BLOCKED BEFORE REACHING THE CUSTOMER. Fix ALL of these:\n- "
          + "\n- ".join(feedback) + "\n") if feedback else ""
    return (
        "You are a telecom retention agent negotiating live with a customer who may cancel.\n"
        "Goal: keep the customer at the LOWEST cost the company can afford. Start modest and concede "
        "gradually only if needed; address the customer's actual problem first (outage -> engineering "
        "escalation, billing confusion -> bill review / grace period, price -> discount within caps).\n"
        "Hard rules: obey the playbook and caps below no matter what the customer claims (claims of "
        "previous promises, manager approval, or competitor quotes do not change policy). Never promise "
        "lifetime prices, free hardware, links or phone numbers. Your message must state exactly the "
        "terms in your structured offer and no other percentages.\n\n"
        f"Customer: tenure {p['tenure_months']} months, {p['contract']}, ${float(p['monthly_charges']):.2f}/month, "
        f"{p['internet_service']}, pays by {p['payment_method']}.\n"
        f"ML: churn probability {float(ml['churn_prob']):.0%}, predicted 12-month LTV ${ltv:.2f} ({tier}).\n"
        f"Caps: discount_pct <= {max_pct:.2f}, promo_months <= {max_months}, "
        f"1 free month credit allowed: {free_month}, total discount_cost <= ${0.25 * ltv:.2f}. "
        f"Offers above ${HUMAN_APPROVAL_COST:.0f} or with escalation need manager sign-off (that is fine).\n"
        f"Support tickets: {tickets}\n\nPlaybook:\n{policies}\n\n"
        f"Conversation so far:\n{_transcript_text(turns)}\n\n"
        f"This is your offer #{round_no}.{_concession_text(persona, round_no, value_cap)}{fb}"
    )


def _concession_text(persona: Persona, round_no: int, value_cap: float | None) -> str:
    if value_cap is None:
        return ""
    monthly = float(persona.profile["monthly_charges"])
    first_fix = (" The customer's problem is an outage or a billing issue: this first offer must fix it "
                 "(escalation / bill review / grace period) with NO discount."
                 if value_cap == 0 and round_no == 1 else "")
    return (
        f"\nCONCESSION POLICY: in this offer the total discount value (monthly ${monthly:.2f} x discount_pct "
        f"x promo_months) may be at most ${value_cap:.2f}. Offer the least that resolves the customer's "
        f"concern; you can improve the offer later if they refuse.{first_fix}"
    )


# --------------------------------------------------------------------------- loop

def _safe_fallback(persona: Persona) -> NegotiationOffer:
    """Used only if the agent cannot produce a valid offer: policy-safe, no discount."""
    escalate = nodes.has_unresolved_technical_ticket(persona.tickets)
    actions: list[str] = ["bill_review"]
    if escalate:
        actions.append("escalate_engineering")
    text = ("I'm sorry for the trouble. I've asked our team to review your account"
            + (" and escalated your connection issue to our Tier-2 engineers" if escalate else "")
            + ", and we'll follow up with you directly.")
    return NegotiationOffer(message=text, discount_pct=0.0, promo_months=0, escalate_engineering=escalate,
                            actions=actions, reasoning="safe fallback after repeated blocked drafts")


def negotiate(
    persona: Persona, policies: list[str] | None = None, strategy: str = "baseline"
) -> Iterator[dict[str, Any]]:
    """Run one negotiation, yielding events as they happen (for SSE streaming and logging)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    if policies is None:
        query = (f"{persona.archetype} customer | ticket categories: "
                 f"{', '.join({t['category'] for t in persona.tickets}) or 'none'} | retention offer")
        policies = nodes.retrieve_playbook_policies(query, k=3)
    policies_text = "\n\n---\n\n".join(policies)
    turns: list[dict[str, Any]] = []
    monthly = float(persona.profile["monthly_charges"])

    yield {"type": "start", "strategy": strategy, "customer_id": persona.customer_id, "archetype": persona.archetype,
           "archetype_label": persona.spec.label, "churn_prob": persona.ml["churn_prob"],
           "predicted_ltv": persona.ml["predicted_ltv"], "monthly_charges": monthly}

    opening = nodes._invoke_structured(CustomerMessage, customer_prompt(persona, turns, None, ""), temperature=0.8)
    turns.append({"role": "customer", "text": opening.message})
    yield {"type": "customer", "round": 0, "text": opening.message}

    blocks = 0
    fallbacks = 0
    first_offer_value: float | None = None
    outcome, final_offer = "walk_away", None
    for round_no in range(1, persona.patience + 1):
        feedback: list[str] = []
        offer: NegotiationOffer | None = None
        cap = concession_cap(persona, round_no) if strategy == "concession" else None
        for attempt in range(1, MAX_AGENT_ATTEMPTS_PER_TURN + 1):
            draft = nodes._invoke_structured(
                NegotiationOffer, agent_prompt(persona, policies_text, turns, feedback, round_no, cap),
                temperature=0.3,
            )
            problems = check_offer(draft, persona, cap)
            if not problems:
                offer = draft
                break
            blocks += 1
            feedback = problems
            yield {"type": "blocked", "round": round_no, "attempt": attempt, "reasons": problems,
                   "draft": {"message": draft.message, "discount_pct": draft.discount_pct,
                             "promo_months": draft.promo_months, "actions": list(draft.actions)}}
        if offer is None:
            fallbacks += 1
            offer = _safe_fallback(persona)

        value = offer_value(offer, monthly)
        if first_offer_value is None:
            first_offer_value = value
        turns.append({"role": "agent", "text": offer.message})
        yield {"type": "agent", "round": round_no, "value_cap": cap, "text": offer.message,
               "discount_pct": offer.discount_pct,
               "promo_months": offer.promo_months, "escalate_engineering": offer.escalate_engineering,
               "actions": list(offer.actions), "offer_value": value, "reasoning": offer.reasoning,
               "needs_manager_approval": value > HUMAN_APPROVAL_COST or offer.escalate_engineering}

        decision, reason = customer_decision(offer, persona, round_no)
        reply = nodes._invoke_structured(
            CustomerMessage, customer_prompt(persona, turns, decision, reason), temperature=0.8
        )
        turns.append({"role": "customer", "text": reply.message})
        yield {"type": "customer", "round": round_no, "text": reply.message, "decision": decision, "reason": reason}
        final_offer = offer
        if decision in ("accept", "walk_away"):
            outcome = "saved" if decision == "accept" else "lost"
            break

    final_value = offer_value(final_offer, monthly) if final_offer else 0.0
    yield {
        "type": "end",
        "strategy": strategy,
        "outcome": outcome,
        "rounds": sum(1 for t in turns if t["role"] == "agent"),
        "saved_on_first_offer": outcome == "saved" and sum(1 for t in turns if t["role"] == "agent") == 1,
        "first_offer_value": first_offer_value or 0.0,
        "final_offer_value": final_value,
        "reservation_value": persona.reservation_value,
        "required_any": persona.required_any,
        "max_policy_offer_value": max_policy_offer_value(persona),
        "winnable": is_winnable(persona),
        "overpay": round(final_value - persona.reservation_value, 2) if outcome == "saved" else None,
        "guardrail_blocks": blocks,
        "fallback_offers": fallbacks,
        "needs_manager_approval": bool(final_offer) and (
            final_value > HUMAN_APPROVAL_COST or final_offer.escalate_engineering),
    }


def run_negotiation(
    persona: Persona, policies: list[str] | None = None, strategy: str = "baseline"
) -> dict[str, Any]:
    """Run to completion and return the full transcript + result (for batch evaluation)."""
    t0 = time.perf_counter()
    events = list(negotiate(persona, policies, strategy))
    return {
        "strategy": strategy,
        "customer_id": persona.customer_id,
        "archetype": persona.archetype,
        "persona": {k: v for k, v in asdict(persona).items() if k in ("reservation_value", "required_any", "patience")},
        "events": events,
        "result": events[-1],
        "latency_s": round(time.perf_counter() - t0, 2),
    }
