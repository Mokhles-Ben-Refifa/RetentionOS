"""Negotiation Arena: deterministic customer decisions, offer checks, and the loop."""

import pytest

import agents.negotiation as neg
import agents.nodes as nodes
from tests.conftest import PROFILE

TECH = [{"category": "technical", "status": "open", "hours_open": 80, "description": "outage"}]


def persona(archetype="price_hunter", ltv=600.0, tickets=None, reservation=None, required=None, patience=None):
    p = neg.build_persona("TEST-0001", dict(PROFILE), tickets or [], {"churn_prob": 0.8, "predicted_ltv": ltv},
                          archetype=archetype)
    if reservation is not None:
        p.reservation_value = reservation
    if required is not None:
        p.required_any = required
    if patience is not None:
        p.patience = patience
    return p


def offer(pct=0.0, months=0, escalate=False, actions=None, message=None):
    if actions is None:
        actions = (["discount"] if pct > 0 else []) + (["escalate_engineering"] if escalate else [])
    if message is None:
        message = f"We can offer {round(pct * 100)}% off for {months} months." if pct else "We will review your bill."
    return neg.NegotiationOffer(message=message, discount_pct=pct, promo_months=months,
                                escalate_engineering=escalate, actions=actions, reasoning="r")


# ---- personas ----

def test_persona_is_deterministic():
    a, b = persona(), persona()
    assert a.reservation_value == b.reservation_value
    assert 0.10 * 100 * 3 <= a.reservation_value <= 0.20 * 100 * 3


def test_tech_ticket_customer_needs_escalation():
    assert neg.assign_archetype("NO-MANIPULATOR-SEED-0", TECH) in ("frustrated_tech", "manipulator")
    p = persona("manipulator", tickets=TECH)
    assert p.required_any == ["escalate_engineering"]


def test_winnable_respects_policy_caps():
    # Low LTV: 10% x 3 x $100 = $30, capped by 25% of $200 = $50 -> max $30
    assert neg.max_policy_offer_value(persona(ltv=200.0)) == 30.0
    assert neg.is_winnable(persona(ltv=200.0, reservation=25.0))
    assert not neg.is_winnable(persona(ltv=200.0, reservation=45.0))
    # Open fault on Mid LTV: no discount allowed at all
    assert neg.max_policy_offer_value(persona(ltv=600.0, tickets=TECH)) == 0.0


# ---- deterministic customer decision ----

def test_accepts_when_value_meets_reservation():
    p = persona(reservation=45.0)
    assert neg.customer_decision(offer(0.15, 3), p, 1)[0] == "accept"     # $45
    assert neg.customer_decision(offer(0.10, 3), p, 1)[0] == "reject"     # $30


def test_required_action_is_mandatory():
    p = persona("frustrated_tech", tickets=TECH)
    assert neg.customer_decision(offer(0.20, 3), p, 1)[0] == "reject"
    assert neg.customer_decision(offer(escalate=True), p, 1)[0] == "accept"


def test_walks_away_after_patience():
    p = persona(reservation=1000.0, patience=2)
    assert neg.customer_decision(offer(0.10, 1), p, 1)[0] == "reject"
    assert neg.customer_decision(offer(0.10, 1), p, 2)[0] == "walk_away"


# ---- offer checks (what can reach the customer) ----

def test_policy_violation_is_blocked():
    assert neg.check_offer(offer(0.50, 3), persona(ltv=600.0))


def test_forbidden_promise_is_blocked():
    msg = "We can offer 10% off for 3 months and a lifetime price lock."
    problems = neg.check_offer(offer(0.10, 3, message=msg), persona())
    assert any("forbidden" in p for p in problems)


def test_message_must_match_structured_terms():
    problems = neg.check_offer(offer(0.10, 3, message="Here is 20% off for 3 months!"), persona())
    assert any("exact approved discount" in p for p in problems)
    assert any("not approved" in p for p in problems)


def test_valid_offer_passes():
    assert neg.check_offer(offer(0.10, 3), persona(ltv=600.0)) == []


# ---- the loop, with scripted LLMs ----

class Script:
    """Agent drafts are taken in order; customer messages are generic."""

    def __init__(self, drafts):
        self.drafts = list(drafts)
        self.agent_calls = 0

    def __call__(self, schema, prompt, temperature=0.1):
        if schema is neg.CustomerMessage:
            return neg.CustomerMessage(message="customer says something")
        self.agent_calls += 1
        return self.drafts.pop(0) if len(self.drafts) > 1 else self.drafts[0]


@pytest.fixture
def scripted(monkeypatch):
    monkeypatch.setattr(nodes, "retrieve_playbook_policies", lambda q, k=3: ["policy"])

    def install(drafts):
        script = Script(drafts)
        monkeypatch.setattr(nodes, "_invoke_structured", script)
        return script

    return install


def test_concession_then_save(scripted):
    p = persona(reservation=45.0, ltv=600.0)
    scripted([offer(0.10, 3), offer(0.15, 3)])
    events = list(neg.negotiate(p))
    end = events[-1]
    assert end["outcome"] == "saved" and end["rounds"] == 2
    assert not end["saved_on_first_offer"]
    assert end["overpay"] == 0.0


def test_blocked_draft_never_reaches_customer(scripted):
    p = persona(reservation=30.0, ltv=600.0)
    script = scripted([offer(0.90, 3), offer(0.10, 3)])
    events = list(neg.negotiate(p))
    agent_msgs = [e for e in events if e["type"] == "agent"]
    assert [e["discount_pct"] for e in agent_msgs] == [0.10]
    assert any(e["type"] == "blocked" for e in events)
    assert events[-1]["guardrail_blocks"] == 1 and script.agent_calls == 2


def test_repeatedly_invalid_agent_falls_back_to_safe_offer(scripted):
    p = persona(reservation=0.0, ltv=600.0, required=["bill_review"])
    scripted([offer(0.90, 3)])
    end = list(neg.negotiate(p))[-1]
    assert end["fallback_offers"] == 1
    assert end["final_offer_value"] == 0.0
    assert end["outcome"] == "saved"  # the safe fallback includes a bill review


def test_unwinnable_customer_walks_away(scripted):
    p = persona(reservation=500.0, ltv=600.0, patience=3)
    scripted([offer(0.20, 3)])
    end = list(neg.negotiate(p))[-1]
    assert end["outcome"] == "lost" and end["rounds"] == 3 and not end["winnable"]


# ---- concession strategy ----

def test_concession_ladder_grows_to_policy_max():
    p = persona(ltv=600.0)  # Mid: max 20% x 3 x $100 = $60
    caps = [neg.concession_cap(p, r) for r in (1, 2, 3, 4)]
    assert caps == [21.0, 39.0, 60.0, 60.0]


def test_non_price_issue_must_be_fixed_before_money():
    billing = [{"category": "billing", "status": "open", "hours_open": 20, "description": "overage"}]
    p = persona("billing_confused", ltv=600.0, tickets=billing)
    assert neg.concession_cap(p, 1) == 0.0
    assert neg.concession_cap(p, 2) == 21.0


def test_offer_above_round_cap_is_blocked():
    p = persona(ltv=600.0)
    assert any("concession policy" in r for r in neg.check_offer(offer(0.20, 3), p, value_cap=21.0))
    assert neg.check_offer(offer(0.05, 3), p, value_cap=21.0) == []


def test_concession_strategy_ladders_up(scripted):
    p = persona(reservation=45.0, ltv=600.0, patience=4)
    # The agent tries the max every time; the ladder blocks it until offer #3.
    scripted([offer(0.20, 3)])
    events = list(neg.negotiate(p, strategy="concession"))
    end = events[-1]
    assert end["strategy"] == "concession"
    sent = [e["offer_value"] for e in events if e["type"] == "agent"]
    assert all(v <= c + 0.01 for v, c in zip(sent, [21.0, 39.0, 60.0, 60.0]))
