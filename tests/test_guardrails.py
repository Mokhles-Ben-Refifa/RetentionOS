"""Deterministic policy guardrail: the rules that money-moving decisions depend on."""

import pytest

from agents.nodes import evaluate_policy_guardrails, get_ltv_tier_limits

TECH_TICKET = [{"category": "technical", "status": "open", "hours_open": 72}]


def check(ltv, pct, months, escalate=False, tickets=None, monthly=100.0):
    return evaluate_policy_guardrails(
        monthly_charges=monthly, predicted_ltv=ltv, discount_pct=pct, promo_months=months,
        escalate_engineering=escalate, ticket_history=tickets or [],
    )


@pytest.mark.parametrize(
    "ltv,tier,max_pct,free_month",
    [(349.99, "Low LTV", 0.10, False), (350.0, "Mid LTV", 0.20, False),
     (749.99, "Mid LTV", 0.20, False), (750.0, "High LTV", 0.25, True)],
)
def test_tier_boundaries(ltv, tier, max_pct, free_month):
    name, pct, months, allow_free = get_ltv_tier_limits(ltv)
    assert (name, pct, months, allow_free) == (tier, max_pct, 3, free_month)


def test_offer_within_tier_passes():
    ok, reasons, cost, _ = check(ltv=600.0, pct=0.20, months=1)
    assert ok, reasons
    assert cost == 20.0


def test_discount_above_tier_cap_fails():
    ok, reasons, _, _ = check(ltv=600.0, pct=0.25, months=1)
    assert not ok
    assert any("Mid LTV cap" in r for r in reasons)


def test_cost_above_quarter_of_ltv_fails():
    # 20% x 3 x $100 = $60 > 25% of $200
    ok, reasons, cost, _ = check(ltv=200.0, pct=0.10, months=3, monthly=200.0)
    assert cost == 60.0
    assert not ok and any("25% LTV cap" in r for r in reasons)


def test_free_month_only_for_high_ltv():
    assert check(ltv=900.0, pct=1.0, months=1)[0]
    assert not check(ltv=600.0, pct=1.0, months=1)[0]


def test_zero_offer_always_within_caps():
    ok, _, cost, needs_human = check(ltv=100.0, pct=0.0, months=0)
    assert ok and cost == 0.0 and not needs_human


def test_open_technical_ticket_requires_escalation():
    ok, reasons, _, _ = check(ltv=600.0, pct=0.0, months=0, tickets=TECH_TICKET)
    assert not ok and any("escalate_engineering=True" in r for r in reasons)
    assert check(ltv=600.0, pct=0.0, months=0, escalate=True, tickets=TECH_TICKET)[0]


def test_no_discount_for_technical_fault_below_high_ltv():
    ok, reasons, _, _ = check(ltv=600.0, pct=0.10, months=1, escalate=True, tickets=TECH_TICKET)
    assert not ok and any("technical faults" in r for r in reasons)


def test_recent_or_resolved_technical_ticket_is_ignored():
    recent = [{"category": "technical", "status": "open", "hours_open": 10}]
    resolved = [{"category": "technical", "status": "resolved", "hours_open": 100}]
    assert check(ltv=600.0, pct=0.10, months=1, tickets=recent)[0]
    assert check(ltv=600.0, pct=0.10, months=1, tickets=resolved)[0]


def test_human_approval_triggers():
    assert check(ltv=900.0, pct=0.25, months=2)[3]           # $50 > $35
    assert not check(ltv=900.0, pct=0.10, months=3)[3]       # $30
    assert check(ltv=600.0, pct=0.0, months=0, escalate=True)[3]
