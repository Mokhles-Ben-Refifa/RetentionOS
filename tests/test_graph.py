"""LangGraph routing: self-correction loop, HITL interrupt, and no auto-execution of failures."""

import uuid

from agents.graph import get_retention_graph, route_after_guardrail
from agents.nodes import MAX_ACTION_LABEL_CHARS, MAX_GUARDRAIL_RETRIES
from tests.conftest import initial_state

COMPLIANT_CHEAP = {"discount_pct": 0.10, "promo_months": 1}     # $10, Mid tier OK
NON_COMPLIANT = {"discount_pct": 0.90, "promo_months": 1}       # way above any cap
COMPLIANT_COSTLY = {"discount_pct": 0.20, "promo_months": 3}    # $60 -> human approval


def run(state):
    graph = get_retention_graph()
    config = {"configurable": {"thread_id": f"t-{uuid.uuid4().hex[:8]}"}}
    final = graph.invoke(state, config)
    return final, graph.get_state(config)


def test_compliant_cheap_offer_auto_approves(stub_agents):
    fake = stub_agents([COMPLIANT_CHEAP])
    final, snap = run(initial_state())
    assert snap.next == ()
    assert final["approval_status"] == "auto_approved"
    assert final["final_email"]
    assert final["first_attempt_compliant"] is True
    assert fake.calls == {"analyst": 1, "strategist": 1, "copywriter": 1}


def test_costly_offer_pauses_for_human(stub_agents):
    stub_agents([COMPLIANT_COSTLY])
    final, snap = run(initial_state())
    assert snap.next == ("human_approval_gate",)
    assert final["approval_status"] == "pending"


def test_always_failing_offer_never_auto_executes(stub_agents):
    fake = stub_agents([NON_COMPLIANT])
    final, snap = run(initial_state())
    assert fake.calls["strategist"] == MAX_GUARDRAIL_RETRIES + 1
    # Deterministic failures skip the copywriter until the last attempt
    assert fake.calls["copywriter"] == 1
    assert snap.next == ("human_approval_gate",)
    assert final["guardrail_passed"] is False
    assert final["approval_status"] == "pending"
    assert final["first_attempt_compliant"] is False


def test_self_correction_after_one_failure(stub_agents):
    fake = stub_agents([NON_COMPLIANT, COMPLIANT_CHEAP])
    final, snap = run(initial_state())
    assert fake.calls["strategist"] == 2
    assert final["guardrail_passed"] is True
    assert final["first_attempt_compliant"] is False
    assert final["retry_count"] == 1
    assert final["approval_status"] == "auto_approved"


def test_llm_audit_failure_goes_to_human(stub_agents):
    stub_agents([COMPLIANT_CHEAP], audit_passed=False)
    final, snap = run(initial_state())
    assert snap.next == ("human_approval_gate",)
    assert final["guardrail_passed"] is False


def test_long_action_label_is_truncated(stub_agents):
    stub_agents([{**COMPLIANT_CHEAP, "proposed_action": "word " * 60}])
    final, _ = run(initial_state())
    assert len(final["proposed_action"]) <= MAX_ACTION_LABEL_CHARS


def test_route_after_guardrail_unit():
    assert route_after_guardrail({"guardrail_passed": False, "retry_count": 1}) == "retention_strategist"
    assert route_after_guardrail(
        {"guardrail_passed": False, "retry_count": MAX_GUARDRAIL_RETRIES + 1}
    ) == "human_approval_gate"
    assert route_after_guardrail({"guardrail_passed": True, "requires_human_approval": True}) == "human_approval_gate"
    assert route_after_guardrail({"guardrail_passed": True, "requires_human_approval": False}) == "__end__"
