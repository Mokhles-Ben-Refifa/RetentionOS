"""Email/offer consistency: the words sent must match what is applied to the account.

Regression for a real incident: an approved free month ($102.10 credited) was emailed as
"a temporary discount of up to 10% for the next three months", with literal "\\n" sequences.
"""

import uuid

from fastapi.testclient import TestClient
import pytest

import api.main as main
from agents.graph import get_retention_graph
from agents.offer_text import check_terms_consistency, normalize_email_text
from database import SessionLocal
from tests.conftest import initial_state

INCIDENT_EMAIL = (
    "Dear Valued Customer,\\n\\nThank you for being a part of our community. We noticed you recently "
    "received a bill that was higher than usual.\\n\\nWe want to help make your experience smoother. "
    "Depending on your account, we can offer a temporary discount of up to 10% for the next three months, "
    "or we can explore other options that fit your needs.\\n\\nBest regards"
)


def test_incident_email_is_rejected_for_a_free_month():
    problems = check_terms_consistency(INCIDENT_EMAIL, discount_pct=1.0, promo_months=1)
    assert any("free month" in p for p in problems)
    assert any("not approved" in p for p in problems)
    assert any("vague" in p for p in problems)


def test_escaped_newlines_are_normalized():
    assert normalize_email_text("Hi,\\n\\nThanks") == "Hi,\n\nThanks"
    assert "\\n" not in normalize_email_text(INCIDENT_EMAIL)


@pytest.mark.parametrize(
    "text,pct,months,escalate",
    [
        ("We have added one free month of service to your account.", 1.0, 1, False),
        ("We will apply 15% off your bill for the next 3 months.", 0.15, 3, False),
        ("We will apply 20% off your bill for two months.", 0.20, 2, False),
        ("We have escalated your outage to our Tier-2 engineers.", 0.0, 0, True),
        ("We reviewed your bill and set up a 7-day grace period.", 0.0, 0, False),
    ],
)
def test_consistent_emails_pass(text, pct, months, escalate):
    assert check_terms_consistency(text, pct, months, escalate) == []


@pytest.mark.parametrize(
    "text,pct,months,escalate,expected",
    [
        ("We will apply 20% off your bill for 3 months.", 0.15, 3, False, "exact approved discount"),
        ("We will apply 15% off your next bill.", 0.15, 3, False, "duration"),
        ("You get 15% off for 3 months, and 25% after that.", 0.15, 3, False, "not approved"),
        ("We are happy to give you a discount next month.", 0.0, 0, False, "no discount was approved"),
        ("We reviewed your account.", 0.0, 0, True, "engineering escalation"),
    ],
)
def test_inconsistent_emails_fail(text, pct, months, escalate, expected):
    assert any(expected in p for p in check_terms_consistency(text, pct, months, escalate))


def test_copywriter_rewrites_a_mismatching_email(stub_agents):
    fake = stub_agents([{"discount_pct": 0.10, "promo_months": 1}], bad_emails=1)
    graph = get_retention_graph()
    config = {"configurable": {"thread_id": f"t-{uuid.uuid4().hex[:8]}"}}
    final = graph.invoke(initial_state(), config)
    assert fake.calls["copywriter"] == 2          # first email rejected, rewritten once
    assert final["guardrail_passed"] is True
    assert "10% off" in final["email_draft"] and "\\n" not in final["email_draft"]


def test_persistently_mismatching_email_never_auto_sends(stub_agents):
    stub_agents([{"discount_pct": 0.10, "promo_months": 1}], bad_emails=99)
    graph = get_retention_graph()
    config = {"configurable": {"thread_id": f"t-{uuid.uuid4().hex[:8]}"}}
    final = graph.invoke(initial_state(), config)
    assert final["guardrail_passed"] is False
    assert graph.get_state(config).next == ("human_approval_gate",)
    assert "mismatch" in final["guardrail_feedback"].lower()


def test_manager_cannot_approve_a_contradicting_email(stub_agents, monkeypatch):
    monkeypatch.setattr(main, "execute_retention_action", lambda db, a, c, s: [])
    stub_agents([{"discount_pct": 1.0, "promo_months": 1}])  # free month on a High-LTV customer
    graph = get_retention_graph()
    thread_id = f"api-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}
    graph.invoke(initial_state(ltv=900.0), config)
    with SessionLocal() as db:
        main._save_run_snapshot(db, thread_id, "TEST-0001", dict(graph.get_state(config).values), "pending_approval")

    client = TestClient(main.app)
    bad = client.post(f"/retention/approve/{thread_id}", json={"approved": True, "edited_email": INCIDENT_EMAIL})
    assert bad.status_code == 422 and "does not match" in bad.json()["detail"]
    ok = client.post(f"/retention/approve/{thread_id}", json={"approved": True})  # agent's consistent email
    assert ok.status_code == 200
