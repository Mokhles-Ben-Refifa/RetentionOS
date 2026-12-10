"""API safety: approval idempotency, API-key auth, and executor gating."""

import uuid

from fastapi.testclient import TestClient
import pytest

import api.main as main
from agents.executor import execute_retention_action
from agents.graph import get_retention_graph
from database import SessionLocal
from tests.conftest import initial_state


@pytest.fixture
def client(monkeypatch):
    # Never run real side effects (billing rows, emails, webhooks) from API tests.
    monkeypatch.setattr(
        main, "execute_retention_action",
        lambda db, action_id, cid, state: [{"channel": "stub", "status": "executed"}],
    )
    return TestClient(main.app)  # no context manager: skips playbook ingestion at startup


def paused_thread(stub_agents) -> str:
    stub_agents([{"discount_pct": 0.20, "promo_months": 3}])  # $60 -> HITL
    graph = get_retention_graph()
    thread_id = f"api-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}
    graph.invoke(initial_state(), config)
    state = dict(graph.get_state(config).values)
    with SessionLocal() as db:
        main._save_run_snapshot(db, thread_id, "TEST-0001", state, "pending_approval")
    return thread_id


def test_approve_twice_is_rejected(client, stub_agents):
    thread_id = paused_thread(stub_agents)
    first = client.post(f"/retention/approve/{thread_id}", json={"approved": True})
    second = client.post(f"/retention/approve/{thread_id}", json={"approved": True})
    assert first.status_code == 200
    assert first.json()["approval_status"] == "approved"
    assert second.status_code == 409


def test_reject_then_approve_is_rejected(client, stub_agents):
    thread_id = paused_thread(stub_agents)
    assert client.post(f"/retention/approve/{thread_id}", json={"approved": False}).status_code == 200
    assert client.post(f"/retention/approve/{thread_id}", json={"approved": True}).status_code == 409


def test_unknown_thread_404(client):
    assert client.post("/retention/approve/does-not-exist", json={"approved": True}).status_code == 404


def test_api_key_required_when_configured(client, monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "s3cret")
    assert client.get("/auth/status").json() == {"auth_required": True, "demo_mode": False}
    assert client.post("/retention/approve/x", json={"approved": True}).status_code == 401
    wrong = client.post("/retention/approve/x", json={"approved": True}, headers={"X-API-Key": "nope"})
    assert wrong.status_code == 401
    ok = client.post("/retention/approve/x", json={"approved": True}, headers={"X-API-Key": "s3cret"})
    assert ok.status_code == 404  # authenticated, thread simply does not exist
    assert client.get("/retention/analyze/TEST-0001/stream").status_code == 401


def test_read_endpoints_stay_open(client, monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "s3cret")
    assert client.get("/health").status_code == 200
    assert client.get("/models/diagnostics").status_code == 200


@pytest.mark.parametrize("status", ["pending", "", "processing", "rejected"])
def test_executor_only_runs_approved_states(status):
    with SessionLocal() as db:
        receipts = execute_retention_action(db, 1, "TEST-0001", {"approval_status": status})
    assert len(receipts) == 1 and receipts[0]["status"] == "skipped"
