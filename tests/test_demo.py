"""Public demo mode: no key needed, per-visitor and daily limits, never real side effects."""

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest

import api.main as main
from agents.executor import _live_side_effects_allowed
from api.demo import HOUR_S, DemoRateLimiter


def test_per_visitor_hourly_limit_and_reset():
    lim = DemoRateLimiter(per_hour=2, per_day=100)
    lim.consume("1.1.1.1", now=0)
    lim.consume("1.1.1.1", now=10)
    with pytest.raises(HTTPException) as exc:
        lim.consume("1.1.1.1", now=20)
    assert exc.value.status_code == 429
    lim.consume("2.2.2.2", now=20)                # other visitors are unaffected
    lim.consume("1.1.1.1", now=HOUR_S + 1)        # window slid past the first run
    assert lim.remaining("1.1.1.1", now=HOUR_S + 1) == 0


def test_global_daily_cap():
    lim = DemoRateLimiter(per_hour=10, per_day=3)
    for i in range(3):
        lim.consume(f"10.0.0.{i}", now=i)
    with pytest.raises(HTTPException) as exc:
        lim.consume("10.0.0.99", now=5)
    assert "daily limit" in exc.value.detail


def test_demo_mode_endpoints(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "1")
    monkeypatch.setattr(main, "API_KEY", "owner-secret")
    monkeypatch.setattr(main, "DEMO_LIMITER", DemoRateLimiter(per_hour=1, per_day=10))
    client = TestClient(main.app)

    status = client.get("/auth/status").json()
    assert status["demo_mode"] is True and status["auth_required"] is False and status["demo_runs_left"] == 1

    # First run passes the access check (404: unknown customer), the second is rate-limited.
    assert client.post("/retention/analyze/NO-SUCH-ID").status_code == 404
    limited = client.post("/retention/analyze/NO-SUCH-ID")
    assert limited.status_code == 429 and "per hour" in limited.json()["detail"]

    # The owner's key bypasses the demo limits.
    assert client.post("/retention/analyze/NO-SUCH-ID", headers={"X-API-Key": "owner-secret"}).status_code == 404


def test_demo_mode_never_sends_real_email(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "1")
    assert _live_side_effects_allowed() is False
    monkeypatch.setenv("DEMO_MODE", "")
    assert _live_side_effects_allowed() is True
