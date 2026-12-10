"""Public demo mode: anyone can try the agents without an API key, within strict limits.

DEMO_MODE=1 is meant for a public deployment (e.g. a Hugging Face Space linked from a CV):
- LLM-heavy endpoints (agent runs, live negotiations) need no key, but each visitor gets
  DEMO_RUNS_PER_HOUR runs per rolling hour and everyone together DEMO_RUNS_PER_DAY per day,
  which caps the LLM quota a stranger can spend.
- Real side effects are disabled: emails and webhooks always produce dry-run receipts, even
  if SMTP/Resend/webhook variables are present.
- A valid API key (if API_KEY is set) bypasses the limits, for the owner's own demos.
"""

from __future__ import annotations

from collections import deque
import os
import threading
import time

from fastapi import HTTPException, Request

HOUR_S = 3600.0
DAY_S = 86400.0


def demo_mode() -> bool:
    return os.getenv("DEMO_MODE", "").strip().lower() in ("1", "true", "yes", "on")


def client_ip(request: Request) -> str:
    """Visitor IP; behind the Spaces proxy the original client is the first X-Forwarded-For entry."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


class DemoRateLimiter:
    """In-memory sliding-window limits (one server process; resets on restart)."""

    def __init__(self, per_hour: int, per_day: int) -> None:
        self.per_hour = per_hour
        self.per_day = per_day
        self._by_ip: dict[str, deque[float]] = {}
        self._global: deque[float] = deque()
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> "DemoRateLimiter":
        return cls(
            per_hour=int(os.getenv("DEMO_RUNS_PER_HOUR", "5")),
            per_day=int(os.getenv("DEMO_RUNS_PER_DAY", "150")),
        )

    @staticmethod
    def _trim(q: deque[float], window: float, now: float) -> None:
        while q and now - q[0] >= window:
            q.popleft()

    def remaining(self, ip: str, now: float | None = None) -> int:
        now = time.time() if now is None else now
        with self._lock:
            q = self._by_ip.get(ip, deque())
            self._trim(q, HOUR_S, now)
            self._trim(self._global, DAY_S, now)
            return max(0, min(self.per_hour - len(q), self.per_day - len(self._global)))

    def consume(self, ip: str, now: float | None = None) -> None:
        """Record one run or raise 429 with a human-readable reason."""
        now = time.time() if now is None else now
        with self._lock:
            self._trim(self._global, DAY_S, now)
            if len(self._global) >= self.per_day:
                raise HTTPException(
                    status_code=429,
                    detail="The public demo reached its daily limit of agent runs. Please come back "
                    "tomorrow, or run the project locally (see the GitHub README).",
                )
            q = self._by_ip.setdefault(ip, deque())
            self._trim(q, HOUR_S, now)
            if len(q) >= self.per_hour:
                wait_min = int((HOUR_S - (now - q[0])) // 60) + 1
                raise HTTPException(
                    status_code=429,
                    detail=f"Demo limit: {self.per_hour} agent runs per hour per visitor. "
                    f"Try again in about {wait_min} min. Recorded runs and all other pages stay available.",
                )
            q.append(now)
            self._global.append(now)
