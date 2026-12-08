"""Compiled LangGraph state machine with self-correcting guardrail loop and HITL interrupt."""

from __future__ import annotations

from functools import lru_cache
import logging
import os
from pathlib import Path
import sqlite3

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agents.nodes import (
    MAX_GUARDRAIL_RETRIES,
    behavioral_analyst_node,
    critic_guardrail_node,
    human_approval_gate_node,
    retention_strategist_node,
)
from agents.state import RetentionState


logger = logging.getLogger(__name__)
ROOT_DIR = Path(__file__).resolve().parent.parent


def make_checkpointer():
    """Durable LangGraph checkpointer so paused HITL threads survive restarts.

    LANGGRAPH_CHECKPOINTER = auto (default) | memory | sqlite | postgres.
    auto -> postgres when DATABASE_URL is PostgreSQL, else a local SQLite file.
    """
    mode = os.getenv("LANGGRAPH_CHECKPOINTER", "auto").strip().lower()
    db_url = os.getenv("DATABASE_URL", "sqlite:///./retention.db")
    if mode == "auto":
        mode = "postgres" if db_url.startswith(("postgresql", "postgres")) else "sqlite"

    if mode == "memory":
        return MemorySaver()

    if mode == "postgres":
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        conninfo = db_url.replace("postgresql+psycopg2://", "postgresql://", 1)
        pool = ConnectionPool(
            conninfo,
            max_size=5,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            open=True,
        )
        saver = PostgresSaver(pool)
        saver.setup()
        return saver

    from langgraph.checkpoint.sqlite import SqliteSaver

    path = os.getenv("LANGGRAPH_CHECKPOINT_PATH", str(ROOT_DIR / "checkpoints.sqlite"))
    conn = sqlite3.connect(path, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def route_after_guardrail(state: RetentionState) -> str:
    """Route back to Strategist on guardrail failure (max 2 retries), else HITL or END.

    A run whose retries are exhausted while still failing is always sent to the human
    gate, so a non-compliant offer can never reach END and be auto-executed.
    """
    if not state.get("guardrail_passed", False):
        if state.get("retry_count", 0) <= MAX_GUARDRAIL_RETRIES:
            return "retention_strategist"
        return "human_approval_gate"
    if state.get("requires_human_approval", False):
        return "human_approval_gate"
    return END


@lru_cache(maxsize=1)
def get_retention_graph():
    """Compile and cache the LangGraph StateGraph with MemorySaver checkpointing."""
    workflow = StateGraph(RetentionState)

    workflow.add_node("behavioral_analyst", behavioral_analyst_node)
    workflow.add_node("retention_strategist", retention_strategist_node)
    workflow.add_node("critic_guardrail", critic_guardrail_node)
    workflow.add_node("human_approval_gate", human_approval_gate_node)

    workflow.add_edge(START, "behavioral_analyst")
    workflow.add_edge("behavioral_analyst", "retention_strategist")
    workflow.add_edge("retention_strategist", "critic_guardrail")
    workflow.add_conditional_edges(
        "critic_guardrail",
        route_after_guardrail,
        {
            "retention_strategist": "retention_strategist",
            "human_approval_gate": "human_approval_gate",
            END: END,
        },
    )
    workflow.add_edge("human_approval_gate", END)

    checkpointer = make_checkpointer()
    logger.info("LangGraph checkpointer: %s", type(checkpointer).__name__)
    return workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=["human_approval_gate"],
    )
