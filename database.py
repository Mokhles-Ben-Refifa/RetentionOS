"""Database engine, session management, and SQLAlchemy ORM models."""

import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./retention.db")


def _build_engine(url: str):
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, pool_pre_ping=True)


engine = _build_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class Customer(Base):
    """Cleaned Telco customer record with deterministic, leak-free engineered features."""

    __tablename__ = "customers"

    customer_id = Column(String(32), primary_key=True, index=True)

    # Demographics & Contract
    gender = Column(String(16), nullable=False)
    senior_citizen = Column(String(8), nullable=False)
    partner = Column(String(8), nullable=False)
    dependents = Column(String(8), nullable=False)
    tenure_months = Column(Integer, nullable=False)
    contract = Column(String(32), nullable=False)
    paperless_billing = Column(String(8), nullable=False)
    payment_method = Column(String(64), nullable=False)

    # Subscribed Telecom Services
    phone_service = Column(String(8), nullable=False)
    multiple_lines = Column(String(32), nullable=False)
    internet_service = Column(String(32), nullable=False)
    online_security = Column(String(32), nullable=False)
    online_backup = Column(String(32), nullable=False)
    device_protection = Column(String(32), nullable=False)
    tech_support = Column(String(32), nullable=False)
    streaming_tv = Column(String(32), nullable=False)
    streaming_movies = Column(String(32), nullable=False)

    # Financials
    monthly_charges = Column(Float, nullable=False)
    total_charges = Column(Float, nullable=False)

    # Deterministic Zero-Leakage Engineered Features
    active_addon_count = Column(Integer, nullable=False)
    charge_per_service = Column(Float, nullable=False)
    avg_monthly_spend_ratio = Column(Float, nullable=False)
    is_month_to_month = Column(Integer, nullable=False)
    has_tech_protection = Column(Integer, nullable=False)
    autopay_enabled = Column(Integer, nullable=False)

    # Ground-Truth Targets & Post-Churn Reference (Excluded from ML features)
    churned = Column(Integer, nullable=False, index=True)
    projected_12m_ltv = Column(Float, nullable=False)
    realized_12m_ltv = Column(Float, nullable=False)
    churn_reason = Column(String(128), nullable=True)


class SupportTicket(Base):
    """Runtime customer support ticket log (used by Analyst Agent only, never ML)."""

    __tablename__ = "support_tickets"

    ticket_id = Column(Integer, primary_key=True, autoincrement=True)
    customer_id = Column(
        String(32), ForeignKey("customers.customer_id"), nullable=False, index=True
    )
    created_at = Column(DateTime, nullable=False)
    hours_open = Column(Integer, nullable=False)
    status = Column(String(24), nullable=False)  # open | in_progress | resolved
    category = Column(String(32), nullable=False)  # technical | billing | pricing | service
    description = Column(Text, nullable=False)


class RetentionLog(Base):
    """Audit log of multi-agent retention decisions and human approvals."""

    __tablename__ = "retention_logs"

    action_id = Column(Integer, primary_key=True, autoincrement=True)
    thread_id = Column(String(64), nullable=False, index=True)
    customer_id = Column(
        String(32), ForeignKey("customers.customer_id"), nullable=False, index=True
    )
    churn_prob = Column(Float, nullable=False)
    predicted_ltv = Column(Float, nullable=False)
    recommended_action = Column(String(128), nullable=False)
    discount_pct = Column(Float, nullable=False, default=0.0)
    promo_months = Column(Integer, nullable=False, default=0)
    discount_cost = Column(Float, nullable=False, default=0.0)
    escalate_engineering = Column(Boolean, nullable=False, default=False)
    approval_status = Column(String(24), nullable=False)
    final_email = Column(Text, nullable=True)
    created_at = Column(
        DateTime, nullable=False, default=lambda: datetime.now(timezone.utc)
    )


class RetentionRun(Base):
    """Persistent LangGraph execution snapshot so HITL approvals survive server restarts."""

    __tablename__ = "retention_runs"

    thread_id = Column(String(64), primary_key=True, index=True)
    customer_id = Column(
        String(32), ForeignKey("customers.customer_id"), nullable=False, index=True
    )
    status = Column(
        String(32), nullable=False, index=True
    )  # pending_approval | auto_approved | approved | rejected
    churn_prob = Column(Float, nullable=False)
    predicted_ltv = Column(Float, nullable=False)
    proposed_action = Column(String(128), nullable=False, default="")
    discount_cost = Column(Float, nullable=False, default=0.0)
    escalate_engineering = Column(Boolean, nullable=False, default=False)
    state_json = Column(Text, nullable=False)
    created_at = Column(
        DateTime, nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    updated_at = Column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class AccountAdjustment(Base):
    """Real billing/promotional adjustments applied to a customer account."""

    __tablename__ = "account_adjustments"

    adjustment_id = Column(Integer, primary_key=True, autoincrement=True)
    customer_id = Column(
        String(32), ForeignKey("customers.customer_id"), nullable=False, index=True
    )
    action_id = Column(
        Integer, ForeignKey("retention_logs.action_id"), nullable=False, index=True
    )
    discount_pct = Column(Float, nullable=False, default=0.0)
    promo_months = Column(Integer, nullable=False, default=0)
    monthly_savings = Column(Float, nullable=False, default=0.0)
    effective_monthly_charges = Column(Float, nullable=False)
    credit_amount = Column(Float, nullable=False, default=0.0)
    note = Column(String(256), nullable=False, default="")
    status = Column(String(24), nullable=False, default="active")
    applied_at = Column(
        DateTime, nullable=False, default=lambda: datetime.now(timezone.utc)
    )


class ExecutionReceipt(Base):
    """Per-channel delivery & execution receipts for approved retention actions."""

    __tablename__ = "execution_receipts"

    receipt_id = Column(Integer, primary_key=True, autoincrement=True)
    action_id = Column(
        Integer, ForeignKey("retention_logs.action_id"), nullable=False, index=True
    )
    customer_id = Column(
        String(32), ForeignKey("customers.customer_id"), nullable=False, index=True
    )
    channel = Column(String(32), nullable=False)  # billing_db | ticket_update | email | escalation_webhook
    status = Column(String(24), nullable=False)  # executed | sent | dry_run | skipped | failed
    details = Column(Text, nullable=False)
    external_ref = Column(String(128), nullable=True)
    created_at = Column(
        DateTime, nullable=False, default=lambda: datetime.now(timezone.utc)
    )


def init_db() -> None:
    """Create all tables if they do not yet exist."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """Yield a SQLAlchemy session for FastAPI dependency injection."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
