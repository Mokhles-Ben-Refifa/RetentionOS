"""Clean IBM Telco Churn dataset, engineer zero-leakage features, export Parquet, and seed DB."""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from database import Customer, SessionLocal, SupportTicket, init_db

RAW_XLSX_PATH = ROOT_DIR / "data" / "Telco_customer_churn.xlsx"
CLEAN_PARQUET_PATH = ROOT_DIR / "data" / "telco_cleaned.parquet"

ADDON_COLS = [
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
]

# Maps real Telco Churn Reason strings -> (category, ticket_templates, is_technical_bug)
CHURN_REASON_TICKET_MAP: dict[str, tuple[str, list[str], bool]] = {
    "Network reliability": (
        "technical",
        [
            "Repeated Fiber/DSL evening packet loss and intermittent disconnects over the past 5 days.",
            "Connection drops multiple times per hour; modem reboot only restores service briefly.",
        ],
        True,
    ),
    "Lack of affordable download/upload speed": (
        "technical",
        [
            "Download throughput is consistently under 25% of provisioned speed during peak hours.",
            "Severe upload bottleneck impacting remote video calls despite Fiber/DSL tier.",
        ],
        True,
    ),
    "Lack of self-service on Website": (
        "technical",
        [
            "Account portal throws 504 timeout when attempting to manage plan add-ons or download invoices.",
            "Unable to update billing preferences online; self-service portal page fails to load.",
        ],
        True,
    ),
    "Extra data charges": (
        "billing",
        [
            "Unexpected $28 extra data overage fee appeared on this month's statement without alert.",
            "Disputing sudden jump in monthly bill due to unnotified data usage charges.",
        ],
        False,
    ),
    "Long distance charges": (
        "billing",
        [
            "Unexpected international/long-distance charges added to latest invoice; requesting bill review.",
            "Customer questioned itemized long-distance fees and requested a 7-day grace period.",
        ],
        False,
    ),
    "Price too high": (
        "pricing",
        [
            "Monthly bill feels too high after promotional rate expired; considering switching providers.",
            "Customer called asking for loyalty discount or lower-cost internet + phone bundle.",
        ],
        False,
    ),
    "Competitor made better offer": (
        "pricing",
        [
            "Received competitor flyer offering $20/mo lower rate for similar internet speed.",
            "Requesting retention match against competitor promotional bundle before cancelling.",
        ],
        False,
    ),
    "Competitor offered higher download speeds": (
        "pricing",
        [
            "Evaluating competitor gigabit fiber promo with faster symmetrical upload/download speeds.",
            "Customer asking about speed upgrade options to match local competitor fiber tier.",
        ],
        False,
    ),
    "Competitor offered more data": (
        "pricing",
        [
            "Competitor plan includes higher data cap at the same monthly price.",
            "Inquiring about unlimited data tier to avoid switching to rival carrier.",
        ],
        False,
    ),
    "Competitor had better devices": (
        "service",
        [
            "Asked about Wi-Fi 6 router upgrade options; current gateway feels outdated vs competitor.",
            "Customer unhappy with older modem hardware compared to competitor equipment.",
        ],
        False,
    ),
    "Attitude of support person": (
        "service",
        [
            "Escalated complaint regarding unhelpful tone on previous billing support call.",
            "Customer reported frustration with unresolved callback promise from prior agent.",
        ],
        False,
    ),
    "Attitude of service provider": (
        "service",
        [
            "General dissatisfaction with communication around recent service fee adjustments.",
            "Customer felt policy exceptions were handled inconsistently across two calls.",
        ],
        False,
    ),
    "Poor expertise of phone support": (
        "technical",
        [
            "Phone troubleshooting did not resolve recurring DNS/router drops; requesting Tier-2 engineer.",
            "Two phone support calls failed to diagnose intermittent broadband line noise.",
        ],
        True,
    ),
    "Poor expertise of online support": (
        "technical",
        [
            "Live chat agent only suggested basic modem reset for persistent high-latency issue.",
            "Online ticket remained unresolved after scripted troubleshooting steps failed.",
        ],
        True,
    ),
    "Product dissatisfaction": (
        "service",
        [
            "Streaming TV & backup add-ons are rarely used and feel overpriced for the value.",
            "Customer dissatisfied with bundled add-on quality and asked about trimming plan.",
        ],
        False,
    ),
    "Service dissatisfaction": (
        "service",
        [
            "Reported inconsistent Wi-Fi coverage across home and slow technician scheduling.",
            "General service quality complaint requesting proactive account health check.",
        ],
        False,
    ),
    "Limited range of services": (
        "pricing",
        [
            "Looking for a more flexible bundle without paying for unused voice lines.",
            "Asked whether custom internet-only pricing is available for long-term subscribers.",
        ],
        False,
    ),
}

ROUTINE_RESOLVED_TICKETS: list[tuple[str, str]] = [
    ("billing", "Requested PDF copy of annual statement; sent and confirmed resolved."),
    ("billing", "Switched payment method to automatic bank transfer; autopay verified."),
    ("service", "Routine Wi-Fi password reset and router firmware check completed."),
    ("pricing", "Inquired about streaming bundle availability; customer satisfied with current plan."),
]


def load_and_clean_telco(xlsx_path: Path = RAW_XLSX_PATH) -> pd.DataFrame:
    """Load Telco_customer_churn.xlsx, impute blank Total Charges, and engineer leak-free features."""
    raw = pd.read_excel(xlsx_path, sheet_name="Telco_Churn")

    # Impute the 11 blank Total Charges rows (all verified Tenure Months == 0) with 0.0
    raw["Total Charges"] = pd.to_numeric(raw["Total Charges"], errors="coerce").fillna(0.0)
    raw["Monthly Charges"] = pd.to_numeric(raw["Monthly Charges"], errors="coerce")
    raw["Tenure Months"] = pd.to_numeric(raw["Tenure Months"], errors="coerce").astype(int)
    raw["Churn Value"] = pd.to_numeric(raw["Churn Value"], errors="coerce").astype(int)

    # Deterministic zero-leakage engineered features (computed strictly from X columns)
    addon_active = (raw[ADDON_COLS] == "Yes").sum(axis=1).astype(int)
    avg_hist_charge = raw["Total Charges"] / raw["Tenure Months"].clip(lower=1)
    spend_ratio = (raw["Monthly Charges"] / (avg_hist_charge + 1e-5)).where(
        (raw["Tenure Months"] > 0) & (raw["Total Charges"] > 0), 1.0
    )

    cleaned = pd.DataFrame(
        {
            "customer_id": raw["CustomerID"].astype(str).str.strip(),
            "gender": raw["Gender"].astype(str),
            "senior_citizen": raw["Senior Citizen"].astype(str),
            "partner": raw["Partner"].astype(str),
            "dependents": raw["Dependents"].astype(str),
            "tenure_months": raw["Tenure Months"],
            "contract": raw["Contract"].astype(str),
            "paperless_billing": raw["Paperless Billing"].astype(str),
            "payment_method": raw["Payment Method"].astype(str),
            "phone_service": raw["Phone Service"].astype(str),
            "multiple_lines": raw["Multiple Lines"].astype(str),
            "internet_service": raw["Internet Service"].astype(str),
            "online_security": raw["Online Security"].astype(str),
            "online_backup": raw["Online Backup"].astype(str),
            "device_protection": raw["Device Protection"].astype(str),
            "tech_support": raw["Tech Support"].astype(str),
            "streaming_tv": raw["Streaming TV"].astype(str),
            "streaming_movies": raw["Streaming Movies"].astype(str),
            "monthly_charges": raw["Monthly Charges"].round(2),
            "total_charges": raw["Total Charges"].round(2),
            "active_addon_count": addon_active,
            "charge_per_service": (raw["Monthly Charges"] / (1 + addon_active)).round(4),
            "avg_monthly_spend_ratio": spend_ratio.round(4),
            "is_month_to_month": (raw["Contract"] == "Month-to-month").astype(int),
            "has_tech_protection": (
                (raw["Tech Support"] == "Yes") | (raw["Online Security"] == "Yes")
            ).astype(int),
            "autopay_enabled": (
                raw["Payment Method"].str.contains("automatic", case=False, na=False)
            ).astype(int),
            # Targets & Post-Churn Reference (never fed as ML inputs)
            "churned": raw["Churn Value"],
            "projected_12m_ltv": (raw["Monthly Charges"] * 12.0).round(2),
            "realized_12m_ltv": (
                raw["Monthly Charges"]
                * raw["Churn Value"].map({0: 12.0, 1: 3.0})
            ).round(2),
            "churn_reason": raw["Churn Reason"].where(raw["Churn Reason"].notna(), None),
        }
    )

    return cleaned


def generate_support_tickets(df: pd.DataFrame, seed: int = 42) -> list[dict]:
    """Generate realistic runtime support tickets (~35% of customers) strictly for agent context."""
    rng = random.Random(seed)
    now = datetime.now(timezone.utc)
    tickets: list[dict] = []

    for row in df.itertuples(index=False):
        if row.churned == 1:
            # ~65% of churned customers have logged tickets mapped to their Churn Reason
            if rng.random() > 0.65:
                continue
            reason = row.churn_reason or "Price too high"
            if reason in ("Moved", "Deceased", "Don't know"):
                cat, templates, is_tech = (
                    "service",
                    ["Customer contacted support regarding account cancellation options."],
                    False,
                )
            else:
                cat, templates, is_tech = CHURN_REASON_TICKET_MAP.get(
                    reason,
                    (
                        "pricing",
                        ["Customer requested a plan pricing review before renewal."],
                        False,
                    ),
                )
            hours_open = rng.randint(52, 168) if is_tech else rng.randint(12, 96)
            status = "open" if rng.random() < 0.85 else "in_progress"
            tickets.append(
                {
                    "customer_id": row.customer_id,
                    "created_at": now - timedelta(hours=hours_open),
                    "hours_open": hours_open,
                    "status": status,
                    "category": cat,
                    "description": rng.choice(templates),
                }
            )
        else:
            # ~24% of retained customers have routine resolved inquiries (overall ~35% coverage)
            if rng.random() > 0.24:
                continue
            cat, desc = rng.choice(ROUTINE_RESOLVED_TICKETS)
            hours_open = rng.randint(2, 24)
            tickets.append(
                {
                    "customer_id": row.customer_id,
                    "created_at": now - timedelta(days=rng.randint(5, 45)),
                    "hours_open": hours_open,
                    "status": "resolved",
                    "category": cat,
                    "description": desc,
                }
            )

    return tickets


def seed_database(df: pd.DataFrame, tickets: list[dict]) -> None:
    """Create tables and idempotently seed customers and support_tickets."""
    init_db()
    with SessionLocal() as session:
        session.query(SupportTicket).delete()
        session.query(Customer).delete()
        session.commit()

        customer_records = df.to_dict(orient="records")
        session.bulk_insert_mappings(Customer, customer_records)
        session.bulk_insert_mappings(SupportTicket, tickets)
        session.commit()


def main() -> None:
    df = load_and_clean_telco()
    CLEAN_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CLEAN_PARQUET_PATH, index=False)

    tickets = generate_support_tickets(df)
    seed_database(df, tickets)

    ticketed_customers = len({t["customer_id"] for t in tickets})
    print(f"Cleaned rows exported to {CLEAN_PARQUET_PATH}: {len(df)}")
    print(f"Churned count: {int(df['churned'].sum())} / {len(df)}")
    print(f"Seeded customers: {len(df)}, support_tickets: {len(tickets)} ({ticketed_customers / len(df):.1%} of customers)")


if __name__ == "__main__":
    main()
