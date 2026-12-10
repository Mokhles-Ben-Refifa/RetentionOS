"""Real-world retention action dispatcher (DB billing adjustments, tickets, email, webhooks)."""

from __future__ import annotations

from email.message import EmailMessage
import os
import smtplib
from typing import Any

import httpx
from sqlalchemy.orm import Session

from agents.offer_text import normalize_email_text
from database import AccountAdjustment, Customer, ExecutionReceipt, SupportTicket


def _record_receipt(
    db: Session,
    action_id: int,
    customer_id: str,
    channel: str,
    status: str,
    details: str,
    external_ref: str | None = None,
) -> dict[str, Any]:
    receipt = ExecutionReceipt(
        action_id=action_id,
        customer_id=customer_id,
        channel=channel,
        status=status,
        details=details,
        external_ref=external_ref,
    )
    db.add(receipt)
    db.commit()
    db.refresh(receipt)
    return {
        "receipt_id": receipt.receipt_id,
        "channel": receipt.channel,
        "status": receipt.status,
        "details": receipt.details,
        "external_ref": receipt.external_ref,
        "created_at": receipt.created_at.isoformat(),
    }


def _apply_billing_adjustment(
    db: Session,
    action_id: int,
    customer_id: str,
    state: dict[str, Any],
) -> dict[str, Any]:
    """Persist promotional discount or free-month credit in account_adjustments."""
    customer = db.query(Customer).filter(Customer.customer_id == customer_id).first()
    if customer is None:
        return _record_receipt(
            db, action_id, customer_id, "billing_db", "failed", "Customer record not found."
        )

    discount_pct = float(state.get("discount_pct", 0.0))
    promo_months = int(state.get("promo_months", 0))
    proposed_action = str(state.get("proposed_action", ""))
    base_charge = float(customer.monthly_charges)

    # Supersede previous active adjustments for clean current billing state
    db.query(AccountAdjustment).filter(
        AccountAdjustment.customer_id == customer_id,
        AccountAdjustment.status == "active",
    ).update({"status": "superseded"})

    if discount_pct == 1.0 and promo_months == 1:
        credit = round(base_charge, 2)
        monthly_savings = 0.0
        effective_charge = base_charge
        detail_msg = (
            f"Issued 1-month free credit (${credit:.2f}) to account {customer_id}."
        )
    elif discount_pct > 0.0 and promo_months > 0:
        credit = 0.0
        monthly_savings = round(base_charge * discount_pct, 2)
        effective_charge = round(base_charge - monthly_savings, 2)
        detail_msg = (
            f"Applied {discount_pct:.0%} discount for {promo_months}m "
            f"(-${monthly_savings:.2f}/mo; effective bill ${effective_charge:.2f}/mo)."
        )
    else:
        credit = 0.0
        monthly_savings = 0.0
        effective_charge = base_charge
        detail_msg = f"Recorded non-monetary intervention ({proposed_action})."

    adj = AccountAdjustment(
        customer_id=customer_id,
        action_id=action_id,
        discount_pct=discount_pct,
        promo_months=promo_months,
        monthly_savings=monthly_savings,
        effective_monthly_charges=effective_charge,
        credit_amount=credit,
        note=proposed_action[:250],
        status="active",
    )
    db.add(adj)
    db.commit()
    return _record_receipt(
        db,
        action_id,
        customer_id,
        "billing_db",
        "executed",
        detail_msg,
        external_ref=f"adj-{adj.adjustment_id}",
    )


def _update_support_tickets(
    db: Session,
    action_id: int,
    customer_id: str,
    escalate_engineering: bool,
) -> dict[str, Any]:
    """Update open support_tickets statuses based on escalation or retention resolution."""
    open_tickets = (
        db.query(SupportTicket)
        .filter(
            SupportTicket.customer_id == customer_id,
            SupportTicket.status.in_(["open", "in_progress"]),
        )
        .all()
    )
    if not open_tickets:
        return _record_receipt(
            db,
            action_id,
            customer_id,
            "ticket_update",
            "skipped",
            "No open support tickets to update.",
        )

    new_status = "in_progress" if escalate_engineering else "resolved"
    for t in open_tickets:
        t.status = new_status
    db.commit()

    return _record_receipt(
        db,
        action_id,
        customer_id,
        "ticket_update",
        "executed",
        f"Updated {len(open_tickets)} ticket(s) to '{new_status}'.",
        external_ref=",".join(str(t.ticket_id) for t in open_tickets),
    )


def _split_subject_and_body(
    raw_body: str, customer_id: str, fallback_subject: str
) -> tuple[str, str]:
    """Promote any leading 'Subject:' line from the LLM draft into the real email subject."""
    lines = raw_body.lstrip().splitlines()
    if lines and lines[0].lower().startswith("subject:"):
        extracted = lines[0].split(":", 1)[1].strip()
        remaining = "\n".join(lines[1:]).lstrip()
        subject = f"[{customer_id}] {extracted}" if extracted else fallback_subject
        return subject, remaining
    return fallback_subject, raw_body.strip()


def _live_side_effects_allowed() -> bool:
    """Public demo deployments (DEMO_MODE) never send real emails or webhooks."""
    return os.getenv("DEMO_MODE", "").strip().lower() not in ("1", "true", "yes", "on")


def _send_email_action(
    db: Session,
    action_id: int,
    customer_id: str,
    email_body: str,
    proposed_action: str,
) -> dict[str, Any]:
    """Send customer email via Resend or SMTP (SSL 465 / STARTTLS 587) if configured."""
    recipient = (
        os.getenv("TEST_RECIPIENT_EMAIL", "").strip()
        or os.getenv("REPLY_TO", "").strip()
        or os.getenv("SMTP_USER", "").strip()
    )
    fallback_subject = f"RetentionOS Update for Account {customer_id}: {proposed_action}"
    subject, clean_body = _split_subject_and_body(
        email_body, customer_id, fallback_subject
    )

    if not _live_side_effects_allowed():
        return _record_receipt(
            db, action_id, customer_id, "email", "dry_run",
            "Public demo: email logged, not sent (real delivery is disabled in DEMO_MODE).",
        )

    resend_key = os.getenv("RESEND_API_KEY", "").strip()
    if resend_key and recipient:
        sender = os.getenv("RESEND_FROM", "onboarding@resend.dev").strip()
        try:
            resp = httpx.post(
                "https://api.resend.com/emails",
                headers={"Authorization": f"Bearer {resend_key}"},
                json={
                    "from": sender,
                    "to": [recipient],
                    "subject": subject,
                    "text": clean_body,
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            msg_id = resp.json().get("id", "resend-ok")
            return _record_receipt(
                db,
                action_id,
                customer_id,
                "email",
                "sent",
                f"Email delivered via Resend to {recipient}.",
                external_ref=msg_id,
            )
        except Exception as exc:
            return _record_receipt(
                db, action_id, customer_id, "email", "failed", f"Resend error: {exc}"
            )

    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = (
        os.getenv("SMTP_PASSWORD", "").strip()
        or os.getenv("SMTP_APP_PASSWORD", "").strip()
    )
    if smtp_host and smtp_user and smtp_pass and recipient:
        smtp_port = int(os.getenv("SMTP_PORT", "587"))
        from_email = (
            os.getenv("SMTP_FROM", "").strip()
            or os.getenv("FROM_EMAIL", "").strip()
            or smtp_user
        )
        sender_name = os.getenv("SENDER_NAME", "").strip()
        reply_to = os.getenv("REPLY_TO", "").strip()

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = f"{sender_name} <{from_email}>" if sender_name else from_email
        msg["To"] = recipient
        if reply_to:
            msg["Reply-To"] = reply_to
        msg.set_content(clean_body)
        try:
            if smtp_port == 465:
                with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=15) as server:
                    server.login(smtp_user, smtp_pass)
                    server.send_message(msg)
            else:
                with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
                    server.starttls()
                    server.login(smtp_user, smtp_pass)
                    server.send_message(msg)
            return _record_receipt(
                db,
                action_id,
                customer_id,
                "email",
                "sent",
                f"Email delivered via SMTP ({smtp_host}:{smtp_port}) to {recipient}.",
                external_ref=f"smtp:{recipient}",
            )
        except Exception as exc:
            return _record_receipt(
                db, action_id, customer_id, "email", "failed", f"SMTP error: {exc}"
            )

    return _record_receipt(
        db,
        action_id,
        customer_id,
        "email",
        "dry_run",
        "Email logged (configure SMTP_HOST/SMTP_USER/SMTP_APP_PASSWORD or RESEND_API_KEY + TEST_RECIPIENT_EMAIL in .env to send live).",
    )


def _send_escalation_webhook(
    db: Session,
    action_id: int,
    customer_id: str,
    state: dict[str, Any],
) -> dict[str, Any]:
    """Post Tier-2 escalation alert to Slack/Discord/generic webhook when configured."""
    if not state.get("escalate_engineering"):
        return _record_receipt(
            db,
            action_id,
            customer_id,
            "escalation_webhook",
            "skipped",
            "Tier-2 engineering escalation not required.",
        )

    webhook_url = os.getenv("ESCALATION_WEBHOOK_URL", "").strip()
    note = str(state.get("escalation_note") or state.get("proposed_action") or "Tier-2 review required")
    text = (
        f"[Tier-2 Escalation] Customer {customer_id} | "
        f"Action: {state.get('proposed_action')} | Note: {note}"
    )

    if not webhook_url or not _live_side_effects_allowed():
        return _record_receipt(
            db,
            action_id,
            customer_id,
            "escalation_webhook",
            "dry_run",
            f"Tier-2 escalation logged ({note[:100]}). Set ESCALATION_WEBHOOK_URL in .env for live Slack/Discord alerts.",
        )

    payload = (
        {"content": text}
        if "discord.com/api/webhooks" in webhook_url.lower()
        else {"text": text}
    )
    try:
        resp = httpx.post(webhook_url, json=payload, timeout=10.0)
        resp.raise_for_status()
        return _record_receipt(
            db,
            action_id,
            customer_id,
            "escalation_webhook",
            "sent",
            f"Escalation webhook delivered (HTTP {resp.status_code}).",
            external_ref=f"http-{resp.status_code}",
        )
    except Exception as exc:
        return _record_receipt(
            db,
            action_id,
            customer_id,
            "escalation_webhook",
            "failed",
            f"Webhook delivery failed: {exc}",
        )


# Only these statuses may trigger billing changes, emails or escalations.
EXECUTABLE_STATUSES = frozenset({"approved", "auto_approved"})


def execute_retention_action(
    db: Session,
    action_id: int,
    customer_id: str,
    state: dict[str, Any],
) -> list[dict[str, Any]]:
    """Execute real side effects for approved/auto-approved retention decisions."""
    approval_status = str(state.get("approval_status", ""))
    if approval_status not in EXECUTABLE_STATUSES:
        detail = (
            "Offer rejected by manager; no account changes or messages executed."
            if approval_status == "rejected"
            else f"Not executed: approval_status '{approval_status or 'missing'}' is not approved."
        )
        return [_record_receipt(db, action_id, customer_id, "billing_db", "skipped", detail)]

    email_body = normalize_email_text(str(state.get("final_email") or state.get("email_draft") or ""))
    proposed_action = str(state.get("proposed_action") or "Retention Offer")
    escalate = bool(state.get("escalate_engineering", False))

    return [
        _apply_billing_adjustment(db, action_id, customer_id, state),
        _update_support_tickets(db, action_id, customer_id, escalate),
        _send_email_action(db, action_id, customer_id, email_body, proposed_action),
        _send_escalation_webhook(db, action_id, customer_id, state),
    ]
