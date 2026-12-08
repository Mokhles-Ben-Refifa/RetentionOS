# Telecom Technical Escalation Policy

## 1. Qualifying Technical & Service Faults
Escalate to **Tier-2 Network & Field Engineering** whenever customer telemetry or `support_tickets` indicates:
- Unresolved fiber/DSL speed drops, packet loss, or intermittent connectivity outages (`Network reliability`, `Lack of affordable download/upload speed`).
- Faulty router/modem hardware or unacknowledged ONT line diagnostics.
- Portal or self-service account management outages (`Lack of self-service on Website`).
- Any open/in-progress `technical` ticket that has remained unresolved for **`> 48 hours`**.

## 2. Mandatory Actions
1. Set `escalate_engineering = True` and draft a concise `escalation_note` summarizing the customer's `internet_service` tier (`Fiber optic` / `DSL`), ticket age in hours, and reported symptoms.
2. **Do NOT issue a generic promotional discount code** to mask an unresolved technical outage.
3. For High-LTV customers (`predicted_ltv >= $750`) experiencing prolonged downtime (`> 48 hours`), you may pair the Tier-2 escalation with a service-recovery goodwill gesture within their LTV tier rules; for Low/Mid-LTV customers, prioritize engineering SLA resolution and proactive status updates (`discount_pct = 0.0`, `promo_months = 0`).
4. All workflows with `escalate_engineering = True` automatically require **human manager approval** before execution.
