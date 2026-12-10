# Telecom Billing Recovery & Payment Friction Policy

## 1. Trigger Conditions
Apply this policy when a customer exhibits billing or payment friction:
- Non-automated payment method (`Electronic check` or `Mailed check`) combined with high churn risk or billing tickets.
- Unexpected overage, long-distance, or extra data charges (`Extra data charges`, `Long distance charges`) or a spike in `avg_monthly_spend_ratio > 1.15`.
- Open or recent `billing` disputes.

## 2. Standard Recovery Actions
1. **Transparent Bill Breakdown & Charge Review:** Acknowledge the specific charge increase and verify whether extra data or add-ons triggered the spike.
2. **Autopay Migration Incentive:** Encourage switching from `Electronic check` or `Mailed check` to `Bank transfer (automatic)` or `Credit card (automatic)` to prevent missed due dates and late-fee friction.
3. **7-Day Payment Grace Period:** Offer a 7-day grace period extension while any disputed charge is reviewed, without disconnecting service.
4. **Tier-Compliant Billing Adjustment:** If a retention discount is offered to retain a price-sensitive customer (`Price too high`, `Competitor made better offer`), strictly obey the customer's LTV tier discount cap (`<= 10%` Low, `<= 20%` Mid, `<= 25%` High) and `discount_cost <= 0.25 * predicted_ltv`.
