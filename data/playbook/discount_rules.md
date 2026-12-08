# Telecom Retention Discount & Margin Policy

## 1. LTV-Tiered Concession Caps
All promotional offers are governed by the customer's **predicted 12-month realized LTV** (`predicted_ltv`) from Model B:

- **Low LTV (`predicted_ltv < $350`):**
  - Maximum **10% discount** (`discount_pct <= 0.10`) for up to **3 months** (`promo_months <= 3`), OR recommend a self-service plan downgrade / add-on removal (e.g., removing unused Streaming TV/Movies).
  - **Strictly NO bill credits or free months.**

- **Mid LTV (`$350 <= predicted_ltv < $750`):**
  - Maximum **20% discount** (`discount_pct <= 0.20`) for up to **3 months** (`promo_months <= 3`), OR offer a **free 6-month speed/security add-on upgrade** (`Tech Support` or `Online Security`, `$0` promo cost).

- **High LTV (`predicted_ltv >= $750`):**
  - Maximum **25% discount** (`discount_pct <= 0.25`) for up to **3 months** (`promo_months <= 3`), OR **1 free month credit** (`discount_pct = 1.0`, `promo_months = 1`, `discount_cost = Monthly Charges`).
  - Eligible for priority **Tier-2 technical / dedicated account manager escalation**.

## 2. Margin Protection Formula (Hard Guardrail)
Total concession cost over the promotional window is defined as:
`discount_cost = Monthly Charges * discount_pct * promo_months`

- **Hard Ceiling:** `discount_cost <= 0.25 * predicted_ltv` must ALWAYS hold.
- **Human-in-the-Loop Trigger:** Any offer with `discount_cost > $35.00` (or requiring engineering escalation) must pause for human manager approval before sending.

## 3. Prohibited Discount Scenarios
- **NEVER offer a promo discount as the sole resolution for an active technical or network bug.** Follow the Technical Escalation Policy first.
- Do not invent unapproved contract buyouts, lifetime price locks, or free hardware replacements unless explicitly authorized.
