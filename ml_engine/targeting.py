"""Expected-value retention targeting and budget allocation.

Ranking customers by ``churn_prob * LTV`` spends budget on two groups that cannot be helped:
"lost causes" (leave whatever we offer) and "sure things" (would have stayed anyway).
The quantity that matters is the *incremental* effect of the offer (uplift):

    tau(x)     = P(churn | no offer) - P(churn | offer)
    net_value  = tau * LTV  -  offer_cost * P(stay | offer)

The discount is only paid by customers who stay, hence the second term. Budget allocation
is a knapsack problem; we solve it greedily by net value per dollar of offer liability,
which is near-optimal when individual offers are small relative to the budget.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Standard retention offer used for planning: 20% off for 3 months (Mid-tier playbook cap).
STANDARD_DISCOUNT_PCT = 0.20
STANDARD_PROMO_MONTHS = 3


def offer_cost(monthly_charges: np.ndarray | pd.Series) -> np.ndarray:
    """Nominal discount liability of the standard offer (paid only if the customer stays)."""
    return np.asarray(monthly_charges, dtype=float) * STANDARD_DISCOUNT_PCT * STANDARD_PROMO_MONTHS


def expected_net_value(
    tau: np.ndarray, churn_prob: np.ndarray, ltv: np.ndarray, cost: np.ndarray
) -> np.ndarray:
    """Expected incremental revenue of making the offer, net of the discount paid."""
    p_stay_treated = 1.0 - np.clip(churn_prob - tau, 0.0, 1.0)
    return tau * ltv - cost * p_stay_treated


@dataclass
class Allocation:
    selected: np.ndarray  # boolean mask
    spend: float          # nominal offer liability committed
    n_selected: int


def allocate_greedy(score: np.ndarray, cost: np.ndarray, budget: float, require_positive: bool = False) -> Allocation:
    """Pick customers in descending ``score`` order until the nominal budget is used up."""
    order = np.argsort(-score, kind="stable")
    selected = np.zeros(len(score), dtype=bool)
    spend = 0.0
    for i in order:
        if require_positive and score[i] <= 0:
            break
        if spend + cost[i] > budget:
            continue  # skip, a cheaper customer further down may still fit
        selected[i] = True
        spend += cost[i]
    return Allocation(selected=selected, spend=round(spend, 2), n_selected=int(selected.sum()))


def plan_budget(
    scored: pd.DataFrame,
    tau_hat: np.ndarray,
    budget: float,
) -> pd.DataFrame:
    """Rank customers by estimated net value per offer dollar and allocate the budget.

    ``scored`` needs churn_probability, predicted_ltv and monthly_charges columns.
    """
    p = scored["churn_probability"].to_numpy(dtype=float)
    ltv = scored["predicted_ltv"].to_numpy(dtype=float)
    cost = offer_cost(scored["monthly_charges"])
    ev = expected_net_value(tau_hat, p, ltv, cost)
    alloc = allocate_greedy(ev / np.maximum(cost, 1e-6), cost, budget, require_positive=True)

    out = scored.copy()
    out["estimated_uplift"] = np.round(tau_hat, 4)
    out["offer_cost"] = np.round(cost, 2)
    out["expected_net_value"] = np.round(ev, 2)
    out["selected"] = alloc.selected
    return out
