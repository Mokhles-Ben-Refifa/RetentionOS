"""Semi-synthetic uplift benchmark: does expected-value targeting beat churn-score ranking?

Telco has no record of who received a retention offer, so the treatment effect cannot be
learned from it directly. Standard practice is a *semi-synthetic* benchmark: keep the real
customers and their real churn risk, and simulate the offer's effect with a known
ground-truth function. Then:

1. Simulate a randomized campaign on the TRAINING customers (50% get the offer) and draw
   outcomes from the ground truth. Baseline risk = out-of-fold churn probability.
2. Fit a T-learner (one LightGBM per arm) on that simulated campaign -> tau_hat(x).
3. On the held-out TEST customers, allocate a budget with several targeting policies and
   score each with the ground-truth effect (never seen by the models).

Ground-truth assumptions (documented, deliberately simple and plausible):
  * price-sensitive customers (month-to-month, electronic check, expensive per service)
    respond more to a discount;
  * fiber customers without tech support churn over service quality: a discount helps less;
  * two-year contract customers are "sleeping dogs": contacting them slightly *raises* churn.
The effect scales with baseline risk: a customer who would not churn cannot be saved.

Results describe the method under these assumptions; they are not a measured business
result. Artifacts: uplift_model.joblib, uplift_simulation.json.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_engine.explainer import predict_batch
from ml_engine.targeting import allocate_greedy, expected_net_value, offer_cost
from ml_engine.train_models import RANDOM_STATE
from ml_engine.uplift import LEARNERS, qini_coefficient

ARTIFACTS_DIR = ROOT_DIR / "ml_engine" / "artifacts"
PARQUET_PATH = ROOT_DIR / "data" / "telco_cleaned.parquet"
BUDGET_FRACTIONS = (0.10, 0.25, 0.50)


def true_effect_share(df: pd.DataFrame, median_cps: float) -> np.ndarray:
    """Ground-truth share of a customer's churn risk the offer removes (negative = backfires).

    ``median_cps`` is the TRAINING median of charge_per_service, so the truth is fixed.
    """
    eff = np.full(len(df), 0.30)
    eff += np.where(df["contract"].eq("Month-to-month"), 0.20, 0.0)
    eff += np.where(df["payment_method"].eq("Electronic check"), 0.10, 0.0)
    eff += np.where(df["charge_per_service"].astype(float) > median_cps, 0.10, 0.0)
    eff -= np.where(df["internet_service"].eq("Fiber optic") & df["tech_support"].eq("No"), 0.25, 0.0)
    eff -= np.where(df["contract"].eq("Two year"), 0.40, 0.0)
    return np.clip(eff, -0.15, 0.70)


def true_uplift(df: pd.DataFrame, p0: np.ndarray, median_cps: float) -> np.ndarray:
    return p0 * true_effect_share(df, median_cps)


def run_simulation(seed: int = RANDOM_STATE) -> dict:
    warnings.filterwarnings("ignore", category=UserWarning)
    rng = np.random.default_rng(seed)
    df = pd.read_parquet(PARQUET_PATH)
    schema = json.loads((ARTIFACTS_DIR / "feature_schema.json").read_text(encoding="utf-8"))
    categories = schema["categorical_categories"]
    test_ids = set(json.loads((ARTIFACTS_DIR / "test_customer_ids.json").read_text(encoding="utf-8")))
    oof = json.loads((ARTIFACTS_DIR / "train_oof_churn.json").read_text(encoding="utf-8"))

    train_df = df[~df["customer_id"].isin(test_ids)].reset_index(drop=True)
    test_df = df[df["customer_id"].isin(test_ids)].reset_index(drop=True)

    median_cps = float(train_df["charge_per_service"].median())

    # 1. Simulated randomized campaign on training customers (baseline risk = OOF prob)
    p0_train = train_df["customer_id"].map(oof).to_numpy(dtype=float)
    tau_train = true_uplift(train_df, p0_train, median_cps)
    treatment = rng.binomial(1, 0.5, len(train_df))
    p_obs = np.clip(p0_train - tau_train * treatment, 0.0, 1.0)
    outcome = rng.binomial(1, p_obs)

    # 2. Pick the uplift estimator on a validation split of the TRAINING campaign, by Qini
    #    coefficient on observed outcomes. The test set is scored once, after selection.
    fit_idx, val_idx = train_test_split(
        np.arange(len(train_df)), test_size=0.25, random_state=seed, stratify=treatment
    )
    selection = {}
    for cls in LEARNERS:
        est = cls().fit(train_df.iloc[fit_idx], treatment[fit_idx], outcome[fit_idx], categories)
        selection[cls.name] = round(
            qini_coefficient(est.predict_uplift(train_df.iloc[val_idx]), treatment[val_idx], outcome[val_idx]), 5
        )
    best_name = max(selection, key=selection.get)
    best_cls = {c.name: c for c in LEARNERS}[best_name]
    learner = best_cls().fit(train_df, treatment, outcome, categories)

    # 3. Evaluate targeting policies on held-out customers against the ground truth
    scored = predict_batch(test_df)
    p0 = scored["churn_probability"].to_numpy(dtype=float)
    ltv = scored["predicted_ltv"].to_numpy(dtype=float)
    cost = offer_cost(scored["monthly_charges"])
    tau = true_uplift(test_df, p0, median_cps)
    tau_hat = learner.predict_uplift(test_df)
    true_net = expected_net_value(tau, p0, ltv, cost)
    est_net = expected_net_value(tau_hat, p0, ltv, cost)

    policies = {
        "random": (rng.random(len(p0)), False),
        "churn_probability": (p0, False),
        "churn_prob_x_ltv (previous)": (p0 * ltv, False),
        "expected_value_uplift (new)": (est_net / np.maximum(cost, 1e-6), True),
        "oracle (true uplift)": (true_net / np.maximum(cost, 1e-6), True),
    }

    total_cost = float(cost.sum())
    results = []
    for frac in BUDGET_FRACTIONS:
        budget = round(total_cost * frac, 2)
        row = {"budget_fraction": frac, "budget": budget, "policies": {}}
        for name, (score, positive_only) in policies.items():
            alloc = allocate_greedy(score, cost, budget, require_positive=positive_only)
            sel = alloc.selected
            row["policies"][name] = {
                "customers_targeted": alloc.n_selected,
                "offer_liability": alloc.spend,
                "true_net_value": round(float(true_net[sel].sum()), 2),
                "customers_saved": round(float(tau[sel].sum()), 1),
                "share_sleeping_dogs": round(float((tau[sel] < 0).mean()) if sel.any() else 0.0, 3),
            }
        prev = row["policies"]["churn_prob_x_ltv (previous)"]["true_net_value"]
        new = row["policies"]["expected_value_uplift (new)"]["true_net_value"]
        row["ev_vs_previous_lift_pct"] = round(100.0 * (new - prev) / abs(prev), 1) if prev else None
        results.append(row)

    summary = {
        "description": "Semi-synthetic uplift benchmark (simulated offer effect, real customers and risk).",
        "train_customers": int(len(train_df)),
        "test_customers": int(len(test_df)),
        "offer": "20% off for 3 months (discount paid only by customers who stay)",
        "uplift_model": best_name,
        "estimator_selection_qini_validation": selection,
        "uplift_spearman_vs_truth": round(float(spearmanr(tau_hat, tau).statistic), 4),
        "share_test_customers_true_uplift_negative": round(float((tau < 0).mean()), 4),
        "budgets": results,
    }

    joblib.dump(learner, ARTIFACTS_DIR / "uplift_model.joblib")
    (ARTIFACTS_DIR / "uplift_simulation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    summary = run_simulation()
    print(f"Estimator selection (validation Qini): {summary['estimator_selection_qini_validation']}")
    print(f"Chosen: {summary['uplift_model']} | Spearman vs truth on test: {summary['uplift_spearman_vs_truth']}")
    for row in summary["budgets"]:
        print(f"\nBudget {row['budget_fraction']:.0%} of full-campaign cost (${row['budget']:,.0f}):")
        for name, r in row["policies"].items():
            print(
                f"  {name:30s} net ${r['true_net_value']:>10,.0f}  targeted {r['customers_targeted']:>4}"
                f"  saved {r['customers_saved']:>6}  sleeping-dogs {r['share_sleeping_dogs']:.1%}"
            )
        print(f"  -> EV policy vs previous ranking: {row['ev_vs_previous_lift_pct']}%")


if __name__ == "__main__":
    main()
