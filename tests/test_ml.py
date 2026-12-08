"""ML layer: survival LTV, drift (PSI), targeting economics, uplift evaluation."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ml_engine.drift import build_reference, compute_drift, simulate_price_shock
from ml_engine.explainer import explain_customer
from ml_engine.targeting import allocate_greedy, expected_net_value, offer_cost
from ml_engine.uplift import qini_coefficient
from tests.conftest import PROFILE

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "ml_engine" / "artifacts"


@pytest.fixture(scope="module")
def data():
    return pd.read_parquet(ROOT / "data" / "telco_cleaned.parquet")


def test_survival_expected_months_bounded(data):
    surv = joblib.load(ARTIFACTS / "survival_ltv.joblib")
    sample = data.sample(500, random_state=0)
    months = surv.expected_active_months(sample)
    assert np.all(months > 0) and np.all(months <= 12.0 + 1e-9)
    ltv = surv.expected_12m_ltv(sample)
    np.testing.assert_allclose(ltv, np.round(sample["monthly_charges"].values * months, 2), atol=0.01)


def test_survival_ranks_risky_contracts_lower(data):
    surv = joblib.load(ARTIFACTS / "survival_ltv.joblib")
    base = data[data["contract"] == "Two year"].head(200).copy()
    risky = base.assign(contract="Month-to-month", is_month_to_month=1)
    assert surv.expected_active_months(risky).mean() < surv.expected_active_months(base).mean()


def test_headline_metrics_meet_floor():
    metrics = json.loads((ARTIFACTS / "feature_schema.json").read_text())["metrics"]
    assert metrics["churn_roc_auc"] >= 0.84
    assert metrics["ltv_c_index"] >= 0.80


def test_explain_customer_contract():
    out = explain_customer(PROFILE, top_k=4)
    assert 0.0 <= out["churn_probability"] <= 1.0
    assert out["predicted_ltv"] > 0
    assert 0 < out["expected_active_months_12m"] <= 12
    assert len(out["top_drivers"]) == 4
    impacts = [abs(d["shap_impact"]) for d in out["top_drivers"]]
    assert impacts == sorted(impacts, reverse=True)


def test_psi_zero_on_identical_and_high_on_shock(data):
    ref = build_reference(data)
    same = compute_drift(ref, data)
    assert same["max_psi"] < 0.01 and same["overall_status"] == "stable"
    shocked = compute_drift(ref, simulate_price_shock(data))
    assert shocked["overall_status"] == "significant"
    assert shocked["features"][0]["psi"] > 0.25


def test_unseen_category_counts_as_drift(data):
    ref = build_reference(data)
    novel = data.assign(payment_method="Crypto wallet")
    row = next(f for f in compute_drift(ref, novel)["features"] if f["feature"] == "payment_method")
    assert row["status"] == "significant"


def test_expected_net_value_formula():
    # 30pp uplift on $1000 LTV, $60 discount paid by the ~60% who stay when treated
    ev = expected_net_value(np.array([0.3]), np.array([0.7]), np.array([1000.0]), np.array([60.0]))
    assert ev[0] == pytest.approx(0.3 * 1000 - 60 * 0.6)


def test_offer_cost_is_20pct_for_3_months():
    assert offer_cost(np.array([100.0]))[0] == pytest.approx(60.0)


def test_greedy_allocation_respects_budget_and_skips_negative():
    score = np.array([5.0, 4.0, -1.0, 3.0])
    cost = np.array([50.0, 80.0, 10.0, 40.0])
    alloc = allocate_greedy(score, cost, budget=100.0, require_positive=True)
    assert alloc.spend <= 100.0
    assert alloc.selected.tolist() == [True, False, False, True]  # 50 + 40, skips 80 and negative


def test_qini_rewards_correct_ranking():
    rng = np.random.default_rng(0)
    n = 4000
    tau = rng.uniform(0, 0.5, n)
    t = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, np.clip(0.6 - tau * t, 0, 1))
    assert qini_coefficient(tau, t, y) > qini_coefficient(-tau, t, y)
