"""Per-customer churn/LTV inference and SHAP feature attribution service.

churn_probability is the isotonic-calibrated probability; SHAP values explain the raw
LightGBM score (calibration is monotone, so driver ranking and direction are unchanged).
predicted_ltv is the survival-based expected revenue over the next 12 months.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
import sys
from typing import Any
import warnings

import joblib
import numpy as np
import pandas as pd
import shap

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_engine.features import prepare_model_inputs

ARTIFACTS_DIR = ROOT_DIR / "ml_engine" / "artifacts"


@lru_cache(maxsize=1)
def _load_artifacts() -> tuple[Any, Any, Any, dict, shap.TreeExplainer]:
    """Load churn model, calibrator, survival LTV model, schema, and TreeExplainer once."""
    churn_model = joblib.load(ARTIFACTS_DIR / "churn_model.joblib")
    calibrator = joblib.load(ARTIFACTS_DIR / "churn_calibrator.joblib")
    survival = joblib.load(ARTIFACTS_DIR / "survival_ltv.joblib")
    schema = json.loads((ARTIFACTS_DIR / "feature_schema.json").read_text(encoding="utf-8"))
    explainer = shap.TreeExplainer(churn_model)
    return churn_model, calibrator, survival, schema, explainer


def _calibrated(calibrator: Any, raw: np.ndarray) -> np.ndarray:
    """Training stores None when calibration did not improve held-out Brier score."""
    raw = np.asarray(raw, dtype=float)
    return raw if calibrator is None else np.clip(calibrator.predict(raw), 0.0, 1.0)


def _extract_positive_class_shap(raw_shap: Any) -> np.ndarray:
    """Normalize SHAP output across versions into shape (n_samples, n_features) for class=1."""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[1])
    else:
        arr = np.asarray(raw_shap)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    return arr


def explain_customer(customer_record: dict, top_k: int = 4) -> dict:
    """Compute churn probability, predicted 12m LTV, and sorted SHAP drivers for one customer."""
    churn_model, calibrator, survival, schema, explainer = _load_artifacts()
    feature_cols: list[str] = schema["feature_columns"]
    cat_categories: dict[str, list[str]] = schema["categorical_categories"]

    row_df = pd.DataFrame([customer_record])
    X = prepare_model_inputs(row_df, cat_categories)

    churn_prob = float(_calibrated(calibrator, churn_model.predict_proba(X)[:, 1])[0])
    predicted_ltv = float(survival.expected_12m_ltv(row_df)[0])
    expected_months = float(survival.expected_active_months(row_df)[0])

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*LightGBM binary classifier with TreeExplainer shap values output has changed.*",
        )
        raw_shap = explainer.shap_values(X)
    shap_row = _extract_positive_class_shap(raw_shap)[0]

    drivers = []
    for idx, feat in enumerate(feature_cols):
        val = customer_record.get(feat)
        if isinstance(val, (np.floating, float)):
            val = round(float(val), 4)
        elif isinstance(val, (np.integer, int)):
            val = int(val)
        drivers.append(
            {
                "feature": feat,
                "value": val,
                "shap_impact": round(float(shap_row[idx]), 4),
            }
        )

    drivers.sort(key=lambda d: abs(d["shap_impact"]), reverse=True)

    return {
        "customer_id": str(customer_record.get("customer_id", "")),
        "churn_probability": round(churn_prob, 4),
        "predicted_ltv": round(predicted_ltv, 2),
        "expected_active_months_12m": round(expected_months, 2),
        "max_retention_budget": round(0.25 * predicted_ltv, 2),
        "top_drivers": drivers[:top_k],
        "all_drivers": drivers,
    }


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Score calibrated churn probability and survival 12m LTV for many customers at once."""
    churn_model, calibrator, survival, schema, _ = _load_artifacts()
    X = prepare_model_inputs(df, schema["categorical_categories"])

    out = df.copy()
    out["churn_probability"] = np.round(_calibrated(calibrator, churn_model.predict_proba(X)[:, 1]), 4)
    out["predicted_ltv"] = survival.expected_12m_ltv(df)
    out["risk_value_score"] = np.round(out["churn_probability"] * out["predicted_ltv"], 2)
    return out
