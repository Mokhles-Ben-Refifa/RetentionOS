"""Shared feature definitions and deterministic dataframe preparation for ML & SHAP."""

from __future__ import annotations

import pandas as pd

NUMERIC_COLS: list[str] = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "active_addon_count",
    "charge_per_service",
    "avg_monthly_spend_ratio",
    "is_month_to_month",
    "has_tech_protection",
    "autopay_enabled",
]

CATEGORICAL_COLS: list[str] = [
    "gender",
    "senior_citizen",
    "partner",
    "dependents",
    "contract",
    "paperless_billing",
    "payment_method",
    "phone_service",
    "multiple_lines",
    "internet_service",
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
]

FEATURE_COLS: list[str] = NUMERIC_COLS + CATEGORICAL_COLS


def extract_categorical_categories(df: pd.DataFrame) -> dict[str, list[str]]:
    """Capture sorted unique category values from training data for consistent inference dtypes."""
    return {
        col: sorted(df[col].astype(str).unique().tolist())
        for col in CATEGORICAL_COLS
    }


def prepare_model_inputs(
    df: pd.DataFrame, categorical_categories: dict[str, list[str]]
) -> pd.DataFrame:
    """Build strictly ordered, typed feature matrix with fixed categorical dtypes."""
    X = df[FEATURE_COLS].copy()
    for col in NUMERIC_COLS:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)
    for col in CATEGORICAL_COLS:
        cats = categorical_categories[col]
        X[col] = pd.Categorical(X[col].astype(str), categories=cats)
    return X
