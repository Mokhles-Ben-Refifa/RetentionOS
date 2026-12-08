"""Survival-based customer lifetime value (replaces the label-derived LTV regressor).

The previous LTV target was ``monthly_charges * (3 if churned else 12)``: a function of the
churn label itself, so the "LTV model" mostly re-learned churn. Here we fit a Cox
proportional-hazards model on (tenure, churned) and derive, for each customer already
active for ``t`` months, the expected number of active months over the next 12:

    E[months] = sum_{k=1..12} S(t + k | x) / S(t | x)
              = sum_{k=1..12} exp(-ph(x) * (H0(t + k) - H0(t)))

and ``expected_12m_ltv = monthly_charges * E[months]``.

The observed data ends at 72 months of tenure, so the baseline cumulative hazard is
extrapolated linearly beyond that, using its average slope over months 48-72.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

from ml_engine.features import CATEGORICAL_COLS, NUMERIC_COLS

HORIZON_MONTHS = 12
MAX_OBSERVED_TENURE = 72
GRID_MAX = MAX_OBSERVED_TENURE + HORIZON_MONTHS + 1

# tenure_months is the duration itself and total_charges ~ tenure * monthly_charges, so both
# are excluded from the hazard covariates (they would leak the duration into the model).
SURVIVAL_NUMERIC_COLS = [
    c for c in NUMERIC_COLS if c not in ("tenure_months", "total_charges")
]


def build_design_matrix(
    df: pd.DataFrame, categorical_categories: dict[str, list[str]]
) -> pd.DataFrame:
    """One-hot encode categoricals against the fixed training vocabulary (drop first level)."""
    parts = [df[SURVIVAL_NUMERIC_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0)]
    for col in CATEGORICAL_COLS:
        cats = categorical_categories[col]
        values = pd.Categorical(df[col].astype(str), categories=cats)
        dummies = pd.get_dummies(values, prefix=col, dtype=float)
        dummies.index = df.index
        parts.append(dummies.iloc[:, 1:])  # drop reference level to avoid collinearity
    return pd.concat(parts, axis=1)


class SurvivalLTVModel:
    """Cox PH model + extrapolated baseline hazard for conditional 12-month expected revenue."""

    def __init__(self, penalizer: float = 0.05) -> None:
        self.penalizer = penalizer
        self.cph: CoxPHFitter | None = None
        self.categorical_categories: dict[str, list[str]] = {}
        self.columns: list[str] = []
        self.baseline_cumhaz: np.ndarray | None = None  # H0 on integer months 0..GRID_MAX

    def fit(
        self, train_df: pd.DataFrame, categorical_categories: dict[str, list[str]]
    ) -> "SurvivalLTVModel":
        self.categorical_categories = categorical_categories
        X = build_design_matrix(train_df, categorical_categories)
        # Constant columns break the Cox fit (e.g. a category absent from training data).
        X = X.loc[:, X.std() > 0]
        self.columns = list(X.columns)

        fit_df = X.copy()
        # A churned customer with tenure 0 still had an event; lifelines needs duration > 0.
        fit_df["duration"] = train_df["tenure_months"].clip(lower=0.5).astype(float).values
        fit_df["event"] = train_df["churned"].astype(int).values

        self.cph = CoxPHFitter(penalizer=self.penalizer)
        self.cph.fit(fit_df, duration_col="duration", event_col="event")
        self.baseline_cumhaz = self._baseline_grid()
        return self

    def _baseline_grid(self) -> np.ndarray:
        """Baseline cumulative hazard on an integer month grid, extrapolated past month 72."""
        assert self.cph is not None
        bch = self.cph.baseline_cumulative_hazard_.iloc[:, 0]
        grid = np.arange(0, MAX_OBSERVED_TENURE + 1, dtype=float)
        h0 = np.interp(grid, bch.index.values, bch.values, left=0.0)
        slope = (h0[MAX_OBSERVED_TENURE] - h0[48]) / (MAX_OBSERVED_TENURE - 48)
        extra = h0[MAX_OBSERVED_TENURE] + slope * np.arange(1, GRID_MAX - MAX_OBSERVED_TENURE + 1)
        return np.concatenate([h0, extra])

    def _design(self, df: pd.DataFrame) -> pd.DataFrame:
        X = build_design_matrix(df, self.categorical_categories)
        return X.reindex(columns=self.columns, fill_value=0.0)

    def partial_hazard(self, df: pd.DataFrame) -> np.ndarray:
        assert self.cph is not None
        return np.asarray(self.cph.predict_partial_hazard(self._design(df)), dtype=float)

    def expected_active_months(self, df: pd.DataFrame) -> np.ndarray:
        """Expected active months in the next 12, conditional on current tenure."""
        assert self.baseline_cumhaz is not None
        ph = self.partial_hazard(df)
        t = df["tenure_months"].clip(lower=0, upper=MAX_OBSERVED_TENURE).astype(int).values
        k = np.arange(1, HORIZON_MONTHS + 1)
        h_now = self.baseline_cumhaz[t][:, None]
        h_future = self.baseline_cumhaz[t[:, None] + k[None, :]]
        surv_ratio = np.exp(-ph[:, None] * (h_future - h_now))
        return surv_ratio.sum(axis=1)

    def expected_12m_ltv(self, df: pd.DataFrame) -> np.ndarray:
        months = self.expected_active_months(df)
        monthly = pd.to_numeric(df["monthly_charges"], errors="coerce").fillna(0.0).values
        return np.round(monthly * months, 2)

    def concordance(self, df: pd.DataFrame) -> float:
        """Harrell's C-index on held-out data (higher risk should churn earlier)."""
        ph = self.partial_hazard(df)
        return float(
            concordance_index(
                df["tenure_months"].clip(lower=0.5).values, -ph, df["churned"].values
            )
        )

    def summary(self) -> dict[str, Any]:
        assert self.cph is not None
        return {
            "model": "CoxPHFitter",
            "penalizer": self.penalizer,
            "n_covariates": len(self.columns),
            "horizon_months": HORIZON_MONTHS,
        }
