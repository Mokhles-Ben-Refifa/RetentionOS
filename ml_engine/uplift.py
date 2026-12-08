"""Uplift (heterogeneous treatment effect) estimators and the Qini evaluation metric.

Lives in its own module so pickled learners can be loaded by the API.
"""

from __future__ import annotations

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd

from ml_engine.features import prepare_model_inputs
from ml_engine.train_models import RANDOM_STATE, make_churn_model


def _uplift_regressor() -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=200, learning_rate=0.03, max_depth=3, num_leaves=7,
        min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=2.0, random_state=RANDOM_STATE, verbosity=-1,
    )


class TLearner:
    """Two outcome models: tau_hat = P(churn | control) - P(churn | treated)."""

    name = "T-learner"

    def fit(self, df: pd.DataFrame, treatment: np.ndarray, outcome: np.ndarray, categories: dict):
        self.categories = categories
        X = prepare_model_inputs(df, categories)
        self.control = make_churn_model().fit(X[treatment == 0], outcome[treatment == 0])
        self.treated = make_churn_model().fit(X[treatment == 1], outcome[treatment == 1])
        return self

    def predict_uplift(self, df: pd.DataFrame) -> np.ndarray:
        X = prepare_model_inputs(df, self.categories)
        return self.control.predict_proba(X)[:, 1] - self.treated.predict_proba(X)[:, 1]


class SLearner:
    """One outcome model with the treatment flag as a feature."""

    name = "S-learner"

    def fit(self, df: pd.DataFrame, treatment: np.ndarray, outcome: np.ndarray, categories: dict):
        self.categories = categories
        X = prepare_model_inputs(df, categories).assign(treated=treatment)
        self.model = make_churn_model().fit(X, outcome)
        return self

    def predict_uplift(self, df: pd.DataFrame) -> np.ndarray:
        X = prepare_model_inputs(df, self.categories)
        p_c = self.model.predict_proba(X.assign(treated=0))[:, 1]
        p_t = self.model.predict_proba(X.assign(treated=1))[:, 1]
        return p_c - p_t


class XLearner:
    """Kunzel et al. (2019): impute individual effects per arm, regress them, average (e=0.5)."""

    name = "X-learner"

    def fit(self, df: pd.DataFrame, treatment: np.ndarray, outcome: np.ndarray, categories: dict):
        self.categories = categories
        X = prepare_model_inputs(df, categories)
        t, c = treatment == 1, treatment == 0
        mu0 = make_churn_model().fit(X[c], outcome[c])
        mu1 = make_churn_model().fit(X[t], outcome[t])
        # Effect = churn reduction. Treated: mu0(x) - y ; control: y - mu1(x)
        d1 = mu0.predict_proba(X[t])[:, 1] - outcome[t]
        d0 = outcome[c] - mu1.predict_proba(X[c])[:, 1]
        self.tau1 = _uplift_regressor().fit(X[t], d1)
        self.tau0 = _uplift_regressor().fit(X[c], d0)
        return self

    def predict_uplift(self, df: pd.DataFrame) -> np.ndarray:
        X = prepare_model_inputs(df, self.categories)
        return 0.5 * (self.tau0.predict(X) + self.tau1.predict(X))


def qini_coefficient(tau_hat: np.ndarray, treatment: np.ndarray, outcome: np.ndarray) -> float:
    """Area between the Qini curve (churn prevented vs. share targeted) and random targeting.

    Uses only observed (treatment, outcome) pairs, as you would with a real campaign.
    """
    order = np.argsort(-tau_hat, kind="stable")
    t, y = treatment[order], outcome[order]
    n_t, n_c = np.cumsum(t), np.cumsum(1 - t)
    churn_t, churn_c = np.cumsum(y * t), np.cumsum(y * (1 - t))
    gain = np.where(n_c > 0, churn_c * n_t / np.maximum(n_c, 1), 0.0) - churn_t
    random_line = gain[-1] * np.arange(1, len(gain) + 1) / len(gain)
    return float(np.mean(gain - random_line) / max(len(gain), 1))


LEARNERS = (TLearner, SLearner, XLearner)
