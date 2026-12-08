"""Train the churn classifier (+ isotonic calibration) and the survival-based LTV model.

Artifacts written to ml_engine/artifacts/:
  churn_model.joblib        raw LightGBM classifier (explained by SHAP)
  churn_calibrator.joblib   isotonic map raw score -> calibrated probability
  survival_ltv.joblib       Cox PH model for expected 12-month revenue
  feature_schema.json       feature lists, category vocabularies, headline metrics
  drift_reference.json      per-feature reference bins for PSI drift monitoring
  model_diagnostics.json    curves, calibration, importances for the dashboard
  test_customer_ids.json    held-out customers (benchmarks never touch training rows)
  train_oof_churn.json      out-of-fold calibrated churn probs (used by the uplift simulation)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_engine.drift import build_reference
from ml_engine.features import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    NUMERIC_COLS,
    extract_categorical_categories,
    prepare_model_inputs,
)
from ml_engine.survival import SurvivalLTVModel

PARQUET_PATH = ROOT_DIR / "data" / "telco_cleaned.parquet"
ARTIFACTS_DIR = ROOT_DIR / "ml_engine" / "artifacts"
RANDOM_STATE = 42


def make_churn_model() -> LGBMClassifier:
    """Regularized shallow trees: avoids overfitting on ~5.6k training rows."""
    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=RANDOM_STATE,
        verbosity=-1,
    )


def _downsample_indices(length: int, max_points: int = 35) -> np.ndarray:
    """Select evenly spaced indices including endpoints for compact chart curves."""
    if length <= max_points:
        return np.arange(length)
    return np.unique(np.linspace(0, length - 1, max_points, dtype=int))


def _out_of_fold_scores(X: pd.DataFrame, y: np.ndarray, n_splits: int = 5) -> np.ndarray:
    """Raw churn scores for every training row from a model that never saw that row."""
    oof = np.zeros(len(y), dtype=float)
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    for fit_idx, pred_idx in folds.split(X, y):
        model = clone(make_churn_model())
        model.fit(X.iloc[fit_idx], y[fit_idx])
        oof[pred_idx] = model.predict_proba(X.iloc[pred_idx])[:, 1]
    return oof


def _choose_calibrator(oof_raw: np.ndarray, y: np.ndarray) -> tuple[IsotonicRegression | None, dict]:
    """Use isotonic calibration only if it lowers Brier score on held-out folds of the OOF scores."""
    oof_iso = np.zeros_like(oof_raw)
    for fit_idx, pred_idx in KFold(5, shuffle=True, random_state=RANDOM_STATE).split(oof_raw):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(oof_raw[fit_idx], y[fit_idx])
        oof_iso[pred_idx] = iso.predict(oof_raw[pred_idx])
    brier_raw = float(brier_score_loss(y, oof_raw))
    brier_iso = float(brier_score_loss(y, oof_iso))
    use_iso = brier_iso < brier_raw - 1e-3
    calibrator = None
    if use_iso:
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof_raw, y)
    decision = {
        "method": "isotonic" if use_iso else "none (raw model already calibrated)",
        "cv_brier_raw": round(brier_raw, 4),
        "cv_brier_isotonic": round(brier_iso, 4),
    }
    return calibrator, decision


def _apply(calibrator: IsotonicRegression | None, raw: np.ndarray) -> np.ndarray:
    return raw if calibrator is None else calibrator.predict(raw)


def _calibration_quintiles(probs: np.ndarray, y: np.ndarray) -> list[dict]:
    cal_df = pd.DataFrame({"prob": probs, "actual": y})
    cal_df["quintile"] = pd.qcut(
        cal_df["prob"].rank(method="first"), q=5, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4", "Q5 (Highest)"]
    )
    return [
        {
            "bucket": str(bucket),
            "predicted_avg": round(float(grp["prob"].mean()), 4),
            "actual_rate": round(float(grp["actual"].mean()), 4),
            "count": int(len(grp)),
        }
        for bucket, grp in cal_df.groupby("quintile", observed=False)
    ]


def _churn_importances(model: LGBMClassifier) -> list[dict]:
    gains = model.booster_.feature_importance(importance_type="gain")
    total = float(np.sum(gains)) or 1.0
    pairs = sorted(zip(FEATURE_COLS, gains), key=lambda x: x[1], reverse=True)[:12]
    return [{"feature": n, "importance_pct": round(100.0 * float(v) / total, 2)} for n, v in pairs]


def _survival_importances(surv: SurvivalLTVModel, train_df: pd.DataFrame) -> list[dict]:
    """|coef| x covariate std, aggregated back to the original feature names."""
    assert surv.cph is not None
    X = surv._design(train_df)
    scores = (surv.cph.params_.abs() * X.std()).fillna(0.0)
    by_feature: dict[str, float] = {}
    for col, val in scores.items():
        base = next((c for c in CATEGORICAL_COLS if col.startswith(c + "_")), col)
        by_feature[base] = by_feature.get(base, 0.0) + float(val)
    total = sum(by_feature.values()) or 1.0
    pairs = sorted(by_feature.items(), key=lambda x: x[1], reverse=True)[:12]
    return [{"feature": n, "importance_pct": round(100.0 * v / total, 2)} for n, v in pairs]


def train_and_save() -> dict:
    """80/20 stratified split, train + calibrate churn model, fit survival LTV, save artifacts."""
    warnings.filterwarnings("ignore", category=UserWarning)
    df = pd.read_parquet(PARQUET_PATH)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df, test_df = train_test_split(
        df, test_size=0.20, stratify=df["churned"], random_state=RANDOM_STATE
    )

    # Category vocabularies are fit strictly on training data
    cat_categories = extract_categorical_categories(train_df)
    X_train = prepare_model_inputs(train_df, cat_categories)
    X_test = prepare_model_inputs(test_df, cat_categories)
    y_train = train_df["churned"].astype(int).values
    y_test = test_df["churned"].astype(int).values

    # --- Model A: churn classifier + isotonic calibration on out-of-fold scores ---
    oof_raw = _out_of_fold_scores(X_train, y_train)
    calibrator, calibration_decision = _choose_calibrator(oof_raw, y_train)

    churn_model = make_churn_model()
    churn_model.fit(X_train, y_train)

    raw_test = churn_model.predict_proba(X_test)[:, 1]
    cal_test = _apply(calibrator, raw_test)
    oof_cal = _apply(calibrator, oof_raw)

    # --- Model B: survival-based LTV (replaces the label-derived LTV regressor) ---
    survival = SurvivalLTVModel().fit(train_df, cat_categories)
    ltv_test = survival.expected_12m_ltv(test_df)
    months_test = survival.expected_active_months(test_df)

    y_pred_bin = (cal_test >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_bin).ravel()
    metrics = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        # Isotonic calibration is a monotone map; ROC-AUC barely changes, so report the raw model.
        "churn_roc_auc": round(float(roc_auc_score(y_test, raw_test)), 4),
        "churn_pr_auc": round(float(average_precision_score(y_test, raw_test)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred_bin)), 4),
        "precision": round(float(precision_score(y_test, y_pred_bin, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred_bin, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred_bin, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_test, cal_test)), 4),
        "calibration": calibration_decision["method"],
        "ltv_c_index": round(survival.concordance(test_df), 4),
        "ltv_mean_expected_months": round(float(np.mean(months_test)), 2),
        "ltv_mean_12m": round(float(np.mean(ltv_test)), 2),
    }

    # --- Save artifacts ---
    joblib.dump(churn_model, ARTIFACTS_DIR / "churn_model.joblib")
    joblib.dump(calibrator, ARTIFACTS_DIR / "churn_calibrator.joblib")
    joblib.dump(survival, ARTIFACTS_DIR / "survival_ltv.joblib")
    stale = ARTIFACTS_DIR / "ltv_model.joblib"
    if stale.exists():
        stale.unlink()

    (ARTIFACTS_DIR / "feature_schema.json").write_text(
        json.dumps(
            {
                "feature_columns": FEATURE_COLS,
                "numeric_columns": NUMERIC_COLS,
                "categorical_columns": CATEGORICAL_COLS,
                "categorical_categories": cat_categories,
                "metrics": metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (ARTIFACTS_DIR / "test_customer_ids.json").write_text(
        json.dumps(test_df["customer_id"].tolist(), indent=2), encoding="utf-8"
    )
    (ARTIFACTS_DIR / "train_oof_churn.json").write_text(
        json.dumps(dict(zip(train_df["customer_id"], np.round(oof_cal, 4).tolist()))),
        encoding="utf-8",
    )
    (ARTIFACTS_DIR / "drift_reference.json").write_text(
        json.dumps(build_reference(train_df), indent=2), encoding="utf-8"
    )

    fpr, tpr, _ = roc_curve(y_test, raw_test)
    prec, rec, _ = precision_recall_curve(y_test, raw_test)
    diagnostics = {
        "metrics": metrics,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "threshold": 0.5},
        "roc_curve": [
            {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)}
            for i in _downsample_indices(len(fpr))
        ],
        "pr_curve": [
            {"recall": round(float(rec[i]), 4), "precision": round(float(prec[i]), 4)}
            for i in _downsample_indices(len(prec))
        ],
        "calibration_quintiles": _calibration_quintiles(cal_test, y_test),
        "calibration_decision": calibration_decision,
        "feature_importance_churn": _churn_importances(churn_model),
        "feature_importance_ltv": _survival_importances(survival, train_df),
        "survival_model": survival.summary(),
    }
    (ARTIFACTS_DIR / "model_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )

    print("Training complete! Held-out 20% test metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    return metrics


if __name__ == "__main__":
    train_and_save()
