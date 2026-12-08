"""Feature drift monitoring with the Population Stability Index (PSI).

At training time ``build_reference`` stores, per model feature, the bin edges (numeric:
training deciles) or category shares (categorical). ``compute_drift`` compares a current
population against that reference:

    PSI = sum_b (cur_b - ref_b) * ln(cur_b / ref_b)

Common reading: < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 significant shift
(consider retraining).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml_engine.features import CATEGORICAL_COLS, NUMERIC_COLS

EPS = 1e-4
N_BINS = 10
PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25


def _shares(counts: np.ndarray) -> np.ndarray:
    total = counts.sum()
    shares = counts / total if total > 0 else np.zeros_like(counts, dtype=float)
    return np.clip(shares, EPS, None)


def _numeric_counts(values: pd.Series, edges: list[float]) -> np.ndarray:
    # Interior edges only: values below/above the training range fall in the end bins.
    idx = np.searchsorted(np.asarray(edges[1:-1]), values.to_numpy(dtype=float), side="right")
    return np.bincount(idx, minlength=len(edges) - 1).astype(float)


def build_reference(train_df: pd.DataFrame) -> dict[str, Any]:
    """Reference distributions from the training data."""
    features: dict[str, Any] = {}
    for col in NUMERIC_COLS:
        values = pd.to_numeric(train_df[col], errors="coerce").fillna(0.0)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, N_BINS + 1))).tolist()
        if len(edges) < 3:  # (near-)constant or binary column: fall back to its distinct values
            edges = sorted(set(values.tolist()))
            edges = [edges[0] - 0.5] + [e + 0.5 for e in edges]
        counts = _numeric_counts(values, edges)
        features[col] = {
            "type": "numeric",
            "edges": [round(float(e), 6) for e in edges],
            "ref_shares": _shares(counts).round(6).tolist(),
        }
    for col in CATEGORICAL_COLS:
        shares = train_df[col].astype(str).value_counts(normalize=True)
        features[col] = {
            "type": "categorical",
            "categories": shares.index.tolist(),
            "ref_shares": shares.round(6).tolist(),
        }
    return {"n_rows": int(len(train_df)), "features": features}


def _psi(ref: np.ndarray, cur: np.ndarray) -> float:
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _status(psi: float) -> str:
    if psi >= PSI_SIGNIFICANT:
        return "significant"
    if psi >= PSI_MODERATE:
        return "moderate"
    return "stable"


def compute_drift(reference: dict[str, Any], current_df: pd.DataFrame) -> dict[str, Any]:
    """PSI per feature for ``current_df`` against the training reference, worst first."""
    rows = []
    for col, spec in reference["features"].items():
        ref = np.clip(np.asarray(spec["ref_shares"], dtype=float), EPS, None)
        if spec["type"] == "numeric":
            values = pd.to_numeric(current_df[col], errors="coerce").fillna(0.0)
            cur = _shares(_numeric_counts(values, spec["edges"]))
        else:
            cats = spec["categories"]
            observed = current_df[col].astype(str)
            counts = np.array([(observed == c).sum() for c in cats], dtype=float)
            unseen = float((~observed.isin(cats)).sum())
            if unseen > 0:  # new category never seen in training: its own bucket
                counts = np.append(counts, unseen)
                ref = np.append(ref, EPS)
            cur = _shares(counts)
        psi = _psi(ref, cur)
        rows.append({"feature": col, "type": spec["type"], "psi": round(psi, 4), "status": _status(psi)})

    rows.sort(key=lambda r: r["psi"], reverse=True)
    worst = rows[0]["psi"] if rows else 0.0
    return {
        "reference_rows": reference.get("n_rows"),
        "current_rows": int(len(current_df)),
        "max_psi": worst,
        "overall_status": _status(worst),
        "n_moderate": sum(r["status"] == "moderate" for r in rows),
        "n_significant": sum(r["status"] == "significant" for r in rows),
        "thresholds": {"moderate": PSI_MODERATE, "significant": PSI_SIGNIFICANT},
        "features": rows,
    }


def simulate_price_shock(df: pd.DataFrame, increase: float = 0.15) -> pd.DataFrame:
    """Demo scenario: a price increase plus a shift to month-to-month contracts."""
    shocked = df.copy()
    shocked["monthly_charges"] = shocked["monthly_charges"] * (1.0 + increase)
    shocked["charge_per_service"] = shocked["charge_per_service"] * (1.0 + increase)
    shocked["avg_monthly_spend_ratio"] = shocked["avg_monthly_spend_ratio"] * (1.0 + increase)
    rng = np.random.default_rng(0)
    flip = (shocked["contract"] == "One year") & (rng.random(len(shocked)) < 0.4)
    shocked.loc[flip, "contract"] = "Month-to-month"
    shocked.loc[flip, "is_month_to_month"] = 1
    return shocked
