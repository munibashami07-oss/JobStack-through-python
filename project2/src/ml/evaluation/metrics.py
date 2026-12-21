"""Reusable metric helpers for salary prediction (Person 3).

All metrics are expressed in PKR per year (the natural unit of salary_target).
MAE is the primary metric because RMSE is dominated by the single posting whose
monthly salary is 1,000,000 PKR (12,000,000 PKR/year annualised).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_metrics(y_true, y_pred) -> dict:
    """Return MAE, RMSE, and sample count for one set of predictions.

    Parameters
    ----------
    y_true : array-like of float
        Ground-truth annual salary in PKR.
    y_pred : array-like of float
        Predicted annual salary in PKR.

    Returns
    -------
    dict with keys: mae, rmse, n
        mae  – mean absolute error  (PKR/year)
        rmse – root mean squared error (PKR/year)
        n    – number of samples
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape; "
            f"got {y_true.shape} vs {y_pred.shape}"
        )
    if len(y_true) == 0:
        raise ValueError("y_true and y_pred must not be empty")
    residuals = y_true - y_pred
    mae  = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    return {"mae": mae, "rmse": rmse, "n": int(len(y_true))}


def metrics_dataframe(results: list[dict]) -> pd.DataFrame:
    """Convert a list of compute_metrics dicts (each with a 'model' key) to a
    tidy DataFrame sorted ascending by MAE.

    Parameters
    ----------
    results : list of dict
        Each dict must contain at least 'model', 'mae', 'rmse', 'n'.

    Returns
    -------
    pd.DataFrame with columns: model, mae, rmse, n
    """
    df = pd.DataFrame(results)[["model", "mae", "rmse", "n"]]
    return df.sort_values("mae").reset_index(drop=True)
