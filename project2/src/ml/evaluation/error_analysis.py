"""Residual / error analysis for the final fitted model (Person 3).

Accepts actual and predicted salary values alongside the metadata columns
available in the prepared dataset, and produces:

- A summary table of MAE/RMSE by salary quartile.
- A summary table of MAE/RMSE by job category (top categories only).
- A summary table of MAE/RMSE by employment_type.
- The rows with the largest absolute errors.
- Matplotlib figures saved to the reports directory.

No causal claims are made about why individual errors are large.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # non-interactive backend; must come before pyplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from project2.src.ml.evaluation.metrics import compute_metrics

FIGURES_DIR = (
    Path(__file__).resolve().parents[4]
    / "project2" / "reports" / "evaluation" / "figures"
)


# ---------------------------------------------------------------------------
# Core analysis helpers
# ---------------------------------------------------------------------------

def residual_dataframe(
    y_true: pd.Series,
    y_pred: np.ndarray,
    meta: pd.DataFrame,
) -> pd.DataFrame:
    """Return a DataFrame with actual, predicted, residual, abs_error and key
    metadata columns.

    Parameters
    ----------
    y_true : pd.Series  — ground-truth salary_target
    y_pred : np.ndarray — model predictions (same length)
    meta   : pd.DataFrame — full prepared dataset rows aligned with y_true/y_pred
    """
    df = meta[["posting_id", "role", "category", "city",
               "employment_type", "experience_years", "n_skills"]].copy()
    df = df.reset_index(drop=True)
    df["actual"]    = np.asarray(y_true, dtype=float)
    df["predicted"] = np.asarray(y_pred, dtype=float)
    df["residual"]  = df["actual"] - df["predicted"]   # positive = under-predicted
    df["abs_error"] = df["residual"].abs()
    return df


def by_group(resid_df: pd.DataFrame, group_col: str, min_rows: int = 3) -> pd.DataFrame:
    """MAE / RMSE / count broken down by a metadata column.

    Groups with fewer than ``min_rows`` rows are merged into an "other" bucket.
    """
    col = resid_df[group_col].fillna("missing")
    counts = col.value_counts()
    # pool rare groups
    rare = counts[counts < min_rows].index
    col = col.where(~col.isin(rare), other="other")
    rows = []
    for grp, sub in resid_df.assign(**{group_col: col}).groupby(group_col, observed=True):
        m = compute_metrics(sub["actual"], sub["predicted"])
        rows.append({"group": str(grp), "mae": m["mae"], "rmse": m["rmse"], "n": m["n"]})
    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)


def by_salary_quartile(resid_df: pd.DataFrame) -> pd.DataFrame:
    """MAE / RMSE / count per quartile of the actual salary."""
    labels = ["Q1 (low)", "Q2", "Q3", "Q4 (high)"]
    quartile = pd.qcut(resid_df["actual"], q=4, labels=labels)
    rows = []
    for grp, sub in resid_df.groupby(quartile, observed=True):
        m = compute_metrics(sub["actual"], sub["predicted"])
        lo, hi = sub["actual"].min(), sub["actual"].max()
        rows.append({
            "quartile": str(grp),
            "range_pkr": f"{lo:,.0f} – {hi:,.0f}",
            "mae": m["mae"], "rmse": m["rmse"], "n": m["n"],
        })
    return pd.DataFrame(rows)


def largest_errors(resid_df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return the ``n`` rows with the largest absolute prediction error."""
    return (
        resid_df.nlargest(n, "abs_error")
        [["posting_id", "role", "category", "actual", "predicted",
          "residual", "abs_error"]]
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------

def _save(fig, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return path


def plot_predicted_vs_actual(resid_df: pd.DataFrame) -> Path:
    """Scatter: predicted vs. actual salary."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(resid_df["actual"], resid_df["predicted"],
               alpha=0.6, edgecolors="none", s=40, color="steelblue")
    lims = [
        min(resid_df["actual"].min(), resid_df["predicted"].min()) * 0.9,
        max(resid_df["actual"].max(), resid_df["predicted"].max()) * 1.05,
    ]
    ax.plot(lims, lims, "k--", linewidth=1, label="perfect prediction")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Actual salary (PKR/year)")
    ax.set_ylabel("Predicted salary (PKR/year)")
    ax.set_title("Predicted vs. actual salary")
    ax.legend()
    fig.tight_layout()
    return _save(fig, "predicted_vs_actual.png")


def plot_residuals_by_category(by_cat: pd.DataFrame) -> Path:
    """Horizontal bar chart of MAE by job category."""
    df = by_cat[by_cat["group"] != "other"].sort_values("mae")
    fig, ax = plt.subplots(figsize=(8, max(3, len(df) * 0.4)))
    ax.barh(df["group"], df["mae"] / 1_000, color="steelblue")
    ax.set_xlabel("MAE (thousands PKR/year)")
    ax.set_title("CV out-of-fold MAE by job category")
    fig.tight_layout()
    return _save(fig, "residuals_by_category.png")


def plot_residuals_by_salary_range(by_q: pd.DataFrame) -> Path:
    """Bar chart of MAE per salary quartile."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(by_q["quartile"], by_q["mae"] / 1_000, color="coral")
    ax.set_xlabel("Salary quartile")
    ax.set_ylabel("MAE (thousands PKR/year)")
    ax.set_title("CV out-of-fold MAE by salary quartile")
    ax.tick_params(axis="x", labelrotation=15)
    fig.tight_layout()
    return _save(fig, "residuals_by_salary_range.png")


def plot_cv_comparison(comparison_df: pd.DataFrame) -> Path:
    """Grouped bar chart: MAE (primary) with error bars from fold std."""
    df = comparison_df.sort_values("mae")
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(
        df["model"], df["mae"] / 1_000,
        yerr=df["mae_std"] / 1_000,
        capsize=4, color="steelblue", alpha=0.8,
    )
    ax.set_ylabel("MAE (thousands PKR/year)")
    ax.set_title("Nested CV MAE comparison — all models\n(error bars = std across folds)")
    ax.tick_params(axis="x", labelrotation=25)
    fig.tight_layout()
    return _save(fig, "cv_mae_comparison.png")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_error_analysis(
    y_true: pd.Series,
    y_pred: np.ndarray,
    meta: pd.DataFrame,
    figures: bool = True,
) -> dict:
    """Run the full error analysis and return a dict of result DataFrames.

    Parameters
    ----------
    y_true  : ground-truth salaries (aligned with meta)
    y_pred  : model predictions (same order)
    meta    : prepared dataset rows aligned with y_true/y_pred
    figures : whether to save charts to FIGURES_DIR

    Returns
    -------
    dict with keys: resid_df, by_category, by_quartile, by_employment, top_errors
    """
    resid_df   = residual_dataframe(y_true, y_pred, meta)
    by_cat     = by_group(resid_df, "category")
    by_emp     = by_group(resid_df, "employment_type")
    by_q       = by_salary_quartile(resid_df)
    top_errors = largest_errors(resid_df)

    if figures:
        plot_predicted_vs_actual(resid_df)
        plot_residuals_by_category(by_cat)
        plot_residuals_by_salary_range(by_q)

    return {
        "resid_df": resid_df,
        "by_category": by_cat,
        "by_quartile": by_q,
        "by_employment": by_emp,
        "top_errors": top_errors,
    }
