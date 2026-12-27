"""Nested group-aware cross-validation for salary model comparison (Person 3).

Design
------
Outer loop  : GroupKFold(N_OUTER) over company groups.
              Provides the unbiased performance estimate for each model.
Inner loop  : GroupKFold(N_INNER) inside each outer training fold.
              Used by GridSearchCV to tune hyperparameters WITHOUT touching
              the outer test fold. This ensures the validation fold is never
              used to select hyperparameters.

Baselines are not tunable, so they skip the inner loop and are scored directly
in the outer loop.

All preprocessing (imputers, encoders, SkillsMultiHot vocabulary) is fitted
inside the Pipeline on each inner or outer training fold. Nothing leaks.
"""
from __future__ import annotations

import copy
import warnings
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GridSearchCV, cross_val_predict

from project2.src.ml.evaluation.metrics import compute_metrics

N_OUTER = 5   # outer CV splits (same as Person 2's flat CV for comparability)
N_INNER = 4   # inner CV splits inside each outer training fold


def _clone(model):
    """Deep-copy a model so each outer fold starts from the same initial state."""
    return copy.deepcopy(model)


def nested_cv_scores(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    param_grid: dict | None = None,
    n_outer: int = N_OUTER,
    n_inner: int = N_INNER,
    seed: int = 42,
) -> dict:
    """Run nested GroupKFold cross-validation and return aggregate metrics.

    If ``param_grid`` is provided, a GridSearchCV is run on the outer training
    fold (inner CV = GroupKFold(n_inner)) before predicting on the outer test
    fold. If ``param_grid`` is None the model is used as-is (baseline or
    untuned candidate).

    Parameters
    ----------
    model       : unfitted sklearn estimator or Pipeline
    X           : feature DataFrame (FEATURES columns)
    y           : target Series (salary_target, PKR/year)
    groups      : group Series (group_id, company)
    param_grid  : dict mapping parameter names to lists of values, or None
    n_outer     : number of outer GroupKFold splits
    n_inner     : number of inner GroupKFold splits (used only when param_grid
                  is not None)
    seed        : random state passed to GroupKFold (not used for ordering, but
                  kept for reproducibility documentation)

    Returns
    -------
    dict with keys:
        mae          – mean of per-fold MAE values (PKR/year)
        rmse         – mean of per-fold RMSE values (PKR/year)
        mae_std      – std of per-fold MAE values (fold spread)
        rmse_std     – std of per-fold RMSE values
        n            – total samples (sum of outer test fold sizes)
        fold_maes    – list of per-fold MAE values
        fold_rmses   – list of per-fold RMSE values
        best_params_per_fold – list of best param dicts (empty when no grid)
    """
    outer_cv = GroupKFold(n_splits=n_outer)
    X_arr = X.reset_index(drop=True)
    y_arr = y.reset_index(drop=True)
    groups_arr = groups.reset_index(drop=True)

    fold_maes: list[float]  = []
    fold_rmses: list[float] = []
    best_params_per_fold: list[dict] = []

    for train_idx, test_idx in outer_cv.split(X_arr, y_arr, groups_arr):
        X_tr, X_te = X_arr.iloc[train_idx], X_arr.iloc[test_idx]
        y_tr, y_te = y_arr.iloc[train_idx], y_arr.iloc[test_idx]
        g_tr = groups_arr.iloc[train_idx]

        if param_grid:
            inner_cv = GroupKFold(n_splits=n_inner)
            search = GridSearchCV(
                _clone(model),
                param_grid,
                cv=inner_cv,
                scoring="neg_mean_absolute_error",
                refit=True,
                n_jobs=-1,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                search.fit(X_tr, y_tr, groups=g_tr)
            fitted = search.best_estimator_
            best_params_per_fold.append(search.best_params_)
        else:
            fitted = _clone(model)
            fitted.fit(X_tr, y_tr)

        preds = fitted.predict(X_te)
        m = compute_metrics(y_te, preds)
        fold_maes.append(m["mae"])
        fold_rmses.append(m["rmse"])

    return {
        "mae":       float(np.mean(fold_maes)),
        "rmse":      float(np.mean(fold_rmses)),
        "mae_std":   float(np.std(fold_maes)),
        "rmse_std":  float(np.std(fold_rmses)),
        "n":         int(len(y_arr)),
        "fold_maes": fold_maes,
        "fold_rmses": fold_rmses,
        "best_params_per_fold": best_params_per_fold,
    }


def compare_all_models(
    models: dict,
    param_grids: dict,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_outer: int = N_OUTER,
    n_inner: int = N_INNER,
) -> pd.DataFrame:
    """Run nested CV for every model and return a tidy comparison DataFrame.

    Parameters
    ----------
    models      : {name: unfitted model/Pipeline}
    param_grids : {name: param_grid dict or None}
                  Pass None for a name to skip tuning (baselines, untuned).
    X, y, groups: training data only
    n_outer, n_inner: passed through to nested_cv_scores

    Returns
    -------
    pd.DataFrame sorted ascending by MAE, with columns:
        model, mae, rmse, mae_std, rmse_std, n, tuned
    """
    rows = []
    for name, model in models.items():
        grid = param_grids.get(name)
        scores = nested_cv_scores(
            model, X, y, groups,
            param_grid=grid,
            n_outer=n_outer,
            n_inner=n_inner,
        )
        rows.append({
            "model":    name,
            "mae":      scores["mae"],
            "rmse":     scores["rmse"],
            "mae_std":  scores["mae_std"],
            "rmse_std": scores["rmse_std"],
            "n":        scores["n"],
            "tuned":    bool(grid),
        })
        print(
            f"  {name:45s}  MAE={scores['mae']:>12,.0f}  "
            f"RMSE={scores['rmse']:>12,.0f}  std={scores['mae_std']:>10,.0f}"
            + ("  [tuned]" if grid else "")
        )

    return (
        pd.DataFrame(rows)
        .sort_values("mae")
        .reset_index(drop=True)
    )


def main() -> pd.DataFrame:
    """Compare baselines, untuned and tuned models on the TRAIN rows and save the table."""
    from pathlib import Path

    from project2.src.ml.evaluation.tune_models import PARAM_GRIDS
    from project2.src.ml.salary_prediction.baseline import MedianBaseline
    from project2.src.ml.salary_prediction.config import FEATURES, GROUP_COLUMN, TARGET
    from project2.src.ml.salary_prediction.pipeline import candidate_models
    from project2.src.ml.salary_prediction.train_models import load_train

    train = load_train()
    models = {
        "baseline_global_median": MedianBaseline(),
        "baseline_category_median": MedianBaseline(segment_col="category", min_count=5),
        **candidate_models(),
        **{f"{name}_tuned": model for name, model in candidate_models().items()},
    }
    grids = {f"{name}_tuned": grid for name, grid in PARAM_GRIDS.items()}
    table = compare_all_models(models, grids, train[FEATURES], train[TARGET], train[GROUP_COLUMN])
    path = Path(__file__).resolve().parents[3] / "reports" / "evaluation" / "model_comparison.csv"
    table.to_csv(path, index=False)
    print(f"Saved {path}")
    return table


if __name__ == "__main__":
    main()
