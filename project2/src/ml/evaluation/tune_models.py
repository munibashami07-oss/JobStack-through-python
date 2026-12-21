"""Final hyperparameter search using all 89 training rows (Person 3).

After nested CV has established which model wins, we run one final
GridSearchCV over ALL training rows (inner CV = GroupKFold(5)) to find the
best hyperparameters for the final fitted model. This is NOT used to estimate
performance -- that estimate came from nested CV.

Usage (from repo root):
    python -m project2.src.ml.evaluation.tune_models
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold

from project2.src.ml.salary_prediction.config import (
    FEATURES, GROUP_COLUMN, MODEL_DIR, SEED, TARGET,
)
from project2.src.ml.salary_prediction.pipeline import candidate_models
from project2.src.ml.salary_prediction.train_models import load_train

# ---------------------------------------------------------------------------
# Parameter grids
# Parameter paths use sklearn's __ separator.
# TransformedTargetRegressor wraps the estimator, so the path is:
#   model__regressor__<param>   (not model__<param>)
# ---------------------------------------------------------------------------

PARAM_GRIDS: dict[str, dict] = {
    "ridge": {
        "model__regressor__alpha": [0.1, 1.0, 10.0, 50.0, 100.0, 500.0],
    },
    "random_forest": {
        "model__regressor__n_estimators":  [100, 300],
        "model__regressor__min_samples_leaf": [2, 3, 5],
        "model__regressor__max_features":  ["sqrt", 0.5],
    },
    "gradient_boosting": {
        "model__regressor__n_estimators":  [100, 150, 200],
        "model__regressor__learning_rate": [0.03, 0.05, 0.10],
        "model__regressor__max_depth":     [2, 3],
    },
}

N_INNER = 5   # inner folds for the final global search


def tune_one(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
) -> tuple:
    """Run GridSearchCV for one named model on the full training set.

    Returns (best_estimator, best_params, best_cv_mae).
    """
    model = candidate_models()[name]
    cv = GroupKFold(n_splits=N_INNER)
    search = GridSearchCV(
        model,
        PARAM_GRIDS[name],
        cv=cv,
        scoring="neg_mean_absolute_error",
        refit=True,
        n_jobs=-1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X, y, groups=groups)

    best_cv_mae = float(-search.best_score_)
    return search.best_estimator_, search.best_params_, best_cv_mae


def main():
    train = load_train()
    X      = train[FEATURES]
    y      = train[TARGET]
    groups = train[GROUP_COLUMN]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tuning_dir = Path(__file__).resolve().parents[4] / "project2" / "reports" / "evaluation"
    tuning_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for name in PARAM_GRIDS:
        print(f"\nTuning {name} ...")
        best_model, best_params, best_mae = tune_one(name, X, y, groups)

        # Save tuned model
        model_path = MODEL_DIR / f"{name}_tuned.joblib"
        joblib.dump(best_model, model_path)

        results[name] = {
            "best_params": best_params,
            "best_cv_mae_pkr_year": best_mae,
        }
        print(f"  best params: {best_params}")
        print(f"  best CV MAE: {best_mae:,.0f} PKR/year")

    # Persist tuning results
    out_path = tuning_dir / "tuning_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nTuning results saved to {out_path}")
    return results


if __name__ == "__main__":
    main()
