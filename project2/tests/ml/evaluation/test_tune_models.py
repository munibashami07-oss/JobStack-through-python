"""Tests for tune_models.py (Person 3).

Verifies that the final GridSearchCV:
- Runs on training data only.
- Populates best_params_ with keys from the param grid.
- Returns a fitted pipeline that produces positive finite predictions.
"""
import numpy as np
import pandas as pd
import pytest

from project2.src.ml.salary_prediction.config import FEATURES, TARGET
from project2.src.ml.evaluation.tune_models import tune_one, PARAM_GRIDS


@pytest.fixture(scope="module")
def train_data():
    rng = np.random.default_rng(42)
    n = 40
    df = pd.DataFrame({
        "role":            rng.choice(["Sales Exec", "Sales Mgr"], n),
        "category":        rng.choice(["IT", "FMCG", None], n),
        "city":            rng.choice(["Lahore", "Karachi", None], n),
        "employment_type": rng.choice(["Full Time/Permanent", "Internship"], n),
        "experience_years": rng.choice([0.0, 1.0, 3.0, np.nan], n),
        "n_skills":        rng.integers(1, 9, n).astype(float),
        "skills":          rng.choice(["Sales|CRM", "Sales|Communication", "Sales"], n),
    })
    y      = pd.Series(rng.integers(300_000, 2_000_000, n).astype(float))
    groups = pd.Series(np.repeat([f"co_{i}" for i in range(8)], 5))
    return df[FEATURES], y, groups


@pytest.mark.parametrize("model_name", ["ridge", "random_forest", "gradient_boosting"])
def test_tune_one_returns_fitted_model(train_data, model_name):
    X, y, groups = train_data
    best_model, best_params, best_mae = tune_one(model_name, X, y, groups)
    # Fitted model must predict positive finite values
    preds = best_model.predict(X)
    assert preds.shape == (len(X),)
    assert np.isfinite(preds).all()
    assert (preds > 0).all()


@pytest.mark.parametrize("model_name", ["ridge", "random_forest", "gradient_boosting"])
def test_tune_one_best_params_in_grid(train_data, model_name):
    X, y, groups = train_data
    _, best_params, _ = tune_one(model_name, X, y, groups)
    for key in PARAM_GRIDS[model_name]:
        assert key in best_params, f"Key {key!r} missing from best_params"
        assert best_params[key] in PARAM_GRIDS[model_name][key]


@pytest.mark.parametrize("model_name", ["ridge", "random_forest", "gradient_boosting"])
def test_tune_one_best_mae_positive(train_data, model_name):
    X, y, groups = train_data
    _, _, best_mae = tune_one(model_name, X, y, groups)
    assert best_mae > 0


def test_param_grids_have_correct_key_format():
    """Parameter keys must follow sklearn __ convention for Pipelines."""
    for model_name, grid in PARAM_GRIDS.items():
        for key in grid:
            assert "__" in key, (
                f"Param key {key!r} for {model_name} has no __ separator; "
                "it won't reach the estimator inside the Pipeline."
            )
