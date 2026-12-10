"""Tests for cross_validation.py (Person 3).

Uses small synthetic data so the suite runs in a few seconds.
"""
import numpy as np
import pandas as pd
import pytest

from project2.src.ml.salary_prediction.pipeline import candidate_models
from project2.src.ml.salary_prediction.baseline import MedianBaseline
from project2.src.ml.evaluation.cross_validation import nested_cv_scores, compare_all_models


# ---------------------------------------------------------------------------
# Shared synthetic dataset
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def synth():
    rng = np.random.default_rng(7)
    n = 50
    # Create 10 groups of 5 rows each so GroupKFold(5) always has >=2 test groups
    groups = pd.Series(np.repeat([f"company_{i}" for i in range(10)], 5))
    df = pd.DataFrame({
        "role":            rng.choice(["Sales Exec", "Sales Mgr", "BDE"], n),
        "category":        rng.choice(["IT", "FMCG", None], n),
        "city":            rng.choice(["Lahore", "Karachi", None], n),
        "employment_type": rng.choice(["Full Time/Permanent", "Internship"], n),
        "experience_years": rng.choice([0.0, 1.0, 3.0, np.nan], n),
        "n_skills":        rng.integers(1, 9, n).astype(float),
        "skills":          rng.choice(["Sales|CRM", "Sales|Communication", "Sales"], n),
    })
    y = pd.Series(rng.integers(300_000, 2_000_000, n).astype(float), name="salary_target")
    return df, y, groups


# ---------------------------------------------------------------------------
# Group separation
# ---------------------------------------------------------------------------

class _GroupLeakDetector:
    """Wrapper that raises if any test-fold group appeared in training."""

    def __init__(self, groups):
        self._groups = groups.reset_index(drop=True)
        self._last_train_groups = set()

    def track(self, train_idx, test_idx):
        self._last_train_groups = set(self._groups.iloc[train_idx])
        test_groups = set(self._groups.iloc[test_idx])
        overlap = self._last_train_groups & test_groups
        if overlap:
            raise AssertionError(f"Group leak detected: {overlap}")


def test_no_group_overlap_in_outer_folds(synth):
    """GroupKFold must never put the same company in both sides of a fold."""
    from sklearn.model_selection import GroupKFold
    df, y, groups = synth
    cv = GroupKFold(n_splits=5)
    detector = _GroupLeakDetector(groups)
    for tr, te in cv.split(df, y, groups):
        detector.track(tr, te)  # raises on overlap


# ---------------------------------------------------------------------------
# nested_cv_scores
# ---------------------------------------------------------------------------

def test_nested_cv_returns_correct_keys(synth):
    df, y, groups = synth
    model = candidate_models()["ridge"]
    result = nested_cv_scores(model, df, y, groups, param_grid=None, n_outer=3, n_inner=2)
    for key in ["mae", "rmse", "mae_std", "rmse_std", "n", "fold_maes", "fold_rmses",
                "best_params_per_fold"]:
        assert key in result, f"Missing key: {key}"


def test_nested_cv_n_equals_total_rows(synth):
    df, y, groups = synth
    model = candidate_models()["ridge"]
    result = nested_cv_scores(model, df, y, groups, param_grid=None, n_outer=3, n_inner=2)
    assert result["n"] == len(y)


def test_nested_cv_mae_positive(synth):
    df, y, groups = synth
    model = candidate_models()["gradient_boosting"]
    result = nested_cv_scores(model, df, y, groups, param_grid=None, n_outer=3, n_inner=2)
    assert result["mae"] > 0
    assert result["rmse"] >= result["mae"]


def test_nested_cv_with_param_grid_populates_best_params(synth):
    df, y, groups = synth
    model = candidate_models()["ridge"]
    grid  = {"model__regressor__alpha": [1.0, 10.0]}
    result = nested_cv_scores(model, df, y, groups, param_grid=grid, n_outer=3, n_inner=2)
    assert len(result["best_params_per_fold"]) == 3
    for p in result["best_params_per_fold"]:
        assert "model__regressor__alpha" in p
        assert p["model__regressor__alpha"] in [1.0, 10.0]


def test_nested_cv_no_grid_gives_empty_best_params(synth):
    df, y, groups = synth
    model = candidate_models()["ridge"]
    result = nested_cv_scores(model, df, y, groups, param_grid=None, n_outer=3, n_inner=2)
    assert result["best_params_per_fold"] == []


def test_nested_cv_baseline_works(synth):
    """MedianBaseline (not a Pipeline) must also run through nested CV."""
    df, y, groups = synth
    model = MedianBaseline()
    result = nested_cv_scores(model, df, y, groups, param_grid=None, n_outer=3, n_inner=2)
    assert result["mae"] > 0


# ---------------------------------------------------------------------------
# compare_all_models
# ---------------------------------------------------------------------------

def test_compare_all_models_returns_dataframe(synth):
    df, y, groups = synth
    models = {
        "baseline": MedianBaseline(),
        "ridge": candidate_models()["ridge"],
    }
    grids = {"baseline": None, "ridge": None}
    result = compare_all_models(models, grids, df, y, groups, n_outer=3, n_inner=2)
    assert list(result.columns) == ["model", "mae", "rmse", "mae_std", "rmse_std", "n", "tuned"]
    assert set(result["model"]) == {"baseline", "ridge"}


def test_compare_all_models_sorted_by_mae(synth):
    df, y, groups = synth
    models = {
        "ridge": candidate_models()["ridge"],
        "rf":    candidate_models()["random_forest"],
    }
    grids = {"ridge": None, "rf": None}
    result = compare_all_models(models, grids, df, y, groups, n_outer=3, n_inner=2)
    assert list(result["mae"]) == sorted(result["mae"].tolist())
