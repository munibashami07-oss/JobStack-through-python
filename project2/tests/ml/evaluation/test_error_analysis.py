"""Tests for error_analysis.py (Person 3)."""
import numpy as np
import pandas as pd
import pytest

from project2.src.ml.evaluation.error_analysis import (
    residual_dataframe,
    by_group,
    by_salary_quartile,
    largest_errors,
    run_error_analysis,
)


@pytest.fixture(scope="module")
def sample_data():
    rng = np.random.default_rng(1)
    n = 30
    meta = pd.DataFrame({
        "posting_id":       [f"id_{i}" for i in range(n)],
        "role":             rng.choice(["Sales Exec", "BDE", "Sales Mgr"], n),
        "category":         rng.choice(["IT", "FMCG", None], n),
        "city":             rng.choice(["Lahore", "Karachi"], n),
        "employment_type":  rng.choice(["Full Time/Permanent", "Internship"], n),
        "experience_years": rng.choice([0.0, 1.0, 3.0], n),
        "n_skills":         rng.integers(1, 9, n).astype(float),
    })
    y_true = pd.Series(rng.integers(300_000, 2_000_000, n).astype(float))
    y_pred = y_true.values * rng.uniform(0.7, 1.3, n)
    return y_true, y_pred, meta


# ---------------------------------------------------------------------------
# residual_dataframe
# ---------------------------------------------------------------------------

def test_residual_dataframe_shape(sample_data):
    y_true, y_pred, meta = sample_data
    df = residual_dataframe(y_true, y_pred, meta)
    assert len(df) == len(y_true)
    for col in ["actual", "predicted", "residual", "abs_error"]:
        assert col in df.columns


def test_residual_dataframe_abs_error_non_negative(sample_data):
    y_true, y_pred, meta = sample_data
    df = residual_dataframe(y_true, y_pred, meta)
    assert (df["abs_error"] >= 0).all()


def test_residual_definition(sample_data):
    y_true, y_pred, meta = sample_data
    df = residual_dataframe(y_true, y_pred, meta)
    np.testing.assert_allclose(
        df["residual"].values,
        df["actual"].values - df["predicted"].values,
    )


# ---------------------------------------------------------------------------
# by_group
# ---------------------------------------------------------------------------

def test_by_group_returns_dataframe(sample_data):
    y_true, y_pred, meta = sample_data
    resid = residual_dataframe(y_true, y_pred, meta)
    result = by_group(resid, "employment_type")
    assert isinstance(result, pd.DataFrame)
    assert "mae" in result.columns
    assert "n" in result.columns


def test_by_group_mae_positive(sample_data):
    y_true, y_pred, meta = sample_data
    resid = residual_dataframe(y_true, y_pred, meta)
    result = by_group(resid, "employment_type")
    assert (result["mae"] >= 0).all()


def test_by_group_n_sums_to_total(sample_data):
    """Total row count across groups must equal total predictions."""
    y_true, y_pred, meta = sample_data
    resid = residual_dataframe(y_true, y_pred, meta)
    result = by_group(resid, "employment_type", min_rows=1)
    assert result["n"].sum() == len(y_true)


# ---------------------------------------------------------------------------
# by_salary_quartile
# ---------------------------------------------------------------------------

def test_by_salary_quartile_has_four_rows(sample_data):
    y_true, y_pred, meta = sample_data
    resid = residual_dataframe(y_true, y_pred, meta)
    result = by_salary_quartile(resid)
    assert len(result) == 4


def test_by_salary_quartile_n_sums_to_total(sample_data):
    y_true, y_pred, meta = sample_data
    resid = residual_dataframe(y_true, y_pred, meta)
    result = by_salary_quartile(resid)
    assert result["n"].sum() == len(y_true)


# ---------------------------------------------------------------------------
# largest_errors
# ---------------------------------------------------------------------------

def test_largest_errors_count(sample_data):
    y_true, y_pred, meta = sample_data
    resid = residual_dataframe(y_true, y_pred, meta)
    top = largest_errors(resid, n=5)
    assert len(top) == 5


def test_largest_errors_sorted_descending(sample_data):
    y_true, y_pred, meta = sample_data
    resid = residual_dataframe(y_true, y_pred, meta)
    top = largest_errors(resid, n=10)
    assert list(top["abs_error"]) == sorted(top["abs_error"].tolist(), reverse=True)


def test_largest_errors_all_non_negative(sample_data):
    y_true, y_pred, meta = sample_data
    resid = residual_dataframe(y_true, y_pred, meta)
    top = largest_errors(resid, n=10)
    assert (top["abs_error"] >= 0).all()


# ---------------------------------------------------------------------------
# run_error_analysis (integration)
# ---------------------------------------------------------------------------

def test_run_error_analysis_returns_all_keys(sample_data, tmp_path, monkeypatch):
    import project2.src.ml.evaluation.error_analysis as ea_mod
    monkeypatch.setattr(ea_mod, "FIGURES_DIR", tmp_path)
    y_true, y_pred, meta = sample_data
    result = run_error_analysis(y_true, y_pred, meta, figures=False)
    for key in ["resid_df", "by_category", "by_quartile", "by_employment", "top_errors"]:
        assert key in result
