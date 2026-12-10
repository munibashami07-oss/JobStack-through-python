"""Tests for metrics.py (Person 3)."""
import numpy as np
import pandas as pd
import pytest

from project2.src.ml.evaluation.metrics import compute_metrics, metrics_dataframe


# ---------------------------------------------------------------------------
# compute_metrics
# ---------------------------------------------------------------------------

def test_perfect_predictions():
    y = np.array([100_000.0, 200_000.0, 300_000.0])
    m = compute_metrics(y, y)
    assert m["mae"]  == 0.0
    assert m["rmse"] == 0.0
    assert m["n"]    == 3


def test_known_values():
    y_true = np.array([100_000.0, 200_000.0, 300_000.0])
    y_pred = np.array([110_000.0, 190_000.0, 310_000.0])
    # abs errors: 10k, 10k, 10k → MAE = 10k
    m = compute_metrics(y_true, y_pred)
    assert m["mae"]  == pytest.approx(10_000.0)
    assert m["rmse"] == pytest.approx(10_000.0)
    assert m["n"]    == 3


def test_rmse_larger_than_mae_for_unequal_errors():
    y_true = np.array([100_000.0, 200_000.0])
    y_pred = np.array([200_000.0, 200_000.0])
    # abs errors: 100k, 0 → MAE=50k, RMSE=sqrt(0.5)*100k≈70711
    m = compute_metrics(y_true, y_pred)
    assert m["rmse"] > m["mae"]


def test_single_sample():
    m = compute_metrics([500_000.0], [600_000.0])
    assert m["mae"]  == pytest.approx(100_000.0)
    assert m["rmse"] == pytest.approx(100_000.0)
    assert m["n"]    == 1


def test_accepts_pandas_series():
    y_true = pd.Series([1_000_000.0, 2_000_000.0])
    y_pred = pd.Series([1_100_000.0, 1_900_000.0])
    m = compute_metrics(y_true, y_pred)
    assert m["mae"] == pytest.approx(100_000.0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="same shape"):
        compute_metrics([1.0, 2.0], [1.0])


def test_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        compute_metrics([], [])


# ---------------------------------------------------------------------------
# metrics_dataframe
# ---------------------------------------------------------------------------

def test_metrics_dataframe_sorted_by_mae():
    rows = [
        {"model": "b", "mae": 200_000.0, "rmse": 300_000.0, "n": 10},
        {"model": "a", "mae": 100_000.0, "rmse": 150_000.0, "n": 10},
    ]
    df = metrics_dataframe(rows)
    assert list(df["model"]) == ["a", "b"]
    assert list(df.columns) == ["model", "mae", "rmse", "n"]
