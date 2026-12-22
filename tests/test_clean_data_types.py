"""Tests for Task 4: explicit type coercion and row-count stats in clean_data.py."""
import math

import numpy as np
import pandas as pd
import pytest

from src.transformation.clean_data import (
    CleaningStats,
    clean_dataset,
    clean_dataset_with_stats,
    handle_missing_values,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_df(**overrides):
    base = {
        "posting_id": "1",
        "source": "remotive",
        "title": "Data Analyst",
        "description": "Work with data",
        "city": "Lahore",
        "employment_type": "full_time",
        "work_mode": "remote",
        "salary_min": None,
        "salary_max": None,
        "posted_at": None,
        "tags": None,
    }
    base.update(overrides)
    return pd.DataFrame([base])


# ---------------------------------------------------------------------------
# Task 4a: pd.to_numeric for salary
# ---------------------------------------------------------------------------

def test_salary_string_number_is_coerced_to_float():
    df = _make_df(salary_min="50000", salary_max="80000")
    cleaned = handle_missing_values(df)
    assert cleaned["salary_min"].iloc[0] == 50000.0
    assert cleaned["salary_max"].iloc[0] == 80000.0


def test_salary_non_numeric_string_becomes_nan_not_zero():
    df = _make_df(salary_min="competitive", salary_max="n/a")
    cleaned = handle_missing_values(df)
    assert math.isnan(cleaned["salary_min"].iloc[0])
    assert math.isnan(cleaned["salary_max"].iloc[0])
    # Must NOT be zero
    assert cleaned["salary_min"].iloc[0] != 0
    assert cleaned["salary_max"].iloc[0] != 0


def test_salary_none_stays_nan_not_zero():
    df = _make_df(salary_min=None, salary_max=None)
    cleaned = handle_missing_values(df)
    assert pd.isna(cleaned["salary_min"].iloc[0])
    assert pd.isna(cleaned["salary_max"].iloc[0])


def test_salary_numeric_value_preserved():
    df = _make_df(salary_min=30_000.0, salary_max=60_000.0)
    cleaned = handle_missing_values(df)
    assert cleaned["salary_min"].iloc[0] == 30_000.0
    assert cleaned["salary_max"].iloc[0] == 60_000.0


# ---------------------------------------------------------------------------
# Task 4b: pd.to_datetime for posted_at
# ---------------------------------------------------------------------------

def test_posted_at_string_coerced_to_datetime():
    df = _make_df(posted_at="2024-05-15T10:00:00")
    cleaned = handle_missing_values(df)
    val = cleaned["posted_at"].iloc[0]
    assert pd.notna(val)
    assert val.year == 2024


def test_posted_at_invalid_string_becomes_nat_not_error():
    df = _make_df(posted_at="not-a-date")
    cleaned = handle_missing_values(df)
    assert pd.isna(cleaned["posted_at"].iloc[0])


def test_posted_at_none_stays_nat():
    df = _make_df(posted_at=None)
    cleaned = handle_missing_values(df)
    assert pd.isna(cleaned["posted_at"].iloc[0])


# ---------------------------------------------------------------------------
# Task 4c: CleaningStats and row counts
# ---------------------------------------------------------------------------

def test_cleaning_stats_dataclass_fields():
    s = CleaningStats(rows_input=10, rows_output=10)
    assert s.rows_input == 10
    assert s.rows_output == 10
    assert s.dropped == {}


def test_cleaning_stats_report_no_drops():
    s = CleaningStats(rows_input=5, rows_output=5)
    report = s.report()
    assert "5" in report
    assert "0" in report


def test_cleaning_stats_to_dict():
    s = CleaningStats(rows_input=100, rows_output=98, dropped={"bad_title": 2})
    d = s.to_dict()
    assert d["rows_input"] == 100
    assert d["rows_output"] == 98
    assert d["dropped"] == {"bad_title": 2}


def test_clean_dataset_with_stats_returns_tuple():
    n = 5
    rows = [{
        "posting_id": str(i),
        "source": "remotive",
        "title": f"Job {i}",
        "description": "Description",
        "city": "Lahore",
        "employment_type": "full_time",
        "work_mode": "remote",
        "salary_min": None,
        "salary_max": None,
        "posted_at": None,
        "tags": None,
    } for i in range(n)]
    df = pd.DataFrame(rows)
    result_df, stats = clean_dataset_with_stats(df)
    assert isinstance(stats, CleaningStats)
    assert stats.rows_input == n
    assert stats.rows_output == n
    assert stats.rows_input == stats.rows_output  # no rows dropped in this step


def test_clean_dataset_still_returns_dataframe():
    """Calling clean_dataset (not _with_stats) must still return a DataFrame."""
    df = _make_df()
    result = clean_dataset(df)
    assert isinstance(result, pd.DataFrame)
    assert "standardized_title" in result.columns


def test_row_counts_match_input():
    """Input and output row counts must be equal for valid data."""
    rows = [{
        "posting_id": str(i),
        "source": "arbeitnow",
        "title": f"Engineer {i}",
        "description": "Build stuff",
        "city": "Berlin",
        "employment_type": "full-time",
        "work_mode": "hybrid",
        "salary_min": float(i * 1000),
        "salary_max": float(i * 1000 + 500),
        "posted_at": "2024-01-01T00:00:00",
        "tags": None,
    } for i in range(1, 8)]
    df = pd.DataFrame(rows)
    _, stats = clean_dataset_with_stats(df)
    assert stats.rows_input == 7
    assert stats.rows_output == 7
