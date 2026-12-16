"""Tests for project3/features/validate_dataset.py"""
import json
import pytest
import pandas as pd

from project3.features.validate_dataset import (
    check_required_columns,
    check_no_null_job_ids,
    check_no_duplicate_job_ids,
    check_split_values,
    check_no_group_leakage,
    check_label_distribution,
    check_no_duplicate_pairs,
    ValidationIssue,
)


def _make_df(**overrides):
    base = {
        "posting_id": ["j1", "j2", "j3"],
        "job_skills_norm": ['["Python"]', '["SQL"]', '["React"]'],
        "job_exp_years": [2.0, 3.0, None],
        "job_exp_band": ["junior", "junior", "unknown"],
        "job_vec": ['[1,0,0]', '[0,1,0]', '[0,0,1]'],
        "split": ["train", "val", "test"],
        "job_group_id": ["acme", "beta", "gamma"],
    }
    base.update(overrides)
    return pd.DataFrame(base)


# ---------------------------------------------------------------------------
# check_required_columns
# ---------------------------------------------------------------------------

def test_all_required_columns_present():
    df = _make_df()
    issues = check_required_columns(df, ["posting_id", "split"])
    assert all(i.severity != "error" for i in issues)


def test_missing_column_is_error():
    df = _make_df()
    issues = check_required_columns(df, ["posting_id", "nonexistent_col"])
    assert any(i.severity == "error" for i in issues)


# ---------------------------------------------------------------------------
# check_no_null_job_ids
# ---------------------------------------------------------------------------

def test_no_null_ids_passes():
    df = _make_df()
    assert check_no_null_job_ids(df) == []


def test_null_id_is_error():
    df = _make_df(posting_id=["j1", None, "j3"])
    issues = check_no_null_job_ids(df)
    assert any(i.severity == "error" for i in issues)


# ---------------------------------------------------------------------------
# check_no_duplicate_job_ids
# ---------------------------------------------------------------------------

def test_unique_ids_pass():
    df = _make_df()
    assert check_no_duplicate_job_ids(df) == []


def test_duplicate_id_is_warning():
    df = _make_df(posting_id=["j1", "j1", "j3"])
    issues = check_no_duplicate_job_ids(df)
    assert any(i.severity == "warning" for i in issues)


# ---------------------------------------------------------------------------
# check_split_values
# ---------------------------------------------------------------------------

def test_valid_splits_pass():
    df = _make_df()
    assert check_split_values(df) == []


def test_invalid_split_is_error():
    df = _make_df(split=["train", "holdout", "test"])
    issues = check_split_values(df)
    assert any(i.severity == "error" for i in issues)


def test_unassigned_split_is_warning():
    df = _make_df(split=["train", "unassigned", "test"])
    issues = check_split_values(df)
    assert any(i.severity == "warning" for i in issues)


# ---------------------------------------------------------------------------
# check_no_group_leakage
# ---------------------------------------------------------------------------

def test_no_leakage_passes():
    df = _make_df()
    assert check_no_group_leakage(df) == []


def test_leakage_is_error():
    # 'acme' appears in both train and val
    df = _make_df(
        split=["train", "val", "test"],
        job_group_id=["acme", "acme", "gamma"],
    )
    issues = check_no_group_leakage(df)
    assert any(i.severity == "error" for i in issues)


def test_empty_string_group_allowed_in_multiple_splits():
    # Empty-string groups (no company name) may appear in multiple splits.
    df = _make_df(
        split=["train", "val", "test"],
        job_group_id=["", "", "gamma"],
    )
    issues = check_no_group_leakage(df)
    # Should not raise an error for the empty group
    assert all(i.check != "group_leakage" for i in issues)


# ---------------------------------------------------------------------------
# check_label_distribution
# ---------------------------------------------------------------------------

def test_balanced_demo_passes():
    records = [
        {"label": 1, "is_synthetic": True},
        {"label": 1, "is_synthetic": True},
        {"label": 0, "is_synthetic": True},
        {"label": 0, "is_synthetic": True},
    ]
    issues = check_label_distribution(records)
    assert not any(i.severity == "error" for i in issues)


def test_extreme_imbalance_is_warning():
    records = [{"label": 1, "is_synthetic": True}] * 10 + [{"label": 0, "is_synthetic": True}]
    issues = check_label_distribution(records)
    assert any(i.severity == "warning" and i.check == "label_imbalance" for i in issues)


def test_non_synthetic_flag_is_error():
    records = [{"label": 1, "is_synthetic": False}]
    issues = check_label_distribution(records)
    assert any(i.severity == "error" and i.check == "synthetic_flag" for i in issues)


# ---------------------------------------------------------------------------
# check_no_duplicate_pairs
# ---------------------------------------------------------------------------

def test_unique_pairs_pass():
    records = [{"pair_id": "p1"}, {"pair_id": "p2"}]
    assert check_no_duplicate_pairs(records) == []


def test_duplicate_pair_id_is_error():
    records = [{"pair_id": "p1"}, {"pair_id": "p1"}]
    issues = check_no_duplicate_pairs(records)
    assert any(i.severity == "error" for i in issues)
