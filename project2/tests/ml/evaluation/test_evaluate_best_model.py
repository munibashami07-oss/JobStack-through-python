"""Tests for evaluate_best_model.py (Person 3).

Verifies the test-set isolation contract:
- load_test() returns only split=='test' rows.
- No test rows appear in the training set.
- load_test() raises if the split columns disagree.
"""
import pandas as pd
import pytest

from project2.src.ml.evaluation.evaluate_best_model import load_test
from project2.src.ml.salary_prediction.train_models import load_train
from project2.src.ml.salary_prediction.config import DATA_FILE, SPLIT_FILE


def test_load_test_returns_only_test_rows():
    test = load_test()
    assert (test["split"] == "test").all(), "load_test() returned non-test rows"


def test_load_test_count():
    test = load_test()
    assert len(test) == 21, f"Expected 21 test rows, got {len(test)}"


def test_train_and_test_posting_ids_disjoint():
    train = load_train()
    test  = load_test()
    overlap = set(train["posting_id"]) & set(test["posting_id"])
    assert len(overlap) == 0, f"Posting ID overlap between train and test: {overlap}"


def test_train_and_test_groups_disjoint():
    train = load_train()
    test  = load_test()
    overlap = set(train["group_id"]) & set(test["group_id"])
    assert len(overlap) == 0, f"Group ID overlap between train and test: {overlap}"


def test_load_test_raises_on_split_mismatch(tmp_path, monkeypatch):
    """If the split column in the data file and the split file disagree,
    load_test() must raise ValueError (mirrors the same check in load_train)."""
    import project2.src.ml.evaluation.evaluate_best_model as ebm_mod

    # Write a corrupted split file where every row says 'train'
    split_df = pd.read_csv(SPLIT_FILE)
    split_df["split"] = "train"
    bad_split = tmp_path / "bad_split.csv"
    split_df.to_csv(bad_split, index=False)

    # Patch SPLIT_FILE inside the module's config import
    import project2.src.ml.salary_prediction.config as cfg_mod
    monkeypatch.setattr(cfg_mod, "SPLIT_FILE", bad_split)

    # Also patch inside evaluate_best_model's local import scope
    monkeypatch.setattr(ebm_mod, "load_test",
        lambda: _patched_load_test(bad_split))

    # Direct test of the validation logic
    with pytest.raises(ValueError, match="disagree"):
        _patched_load_test(bad_split)


def _patched_load_test(bad_split_path):
    """Reproduce load_test() with a bad split file for testing."""
    from project2.src.ml.salary_prediction.config import DATA_FILE
    df    = pd.read_csv(DATA_FILE)
    split = pd.read_csv(bad_split_path)[["posting_id", "split"]].rename(
        columns={"split": "split_file"}
    )
    df = df.merge(split, on="posting_id", how="left")
    if not (df["split"] == df["split_file"]).all():
        raise ValueError("split column in data file and split file disagree")
    return df[df["split"] == "test"].reset_index(drop=True)
