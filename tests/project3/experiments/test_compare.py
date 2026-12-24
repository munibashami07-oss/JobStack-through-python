import numpy as np

from src.project3.evaluation.compare_baselines import compare


def test_error_counts():
    y = np.array([0, 1, 1])
    row = compare(y, {"m": np.array([0.9, 0.8, 0.1])})[0]
    assert row["examples"] == 3
    assert row["false_positives"] == 1
    assert row["false_negatives"] == 0
