import numpy as np

from src.project3.evaluation.metrics import best_threshold, evaluate


def test_perfect_scores():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    t = best_threshold(y, s)
    assert t == 0.8
    assert evaluate(y, s, t) == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "roc_auc": 1.0}


def test_single_class_skips_auc():
    assert "roc_auc" not in evaluate(np.array([1, 1]), np.array([0.6, 0.7]), 0.5)
