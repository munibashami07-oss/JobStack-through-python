"""Metrics shared by the baseline and the neural model (same code = fair comparison)."""
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def best_threshold(y_true, scores):
    """Pick the F1-maximising cut-off. Use on VALIDATION data only, never on test."""
    candidates = np.unique(scores)
    return float(max(candidates, key=lambda t: f1_score(y_true, scores >= t, zero_division=0)))


def evaluate(y_true, scores, threshold):
    predicted = scores >= threshold
    result = {
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "f1": f1_score(y_true, predicted, zero_division=0),
    }
    # ROC-AUC is undefined if only one class is present.
    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = roc_auc_score(y_true, scores)
    return {name: float(value) for name, value in result.items()}
