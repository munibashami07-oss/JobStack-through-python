"""Metrics shared by every model, so the comparison is fair."""
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def best_threshold(y_true, scores):
    """F1-maximising cut-off. Use on VALIDATION data only."""
    return float(max(np.unique(scores), key=lambda t: f1_score(y_true, scores >= t, zero_division=0)))


def evaluate(y_true, scores, threshold):
    predicted = scores >= threshold
    result = {
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "false_positives": int((predicted & (y_true == 0)).sum()),
        "false_negatives": int((~predicted & (y_true == 1)).sum()),
    }
    result["roc_auc"] = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else float("nan")
    return result


def f1_interval(y_true, scores, threshold, groups, repeats=1000, seed=42):
    """95% bootstrap interval for F1, resampling whole jobs (pairs of one job are related)."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    values = []
    for _ in range(repeats):
        idx = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        values.append(f1_score(y_true[idx], scores[idx] >= threshold, zero_division=0))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)
