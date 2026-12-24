"""Compare the baseline and the model on the SAME examples with the SAME metrics.

Run from the project root:  python -m src.project3.evaluation.compare_baselines
Uses VALIDATION data. The test set is used once, at the very end.
"""
import csv
from pathlib import Path

from src.project3.evaluation.metrics import best_threshold, evaluate
from src.project3.experiments.demo_data import load_demo_data
from src.project3.experiments.smoke_test import train_and_score

OUTPUT = Path("reports/project3/experiments/model_comparison.csv")
# Temporary settings (best smoke-test trial). Replace after the full Optuna study.
PARAMS = {"hidden_size": 128, "learning_rate": 0.004138, "batch_size": 64, "weight_decay": 2.09e-05}


def error_counts(y_true, scores, threshold):
    predicted = scores >= threshold
    return {
        "false_positives": int(((predicted == 1) & (y_true == 0)).sum()),
        "false_negatives": int(((predicted == 0) & (y_true == 1)).sum()),
    }


def compare(y_true, scores_by_model):
    rows = []
    for name, scores in scores_by_model.items():
        threshold = best_threshold(y_true, scores)
        row = {"model": name, "data": "SYNTHETIC", "split": "validation", "examples": len(y_true)}
        row.update({k: round(v, 3) for k, v in evaluate(y_true, scores, threshold).items()})
        row.update(error_counts(y_true, scores, threshold))
        rows.append(row)
    return rows


def main():
    (x_train, y_train), (x_val, y_val) = load_demo_data()
    rows = compare(y_val, {
        "baseline-required-overlap": x_val[:, 0],
        "stand-in-mlp": train_and_score(PARAMS, x_train, y_train, x_val),
    })
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
