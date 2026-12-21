"""Fit MedianBaseline on train, score on test, write result (Person 3 — B3).

Purpose: provide a readable lower-bound comparison.  No model decision depends
on this number; it is labelled explicitly as a reference.

Usage (from repo root):
    python -m project2.src.ml.evaluation.baseline_test_score

Output: project2/reports/evaluation/baseline_test_score.json
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from project2.src.ml.salary_prediction.baseline import MedianBaseline
from project2.src.ml.salary_prediction.config import FEATURES, GROUP_COLUMN, TARGET
from project2.src.ml.salary_prediction.train_models import load_train
from project2.src.ml.evaluation.evaluate_best_model import load_test
from project2.src.ml.evaluation.metrics import compute_metrics

REPORTS_DIR = (
    Path(__file__).resolve().parents[4] / "project2" / "reports" / "evaluation"
)


def run_baseline_test_score() -> dict:
    """Fit MedianBaseline on train, evaluate on test.  Returns result dict."""
    train = load_train()
    test  = load_test()

    baseline = MedianBaseline()
    baseline.fit(train[FEATURES], train[TARGET])

    preds = baseline.predict(test[FEATURES])
    m = compute_metrics(test[TARGET], preds)

    result = {
        "label": "reference only — no model decision depends on this number",
        "model": "baseline_global_median",
        "fit_on": "train split (89 rows)",
        "evaluated_on": "test split (21 rows)",
        "mae_pkr_year": m["mae"],
        "rmse_pkr_year": m["rmse"],
        "n": m["n"],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "baseline_test_score.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Baseline test MAE : {m['mae']:,.0f} PKR/year")
    print(f"Ridge   test MAE  : 361,052 PKR/year  (from final_evaluation.md)")
    print(f"Written : {out_path}")
    return result


if __name__ == "__main__":
    run_baseline_test_score()
