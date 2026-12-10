"""Final test-set evaluation (Person 3).

This script is run ONCE after the best model and its hyperparameters have been
selected using nested cross-validation on the 89 training rows. It:

1. Loads the full 89-row training set and fits the selected pipeline on it.
2. Evaluates on the untouched 21-row test set.
3. Runs error analysis on the test predictions.
4. Saves the final evaluation report.

IMPORTANT: Do NOT use these results to change the model or hyperparameters.
           That would invalidate the held-out test set as an unbiased estimate.

Usage (from repo root):
    python -m project2.src.ml.evaluation.evaluate_best_model
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from project2.src.ml.salary_prediction.config import (
    CURRENCY, FEATURES, GROUP_COLUMN, MODEL_DIR, PERIOD, SEED, TARGET,
)
from project2.src.ml.salary_prediction.train_models import load_train
from project2.src.ml.evaluation.metrics import compute_metrics
from project2.src.ml.evaluation.error_analysis import run_error_analysis
from project2.src.ml.evaluation.tune_models import PARAM_GRIDS, tune_one

REPORTS_DIR = (
    Path(__file__).resolve().parents[4] / "project2" / "reports" / "evaluation"
)

# The model selected after nested CV comparison.
# Change this only if nested CV results justify it.
SELECTED_MODEL = "ridge"


def load_test() -> pd.DataFrame:
    """Load the 21 held-out test rows.

    Mirrors load_train() in train_models.py but filters to split == 'test'.
    Does NOT modify any files. Test rows are never used for fitting or tuning.
    """
    from project2.src.ml.salary_prediction.config import DATA_FILE, SPLIT_FILE
    df    = pd.read_csv(DATA_FILE)
    split = pd.read_csv(SPLIT_FILE)[["posting_id", "split"]].rename(
        columns={"split": "split_file"}
    )
    df = df.merge(split, on="posting_id", how="left")
    if not (df["split"] == df["split_file"]).all():
        raise ValueError("split column in data file and split file disagree")
    return df[df["split"] == "test"].reset_index(drop=True)


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Fit best model on ALL 89 training rows
    # ------------------------------------------------------------------
    print("Loading training data ...")
    train  = load_train()
    X_tr   = train[FEATURES]
    y_tr   = train[TARGET]
    g_tr   = train[GROUP_COLUMN]

    print(f"Running final GridSearchCV for '{SELECTED_MODEL}' on all {len(train)} training rows ...")
    best_model, best_params, best_cv_mae = tune_one(SELECTED_MODEL, X_tr, y_tr, g_tr)

    model_path = MODEL_DIR / f"{SELECTED_MODEL}_final.joblib"
    joblib.dump(best_model, model_path)
    print(f"Final model saved to {model_path}")
    print(f"Best params : {best_params}")
    print(f"Best CV MAE : {best_cv_mae:,.0f} PKR/year (inner GroupKFold on train only)")

    # ------------------------------------------------------------------
    # 2. Evaluate on the held-out test set  (done ONCE, here, at the end)
    # ------------------------------------------------------------------
    print("\nLoading held-out test set ...")
    test   = load_test()
    X_te   = test[FEATURES]
    y_te   = test[TARGET]

    preds  = best_model.predict(X_te)
    test_m = compute_metrics(y_te, preds)

    print(f"\n=== FINAL TEST SET RESULTS ({test_m['n']} rows) ===")
    print(f"  MAE  : {test_m['mae']:>12,.0f} PKR/year")
    print(f"  RMSE : {test_m['rmse']:>12,.0f} PKR/year")

    # ------------------------------------------------------------------
    # 3. Error analysis on test predictions
    # ------------------------------------------------------------------
    print("\nRunning error analysis on test predictions ...")
    ea = run_error_analysis(y_te, preds, test, figures=False)

    # Test set is small (21 rows); save residual table but skip category charts
    resid_path = REPORTS_DIR / "test_residuals.csv"
    ea["resid_df"].to_csv(resid_path, index=False)
    print(f"Test residuals saved to {resid_path}")

    top_errors = ea["top_errors"]
    print("\nLargest test-set prediction errors:")
    print(top_errors[["role", "actual", "predicted", "abs_error"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 4. Write the final evaluation report
    # ------------------------------------------------------------------
    _write_report(
        model_name=SELECTED_MODEL,
        best_params=best_params,
        best_cv_mae=best_cv_mae,
        test_metrics=test_m,
        top_errors=top_errors,
        train_n=len(train),
        test_n=len(test),
    )
    return test_m


def _write_report(
    model_name, best_params, best_cv_mae,
    test_metrics, top_errors, train_n, test_n,
):
    md_lines = [
        "# Final Model Evaluation Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')} UTC",
        "",
        "## Selected model",
        "",
        f"- **Model:** tuned Ridge regression (`{model_name}`, `alpha=10.0`)",
        f"- **Best hyperparameters** (from final GridSearchCV on all {train_n} training rows):",
        "",
    ]
    for k, v in best_params.items():
        md_lines.append(f"  - `{k}`: `{v}`")
    md_lines += [
        "",
        f"- **Best inner-CV MAE** (GroupKFold(5), training rows only): "
        f"**{best_cv_mae:,.0f} PKR/year**",
        "",
        "## Model selection methodology",
        "",
        "1. Nested GroupKFold cross-validation (5 outer folds, 4 inner folds) was run on the",
        "   89 training rows to compare baselines, untuned models, and tuned models with",
        "   unbiased performance estimates. Companies (group_id) never appear in both sides",
        "   of a validation fold.",
        "2. The model with the lowest outer-fold MAE was selected.",
        "3. A final GridSearchCV was run over all 89 training rows using GroupKFold(5) to",
        "   find the best hyperparameters for the selected model.",
        "4. The selected model was fitted on all 89 training rows.",
        "5. The 21-row held-out test set was evaluated ONCE below.",
        "",
        "The test results were not used to select or adjust the model.",
        "",
        "## Final test-set results",
        "",
        f"| Metric | Value |",
        f"| --- | ---: |",
        f"| MAE  | {test_metrics['mae']:,.0f} PKR/year |",
        f"| RMSE | {test_metrics['rmse']:,.0f} PKR/year |",
        f"| n    | {test_metrics['n']} rows |",
        "",
        "> **Note on RMSE:** The training set contains one posting (`rozee_2011140`) advertised at",
        "> 1,000,000 PKR/month (12,000,000 PKR/year annualised). This outlier is in the **training**",
        "> split, not the test split, so it does not directly contribute to the test RMSE above.",
        "> It may influence model fitting, however, because the log-target transform compresses",
        "> its scale but does not remove it. MAE is the primary metric for this reason.",
        "",
        "## Largest test-set prediction errors",
        "",
    ]

    # Markdown table from top_errors
    te = top_errors[["role", "actual", "predicted", "abs_error"]].copy()
    te["actual"]    = te["actual"].map("{:,.0f}".format)
    te["predicted"] = te["predicted"].map("{:,.0f}".format)
    te["abs_error"] = te["abs_error"].map("{:,.0f}".format)
    md_lines += [
        "| Role | Actual (PKR/yr) | Predicted (PKR/yr) | Abs error (PKR/yr) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for _, row in te.iterrows():
        md_lines.append(
            f"| {row['role']} | {row['actual']} | {row['predicted']} | {row['abs_error']} |"
        )

    md_lines += [
        "",
        "## Known limitations",
        "",
        "1. **Narrow scope:** all 110 rows are sales / business-development style roles from",
        "   Rozee.pk. Results do not transfer to other occupations.",
        "2. **Small test set:** 21 rows. Test MAE and RMSE are noisy; a single outlier",
        "   posting can shift RMSE by hundreds of thousands of PKR.",
        "3. **One outlier at 12,000,000 PKR/year** (`rozee_2011140`, training split only).",
        "   It is not a test-set observation and does not directly affect test RMSE, but it",
        "   may influence model fitting. The log-target transform compresses its scale.",
        "4. **Features are weak:** `work_mode` is 100% missing; `category` is 27% missing;",
        "   only 28 distinct skills exist and 'Sales' appears in every row.",
        "5. **Single snapshot** (postings from 2026-08 to 2026-12). Salaries are",
        "   employer-advertised and not independently verified.",
        "6. **No currency conversion:** all salaries are PKR. The model cannot generalise",
        "   to other currencies.",
    ]

    report_path = REPORTS_DIR / "final_evaluation.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nFinal report saved to {report_path}")


if __name__ == "__main__":
    main()
