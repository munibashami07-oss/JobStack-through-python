"""Regenerate and save the final model on TRAIN rows only (Person 3 — B2).

Replaces evaluate_best_model.py's incidental model-saving with a dedicated,
audit-friendly script that:
  1. Tunes `SELECTED_MODEL` on the 89 training rows (never touches test rows).
  2. Saves `ridge_final.joblib` to models/salary/.
  3. Writes `ridge_final.json` with library versions, seed, features, best params,
     row count, and timestamp.

This script is safe to re-run when the library environment changes.
It DOES NOT evaluate the test set — that happened once and the results are in
final_evaluation.md. The test MAE (361,052) and RMSE (572,801) are left unchanged.

Usage (from repo root):
    python -m project2.src.ml.evaluation.save_final_model

Environment that produced the committed numbers (A2 evidence):
    scikit-learn 1.8.0, numpy 1.26.4, pandas 3.0.3, joblib 1.5.3, Python 3.11.4
The environment pin in requirements.txt now documents these versions.
Running under sklearn 1.9.1 gave baseline_global_median 737,953 (vs CSV 720,894),
confirming the committed files were produced under 1.8.0.  Stay on 1.8.0 to keep
the CV numbers comparable; if the environment is upgraded, re-run this script and
update model_comparison.csv and the CV line in final_evaluation.md, but do NOT
re-run evaluate_best_model.py.
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy
import pandas
import sklearn

from project2.src.ml.salary_prediction.config import (
    FEATURES, GROUP_COLUMN, MODEL_DIR, SEED, TARGET,
)
from project2.src.ml.salary_prediction.train_models import load_train
from project2.src.ml.evaluation.tune_models import PARAM_GRIDS, tune_one

SELECTED_MODEL = "ridge"   # must match evaluate_best_model.SELECTED_MODEL


def save_final_model() -> dict:
    """Fit and save the final model. Returns the metadata dict."""
    print("Loading training data (89 rows, never test rows) ...")
    train  = load_train()
    X      = train[FEATURES]
    y      = train[TARGET]
    groups = train[GROUP_COLUMN]

    print(f"Running final GridSearchCV for '{SELECTED_MODEL}' on {len(train)} training rows ...")
    best_model, best_params, best_cv_mae = tune_one(SELECTED_MODEL, X, y, groups)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"{SELECTED_MODEL}_final.joblib"
    joblib.dump(best_model, model_path)
    print(f"Saved: {model_path}")

    meta = {
        "model": f"{SELECTED_MODEL}_final",
        "selected_model": SELECTED_MODEL,
        "best_params": best_params,
        "best_cv_mae_pkr_year": best_cv_mae,
        "train_rows": int(len(train)),
        "features": list(FEATURES),
        "seed": SEED,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "library_versions": {
            "scikit_learn": sklearn.__version__,
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "joblib": joblib.__version__,
            "python": sys.version,
            "platform": platform.platform(),
        },
        "note": (
            "Model fitted on TRAIN rows only. Test-set evaluation (MAE 361,052 PKR/yr, "
            "RMSE 572,801 PKR/yr) was performed once and recorded in final_evaluation.md. "
            "Do not re-evaluate the test set without updating test_evaluation_log.json."
        ),
    }

    meta_path = MODEL_DIR / f"{SELECTED_MODEL}_final.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved: {meta_path}")

    print(f"\nBest params : {best_params}")
    print(f"Best CV MAE : {best_cv_mae:,.0f} PKR/year")
    print(f"sklearn     : {sklearn.__version__}")
    return meta


if __name__ == "__main__":
    save_final_model()
