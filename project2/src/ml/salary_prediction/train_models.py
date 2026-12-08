"""Train baseline + candidates on the TRAIN rows only and save them (Person 2).

Run from the repo root:
    python -m project2.src.ml.salary_prediction.train_models

The 21 held-out test rows are never loaded into a model or a metric here.
Final test evaluation belongs to Person 3.
"""
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict

from .baseline import MedianBaseline
from .config import (DATA_FILE, FEATURES, GROUP_COLUMN, MODEL_DIR, SEED, SPLIT_FILE,
                     TARGET, CURRENCY, PERIOD)
from .pipeline import candidate_models


def load_train():
    df = pd.read_csv(DATA_FILE)
    split = pd.read_csv(SPLIT_FILE)[["posting_id", "split"]].rename(columns={"split": "split_file"})
    df = df.merge(split, on="posting_id", how="left")
    if not (df["split"] == df["split_file"]).all():
        raise ValueError("split column in data and split file disagree")
    return df[df["split"] == "train"].reset_index(drop=True)


def cv_scores(model, X, y, groups, n_splits=5):
    """Out-of-fold MAE/RMSE in PKR/year, plus per-fold spread. Group = company."""
    cv = GroupKFold(n_splits=n_splits)
    pred = cross_val_predict(model, X, y, cv=cv, groups=groups)
    fold_mae = [float(np.mean(np.abs(y.iloc[te] - pred[te])))
                for _, te in cv.split(X, y, groups)]
    return {
        "mae": float(np.mean(np.abs(y - pred))),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "mae_fold_std": float(np.std(fold_mae)),
        "n": int(len(y)),
    }


def main():
    train = load_train()
    X, y, groups = train[FEATURES], train[TARGET], train[GROUP_COLUMN]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    models = {
        "baseline_global_median": MedianBaseline(),
        "baseline_category_median": MedianBaseline(segment_col="category", min_count=5),
        **candidate_models(),
    }
    rows = []
    for name, model in models.items():
        scores = cv_scores(model, X, y, groups)
        model.fit(X, y)
        path = MODEL_DIR / f"{name}.joblib"
        joblib.dump(model, path)
        meta = {
            "model": name, "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seed": SEED, "features": FEATURES, "target": TARGET,
            "target_unit": f"{CURRENCY} per {PERIOD}", "train_rows": scores["n"],
            "data_file": str(DATA_FILE.name), "cv": "GroupKFold(5) by group_id, train rows only",
            "cv_scores": scores, "params": str(model.get_params(deep=False)),
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        rows.append({"model": name, **scores})

    out = pd.DataFrame(rows).sort_values("rmse")
    pd.set_option("display.float_format", "{:,.0f}".format)
    print(f"\nCross-validated results (train rows only, {CURRENCY} per {PERIOD}):")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
