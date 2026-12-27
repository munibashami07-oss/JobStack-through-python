# JobStack — Project 2 (scikit-learn salary prediction)

Everything for Project 2 lives in this folder inside the existing JobStack repo.

Project 1 data stays in `data/transformed/` and is never modified.

## Layout

```
project2/
  src/ml/
    data_preparation/   Person 1 — Rozee.pk data preparation
    salary_prediction/  Person 2 — Ridge, RF, GBM pipelines + baselines
    evaluation/         Person 3 — nested CV, tuning, error analysis, test evaluation
    job_fit/            Person 4 — job fit
  tests/ml/             unit + integration tests per component
  data/                 prepared CSVs and split manifest (never raw data)
  models/salary/        saved .joblib and .json metadata
  reports/
    data_preparation/   feature dictionary, audit
    salary_prediction/  Person 2 CV results (model_candidates.md)
    evaluation/         nested CV comparison, final report, figures
    verification/       Part A verification notes
```

## Python environment

```
Python  3.11.4
scikit-learn  1.8.0    (the committed CV numbers reproduce exactly under this version)
numpy         1.26.4
pandas        3.0.3
joblib        1.5.3
matplotlib    3.11.0
```

> **Important:** Running under scikit-learn 1.9.1 gives different CV numbers
> (baseline_global_median 737,953 vs committed 720,894) because GroupKFold
> fold assignment changed between minor versions on small datasets.
> Stay on 1.8.0, the version the saved model was fitted with.
>
> The scikit-learn version alone is not enough to reproduce the CV table. With scikit-learn 1.8.0,
> numpy 2.5.4, pandas 3.0.6 and Python 3.12, Ridge CV MAE is 638,119 (committed 634,125) and nested
> tuned Ridge is 682,924 (committed 625,502). Ridge still has the lowest CV MAE, and the saved
> `ridge_final.joblib` still gives the committed test MAE of 361,052.

Install the ML dependencies (from repo root):

```bash
pip install scikit-learn==1.8.0 numpy==1.26.4 pandas==3.0.3 \
            joblib==1.5.3 matplotlib==3.11.0
```

## Run order

Run all commands from the **repo root** (`JobStack-through-python/`).

### 1. Prepare data (Person 1 — already done)

```bash
python -m project2.src.ml.data_preparation.prepare_salary_data
```

Outputs: `project2/data/prepared/salary_training_data.csv`,
`project2/data/splits/salary_split.csv`.

### 2. Train candidate models (Person 2 — already done)

```bash
python -m project2.src.ml.salary_prediction.train_models
```

Saves `models/salary/ridge.joblib`, `random_forest.joblib`, `gradient_boosting.joblib`
plus a `.json` metadata file for each.

### 3. Run nested CV comparison (Person 3)

```bash
python -m project2.src.ml.evaluation.cross_validation
```

Outputs `reports/evaluation/model_comparison.csv`.

### 4. Save final model (Person 3)

```bash
python -m project2.src.ml.evaluation.save_final_model
```

Tunes Ridge on the 89 training rows and saves `models/salary/ridge_final.joblib`
and `ridge_final.json`.  **Never loads the 21 test rows.**

### 5. Run tuning across all three models (Person 3)

```bash
python -m project2.src.ml.evaluation.tune_models
```

Outputs `reports/evaluation/tuning_results.json`.

### 6. Baseline test score (Person 3 — reference only)

```bash
python -m project2.src.ml.evaluation.baseline_test_score
```

Outputs `reports/evaluation/baseline_test_score.json`.
**No model decision depends on this number.**

### 7. Test evaluation — run ONCE only

```bash
# Guarded: will refuse if test_evaluation_log.json already has an entry
python -m project2.src.ml.evaluation.evaluate_best_model

# Override only if you genuinely need to re-evaluate (e.g. environment change)
python -m project2.src.ml.evaluation.evaluate_best_model --force
```

**Expected results (committed):**

| Metric | Value |
|---|---|
| Split | 89 train / 21 test, by company (GroupShuffleSplit, seed 42) |
| Test MAE | **361,052 PKR/year** |
| Test RMSE | **572,801 PKR/year** |
| n (test) | 21 rows |

### 8. Generate test-set figures

```bash
python -m project2.src.ml.evaluation.generate_test_figures
```

Reads the saved `test_residuals.csv` — does not re-evaluate the test set.

### 9. Run all tests

```bash
python -m pytest project2/tests -q
```

## Live prediction example

```python
from project2.src.ml.salary_prediction.predict import predict_salary

# Default model is ridge_final (the committed final model)
result = predict_salary({
    "role": "Sales Executive",
    "city": "Lahore",
    "experience_years": 2,
    "skills": ["Communication", "CRM"],
})
# {"estimate": 430000, "currency": "PKR", "period": "year",
#  "model": "ridge_final", "note": "..."}
```

You can also pass any of: `category`, `employment_type`, `n_skills`.
All fields except `role` are optional.

## Why no stratify / class balance / confusion matrix?

This is a **regression** problem: `salary_target` is a continuous variable
(annual PKR). There are no classes, no positive/negative labels, and no
confusion matrix. The evaluation metrics are MAE and RMSE. The train/test
split uses `GroupShuffleSplit` by company name (not stratified by salary
value) to prevent the same employer from appearing in both splits.

## Limitations

1. All 110 rows are sales/business-development roles from Rozee.pk.
   Results do not transfer to other occupations.
2. Only 21 test rows — MAE and RMSE are noisy.
3. One outlier at 12,000,000 PKR/year inflates RMSE; use MAE as the primary metric.
4. Skills are weak features (only 28 distinct, "Sales" in every row).
5. Single snapshot (2026-08 to 2026-12); salaries are employer-advertised.
