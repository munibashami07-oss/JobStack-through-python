# Salary prediction: candidate models (Person 2)

Handoff from Person 2 to Person 3. All numbers are cross-validated on the **89 training rows only**.
The 21 test rows were not used for fitting, tuning or metrics.

## Data and target
- Data: `project2/data/prepared/salary_training_data.csv`, split from `project2/data/splits/salary_split.csv` (group split by company, seed 42).
- Target: `salary_target`, annual PKR (monthly x 12). Sales / business-development postings from Rozee.pk only.
- Features used: `role`, `category`, `city`, `employment_type`, `experience_years`, `n_skills`, `skills`.
- Dropped: `work_mode` (100% missing), `country` (constant), and all metadata / leakage columns listed in the feature dictionary.

## Pipeline (same preprocessing for every model)
- Categorical: constant "missing" imputation, then one-hot encoding. Values seen fewer than 5 times are pooled (most roles appear once). Unseen values at prediction time are handled safely.
- Numeric: median imputation with a missing-indicator (Ridge also scales).
- Skills: `SkillsMultiHot(min_count=5)` from Person 1, vocabulary learned on training folds only.
- Target: models learn `log1p(salary)` and predictions are converted back to PKR, because salary is right-skewed.
- Everything that learns from data sits inside one scikit-learn `Pipeline`, so cross-validation never leaks.

## Models
| Name | Setup |
| --- | --- |
| `baseline_global_median` | Median of training salaries |
| `baseline_category_median` | Median per `category`, global median if fewer than 5 rows or unseen |
| `ridge` | `Ridge(alpha=10)`, scaled numerics |
| `random_forest` | 300 trees, `min_samples_leaf=3`, `random_state=42` |
| `gradient_boosting` | 150 trees, `learning_rate=0.05`, `max_depth=2`, `subsample=0.8`, `random_state=42` |

Hyperparameters were set once and not tuned. Tuning is Person 3's job.

## Cross-validation results
Method: `GroupKFold(5)`, groups = company (`group_id`), out-of-fold predictions. Units: PKR per year.

| Model | MAE | RMSE | MAE std across folds |
| --- | ---: | ---: | ---: |
| ridge | 636,073 | 1,398,680 | 453,586 |
| gradient_boosting | 639,544 | 1,434,305 | 458,816 |
| random_forest | 667,923 | 1,456,965 | 471,712 |
| baseline_global_median | 739,820 | 1,498,356 | 448,439 |
| baseline_category_median | 781,618 | 1,536,090 | 403,636 |

## Reading the results honestly
- The models improve on the median baseline only slightly (MAE about 14% lower for Ridge). The fold-to-fold spread (about 450,000 PKR) is as large as the gaps between models, so **the ranking of the three models is not reliable**.
- RMSE is dominated by the one posting at 1,000,000 PKR/month (12,000,000/year). Use MAE as the main metric, and report RMSE with that caveat.
- The category median baseline is worse than the global median, which shows how little signal a single feature has with this data.

## Limits (from the data handoff, still true)
1. All rows are sales-type roles; results do not transfer to other occupations.
2. Only 110 usable rows (37% of 298 scraped), 89 for training; the 21-row test set will give noisy metrics.
3. Salaries are employer-advertised, not verified, from one snapshot (2026-08 to 2026-12).
4. `employment_type` mixes contract types and shift labels; `city` includes "Multiple Cities".
5. Only 28 distinct skills, "Sales" is in every row, so skill features are weak.
6. Estimates are demonstrations of the method, not reliable salary advice.

## How Person 3 uses this
Train and save (from the repo root):
```
python -m project2.src.ml.salary_prediction.train_models
```
Models are saved to `project2/models/salary/<name>.joblib` with a `<name>.json` describing config, features, seed and CV scores.

Load and evaluate:
```python
import joblib, pandas as pd
from project2.src.ml.salary_prediction.config import FEATURES, TARGET
from project2.src.ml.salary_prediction.train_models import load_train

model = joblib.load("project2/models/salary/ridge.joblib")   # a full Pipeline
train = load_train()
preds = model.predict(train[FEATURES])
```
- Use `GroupKFold` with `group_id` for any tuning; use only `split == "train"` rows.
- Evaluate on the test rows once, at the end.
- Single predictions: `predict_salary({...}, model_name="ridge")` in `project2/src/ml/salary_prediction/predict.py`. `role` is required; other fields are optional.

## Tests
`python -m pytest project2/tests/ml/salary_prediction -q` covers the baseline fallback, fitting and predicting for all three models, unseen categories, saving and loading, and invalid input.

## Baseline MAE reconciliation (B8)

Three different numbers appear for `baseline_global_median` across the codebase.
They are all correct but measure different things:

| Value (PKR/year) | Source file | Method | sklearn version |
| ---: | --- | --- | --- |
| **739,820** | `model_candidates.md` (this file) | `cv_scores()` → `cross_val_predict` → MAE pooled over all 89 OOF predictions at once | 1.8.0 |
| **720,894** | `reports/evaluation/model_comparison.csv` | `nested_cv_scores()` → mean of 5 per-fold MAEs (each fold MAE computed separately) | 1.8.0 |
| **737,953** | Reported rerun (not committed) | Same code as model_comparison.csv | **1.9.1** |

**Why pooled ≠ mean-of-folds:**
`cv_scores` computes `mean(|y_i − yhat_i|)` over all 89 rows at once.
`nested_cv_scores` computes `(1/5) × Σ_k mean_k(|y_i − yhat_i|)`.
GroupKFold creates unequal fold sizes (73 companies, 5 folds).
The unweighted fold average gives equal weight to each fold regardless of size,
while the pooled estimate gives equal weight to each row.
On this dataset the two diverge by ~19,000 PKR/year.

**Why 1.9.1 ≠ 1.8.0 on the same method:**
GroupKFold's internal group-to-fold assignment changed between minor versions
(different sort stability). With only 73 groups and 5 folds the group boundary
lands differently, shifting the fold-level MAEs and therefore their mean.

The committed `model_comparison.csv` was produced under sklearn 1.8.0 and is
reproduced exactly when that version is used.
