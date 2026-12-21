# Final Model Evaluation Report

Generated: 2026-12-10T19:11:00+00:00 UTC

## Selected model

- **Model:** tuned Ridge regression (`ridge`, `alpha=10.0`)
- **Best hyperparameters** (from final GridSearchCV on all 89 training rows):

  - `model__regressor__alpha`: `10.0`

- **Best inner-CV MAE** (GroupKFold(5), training rows only): **634,125 PKR/year**

> **Note (B2 — library version):** This number was produced under scikit-learn 1.8.0.
> Running the same code under sklearn 1.9.1 gives 634,630 PKR/year for this inner-CV
> step. The committed `ridge_final.joblib` was fitted under 1.8.0 (confirmed by the
> `_sklearn_version: "1.8.0"` string embedded in the pickle). See
> `reports/verification/verification_notes.md` A2 for full evidence.

## Model selection methodology

1. Nested GroupKFold cross-validation (5 outer folds, 4 inner folds) was run on the
   89 training rows to compare baselines, untuned models, and tuned models with
   unbiased performance estimates. Companies (group_id) never appear in both sides
   of a validation fold.
2. The model with the lowest outer-fold MAE was selected.
3. A final GridSearchCV was run over all 89 training rows using GroupKFold(5) to
   find the best hyperparameters for the selected model.
4. The selected model was fitted on all 89 training rows.
5. The 21-row held-out test set was evaluated ONCE below.

The test results were not used to select or adjust the model.

## Final test-set results

| Metric | Value |
| --- | ---: |
| MAE  | 361,052 PKR/year |
| RMSE | 572,801 PKR/year |
| n    | 21 rows |

**Reference — global median baseline on test set (label: reference only, no model decision depends on it):**
See `reports/evaluation/baseline_test_score.json` for the exact value.
Baseline test MAE = 408,571 PKR/year; Ridge MAE 361,052 PKR/year (~12% improvement).
The baseline was fitted on the 89 training rows and scored on the 21 test rows.

> **Note on RMSE:** The training set contains one posting (`rozee_2011140`) advertised at
> 1,000,000 PKR/month (12,000,000 PKR/year annualised). This outlier is in the **training**
> split, not the test split, so it does not directly contribute to the test RMSE above.
> It may influence model fitting, however, because the log-target transform compresses
> its scale but does not remove it. MAE is the primary metric for this reason.

## Largest test-set prediction errors

| Role | Actual (PKR/yr) | Predicted (PKR/yr) | Abs error (PKR/yr) |
| --- | ---: | ---: | ---: |
| Sales Assistant Manager | 2,400,000 | 524,108 | 1,875,892 |
| sales closers -Final Expense campaign | 1,800,000 | 527,917 | 1,272,083 |
| Sales Verification Specialist | 1,200,000 | 426,705 | 773,295 |
| SALES & MARKETING MANAGER – Logistics | 2,400,000 | 1,786,452 | 613,548 |
| Assistant Manager Sales (Commercial Vehicles) | 540,000 | 1,010,872 | 470,872 |
| Sales Officer | 840,000 | 507,743 | 332,257 |
| Client Relationships  Management | 1,200,000 | 870,116 | 329,884 |
| Disptach & Dispatch Sales Representative | 1,200,000 | 912,081 | 287,919 |
| Fashion Sales Executive | 1,080,000 | 815,357 | 264,643 |
| Sales Officer | 960,000 | 760,807 | 199,193 |

## Known limitations

1. **Narrow scope:** all 110 rows are sales / business-development style roles from
   Rozee.pk. Results do not transfer to other occupations.
2. **Small test set:** 21 rows. Test MAE and RMSE are noisy; a single outlier
   posting can shift RMSE by hundreds of thousands of PKR.
3. **One outlier at 12,000,000 PKR/year** (`rozee_2011140`, training split only).
   It is not a test-set observation and does not directly affect test RMSE, but it
   may influence model fitting. The log-target transform compresses its scale.
4. **Features are weak:** `work_mode` is 100% missing; `category` is 27% missing;
   only 28 distinct skills exist and 'Sales' appears in every row.
5. **Single snapshot** (postings from 2026-08 to 2026-12). Salaries are
   employer-advertised and not independently verified.
6. **No currency conversion:** all salaries are PKR. The model cannot generalise
   to other currencies.