# Handoff note — Person 1 to Persons 2 and 3

**Status (read first):** real salary data is now available. The original 300-row Project 1
dataset has 0 reliable salary rows (`data_audit.md`), so a new source was scraped from
Rozee.pk (Apify actor `maximedupre/rozee-pk-jobs-scraper`, export dated 2026-12-07).

| Item | Value |
| --- | --- |
| Scraped postings | 298 (keyword "sales" only) |
| Usable for salary training | **110** (37%) |
| Excluded | 188, all `no_salary_text` (no published salary) |
| Currency / period | PKR, per month; target = annual (monthly x 12) |
| Salary type | a single published figure per posting (min = max), so no ranges |
| Split | group-split by company, seed 42: 89 train / 21 test |
| Distinct companies | 92 |

Only salaries the employer published are used. Rozee's hidden amounts (`isHidden`,
`hiddenMin/hiddenMax`) are never read.

## Files to use
| File | Use |
| --- | --- |
| `project2/data/prepared/salary_training_data.csv` | The 110 usable rows with features and `salary_target`. |
| `project2/data/splits/salary_split.csv` | `posting_id, group_id, split`. |
| `project2/data/prepared/preparation_summary.json` | Counts, target definition, exclusions. |
| `project2/reports/data_preparation/feature_dictionary.md` | Columns, types, missing-value strategy. |
| `project2/src/ml/data_preparation/features.py` | `SkillsMultiHot` (inside your Pipeline), column lists, `TARGET`, `GROUP_COLUMN`. |

`project2/data/mock/salary_mock_SYNTHETIC.csv` is random and is no longer needed. Never
report metrics from it.

## Contract
- Target: `salary_target` = annual midpoint in PKR.
- Never use as features: `posting_id, group_id, split, source, salary_*`.
- Person 3: use `group_id` with GroupKFold; only `split == "train"` rows for CV and tuning.
- Imputers and encoders belong inside your Pipeline, fitted on training folds only.

## Limits you must state in the report
1. **Narrow scope:** all rows are sales / business-development style roles. Results do not
   transfer to other occupations (accounting, software, teaching).
2. **Small test set:** 21 rows, so MAE/RMSE are noisy. Use cross-validation on train and
   report the spread.
3. **Skewed target with an outlier:** median 70,000 PKR/month, max 1,000,000 PKR/month (one
   posting). The outlier was kept; consider a log target or a robust metric and say which.
4. **`work_mode` is 100% missing** for this source. Drop it from the feature list.
5. **`category` is missing for 27%** (taken from Rozee's `industry`); `city` for 8%, and it
   includes values such as "Multiple Cities".
6. **`employment_type` is messy:** it mixes contract types with shift labels
   ("Full Time/Permanent", "First Shift (Day)").
7. **Skills are canonical names** from the Project 1 dictionary extractor (searched in the
   title, Rozee's own skill tags and the description). Mean 5.9 skills per posting, no row
   with zero skills, but only **28 distinct skills** (18 appear in at least 5 rows). "Sales"
   is present in all 110 rows (the scrape keyword was "sales"), so it carries no signal;
   "Communication" is in 101. Set a minimum frequency inside `SkillsMultiHot` or the
   Pipeline and expect weak skill features.
8. **Single snapshot** (postings dated 2026-08 to 2026-12). Salaries are stated by employers
   and are not verified.

## Reproduce
```
python -m project2.src.ml.data_preparation.rozee_import --input <rozee_export.json> --output project2/data/raw_new/rozee_jobs.csv
python -m project2.src.ml.data_preparation.audit_dataset --input project2/data/raw_new/rozee_jobs.csv --report project2/reports/data_preparation/data_audit_rozee.md
python -m project2.src.ml.data_preparation.prepare_salary_data --input project2/data/raw_new/rozee_jobs.csv
```
The raw export and `raw_new/` are not committed (third-party scraped content, public repo).
More keywords can be added by scraping them separately and passing several files to
`--input`; duplicate job ids are dropped.
