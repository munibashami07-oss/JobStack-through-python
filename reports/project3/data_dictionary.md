# Data Dictionary — Project 3 Matching Dataset (Person 1)

## Source datasets (read-only, never duplicated)

| File | Shape | Purpose |
|------|-------|---------|
| `data/transformed/jobs_final.csv` | 300 × 26 | Primary job source (Project 1 output) |
| `project2/data/prepared/salary_training_data.csv` | 110 × 19 | Supplementary (Project 2, narrower scope) |

## Derived outputs (`project3/data/processed/`)

### `jobs_featurised.csv`

All 300 job records from `jobs_final.csv` with additional feature columns.

| Column | Type | Description |
|--------|------|-------------|
| `posting_id` | str | Original Project 1 identifier |
| `source` | str | Data source: remotive / arbeitnow / kaggle_pk |
| `title` | str | Raw job title |
| `standardized_title` | str | Standardised title (Project 1) |
| `experience` | str | Raw experience requirement (e.g. "3 Years Job Exp.") |
| `extracted_skills` | str | Raw skills as Python-list string (Project 1) |
| `job_skills_raw` | JSON str | Parsed list of raw skill strings |
| `job_skills_norm` | JSON str | Canonical normalised skill names |
| `job_skills_unmapped` | JSON str | Skill strings not resolved to any canonical name |
| `job_exp_years` | float / NaN | Lower bound of experience in years; NaN if unparseable |
| `job_exp_band` | str | entry / junior / mid / senior / unknown |
| `job_vec` | JSON str | Multi-hot integer vector indexed by `skill_vocabulary.json` |
| `job_group_id` | str | Normalised company name (used for split stratification) |
| `split` | str | train / val / test / unassigned |
| *(all original Project 1 columns)* | — | Preserved for traceability |

### `skill_vocabulary.json`

```json
{
  "vocabulary":  ["AWS", "C#", ...],   // sorted canonical names
  "rare_skills": ["FastAPI", ...],     // below min_count threshold
  "min_count":   3,
  "fitted_on":   "train split of jobs_final.csv",
  "seed":        42
}
```

## Split manifest (`project3/data/splits/split_manifest.json`)

```json
{
  "seed": 42,
  "train_frac": 0.70,
  "val_frac":   0.15,
  "test_frac":  0.15,
  "source_file": "data/transformed/jobs_final.csv",
  "source_sha256": "<hash>",
  "split_counts": {"train": 210, "val": 44, "test": 46},
  "group_leakage_check": { ... }
}
```

`source_file` is a **portable relative POSIX path** resolved against the
repository root (never a machine-specific absolute path). A stale-hash guard
test (`project3/tests/test_split_manifest.py`) fails whenever
`data/transformed/jobs_final.csv` changes without regenerating the manifest.

## Candidate–job pair schema (`CandidatePairRecord`)

One record = one candidate compared against one job.

| Field | Type | Description |
|-------|------|-------------|
| `pair_id` | str | Unique: `"{candidate_id}__{job_id}"` |
| `job_id` | str | Refers to `posting_id` in jobs_featurised.csv |
| `candidate_id` | str | `"SYNTHETIC_*"` for demo records |
| `job_title` | str | Standardised job title |
| `job_skills` | list[str] | Canonical required skills |
| `job_exp_years` | float \| None | Minimum years required |
| `job_work_mode` | str | remote / onsite / hybrid / unknown |
| `job_category` | str \| None | Industry category |
| `candidate_skills` | list[str] | Candidate's canonical skills |
| `candidate_exp_years` | float \| None | Total experience years |
| `overlap_required` | float | MODEL-FACING fraction of vocabulary-encodable required skills matched [0–1]; agrees exactly with `job_vec`/`cand_vec` |
| `n_missing_required` | int | MODEL-FACING count of encodable required skills not held |
| `n_matched` | int | MODEL-FACING matched count (vocabulary-encoded matches only) |
| `matched_skills` | list[str] | FULL canonical matched names (may include rare matches) |
| `missing_skills` | list[str] | FULL canonical required skills not held, including rare/unmapped ones (e.g. Pandas, Django, Docker) |
| `overlap_required_full` | float \| null | FULL overlap ratio including rare required skills (explainability only) |
| `n_matched_full` | int \| null | FULL matched count including rare matches |
| `n_missing_full` | int \| null | FULL missing count including rare required skills |
| `n_required_vocab` | int \| null | encodable required-skill count (== `sum(job_vec)`) |
| `n_required_full` | int \| null | FULL required-skill count including rare/unencodable ones |
| `exp_compat` | float \| None | candidate_exp − job_exp (clamped ±10) |
| `label` | int \| None | 0 = no match, 1 = match; None = no label |
| `label_source` | str | "none" / "synthetic_demo" / "proxy_*" |
| `split` | str | train / val / test / unassigned |
| `is_synthetic` | bool | True when candidate is not from real data |

## Synthetic demo pairs (`project3/data/demo/demo_pairs_SYNTHETIC.json`)

9 hand-constructed pairs (3 strong, 3 partial, 3 weak) for pipeline testing
only. All have `is_synthetic=True` and `label_source="synthetic_demo"`.
**Must never be mixed with real training data.**
