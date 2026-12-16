# Data Quality Report — Project 3 Matching Dataset (Person 1)

## Source dataset findings

### `data/transformed/jobs_final.csv` (300 rows)

| Field | Coverage | Notes |
|-------|----------|-------|
| `posting_id` | 100% | Unique identifiers |
| `title` | 100% | All non-null |
| `description` | 100% | All non-null |
| `extracted_skills` | ~38% non-empty | 114/300 postings had at least one skill extracted |
| `experience` | 60% | 180/300 non-null; 120 rows missing |
| `work_mode` | 100% present but 92% = "unknown" | Only 24/300 are "remote"; very weak signal |
| `employment_type` | varies | Mixed contract/shift labels |
| `salary_min/max` | 0% | No salary data in this dataset |
| `company_name` | varies | Some missing (used for group-based splitting) |

### Key limitations

1. **Work mode is near-useless** (276/300 = "unknown"). The matching model
   cannot reliably use work_mode preferences.
2. **40% of jobs have zero extracted skills**. This is because the
   Project 1 skill dictionary has only 21 canonical skills, and many
   job descriptions are in German or use specialised terminology not
   covered. The vocabulary is small by design for the current stage.
3. **Experience is missing for 40% of jobs**. The `f_exp_compat` feature
   will be NaN for these pairs.
4. **No salary data** in `jobs_final.csv`. Salary-based matching signals
   are not available from this source (Project 2's dataset has salary but
   is narrow in scope).

### Unmapped skills (top candidates for future alias additions)

Skills from job descriptions that did not resolve to any canonical name
are logged in `jobs_featurised.csv:job_skills_unmapped` after running
`build_dataset.py`. Review this list to extend `SKILL_ALIASES` in
`project3/features/skill_vocab.py`.

## Skill vocabulary (training split, min_count=3)

Reported after running `python -m project3.features.build_dataset`.
See `project3/data/processed/skill_vocabulary.json` for the current list.

## Split quality

| Split | Expected fraction | Method |
|-------|-------------------|--------|
| train | 70% | `GroupShuffleSplit(seed=42)` by normalised company name |
| val   | 15% | Second `GroupShuffleSplit(seed=43)` on remainder |
| test  | 15% | Remainder |

Named companies do not appear in more than one split (checked in
`split_manifest.json:group_leakage_check`). Jobs with no company name
(empty `job_group_id`) may appear in multiple splits but are independent
postings.

## Candidate data: not available

No candidate profiles exist in this repository. This is the most
significant data quality limitation for Project 3.

Consequence: the matching model cannot be trained or evaluated on real
candidate-job interactions. The only labelled data currently available
is the synthetic demonstration set (9 pairs). See `label_strategy.md`.

## Recommended actions (team decision required)

1. Acquire or construct candidate profiles before model training begins.
2. Choose a label strategy from `label_strategy.md` and get team/instructor
   approval.
3. Consider extending the Project 1 skill dictionary to increase the
   40% zero-skills rate before feature engineering is finalised.
