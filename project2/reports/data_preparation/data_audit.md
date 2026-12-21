# Data audit — data/transformed/jobs_final.csv

Rows: **300**, columns: **26**

## Rows per source

| source | rows |
| --- | --- |
| kaggle_pk | 180 |
| arbeitnow | 115 |
| remotive | 5 |

## Duplicates

| posting_id | title+company | description |
| --- | --- | --- |
| 0 | 0 | 0 |

## Missingness and distinct values

| column | missing | missing_% | distinct |
| --- | --- | --- | --- |
| posting_id | 0 | 0.0 | 300 |
| source | 0 | 0.0 | 3 |
| source_url | 180 | 60.0 | 120 |
| title | 0 | 0.0 | 291 |
| description | 0 | 0.0 | 300 |
| company_name | 9 | 3.0 | 259 |
| category | 7 | 2.3 | 104 |
| tags | 0 | 0.0 | 87 |
| city | 20 | 6.7 | 76 |
| country | 120 | 40.0 | 1 |
| candidate_location | 295 | 98.3 | 2 |
| work_mode | 0 | 0.0 | 2 |
| employment_type | 22 | 7.3 | 33 |
| experience | 120 | 40.0 | 12 |
| salary_min | 300 | 100.0 | 0 |
| salary_max | 300 | 100.0 | 0 |
| currency | 300 | 100.0 | 0 |
| salary_text | 297 | 99.0 | 3 |
| posted_at | 0 | 0.0 | 233 |
| language | 0 | 0.0 | 2 |
| cleaned_description | 0 | 0.0 | 300 |
| standardized_title | 0 | 0.0 | 290 |
| standardized_city | 20 | 6.7 | 69 |
| standardized_employment_type | 22 | 7.3 | 8 |
| standardized_work_mode | 0 | 0.0 | 2 |
| extracted_skills | 0 | 0.0 | 54 |

## Salary coverage and exclusion reasons

| status | rows | % |
| --- | --- | --- |
| no_salary_text | 297 | 99.0 |
| variable_compensation | 1 | 0.3 |
| malformed_number | 1 | 0.3 |
| period_unknown | 1 | 0.3 |

Structured salary_min/max present: **0**; salary_text present: **3**.

Non-empty salary_text values (raw):

- `OTE $25k - $35k`
- `$35,3k- $52k`
- `$20k -$35k`


Postings whose *description* contains a salary-like range: **12**. These are NOT used as targets (prose is ambiguous: stipends, regional ranges, multiple levels). They are only a pointer to possible recovery by manual review.

| source | desc_salary_mentions |
| --- | --- |
| arbeitnow | 11 |
| kaggle_pk | 0 |
| remotive | 1 |

## Feature availability

| feature | rows |
| --- | --- |
| experience parseable | 180 |
| rows with >=1 skill | 114 |
| rows with 0 skills | 186 |
| work_mode != 'unknown' | 24 |
| standardized_title non-null | 300 |
| standardized_city non-null | 280 |
| category non-null | 293 |
| country non-null | 180 |
| standardized_employment_type non-null | 278 |

## Verdict

**Only 0 of 300 rows have a reliable salary.** Supervised salary training, cross-validation and a held-out test set are not meaningful at this size. Do not train on this data; expand the dataset with sources that publish structured salary, currency and period, then re-run this audit.
