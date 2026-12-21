# Data audit — project2/data/raw_new/rozee_jobs.csv

Rows: **298**, columns: **19**

## Rows per source

| source | rows |
| --- | --- |
| rozee | 298 |

## Duplicates

| posting_id | title+company |
| --- | --- |
| 0 | 2 |

## Missingness and distinct values

| column | missing | missing_% | distinct |
| --- | --- | --- | --- |
| posting_id | 0 | 0.0 | 298 |
| source | 0 | 0.0 | 1 |
| source_url | 0 | 0.0 | 298 |
| title | 0 | 0.0 | 243 |
| company_name | 0 | 0.0 | 259 |
| category | 59 | 19.8 | 33 |
| city | 32 | 10.7 | 18 |
| standardized_city | 32 | 10.7 | 18 |
| country | 0 | 0.0 | 1 |
| experience | 0 | 0.0 | 9 |
| employment_type | 0 | 0.0 | 4 |
| standardized_employment_type | 0 | 0.0 | 4 |
| posted_at | 0 | 0.0 | 38 |
| salary_min | 188 | 63.1 | 27 |
| salary_max | 188 | 63.1 | 27 |
| currency | 188 | 63.1 | 1 |
| salary_period | 188 | 63.1 | 1 |
| salary_text | 188 | 63.1 | 27 |
| extracted_skills | 0 | 0.0 | 234 |

## Salary coverage and exclusion reasons

| status | rows | % |
| --- | --- | --- |
| no_salary_text | 188 | 63.1 |
| USABLE | 110 | 36.9 |

Structured salary_min/max present: **110**; salary_text present: **110**.

Non-empty salary_text values (raw):

- `PKR100000`
- `PKR150000`
- `PKR120000`
- `PKR120000`
- `PKR50000`
- `PKR90000`
- `PKR85000`
- `PKR50000`
- `PKR80000`
- `PKR150000`
- `PKR70000`
- `PKR50000`
- `PKR50000`
- `PKR200000`
- `PKR70000`
- `PKR200000`
- `PKR65000`
- `PKR35000`
- `PKR70000`
- `PKR50000`
- `PKR150000`
- `PKR100000`
- `PKR70000`
- `PKR150000`
- `PKR80000`
- `PKR150000`
- `PKR45000`
- `PKR150000`
- `PKR350000`
- `PKR80000`
- `PKR150000`
- `PKR120000`
- `PKR35000`
- `PKR75000`
- `PKR50000`
- `PKR100000`
- `PKR200000`
- `PKR35000`
- `PKR60000`
- `PKR100000`
- `PKR70000`
- `PKR50000`
- `PKR80000`
- `PKR100000`
- `PKR80000`
- `PKR200000`
- `PKR300000`
- `PKR150000`
- `PKR25000`
- `PKR90000`
- `PKR50000`
- `PKR100000`
- `PKR100000`
- `PKR100000`
- `PKR70000`
- `PKR70000`
- `PKR200000`
- `PKR45000`
- `PKR100000`
- `PKR140000`
- `PKR80000`
- `PKR100000`
- `PKR45000`
- `PKR90000`
- `PKR30000`
- `PKR40000`
- `PKR35000`
- `PKR50000`
- `PKR30000`
- `PKR280000`
- `PKR40000`
- `PKR35000`
- `PKR50000`
- `PKR85000`
- `PKR15000`
- `PKR300000`
- `PKR45000`
- `PKR50000`
- `PKR35000`
- `PKR60000`
- `PKR100000`
- `PKR35000`
- `PKR25000`
- `PKR15000`
- `PKR25000`
- `PKR50000`
- `PKR25000`
- `PKR250000`
- `PKR200000`
- `PKR1000000`
- `PKR150000`
- `PKR250000`
- `PKR45000`
- `PKR130000`
- `PKR100000`
- `PKR28000`
- `PKR70000`
- `PKR30000`
- `PKR30000`
- `PKR60000`
- `PKR55000`
- `PKR60000`
- `PKR55000`
- `PKR50000`
- `PKR60000`
- `PKR25000`
- `PKR120000`
- `PKR75000`
- `PKR60000`
- `PKR150000`

## Feature availability

| feature | rows |
| --- | --- |
| experience parseable | 298 |
| rows with >=1 skill | 298 |
| rows with 0 skills | 0 |
| standardized_city non-null | 266 |
| category non-null | 239 |
| country non-null | 298 |
| standardized_employment_type non-null | 298 |

## Verdict

110 of 298 rows are usable. Check currency mix and per-source balance before training.
