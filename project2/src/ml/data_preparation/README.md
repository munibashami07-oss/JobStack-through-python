# Person 1 — ML data preparation

Original Project 1 data (0 reliable salary rows, kept for the audit):

    python -m project2.src.ml.data_preparation.audit_dataset --input data/transformed/jobs_final.csv

Salary data (Rozee.pk export from the Apify actor `maximedupre/rozee-pk-jobs-scraper`; raw exports are NOT committed):

    python -m project2.src.ml.data_preparation.rozee_import --input <export.json> [<more.json> ...] --output project2/data/raw_new/rozee_jobs.csv
    python -m project2.src.ml.data_preparation.audit_dataset --input project2/data/raw_new/rozee_jobs.csv --report project2/reports/data_preparation/data_audit_rozee.md
    python -m project2.src.ml.data_preparation.prepare_salary_data --input project2/data/raw_new/rozee_jobs.csv
    python -m pytest project2/tests/ml/data_preparation -q

`rozee_import` keeps only salaries the employer published (never `hiddenMin/hiddenMax`), drops duplicate job ids and
writes the Project 1 column names. `prepare_salary_data` maps `Rs.` to PKR and `Month` to month.

Outputs: `project2/reports/data_preparation/data_audit*.md`, `project2/data/prepared/*`, `project2/data/splits/salary_split.csv`.
Reliability rule, target definition and exclusion reasons are in the module docstring of `prepare_salary_data.py`.
Split: `GroupShuffleSplit` by company, seed 42, 20% test, only when >= 30 usable rows.
To add data, scrape more keywords (one keyword per run), pass all exports to `rozee_import --input`, and rerun the last two commands.
