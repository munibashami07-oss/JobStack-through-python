# job_fit (Person 4): interpretable candidate-job matching

Compares a `CandidateProfile` (skills, optional experience) with a job's stated skills and experience.
Returns a score, matched skills, missing required/preferred skills, prioritised gaps, confidence and notes.

| File | Purpose |
| --- | --- |
| `schemas.py` | Pydantic structures: candidate, job, result |
| `normalize_skills.py` | free text -> Project 1 canonical skills (aliases, punctuation) |
| `matcher.py` | score formula, `match`, `rank_jobs`, `load_jobs`, `fit_for_job_id` |
| `explanations.py` | gap priorities and plain-text explanation |
| `demo.py` | runs example candidates on the real jobs, writes `reports/job_fit/example_outputs.md` |

```
python -m project2.src.ml.job_fit.demo
python -m pytest project2/tests/ml/job_fit -q
```
Formula, assumptions and limitations: `project2/reports/job_fit/methodology.md`.
The score is a fit indicator, not a hiring decision and not a probability of being hired.
