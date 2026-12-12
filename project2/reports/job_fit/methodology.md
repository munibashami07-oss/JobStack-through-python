# Candidate-job fit: methodology (Person 4)

## 1. What this component is
An **interpretable, feature-based matching score**. It compares a structured candidate profile with the
skills and experience a job posting states. It is **not** a trained ML model and **not** a probability of
being hired: Project 1 contains no verified hiring outcomes, so there are no labels to learn from.

## 2. Inputs (`schemas.py`)
| Structure | Field | Required? | Meaning |
| --- | --- | --- | --- |
| `CandidateProfile` | `skills` | **yes** (may be `[]`) | free-text skill names, normalised to the canonical vocabulary |
| | `experience_years` | optional (0-60) | years of experience; missing is never guessed |
| | `target_roles`, `name` | optional | informational only, **never used in the score** |
| `JobRequirements` | `job_id` | **yes** | `"<source>:<posting_id>"` (posting_id alone is not unique across sources) |
| | `required_skills`, `preferred_skills` | optional | canonical skills |
| | `min_experience_years` | optional | lower bound of the experience requirement |
| | `title` | optional | display only |

Project 1 stores **one list of extracted skills** per posting with no required/preferred split. `job_from_record`
therefore puts every extracted skill into `required_skills` ("skills the posting mentions"). `preferred_skills`
is supported by the schema for future data and is empty for current data.

## 3. Skill normalisation (`normalize_skills.py`)
The vocabulary is Project 1's `SKILL_DICTIONARY` (95 canonical skills, 175 aliases), so candidate and job use the
same names as the database. Lookup: exact (case-insensitive) match on a canonical name or alias, then a
punctuation-insensitive match (`"node js"`, `"scikit learn"`, `"ui ux"`). A skill in neither is **unknown**: it is kept as the
user's own text, matched only by identical text, and listed in `unknown_candidate_skills`. Nothing is guessed.
`C++`, `C#` and `Java` stay distinct.

## 4. Score formula (`matcher.py`)
```
required_skills  = matched required skills  / required skills            (weight 0.70)
preferred_skills = matched preferred skills / preferred skills           (weight 0.15)
experience       = min(1, candidate years / job minimum years)           (weight 0.15)
                   (1.0 when the job minimum is 0)
score = 100 x  sum(weight x value) / sum(weight)      over the components that HAVE data
```
* A component with no data (no preferred skills listed; experience missing on either side) is **left out** and the
  remaining weights are re-normalised. Missing information is never treated as 0 or as a perfect match.
* A skill listed as both required and preferred counts as required.
* If the job states **no skills**, the score is `None` ("insufficient data"): an empty requirement list would give a
  misleading 100 or 0, and experience alone says nothing about fit.
* The weights are design choices (required skills matter most), not fitted values. They can be changed with
  `FitWeights`; they are not validated against outcomes.
* Labels: `>= 75` strong match, `>= 40` partial match, below that weak match (descriptive only).

### Worked examples (these are the documented test cases in `tests/ml/job_fit/fixtures/cases.json`)
1. **Partial match.** Job requires Python, SQL, Docker, AWS; prefers Git, Linux; minimum 3 years. Candidate has Python, SQL, Git, 1 year.
   required 2/4 = 0.5, preferred 1/2 = 0.5, experience 1/3 = 0.3333.
   Score = 0.70 x 0.5 + 0.15 x 0.5 + 0.15 x 0.3333 = 0.35 + 0.075 + 0.05 = 0.475 -> **47.5**.
2. **Candidate experience missing.** Job requires Python, SQL (minimum 2 years); candidate has Python, no experience stated.
   Only the required component exists: 1/2 -> weight 0.70/0.70 = 1 -> **50.0**, plus a note that experience was not used.
3. **Required wins over preferred.** Job requires Python and prefers Python, SQL; candidate has Python.
   Preferred becomes {SQL}: required 1/1, preferred 0/1. Score = (0.70 x 1 + 0.15 x 0) / 0.85 = 0.8235 -> **82.4**.
4. **Job without skills.** Score `None`, confidence `insufficient`, note explains why.

## 5. Experience
`parse_experience_years`: `< 1 Year`, `Job for Fresh Graduates`, `Job for Students` -> 0; `N Years Job Exp.` -> N;
`3-5 years` -> 3 (lower bound); anything else or missing -> unknown. It agrees with Person 1's
`features.parse_experience_years` (a test checks it). Experience is used only when **both** sides are known;
`experience_status` is `meets`, `below` or `unknown`. Only the lower bound is available, so "overqualified" is not modelled.

## 6. Skill-gap priorities (`explanations.py`)
1. Missing **required** skills come before missing **preferred** skills.
2. Inside a tier, skills mentioned by **more postings in the dataset** come first. This is dataset demand, **not** the
   employer's own ranking (the source gives no importance values, and none are invented).
3. Ties are alphabetical, so the order is always the same.
Each gap carries `priority`, `tier`, `reason` and `demand_in_dataset`.

## 7. Confidence and coverage notes
| Confidence | Rule |
| --- | --- |
| `insufficient` | no score |
| `low` | job states 1-2 skills, or the candidate lists no skills |
| `medium` | job states 3-4 skills, or experience is not comparable |
| `high` | job states 5+ skills, candidate has skills, experience comparable on both sides |
Notes are added for: few job skills, empty candidate profile, missing experience (either side), job without skills, and
candidate skills outside the vocabulary.

## 8. Output contract
```python
from project2.src.ml.job_fit.matcher import fit_for_job_id
fit_for_job_id({"skills": ["Python", "SQL"], "experience_years": 2}, "arbeitnow:some-slug-123")  # -> dict
```
`score` (0-100 or None), `score_label`, `required_coverage`, `preferred_coverage`, `experience_fit`, `experience_status`,
`matched_skills`, `missing_required`, `missing_preferred`, `gap_priorities`, `unknown_candidate_skills`, `components`
(each part of the score with its weight), `confidence`, `notes`, `disclaimer`. Everything is JSON-serialisable.
Errors: `pydantic.ValidationError` (malformed profile), `JobNotFoundError` (unknown id).
Other entry points: `match(candidate, job)`, `rank_jobs(candidate, jobs, top_n, min_job_skills)`, `load_jobs()`,
`explain(result)` (plain-text explanation).

## 9. Real data (Project 1, `jobs_final.json`)
| Fact | Count (of 300 postings) |
| --- | --- |
| state at least 1 skill | 114 |
| state at least 3 skills | 25 |
| state at least 5 skills | 8 |
| state a minimum experience | 180 (Kaggle Pakistan only) |
| state both skills and experience | 31 |
Most postings state too few skills for a confident score, so confidence is mostly `low` or `medium`.
`example_outputs.md` (made by `python -m project2.src.ml.job_fit.demo`) shows three candidates against the real jobs.

## 10. Limitations
* Hand-designed score, not learned; weights and thresholds are not validated against real hiring outcomes.
* Skills come from a dictionary matcher: only 95 known skills; a skill the posting does not name (or names differently) is invisible. Skill sets are small, so the score moves in big steps.
* No required/preferred distinction in the source; every extracted skill counts as required.
* Skill gaps are ordered by dataset demand, which reflects this sample (Pakistan and Germany postings), not the market or the employer.
* Role, location, seniority wording and skill level (beginner vs expert) are not compared; target roles are not scored.
* Experience is a lower bound taken from one source (Kaggle Pakistan); other sources have none.
* The result must not be used to select or reject people. It only shows which stated skills match and which are missing.

## 11. Run and test
```
python -m project2.src.ml.job_fit.demo
python -m pytest project2/tests/ml/job_fit -q
```
