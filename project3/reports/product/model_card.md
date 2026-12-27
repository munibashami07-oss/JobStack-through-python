# Model Card — Project 3 Matching System

**Status:** Interim scoring active. No trained neural model is available yet.

| Item | Value |
|---|---|
| Project | JobStack Project 3 — Candidate–Job Matching |
| Person 4 scope | Inference, explainability, demo |
| Score source | `interim_feature_formula` (deterministic, documented below) |
| Neural model | **Pending Person 2 architecture + Person 3 artifact selection** |
| Evaluation | **Pending Person 3 results** |

---

## Intended use

Demonstrate how the Project 3 feature set can be used to rank or explain the
compatibility between a synthetic candidate profile and a job posting from the
Project 1 corpus. The system is an **academic demonstration** only.

**Not intended for:** real hiring decisions, production screening, legal or
employment compliance purposes.

---

## What the compatibility score represents

The score is a **feature-based compatibility proxy** in [0, 1]. It is computed
from two signals:

```
fit = 1.0                       if exp_compat >= 0
    = 0.5                       if exp_compat is unknown
    = max(0, 1 + exp_compat/5)  if exp_compat < 0
score = round(clip(0.7 * f_overlap_required + 0.3 * fit, 0, 1), 4)
```

**It is NOT a probability of hiring or of any employment outcome.**
Every API response includes `score_semantics` that states this explicitly.

The weights (0.7 / 0.3) are a reasonable prior, not empirically optimised.
Once Person 2's neural model and Person 3's selected artifact are available, the
score field will be replaced by the model output and `score_source` will change
from `"interim_feature_formula"` to `"trained_model"`.

---

## Input features (Person 1 contract — frozen)

| Feature | Type | Missing convention |
|---|---|---|
| `f_overlap_required` | float [0–1] | MODEL-FACING fraction of **vocabulary-encodable** required skills matched; 0.0 when nothing encodable |
| `f_n_missing_required` | float | MODEL-FACING count of encodable required skills not held |
| `f_n_job_skills` | float | MODEL-FACING encodable required count (== `sum(job_vec)`) |
| `f_n_candidate_skills` | float | MODEL-FACING encodable candidate count (== `sum(cand_vec)`) |
| `f_exp_compat` | float [−10, +10] | NaN → `null` in API, neutral 0.5 fit term in score |
| `f_candidate_exp_years` | float ≥ 0 | NaN → `null` |
| `f_job_exp_years` | float ≥ 0 | NaN → `null` |

Skill encoding: frozen 15-skill vocabulary from
`project3/data/processed/skill_vocabulary.json`. Both `job_vec` and `cand_vec`
must use the same vocabulary object (identical length and index).

Rare excluded skills (reported as warnings, not scored):
Django, Docker, Linux, Pandas, Problem Solving.

---

## Training data (job side only)

- **Job source:** `project3/data/processed/jobs_featurised.csv`
  (300 postings, Project 1 output from `data/transformed/jobs_final.csv`)
- **Split:** GroupShuffleSplit seed 42, company-stratified — train 210 / val 44 / test 46
- **Labels:** `synthetic_demo_only` — 9 hand-constructed SYNTHETIC pairs
  (`project3/data/demo/demo_pairs_SYNTHETIC.json`).
  No real candidate profiles and no verified hiring outcomes exist.
- **Candidate profiles:** None — the demo uses synthetic profiles only.

---

## Evaluation (pending)

| Metric | Value |
|---|---|
| Primary metric | **Pending Person 3** |
| Test score | **Pending Person 3** |
| CV score | **Pending Person 3** |
| Test rows | **Pending Person 3** |

These fields will be populated when Person 3 delivers MLflow results.

---

## Known limitations

1. **No real candidate profiles or verified match labels exist.** All scores shown through this interface are demonstration values.
2. The job side covers 300 postings, 62% of which list no extracted skills; that bounds what any explanation can state.
3. Only 15 vocabulary skills are encoded. Rare required skills (Docker, Linux, Pandas, Django, Problem Solving) are **never counted in the model-facing overlap ratio**; they remain visible in FULL matched/missing lists, in the stored dual counters (`n_required_vocab`, `n_required_full`, `n_missing_full`), and as API warnings — nothing is silently dropped.
4. All 300 postings are sourced from a narrow 2026 snapshot; generalisability is unknown.
5. The compatibility score is not a hiring probability and must not be presented as one.
6. The 15-skill vocabulary was fitted on training-split jobs only. Never refit it.
