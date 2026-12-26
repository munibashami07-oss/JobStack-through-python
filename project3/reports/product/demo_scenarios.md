# Demo Scenarios — Project 3 Matching System (Person 4)

All candidate profiles in this document are **SYNTHETIC**. No real personal
information is used. Labels are assigned by construction, not from hiring data.

---

## Scenario 1 — Strong match (pair_id: `strong_01`)

**Narrative:** A candidate with exactly the right skills and one year of
extra experience applies for a Python data-engineering role.

**Request**
```json
{
  "candidate_id": "SYNTHETIC_strong_01",
  "job_id":       "demo_job_strong_01",
  "candidate_skills": ["Python", "SQL", "Git", "JavaScript", "React"],
  "candidate_experience_years": 4
}
```

**Key response values**
| Field | Value |
|---|---|
| `compatibility_score` | 1.0 |
| `score_source` | `interim_feature_formula` |
| `matched_skills` | `["Git", "JavaScript", "Python", "SQL"]` |
| `missing_skills` | `[]` |
| `experience.compat_years` | `1.0` (candidate has 1 year more than required) |
| `experience.band` | `junior` |
| `model.available` | `false` |

**Expected explanation highlights**
- `f_overlap_required`: direction=positive — "Candidate holds 4 of 4 required skills (overlap 1.00)."
- `f_n_missing_required`: direction=neutral — "No required skills are missing (0 missing)."
- `f_exp_compat`: direction=positive — "Candidate experience meets or exceeds the job minimum by 1.0 year(s)."
- `React` appears in `warnings` as a candidate skill beyond the job's requirements.

**What to point out in a demo:** The score of 1.0 reflects full skill coverage
and adequate experience. The score is a compatibility proxy, not a hiring
prediction.

---

## Scenario 2 — Strong match with no extra experience (pair_id: `strong_02`)

**Request**
```json
{
  "candidate_id": "SYNTHETIC_strong_02",
  "job_id":       "demo_job_strong_02",
  "candidate_skills": ["JavaScript", "React", "TypeScript", "Git", "Communication"],
  "candidate_experience_years": 3
}
```

**Key response values** — score 1.0, all 3 required skills matched,
exp_compat=+1.0, `Communication` warned as beyond required.

---

## Scenario 3 — Strong match (pair_id: `strong_03`)

**Request**
```json
{
  "candidate_id": "SYNTHETIC_strong_03",
  "job_id":       "demo_job_strong_03",
  "candidate_skills": ["AWS", "Git", "Python", "TypeScript", "SQL"],
  "candidate_experience_years": 5
}
```

**Key response values** — score 1.0, all 4 required skills matched,
exp_compat=+1.0.

---

## Scenario 4 — Partial match, experience gap (pair_id: `partial_01`)

**Narrative:** A candidate with only 2 of 4 required skills who is also one
year short of the minimum experience.

**Request**
```json
{
  "candidate_id": "SYNTHETIC_partial_01",
  "job_id":       "demo_job_partial_01",
  "candidate_skills": ["JavaScript", "React"],
  "candidate_experience_years": 2
}
```

**Key response values**
| Field | Value |
|---|---|
| `compatibility_score` | 0.59 |
| `matched_skills` | `["JavaScript", "React"]` |
| `missing_skills` | `["Node.js", "SQL"]` |
| `experience.compat_years` | `-1.0` |

**Expected explanation highlights**
- `f_overlap_required`: direction=positive — "Candidate holds 2 of 4 required skills (overlap 0.50)."
- `f_n_missing_required`: direction=negative — "The candidate is missing 2 required skill(s)."
- `f_exp_compat`: direction=negative — "Candidate experience is 1.0 year(s) below the job minimum."

**What to point out:** Score drops because of both skill gap and experience
shortfall. The two missing skills are named explicitly.

---

## Scenario 5 — Partial match, experience surplus (pair_id: `partial_02`)

**Request**
```json
{
  "candidate_id": "SYNTHETIC_partial_02",
  "job_id":       "demo_job_partial_02",
  "candidate_skills": ["Excel", "SQL"],
  "candidate_experience_years": 2.5
}
```

**Key response values** — score 0.65, matched `["Excel","SQL"]`,
missing `["Pandas","Python"]`, exp_compat=+0.5.

**Note on `Pandas`:** Pandas is a rare skill (below `min_count=3` in the
frozen vocabulary). It is reported as a missing required skill by the overlap
calculation and listed in `missing_skills`. The frozen vocabulary does not
encode it into `job_vec`; this is a known limitation documented in the model
card and in every response's `limitations` list.

---

## Scenario 6 — Partial match with rare required skills (pair_id: `partial_03`)

**Request**
```json
{
  "candidate_id": "SYNTHETIC_partial_03",
  "job_id":       "demo_job_partial_03",
  "candidate_skills": ["Python", "SQL"],
  "candidate_experience_years": 1.5
}
```

**Key response values** — score 0.56, matched `["Python","SQL"]`,
missing `["Django","Docker"]` (both rare), exp_compat=−1.5.

**What to point out:** `Django` and `Docker` are listed as missing because they
are canonical required skills; the warning mentions they are outside the frozen
vocabulary. This is the honest rare-skill path.

---

## Scenario 7 — Weak match, skill mismatch + large experience gap (pair_id: `weak_01`)

**Request**
```json
{
  "candidate_id": "SYNTHETIC_weak_01",
  "job_id":       "demo_job_weak_01",
  "candidate_skills": ["Communication", "Excel"],
  "candidate_experience_years": 1.0
}
```

**Key response values** — score 0.06, 0 of 5 skills matched, exp_compat=−4.0.

**What to point out:** Even with moderate experience the score is very low
because no required technical skills are present. The score approaches 0 but
stays above it because the experience-fit term is small but positive: `fit =
max(0, 1 − 4/5) = 0.2`, score = `0.7×0 + 0.3×0.2 = 0.06`.

---

## Scenario 8 — Weak match, almost zero experience (pair_id: `weak_02`)

**Request**
```json
{
  "candidate_id": "SYNTHETIC_weak_02",
  "job_id":       "demo_job_weak_02",
  "candidate_skills": ["Communication"],
  "candidate_experience_years": 0.5
}
```

**Key response values** — score 0.0 (clamped; `fit = max(0, 1 − 5.5/5) = 0`),
0 of 4 skills matched, exp_compat=−5.5.

---

## Scenario 9 — Weak match, **unknown experience** (pair_id: `weak_03`)

**Narrative:** Demonstrates the honest unknown-experience path: NaN is never
guessed; a neutral 0.5 fit term is used and a warning is emitted.

**Request**
```json
{
  "candidate_id": "SYNTHETIC_weak_03",
  "job_id":       "demo_job_weak_03",
  "candidate_skills": ["Problem Solving"]
}
```

*(No `candidate_experience_years` field.)*

**Key response values**
| Field | Value |
|---|---|
| `compatibility_score` | 0.15 |
| `matched_skills` | `[]` |
| `missing_skills` | `["React","TypeScript"]` + "Node.js" (rare) |
| `experience.candidate_years` | `null` |
| `experience.compat_years` | `null` |
| Score breakdown | `0.7×0 + 0.3×0.5 = 0.15` |

**Expected explanation highlights**
- `f_exp_compat`: direction=context — "Experience comparison is unavailable because one side is unknown; a neutral 0.5 experience-fit term is used."
- `f_candidate_exp_years`: "Candidate experience is unknown; it stays unknown (NaN preserved, never guessed)."
- `warnings` includes: "experience_years is unknown; the experience-fit term uses a neutral 0.5 instead of guessing a value"

**What to point out:** The API never imputes or guesses the missing experience.
The honest neutral term is documented in both the explanation and the warning.
`Problem Solving` is a rare skill and appears in the vocabulary warnings, not
in matched or missing (it is not a required skill for this job anyway).

---

## Edge-case scenario — Unmapped candidate skill

**Request** — use `strong_02` job but add an unmapped skill:
```json
{
  "candidate_id": "SYNTHETIC_strong_02",
  "job_id":       "demo_job_strong_02",
  "candidate_skills": ["JavaScript", "React", "TypeScript", "Haskell"],
  "candidate_experience_years": 3
}
```

**Expected `warnings`:**
> "candidate skills not encodable by the frozen vocabulary (excluded from the
> score, reported as-is): Haskell"

**Score:** 1.0 (Haskell is excluded; the three required skills still match).

**What to point out:** Unmapped skills are always named, never silently dropped.
