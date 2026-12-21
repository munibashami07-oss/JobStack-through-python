# Feature Specification — Project 3 Matching Dataset (Person 1)

## Numeric feature vector

Each candidate–job pair produces a fixed-size numeric feature dict.
Key names are prefixed `f_` for clarity.

| Feature key | Type | Description | Missing-value convention |
|-------------|------|-------------|--------------------------|
| `f_overlap_required` | float [0–1] | Fraction of required job skills the candidate has | 0.0 (no skills = no overlap) |
| `f_n_missing_required` | float | Required skills the candidate does not have | 0.0 |
| `f_n_job_skills` | float | Total required skills in the job posting | 0.0 |
| `f_n_candidate_skills` | float | Total canonical skills the candidate holds | 0.0 |
| `f_exp_compat` | float [-10, +10] | Candidate experience − job minimum requirement | NaN |
| `f_candidate_exp_years` | float ≥ 0 | Candidate total experience in years | NaN |
| `f_job_exp_years` | float ≥ 0 | Job minimum experience requirement in years | NaN |

Downstream models (Person 2) must handle NaN values through imputation inside
their Pipeline, not by assuming a default.

## Multi-hot skill vectors

Two vectors are produced per pair, both indexed by `skill_vocabulary.json`:

- `job_vec`  — 1 where the job requires the skill
- `cand_vec` — 1 where the candidate holds the skill

Vector length = vocabulary size (varies with `SKILL_MIN_COUNT` setting).

**`job_vec` is precomputed** and stored in `project3/data/processed/jobs_featurised.csv`
as a JSON-encoded list (e.g. `[1, 0, 0, 1, ...]`).

**`cand_vec` is NOT precomputed.** No candidate profiles exist yet, so there is
nothing to encode. Person 2 must generate it at training and inference time:

```python
import json
from project3.features.skill_vocab import SkillVocabulary

# Load the vocabulary saved during build_dataset.py
vocab_data = json.loads(open("project3/data/processed/skill_vocabulary.json").read())
vocab = SkillVocabulary(min_count=vocab_data["min_count"])
vocab.vocabulary_ = vocab_data["vocabulary"]
vocab._index = {s: i for i, s in enumerate(vocab.vocabulary_)}
vocab._is_fitted = True

# For each candidate:
cand_vec, unmapped = vocab.encode(candidate_skills)  # list[int], length == len(vocab.vocabulary_)
```

**Critical rule:** `job_vec` and `cand_vec` must use the **same vocabulary object**
and therefore have **identical length and index mapping**. Never refit the vocabulary
on candidate data or on val/test jobs — always load from `skill_vocabulary.json`.

**Important:** The vocabulary is fitted on training-split jobs only. Skill
indices are stable across the train/val/test split for a given vocabulary
file. Never refit the vocabulary on val or test data.

## Categorical features

| Feature | Values | Encoding recommendation |
|---------|--------|------------------------|
| `job_work_mode` | remote / onsite / hybrid / unknown | One-hot |
| `job_category` | 20+ categories from Project 1 | Embedding or frequency encoding |
| `job_exp_band` | entry / junior / mid / senior / unknown | Ordinal or one-hot |

## Skill vocabulary

Vocabulary is built from canonical skills extracted by Project 1's
`extract_skills_from_text()` pipeline. Additional aliases are defined in
`project3/features/skill_vocab.py:SKILL_ALIASES`.

Current vocabulary statistics (from `jobs_final.csv` training split,
`SKILL_MIN_COUNT=3`): reported in `data_quality_report.md`.

Unmapped skills are reported in `jobs_featurised.csv:job_skills_unmapped`
and must not be silently discarded.

## Experience parsing

Reuses `project2.src.ml.data_preparation.features.parse_experience_years()`:

| Input string | Parsed value |
|---|---|
| "3 Years Job Exp." | 3.0 |
| "Job for Fresh Graduates" | 0.0 |
| "< 1 Year" | 0.0 |
| `None` / unparseable | NaN |

## Skill normalisation

Three resolution levels (in order):

1. **Exact**: raw string is already a canonical name (e.g. `"Python"`)
2. **Canonical-lower**: lower-cased match to a canonical name (e.g. `"python"`)
3. **Alias**: matches `SKILL_ALIASES` (e.g. `"nodejs"` → `"Node.js"`)

Unresolved skills are returned in the `unmapped` list, never silently dropped.

## Experience compatibility

`f_exp_compat = candidate_exp_years − job_exp_years`, clamped to [-10, +10].

Positive values mean the candidate is over-qualified; negative means
under-qualified. NaN is propagated when either value is unknown.

## Reproducibility

All feature computations are deterministic given the same inputs.
The vocabulary requires a fitted state (from training data). Vocabulary and
splits are saved to disk and can be reloaded for reproducible inference.
