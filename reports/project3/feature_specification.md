# Feature Specification — Project 3 Matching Dataset (Person 1)

## Numeric feature vector

Each candidate–job pair produces a fixed-size numeric feature dict.
Key names are prefixed `f_` for clarity.

| Feature key | Type | Description | Missing-value convention |
|-------------|------|-------------|--------------------------|
| `f_overlap_required` | float [0–1] | MODEL-FACING fraction of **vocabulary-encodable** required skills matched (`matched_encodable / required_encodable`) | 0.0 (no encodable required skills) |
| `f_n_missing_required` | float | MODEL-FACING count of encodable required skills not held | 0.0 |
| `f_n_job_skills` | float | MODEL-FACING count of encodable required skills (== `sum(job_vec)`) | 0.0 |
| `f_n_candidate_skills` | float | MODEL-FACING count of encodable candidate skills (== `sum(cand_vec)`) | 0.0 |
| `f_exp_compat` | float [-10, +10] | Candidate experience − job minimum requirement | NaN |
| `f_candidate_exp_years` | float ≥ 0 | Candidate total experience in years | NaN |
| `f_job_exp_years` | float ≥ 0 | Job minimum experience requirement in years | NaN |

Downstream models (Person 2) must handle NaN values through imputation inside
their Pipeline, not by assuming a default.

## Skill-overlap rule (single, documented)

There is exactly ONE rule for model-facing overlap and skill counts, and it is
vocabulary-restricted so it can never disagree with the multi-hot vectors:

* `n_required`  counts only required skills the frozen vocabulary can encode —
  therefore `n_required == sum(job_vec)` by construction.
* `n_candidate` counts only encodable candidate skills — `n_candidate == sum(cand_vec)`.
* `matched` counts only vocabulary-encoded matches — it equals the number of
  positions where `job_vec[i] == cand_vec[i] == 1`.
* `overlap_ratio = matched / n_required` (0.0 when nothing encodable).

Rare required skills (below `SKILL_MIN_COUNT`: Django, Docker, Linux, Pandas,
Problem Solving — and any canonical skill absent from the frozen vocabulary,
such as `.NET`) are therefore **never counted in the model-facing ratio**.
They remain fully visible for explainability:

* FULL canonical lists (`matched_skills`, `missing_skills`) still include them,
  alongside explicit dual counters (`overlap_required_full`, `n_matched_full`,
  `n_missing_full`, `n_required_vocab`, `n_required_full`) stored on every demo
  pair record.
* Unmapped raw spellings are reported via `SkillVocabulary.encode` unmapped and
  surface as API warnings; nothing original is silently dropped.

This rule is implemented once in `SkillVocabulary.skill_overlap_model` /
`restrict_to_vocab` (`project3/features/skill_vocab.py`) and reused by
`skill_overlap_features`, `demo_pairs._make_pair`, and Person 4's
`features_io.build_pair_features`. Assertions inside `build_pair_features`
fail loudly if the vector popcounts ever drift from these counts.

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

Four resolution levels (in order):

1. **Exact**: raw string is already a canonical name (e.g. `"Python"`, `".NET"`)
2. **Canonical-lower**: lower-cased match to a canonical name (e.g. `"python"`, `".net" → ".NET"`)
3. **Alias**: matches `SKILL_ALIASES` (e.g. `"nodejs"` → `"Node.js"`, `"dotnet"/"asp.net"` → `".NET"`, `"csharp"` → `"C#"`)
4. **Partial alias substring**: any alias key contained in the lower-cased input

The `.NET` family resolves to the canonical skill `.NET` (never to `C#`),
matching Project 1's `SKILL_DICTIONARY`, which defines `.NET` with aliases
`.net`, `dotnet`, `asp.net`. Unresolved skills are returned in the `unmapped`
list, never silently dropped.

## Experience compatibility

`f_exp_compat = candidate_exp_years − job_exp_years`, clamped to [-10, +10].

Positive values mean the candidate is over-qualified; negative means
under-qualified. NaN is propagated when either value is unknown.

## Reproducibility

All feature computations are deterministic given the same inputs.
The vocabulary requires a fitted state (from training data). Vocabulary and
splits are saved to disk and can be reloaded for reproducible inference.
