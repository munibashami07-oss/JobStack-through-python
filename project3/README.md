# Project 3 — Advanced Job–Candidate Matching (JobStack)

Project 3 adds PyTorch-based job–candidate matching to the existing JobStack
system. This README covers **Person 1's scope only**: dataset preparation,
feature engineering, validation, and reproducible splits.

## Ownership boundaries

| Person | Responsibility |
|--------|---------------|
| **Person 1 (this folder)** | Matching dataset, feature representation, splits, validation |
| Person 2 | PyTorch neural network architecture and training |
| Person 3 | Optuna hyperparameter search and MLflow experiment tracking |
| Person 4 | Inference API and frontend explanations |

## Folder layout

```
project3/
  data/
    raw/            symlink-free references to existing Project 1 data (see config.py)
    processed/      derived outputs from this stage (not duplicates of raw data)
    splits/         split manifests, hashes, seed records
    demo/           clearly-labelled SYNTHETIC demonstration pairs only
  features/         feature engineering modules (Person 1)
  tests/            unit tests for data preparation and features
  README.md         this file
  requirements-project3.txt
reports/project3/
  data_dictionary.md
  data_quality_report.md
  feature_specification.md
  label_strategy.md
```

## Quick start (from repository root)

```bash
# 1. Install dependencies
pip install -r project3/requirements-project3.txt

# 2. Build the matching dataset (jobs side only — no real candidates exist)
python -m project3.features.build_dataset

# 3. Validate the dataset
python -m project3.features.validate_dataset

# 4. Run tests
python -m pytest project3/tests/ -v
```

## Important limitations

- **No real candidate profiles exist** in this repository. The matching
  dataset currently contains only the job side.
- **No verified match labels** exist. The `demo/` folder contains a small
  synthetic demonstration set for testing model I/O only.
- Both limitations are documented in `reports/project3/label_strategy.md`.
  Team/instructor approval is required before using synthetic proxy labels
  in any evaluation reported as real-world performance.

## Missing skills and model-facing skill counts

Jobs with no extracted skills produce an empty supported-skill list and
`f_n_job_skills = 0`. Their model-facing `f_overlap_required` is `0.0`.

Unknown or rare skills are not invented as vocabulary entries. They remain
visible in pair records as `job_excluded_skills`,
`candidate_excluded_skills`, `job_unmapped_skills`, and
`candidate_unmapped_skills`.

Overlap, matched/missing counts, and candidate/job skill counts are calculated
only from skills present in the saved 15-skill vocabulary. The original job
and candidate skill lists are preserved.

## Handoff note for Person 2 — candidate vectors (`cand_vec`)

`job_vec` is precomputed in `project3/data/processed/jobs_featurised.csv` as a
JSON-encoded integer list (length 15 = vocabulary size).

**`cand_vec` is not precomputed** because no candidate profiles exist yet.
Person 2 must generate it at training time by calling:

```python
cand_vec, unmapped = vocab.encode(candidate_skills)
```

where `vocab` is the vocabulary loaded from
`project3/data/processed/skill_vocabulary.json` — **the same object used to
produce `job_vec`**. Both vectors must have identical length and index mapping
or the dot-product / cosine similarity will be meaningless.

Concretely:

```python
import json
from project3.features.skill_vocab import SkillVocabulary

data = json.loads(open("project3/data/processed/skill_vocabulary.json").read())
vocab = SkillVocabulary(min_count=data["min_count"])
vocab.vocabulary_ = data["vocabulary"]          # 15-element list, alphabetically sorted
vocab._index = {s: i for i, s in enumerate(vocab.vocabulary_)}
vocab._is_fitted = True

job_vec = json.loads(row["job_vec"])            # already in jobs_featurised.csv
cand_vec, _ = vocab.encode(candidate_skills)    # generate at training time
# len(job_vec) == len(cand_vec) == 15
```

Never refit the vocabulary on candidate data or on val/test jobs.

## Data provenance

Job data originates from:
- `data/transformed/jobs_final.csv` (300 postings, Project 1 output)
- `project2/data/prepared/salary_training_data.csv` (110 Rozee sales postings,
  Project 2 output — supplementary, narrower scope)

Neither file is copied. Paths are configured in `project3/features/config.py`.

## Tuning, evaluation and MLflow (Person 3)

Run from the repository root:

```bash
# Install
pip install -r project3/requirements-project3.txt -r requirements-person3.txt

# Everything: 30-trial Optuna study, final evaluation, model load check
python -m project3.experiments.run_all

# Or one step at a time
python -m project3.experiments.run_study --trials 30
python -m project3.evaluation.final_evaluation
python -m project3.experiments.load_model      # loads the MLflow model and scores a demo pair

# Open the MLflow UI, then go to http://127.0.0.1:5000
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

- MLflow experiment: `project3-matching`. Registered model: `project3-matching-model`.
- `mlflow.db` and `mlruns/` stay on your computer and are not committed. On a new
  computer, run `run_all` first, otherwise the UI and `load_model` have nothing to show.
- Reports: `reports/project3/experiments/`. Selected checkpoint:
  `models/project3/matching_model_tuned.pt`.
- Labels are proxy/synthetic. Scores are not hiring probabilities.
