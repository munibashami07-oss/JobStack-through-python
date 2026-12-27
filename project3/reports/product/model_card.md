# Model Card — Project 3 Matching System

**Status:** Tuned PyTorch model is used for inference. Evaluation labels and
candidate profiles remain synthetic/proxy; this is an academic demonstration.

| Item | Value |
|---|---|
| Inference model | `MatchScorer` (`project3/model/inference.py`) |
| Checkpoint | `models/project3/matching_model_tuned.pt` |
| Score source | `trained_model` only after the checkpoint loads and scoring succeeds |
| Evaluation | Person 3 evaluation is based on proxy/synthetic labels |

## Intended use

Demonstrate candidate-job compatibility scoring using synthetic candidate
profiles and job postings from the Project 1 corpus. This system is **not
intended for real hiring decisions, production screening, or employment
compliance purposes**.

## Score meaning

`MatchScorer.score()` returns a sigmoid compatibility score in `[0, 1]` and
the raw model logit. The score is **not calibrated** and is **not a probability
of hiring or any employment outcome**. The API returns the score in
`compatibility_score`, the raw value in `model_logit`, and
`score_source="trained_model"`.

There is no interim-formula fallback. If the checkpoint is missing, corrupt,
or incompatible, inference reports model unavailable. A job with no nonblank
skills is invalid for this scorer. An empty candidate skill list is accepted
and produces the scorer's warning.

## Inference flow

`project3/inference/model_loader.py` lazily loads and caches
`MatchScorer.from_checkpoint()` for the tuned checkpoint. Person 4 resolves the
job/candidate pair, builds the existing Person 1 application features for
descriptive explanations, and passes skills and experience to
`MatchScorer.score()`. The scorer applies its checkpoint-compatible numeric
features and the preprocessing statistics embedded in the checkpoint.

Person 4's `contributing_features` remain descriptive application-feature
summaries; they are not model attributions. The response warns users of this.
The trained model's score is not explained by claiming a causal effect for any
one feature.

## Feature and skill limitations

The saved 15-skill vocabulary is used for individual skill identities.
Vocabulary-supported overlap features use only supported skills. Rare or
out-of-vocabulary canonical skills are mapped to the model's unknown token,
included in the checkpoint-compatible broad skill-count inputs, and retained
in the response's excluded-skill/explainability fields. Unresolved strings are
reported and are not included in canonical counts.

The numeric input order is:

1. `f_overlap_required`
2. `f_n_missing_required`
3. `f_n_job_skills`
4. `f_n_candidate_skills`
5. `f_exp_compat`
6. `f_candidate_exp_years`
7. `f_job_exp_years`

Missing experience remains NaN until the checkpoint preprocessor applies its
stored medians, means, standard deviations, and missing indicators. Inference
does not fit new preprocessing statistics.

## Training data and labels

- Job source: `project3/data/processed/jobs_featurised.csv` (300 postings).
- Labels: proxy/synthetic pairs; no genuine matching labels are available.
- Candidate profiles: no real candidate profiles are present.

The score must not be interpreted as a validated estimate of candidate
quality, hiring likelihood, or employment outcome. Generalisability is
unknown.
