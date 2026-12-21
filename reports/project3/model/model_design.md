# Model design: Project 3 neural matching model (Person 2)

> **Read this first.** No real candidate profiles and no verified match labels exist in the
> repository (`reports/project3/label_strategy.md`). Everything below was trained and measured on
> **proxy / synthetic pairs** (`project3/model/synthetic_pairs.py`). The numbers show that the
> pipeline works. They are **not** hiring performance and must not be reported as such.

## What one example is
One candidate-job pair. Job side: the real, canonical required skills and minimum experience of a
posting from Person 1's `jobs_featurised.csv`. Candidate side: a synthetic profile (see
*Training data*). Label: 1 = "profile derived from this job", 0 = "profile derived from a different
job in the same split". The label is a weak same-origin signal, not an outcome.

## Architecture (`network.py`, `layers.py`)
```
job skills  --index+mask--> SkillEncoder --+
                              (shared)     +--> InteractionBlock [u, v, u*v, |u-v|] --+
cand skills --index+mask--> SkillEncoder --+                                          +--> ScoringHead (MLP) --> raw score
numeric block (10 columns, Person 1's 7 features + 3 "was missing" flags) ------------+
```
* **SkillEncoder:** embedding table (vocabulary + PAD + UNK rows), then masked mean (or max) pooling.
* **InteractionBlock:** concatenates both vectors with their product and absolute difference.
* **ScoringHead:** MLP, default sizes (32, 16), ReLU, dropout 0.2, optional layer/batch norm.
* **Size:** 3,217 parameters at the default settings (embedding dim 16, 15-skill vocabulary). The data
  is tiny (352 training pairs from 44 jobs), so the model is deliberately small.
* Every size, activation, dropout, normalisation, pooling and embedding choice is a field of
  `ModelConfig` (`config.py`), so Person 3 can search over them without code changes.

## Input contract
| Input | Shape / type | Source |
| --- | --- | --- |
| `job_idx`, `cand_idx` | `[B, L]` long. 0 = PAD, 1 = UNK, skill *i* = *i* + 2 | `masking.skills_to_indices` |
| `job_mask`, `cand_mask` | `[B, L]` bool, True on real skills | `masking.pad_sequences` |
| `numeric` | `[B, 10]` float | `dataset.NumericPreprocessor` (fitted on train only) |

* Person 1's vocabulary (`skill_vocabulary.json`, 15 skills) is loaded, never refitted.
* A skill that resolves to a known name but is outside the vocabulary, or a string that cannot be
  resolved, becomes UNK and is **reported** (`unmapped_*`), never dropped.
* Lists longer than `max_skills` (32) are truncated and flagged. Experience outside 0-60 is rejected.
* **Padding never affects the score.** Pooling uses the mask, and tests change the padding length and
  overwrite the PAD embedding with huge values without changing the output.
* Numeric features come from Person 1's functions (`skill_overlap_features`, `exp_compat`,
  `build_numeric_feature_vector`), applied to strictly resolved skill names. Unknown experience is
  median-imputed and flagged, using statistics from the training split only.

## Output
`score_pairs` returns, per pair: `score` (sigmoid of the raw score, 0-1), `logit`, `matched_skills`,
`missing_skills`, `unmapped_*_skills` and `warnings`. **The score is a compatibility score. It is not
calibrated and not a probability of being hired.**

## Objective and training (`train.py`)
* Binary cross-entropy on the logit, optional `pos_weight` ("balanced") for class imbalance.
* AdamW, learning-rate schedule (plateau / cosine / none), gradient clipping (1.0), early stopping on
  validation loss (patience 15, `min_delta` 1e-4), best-checkpoint selection. All settings live in
  `TrainConfig` and are saved with the checkpoint.
* The numeric preprocessor is fitted on the training pairs only. The test split is not used in
  training or model choice. (`label_shuffle_check` uses it once, as a leakage alarm.)
* Seeds: Python, NumPy, torch and the DataLoader shuffle are all seeded from `TrainConfig.seed`.

## Training data (`synthetic_pairs.py`)
62 of the 300 jobs have at least two canonical skills and were used (train 44, val 6, test 12 jobs,
Person 1's split). Per job: 4 positives and 4 negatives, so 352 / 48 / 96 pairs. A candidate is a
noisy copy of a job's skills (each kept with p ~ U(0.5, 1), up to 2 random extras, experience near the
job's). Negatives copy a *different* job of the same split (other category preferred, never a
near-duplicate, Jaccard < 0.6). Jobs never cross splits. Because skill overlap is how the profiles are
built, **overlap predicts the label by construction**; a model trained here learns that construction.

## Explanation hooks for Person 4 (`inference.py`)
* `score_with_skill_masked(pair, skill, side)`: score with one skill removed from the candidate or the job.
* `skill_contributions(pair)`: for each *matched* skill the drop in score when it is removed; for each
  *missing* required skill the rise in score if the candidate had it. Only skills present in the input
  appear. These describe how this model reacts to its inputs; they are not causal claims.

## Findings and limitations
1. **No neural advantage on proxy labels.** A logistic regression on the numeric block (11 parameters)
   reaches validation AUC 0.997 against 0.989 for the default neural model (`ablation_results.md`).
   Skill embeddings add nothing here. This is what circular labels predict, so it says nothing about
   real matching quality. A real comparison needs labels that do not come from the same overlap.
2. **Tiny evaluation sets.** Validation is 48 pairs from 6 jobs, test 96 pairs from 12 jobs. Pairs of
   one job are not independent, so differences of a few points are noise.
3. **Narrow vocabulary.** Only 15 skills; 238 of 300 jobs have fewer than two and are unusable.
4. **Skills outside the vocabulary** (for example Docker, Django, Pandas) are UNK and carry no identity.
5. Label provenance, bias and uncertainty: proxy labels encode our own construction rule, not recruiter
   decisions; no personal attributes are used as features.

## Issues found in upstream components (reported, not changed)
* `skill_vocab.normalise_skill` has a last rule that accepts any text containing an alias as a
  substring, so "Documents" -> TypeScript ("ts"), "happy" -> Python ("py"), "JSON" -> JavaScript ("js").
  `masking.resolve_skill` ignores that rule. Person 1 should fix it at the source.
* Project 1's skill dictionary now has ".NET", "Kubernetes" and "Azure" as canonical skills, so
  `test_alias_match_dotnet` in `project3/tests/test_skill_vocab.py` fails (".net" now resolves to
  ".NET", not "C#"), and the aliases `kubernetes -> Docker`, `azure -> AWS` are shadowed. The saved
  vocabulary file is unaffected.
* Person 1's deliverables do not yet include `build_pairs.py`, negative sampling, cross-validation
  folds or a real pair dataset, so this model package ships its own clearly marked proxy generator.
