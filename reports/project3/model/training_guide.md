# Training guide (Person 2)

All commands run from the repository root. Python 3.12/3.13, `pip install -r project3/requirements-project3.txt`
(adds `torch`). Training uses **proxy / synthetic pairs** until the team and instructor approve a label
strategy (`label_strategy.md`).

## Train
```
python -m project3.model.train --seed 42 --out models/project3/matching_model_v1.pt --quiet
```
Options: `--embedding-dim`, `--dropout`, `--epochs`, `--class-weight {none,balanced}`. Everything else
is the default of `ModelConfig` / `TrainConfig` (`project3/model/config.py`). The command rebuilds the
pairs from Person 1's files with the same seed, trains, and writes `matching_model_v1.pt` plus a
human-readable `matching_model_v1.json` (configuration, vocabulary, preprocessor statistics, label
provenance, metrics).

## What to expect (seed 42, default configuration)
| Item | Value |
| --- | --- |
| Pairs (train / val / test) | 352 / 48 / 96 (44 / 6 / 12 jobs) |
| Best epoch / stopped at | 24 / 39 (early stopping, patience 15) |
| Parameters | 3,217 |
| Train loss / accuracy / AUC | 0.187 / 0.932 / 0.979 |
| Validation loss / accuracy / AUC | 0.188 / 0.917 / 0.986 |
| Runtime | about 3 s on one CPU thread |
| Checkpoint size | about 18 KB |

## Reproduction tolerance
Two runs in separate processes on the same machine and library versions gave identical validation
metrics and bit-identical weights. On another machine or torch build, small floating-point
differences are possible; accept a validation-loss difference up to 0.01 and a best epoch within +-3.
Note the library versions used for a result: torch 2.16.0 (CPU), scikit-learn 1.9.1, Python 3.12.
Do not report a result whose seed, data version or configuration was not recorded; they are all in the
checkpoint JSON.

## Use the trained model
```python
from project3.model.inference import MatchScorer
scorer = MatchScorer.from_checkpoint("models/project3/matching_model_v1.pt")
scorer.score({"job_skills": ["Python", "SQL"], "candidate_skills": ["Python"],
              "job_exp_years": 2, "candidate_exp_years": 1})
```
Checkpoints are read with `torch.load(weights_only=True)`. Only load files from our repository.

## For Person 3 (Optuna / MLflow)
```python
from project3.model.config import ModelConfig, TrainConfig
from project3.model.train import train
res = train(train_pairs, val_pairs, vocab,
            ModelConfig(vocab_size=vocab.size, embedding_dim=8, hidden_sizes=(32, 16), dropout=0.2),
            TrainConfig(seed=42, learning_rate=1e-3, batch_size=32))
res.val_metrics   # {"loss", "accuracy", "auc", "n"}; res.history; res.best_epoch; res.n_parameters
```
Searchable fields: `embedding_dim`, `hidden_sizes`, `activation`, `dropout`, `norm`, `pooling`,
`shared_encoder`, `use_numeric`, `use_skill_embeddings`, `learning_rate`, `weight_decay`, `batch_size`,
`scheduler`, `class_weight`. Use validation metrics only. The test split is for the final comparison.

## Checks and experiments
```
python -m pytest project3/tests -q                    # all Project 3 tests
python -m project3.model.sanity_checks               # memorise 16 pairs, shuffle labels, sensitivity
python -m project3.model.ablations                   # writes reports/project3/model/ablation_results.csv
python -m project3.model.profile_inference           # latency, throughput, memory
```
Sanity results (seed 42): the model fits a 16-pair subset to 100% accuracy; with shuffled labels the
mean test AUC over 5 seeds is 0.59 (runs 0.41-0.79, noisy because the test set is 96 pairs from 12
jobs) against 0.90 with real proxy labels; adding a missing required skill raises the score in 66 of 66
cases and removing a matched skill lowers it in 62 of 62.
