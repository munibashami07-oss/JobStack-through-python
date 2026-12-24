# Optuna Study Summary

> Status: TEMPLATE. Fill in only with results from the real study.

- Data version / split manifest: TBD (Person 1)
- Model: TBD (Person 2)
- Objective: validation F1, maximize (confirm with team)
- Sampler and seed: TPE, 42

## Search space
| Hyperparameter | Range |
|---|---|
| hidden_size | 32, 64, 128 |
| learning_rate | 0.0001 to 0.01 (log) |
| batch_size | 16, 32, 64 |
| weight_decay | 0.000001 to 0.001 (log) |

## Results
- Trials completed / pruned / failed: TBD
- Stopping rule: TBD
- Best trial number and validation F1: TBD
- Best parameters: TBD
