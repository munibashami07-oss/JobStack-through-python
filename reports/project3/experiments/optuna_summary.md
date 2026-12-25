# Optuna Study Summary

> All labels are PROXY/SYNTHETIC (same-origin sampling). These results are not real hiring outcomes and a score is not a hiring probability.

- Objective: mean binary cross-entropy over 4 grouped folds of the training split (minimize)
- Sampler: TPE, seed 42. Stopping rule: fixed number of trials (30); no pruning
- Trials: 30 completed, 0 pruned, 0 failed
- Early stopping inside each fold (patience 15, up to 200 epochs)
- Note: the held-out fold also drives early stopping, so cv loss is slightly optimistic

## Search space
| Hyperparameter | Range |
|---|---|
| embedding_dim | 8, 16, 32 |
| hidden_sizes | 32-16, 64-32, 32, 64 |
| dropout | 0.1 to 0.5 |
| learning_rate | 0.0001 to 0.01 (log) |
| weight_decay | 0.000001 to 0.001 (log) |
| batch_size | 16, 32, 64 |

## Best trial: 11 (cv loss 0.2876)
| Parameter | Value |
|---|---|
| embedding_dim | 32 |
| hidden_sizes | 32-16 |
| dropout | 0.277275750071199 |
| learning_rate | 0.002549160183926901 |
| weight_decay | 0.00018774920959143443 |
| batch_size | 16 |
