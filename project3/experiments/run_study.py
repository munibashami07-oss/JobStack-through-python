"""Optuna study: grouped cross-validation inside the TRAINING split, every trial logged to MLflow.

    python -m project3.experiments.run_study --trials 30
"""
import argparse
import json

import mlflow
import numpy as np
import optuna
from sklearn.model_selection import GroupKFold

from project3.experiments.common import (DATA_NOTE, EXPERIMENT, N_FOLDS, N_TRIALS, REPORT_DIR, SEED,
                                         TRACKING_URI, load_parts)
from project3.model.config import ModelConfig, TrainConfig
from project3.model.train import train

HIDDEN = {"32-16": (32, 16), "64-32": (64, 32), "32": (32,), "64": (64,)}


def configs(params, vocab_size):
    model = ModelConfig(vocab_size=vocab_size, embedding_dim=params["embedding_dim"],
                        hidden_sizes=HIDDEN[params["hidden_sizes"]], dropout=params["dropout"])
    training = TrainConfig(seed=SEED, batch_size=params["batch_size"],
                           learning_rate=params["learning_rate"], weight_decay=params["weight_decay"])
    return model, training


def suggest(trial):
    return {
        "embedding_dim": trial.suggest_categorical("embedding_dim", [8, 16, 32]),
        "hidden_sizes": trial.suggest_categorical("hidden_sizes", list(HIDDEN)),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
    }


def main(n_trials=N_TRIALS):
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    vocab, parts, _ = load_parts()
    pairs = parts["train"]
    # All pairs of one company/job group stay in the same fold (no leakage).
    folds = list(GroupKFold(N_FOLDS).split(pairs, groups=[p.group_id for p in pairs]))

    def objective(trial):
        params = suggest(trial)
        model_config, train_config = configs(params, vocab.size)
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.set_tags({"stage": "tuning", "labels": "proxy-synthetic"})
            mlflow.log_params(params)
            losses, aucs = [], []
            for fit_idx, held_idx in folds:
                result = train([pairs[i] for i in fit_idx], [pairs[i] for i in held_idx],
                               vocab, model_config, train_config)
                losses.append(result.val_metrics["loss"])
                aucs.append(result.val_metrics["auc"])
            loss = float(np.mean(losses))
            mlflow.log_metrics({"cv_loss": loss, "cv_loss_std": float(np.std(losses)),
                                "cv_auc": float(np.nanmean(aucs))})
        return loss

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    with mlflow.start_run(run_name="optuna-study") as run:
        study.optimize(objective, n_trials=n_trials)
        mlflow.log_params(study.best_params)
        mlflow.log_metric("best_cv_loss", study.best_value)

    states = [t.state.name for t in study.trials]
    summary = {"study_run_id": run.info.run_id, "best_trial": study.best_trial.number,
               "best_cv_loss": study.best_value, "best_params": study.best_params,
               "completed": states.count("COMPLETE"), "failed": states.count("FAIL"),
               "pruned": states.count("PRUNED")}
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "best_params.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = "\n".join(f"| {k} | {v} |" for k, v in study.best_params.items())
    (REPORT_DIR / "optuna_summary.md").write_text(f"""# Optuna Study Summary

> {DATA_NOTE}

- Objective: mean binary cross-entropy over {N_FOLDS} grouped folds of the training split (minimize)
- Sampler: TPE, seed {SEED}. Stopping rule: fixed number of trials ({n_trials}); no pruning
- Trials: {summary['completed']} completed, {summary['pruned']} pruned, {summary['failed']} failed
- Early stopping inside each fold (patience 15, up to 200 epochs)
- Note: the held-out fold also drives early stopping, so cv loss is slightly optimistic

## Search space
| Hyperparameter | Range |
|---|---|
| embedding_dim | 8, 16, 32 |
| hidden_sizes | {', '.join(HIDDEN)} |
| dropout | 0.1 to 0.5 |
| learning_rate | 0.0001 to 0.01 (log) |
| weight_decay | 0.000001 to 0.001 (log) |
| batch_size | 16, 32, 64 |

## Best trial: {study.best_trial.number} (cv loss {study.best_value:.4f})
| Parameter | Value |
|---|---|
{rows}
""", encoding="utf-8")
    print("Best trial", study.best_trial.number, "cv loss", round(study.best_value, 4), study.best_params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    main(parser.parse_args().trials)
