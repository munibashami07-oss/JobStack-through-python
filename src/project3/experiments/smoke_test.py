"""Step 1: baseline metrics, MLflow runs and a tiny Optuna study.

Run from the project root:  python -m src.project3.experiments.smoke_test
"""
import mlflow
import optuna
from sklearn.neural_network import MLPClassifier

from src.project3.evaluation.metrics import best_threshold, evaluate
from src.project3.experiments.demo_data import load_demo_data

SEED = 42
TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "project3-smoke-test"


def log_run(name, model_type, params, metrics):
    with mlflow.start_run(run_name=name, nested=mlflow.active_run() is not None):
        mlflow.set_tags({"model_type": model_type, "data": "SYNTHETIC"})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)


def run_baseline(x_val, y_val):
    """Rule-based baseline: score = share of required skills the candidate has."""
    scores = x_val[:, 0]
    threshold = best_threshold(y_val, scores)
    metrics = evaluate(y_val, scores, threshold)
    log_run("baseline-required-overlap", "baseline", {"threshold": threshold}, metrics)
    return metrics


def train_and_score(params, x_train, y_train, x_val):
    """STAND-IN for Person 2's PyTorch training function. Replace only this."""
    model = MLPClassifier(
        hidden_layer_sizes=(params["hidden_size"],),
        learning_rate_init=params["learning_rate"],
        batch_size=params["batch_size"],
        alpha=params["weight_decay"],
        max_iter=100,
        random_state=SEED,
    )
    model.fit(x_train, y_train)
    return model.predict_proba(x_val)[:, 1]


def make_objective(x_train, y_train, x_val, y_val):
    def objective(trial):
        params = {
            "hidden_size": trial.suggest_categorical("hidden_size", [32, 64, 128]),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        }
        scores = train_and_score(params, x_train, y_train, x_val)
        metrics = evaluate(y_val, scores, best_threshold(y_val, scores))
        log_run(f"trial-{trial.number}", "stand-in-mlp", params, metrics)
        return metrics["f1"]

    return objective


def main(n_trials=5):
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    (x_train, y_train), (x_val, y_val) = load_demo_data(SEED)

    print("Baseline:", run_baseline(x_val, y_val))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    with mlflow.start_run(run_name="optuna-smoke-study"):
        study.optimize(make_objective(x_train, y_train, x_val, y_val), n_trials=n_trials)
        mlflow.log_metric("best_val_f1", study.best_value)
        mlflow.log_params(study.best_params)

    print("Best trial:", study.best_trial.number)
    print("Best validation F1:", round(study.best_value, 3))
    print("Best params:", study.best_params)


if __name__ == "__main__":
    main()
