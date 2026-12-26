"""Train the selected configuration, compare all models on the test split and write the reports.

    python -m project3.evaluation.final_evaluation

Model selection uses training/validation data only. The test split is used here and nowhere else.
"""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np

from project3.evaluation.baselines import project2_job_fit, required_overlap
from project3.evaluation.metrics import best_threshold, evaluate, f1_interval
from project3.experiments.common import DATA_NOTE, EXPERIMENT, REPORT_DIR, SEED, TRACKING_URI, load_parts
from project3.experiments.run_study import configs
from project3.model.config import MODEL_DIR
from project3.model.inference import MatchScorer
from project3.model.reference_model import LogisticReference
from project3.model.train import train

CHECKPOINT = MODEL_DIR / "matching_model_tuned.pt"
REGISTERED_NAME = "project3-matching-model"


def neural_scores(scorer, pairs):
    return np.array([r["score"] for r in scorer.score_pairs(pairs)])


def skill_share(pair):
    """Share of the job's skills that the candidate has."""
    return len(set(pair.job_skills) & set(pair.candidate_skills)) / max(len(set(pair.job_skills)), 1)


def error_analysis(pairs, scores, predicted, threshold):
    """Describe the wrong predictions using counts from this run only."""
    false_pos = [(p, s) for p, s, g in zip(pairs, scores, predicted) if g and not p.label]
    false_neg = [(p, s) for p, s, g in zip(pairs, scores, predicted) if not g and p.label]
    lines = [f"- {len(false_pos)} false positives and {len(false_neg)} false negatives, "
             f"at a threshold of {threshold:.3f} chosen for F1 on validation data"]
    if false_pos:
        half = sum(skill_share(p) >= 0.5 for p, _ in false_pos)
        full = sum(skill_share(p) == 1 for p, _ in false_pos)
        low = sum(s < 0.5 for _, s in false_pos)
        lines += [f"- False positives: in {half} of {len(false_pos)} the candidate has at least half of the job's "
                  f"skills, and in {full} all of them. These pairs look like matches from skills alone, but the "
                  "proxy label is 0 because the candidate was not generated from that job",
                  f"- {low} of {len(false_pos)} false positives score below 0.5, so they come from the low threshold. "
                  "A higher threshold would remove them but could miss more true matches"]
    if false_neg:
        few = sum(skill_share(p) <= 0.5 for p, _ in false_neg)
        lines.append(f"- False negatives: in {few} of {len(false_neg)} the candidate has half or fewer of the job's skills, "
                     "so the pair looks weak although its proxy label is 1")
    lines.append("- Part of the error therefore comes from the proxy labels, not only from the model")
    return "\n".join(lines)


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    best = json.loads((REPORT_DIR / "best_params.json").read_text(encoding="utf-8"))
    vocab, parts, stats = load_parts()
    val, test = parts["val"], parts["test"]
    y_val, y_test = (np.array([p.label for p in s]) for s in (val, test))

    model_config, train_config = configs(best["best_params"], vocab.size)
    label_info = {"label_source": "proxy_same_origin_sampling", "is_synthetic": True}
    result = train(parts["train"], val, vocab, model_config, train_config, CHECKPOINT, label_info)
    tuned = MatchScorer.from_checkpoint(CHECKPOINT)
    reference = LogisticReference(vocab.vocabulary_).fit(parts["train"])

    scorers = {
        "rule-required-overlap": lambda s: required_overlap(s, vocab),
        "project2-job-fit": project2_job_fit,
        "logistic-regression": lambda s: np.array([r["score"] for r in reference.score_pairs(s)]),
        "pytorch-v1 (Person 2)": lambda s: neural_scores(MatchScorer.from_checkpoint(MODEL_DIR / "matching_model_v1.pt"), s),
        "pytorch-tuned": lambda s: neural_scores(tuned, s),
    }

    rows, test_scores, thresholds = [], {}, {}
    for name, score in scorers.items():
        threshold = best_threshold(y_val, score(val))          # chosen on validation
        scores = score(test)
        metrics = evaluate(y_test, scores, threshold)
        low, high = f1_interval(y_test, scores, threshold, [p.job_id for p in test])
        rows.append({"model": name, "threshold": round(threshold, 4),
                     **{k: round(v, 3) for k, v in metrics.items()},
                     "f1_ci_low": round(low, 3), "f1_ci_high": round(high, 3), "test_pairs": len(test)})
        test_scores[name], thresholds[name] = scores, threshold

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with (REPORT_DIR / "model_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    epochs = [h["epoch"] for h in result.history]
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, [h["train_loss"] for h in result.history], label="training loss")
    plt.plot(epochs, [h["val_loss"] for h in result.history], label="validation loss")
    plt.axvline(result.best_epoch, color="grey", linestyle="--", label="best epoch")
    plt.xlabel("epoch"); plt.ylabel("BCE loss"); plt.legend(); plt.tight_layout()
    plt.savefig(REPORT_DIR / "loss_curves.png", dpi=150); plt.close()

    predicted = test_scores["pytorch-tuned"] >= thresholds["pytorch-tuned"]
    errors = [f"| {p.pair_id} | {p.label} | {s:.3f} | {', '.join(p.job_skills)} | {', '.join(p.candidate_skills)} |"
              for p, s, guess in zip(test, test_scores["pytorch-tuned"], predicted) if guess != bool(p.label)]

    analysis = error_analysis(test, test_scores["pytorch-tuned"], predicted, thresholds["pytorch-tuned"])
    balance = "\n".join(f"| {name} | {len(parts[key])} | {sum(p.label for p in parts[key])} | "
                        f"{sum(not p.label for p in parts[key])} |"
                        for name, key in (("train", "train"), ("validation", "val"), ("test", "test")))

    with mlflow.start_run(run_name="final-tuned-model") as run:
        mlflow.set_tags({"stage": "final", "labels": "proxy-synthetic"})
        mlflow.log_params(best["best_params"])
        for h in result.history:
            mlflow.log_metrics({"train_loss": h["train_loss"], "val_loss": h["val_loss"]}, step=h["epoch"])
        tuned_row = next(r for r in rows if r["model"] == "pytorch-tuned")
        mlflow.log_metrics({f"test_{k}": tuned_row[k] for k in ("precision", "recall", "f1", "roc_auc")})
        logged = mlflow.pytorch.log_model(result.model.eval(), name="model", serialization_format="pickle",
                                          registered_model_name=REGISTERED_NAME)
        version = logged.registered_model_version
        for row in rows[:-1]:
            with mlflow.start_run(run_name=row["model"], nested=True):
                mlflow.set_tags({"stage": "baseline"})
                mlflow.log_metrics({f"test_{k}": row[k] for k in ("precision", "recall", "f1", "roc_auc")})

        table = "\n".join(
            f"| {r['model']} | {r['precision']} | {r['recall']} | {r['f1']} ({r['f1_ci_low']} to {r['f1_ci_high']}) "
            f"| {r['roc_auc']} | {r['false_positives']} | {r['false_negatives']} |" for r in rows)
        leader = max(rows, key=lambda r: r["f1"])
        overlapping = [r["model"] for r in rows if r is not leader and r["f1_ci_high"] >= leader["f1_ci_low"]]
        verdict = (f"Highest test F1: {leader['model']} ({leader['f1']}). " +
                   (f"Its interval overlaps with: {', '.join(overlapping)}, so this test set does not show "
                    "a clear difference between them." if overlapping else
                    "Its interval does not overlap with the other models."))
        gap = result.val_metrics["loss"] - result.train_metrics["loss"]
        (REPORT_DIR / "final_evaluation.md").write_text(f"""# Final Evaluation

> {DATA_NOTE}

## Protocol
- Labels: proxy/synthetic. A positive is a candidate generated from that job's skills
- Pairs: train {len(parts['train'])}, validation {len(val)}, test {len(test)} (jobs: {stats['train']['jobs']}, {stats['val']['jobs']}, {stats['test']['jobs']})
- Splits by job group (Person 1), seed {SEED}
- Each model's threshold was chosen on validation data; test data was not used for tuning

## Class balance
| Split | Pairs | Match (1) | No match (0) |
|---|---|---|---|
{balance}

## Test results
| Model | Precision | Recall | F1 (95% interval) | ROC-AUC | False positives | False negatives |
|---|---|---|---|---|---|---|
{table}

## Conclusion
{verdict}

## Overfitting check
- Best epoch {result.best_epoch}, stopped at epoch {result.stopped_epoch} (early stopping: {result.stopped_early})
- At the best epoch: training loss {result.train_metrics['loss']:.3f}, validation loss {result.val_metrics['loss']:.3f}, gap {gap:.3f}
- Curves: loss_curves.png
- Controls used: early stopping, dropout, weight decay

## Error analysis of the tuned model
{analysis}

### All wrong predictions
| Pair | Label | Score | Job skills | Candidate skills |
|---|---|---|---|---|
{chr(10).join(errors) if errors else '| none | | | | |'}

## Selected model
- Checkpoint: models/project3/matching_model_tuned.pt
- MLflow run ID: {run.info.run_id} (model URI: runs:/{run.info.run_id}/model)
- MLflow registered model: {REGISTERED_NAME}, version {version}

## Limitations
- No real candidates or hiring outcomes; skill overlap built the labels, so overlap rules are favoured
- Very small data: {stats['val']['jobs']} validation jobs and {stats['test']['jobs']} test jobs
- 15-skill vocabulary; other skills are treated as unknown
- Scores are not calibrated and are not hiring probabilities
""", encoding="utf-8")
        mlflow.log_artifacts(str(REPORT_DIR), artifact_path="reports")
        mlflow.log_artifact(str(CHECKPOINT), artifact_path="checkpoint")
    (REPORT_DIR / "selected_run.json").write_text(json.dumps(
        {"run_id": run.info.run_id, "registered_model": REGISTERED_NAME, "version": version}, indent=2), encoding="utf-8")

    for row in rows:
        print(f"{row['model']:<24} F1={row['f1']}  AUC={row['roc_auc']}")
    print(verdict)


if __name__ == "__main__":
    main()
