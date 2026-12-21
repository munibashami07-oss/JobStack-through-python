"""Ablations on the primary architecture (Person 2). Validation data only; the test split stays untouched.

    python -m project3.model.ablations
"""
from __future__ import annotations

import csv
import statistics
from dataclasses import replace
from pathlib import Path

from project3.model.config import REPORT_DIR, ModelConfig, TrainConfig, ensure_dir
from project3.model.dataset import load_vocabulary
from project3.model.reference_model import LogisticReference
from project3.model.synthetic_pairs import generate_pairs, load_job_side, split_pairs
from project3.model.train import train

VARIANTS = {
    "full (embeddings + numeric, dim 16)": {},
    "no numeric block": {"use_numeric": False},
    "no skill embeddings": {"use_skill_embeddings": False},
    "embedding dim 4": {"embedding_dim": 4},
    "embedding dim 8": {"embedding_dim": 8},
    "embedding dim 32": {"embedding_dim": 32},
    "no dropout": {"dropout": 0.0},
    "max pooling": {"pooling": "max"},
}


def run(seeds=(0, 1, 2, 3, 4)) -> list[dict]:
    vocab = load_vocabulary()
    jobs, _ = load_job_side()
    parts = split_pairs(generate_pairs(jobs, vocab.vocabulary_)[0])
    base = ModelConfig(vocab_size=vocab.size)
    rows = []
    for name, change in VARIANTS.items():
        mc = replace(base, **change)
        results = [train(parts["train"], parts["val"], vocab, mc, TrainConfig(seed=s)) for s in seeds]
        col = lambda f: [f(r) for r in results]
        rows.append({
            "variant": name, "parameters": results[0].n_parameters, "seeds": len(seeds),
            "val_loss_mean": statistics.mean(col(lambda r: r.val_metrics["loss"])),
            "val_loss_std": statistics.pstdev(col(lambda r: r.val_metrics["loss"])),
            "val_auc_mean": statistics.mean(col(lambda r: r.val_metrics["auc"])),
            "val_accuracy_mean": statistics.mean(col(lambda r: r.val_metrics["accuracy"])),
            "train_accuracy_mean": statistics.mean(col(lambda r: r.train_metrics["accuracy"])),
            "best_epoch_mean": statistics.mean(col(lambda r: r.best_epoch)),
        })
    ref = LogisticReference(vocab.vocabulary_).fit(parts["train"])
    val_scores = ref.score_pairs(parts["val"])
    from sklearn.metrics import accuracy_score, roc_auc_score
    y = [p.label for p in parts["val"]]
    rows.append({"variant": "reference: logistic regression (numeric block)", "parameters": len(ref.clf.coef_[0]) + 1, "seeds": 1,
                 "val_loss_mean": float("nan"), "val_loss_std": float("nan"),
                 "val_auc_mean": roc_auc_score(y, [s["score"] for s in val_scores]),
                 "val_accuracy_mean": accuracy_score(y, [s["score"] > 0.5 for s in val_scores]),
                 "train_accuracy_mean": accuracy_score([p.label for p in parts["train"]], [s["score"] > 0.5 for s in ref.score_pairs(parts["train"])]),
                 "best_epoch_mean": float("nan")})
    return rows


def main() -> None:
    rows = run()
    out = ensure_dir(REPORT_DIR) / "ablation_results.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['variant']:<52} params {r['parameters']:>5}  val loss {r['val_loss_mean']:.3f}  auc {r['val_auc_mean']:.3f}  acc {r['val_accuracy_mean']:.3f}  train acc {r['train_accuracy_mean']:.3f}")
    print("written:", out)


if __name__ == "__main__":
    main()
