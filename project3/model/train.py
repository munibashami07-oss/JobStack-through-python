"""Configurable, repeatable training loop (Person 2).

    python -m project3.model.train --seed 42 --out models/project3/matching_model_v1.pt

Trains on PROXY/SYNTHETIC pairs (project3/model/synthetic_pairs.py) until real labels are approved.
Validation data drives early stopping and checkpoint choice; the test split is never used here.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from project3.model.config import MODEL_DIR, REPORT_DIR, ModelConfig, TrainConfig
from project3.model.dataset import (
    PairDataset, PairExample, encode_pairs, fit_preprocessor, load_vocabulary, make_loader,
)
from project3.model.inference import save_checkpoint
from project3.model.network import MatchingNetwork


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


@dataclass
class TrainResult:
    history: list[dict]
    best_epoch: int
    best_val_loss: float
    stopped_epoch: int
    stopped_early: bool
    train_metrics: dict          # at the best epoch, evaluated in eval mode (no dropout)
    val_metrics: dict
    n_parameters: int
    seconds: float
    checkpoint_path: str | None
    model: MatchingNetwork = field(repr=False, default=None)
    preprocessor: object = field(repr=False, default=None)
    model_config: ModelConfig = field(repr=False, default=None)
    train_config: TrainConfig = field(repr=False, default=None)


@torch.no_grad()
def evaluate(model: MatchingNetwork, loader, device: str = "cpu") -> dict:
    """Plain (unweighted) BCE loss, accuracy at 0.5 and ROC-AUC (NaN if one class only)."""
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    total, n, correct, scores, labels = 0.0, 0, 0, [], []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        logit = model(b["job_idx"], b["job_mask"], b["cand_idx"], b["cand_mask"], b["numeric"])
        total += loss_fn(logit, b["label"]).item()
        n += len(logit)
        correct += ((logit > 0).float() == b["label"]).sum().item()
        scores.append(logit.cpu().numpy()); labels.append(b["label"].cpu().numpy())
    y, s = np.concatenate(labels), np.concatenate(scores)
    auc = float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")
    return {"loss": total / max(n, 1), "accuracy": correct / max(n, 1), "auc": auc, "n": n}


def train(train_examples: Sequence[PairExample], val_examples: Sequence[PairExample], vocab,
          model_config: ModelConfig | None = None, train_config: TrainConfig | None = None,
          checkpoint_path: str | Path | None = None, label_info: dict | None = None,
          verbose: bool = False) -> TrainResult:
    """Train, validate every epoch, stop early, restore the best weights and (optionally) save them."""
    tc = train_config or TrainConfig()
    mc = model_config or ModelConfig(vocab_size=vocab.size)
    if mc.vocab_size != vocab.size:
        raise ValueError(f"model vocab_size {mc.vocab_size} != vocabulary size {vocab.size}")
    set_seed(tc.seed)
    started = time.time()

    enc_train = encode_pairs(train_examples, vocab, mc.max_skills)
    enc_val = encode_pairs(val_examples, vocab, mc.max_skills)
    if np.isnan(enc_train.labels).any() or np.isnan(enc_val.labels).any():
        raise ValueError("training and validation examples must all have a label")
    if len(enc_train) == 0 or len(enc_val) == 0:
        raise ValueError("need at least one training and one validation example")
    pre = fit_preprocessor(enc_train)            # statistics from TRAINING pairs only
    train_ds, val_ds = PairDataset(enc_train, pre), PairDataset(enc_val, pre)
    train_loader = make_loader(train_ds, tc.batch_size, shuffle=True, seed=tc.seed)
    train_eval_loader, val_loader = make_loader(train_ds, 256), make_loader(val_ds, 256)

    model = MatchingNetwork(mc).to(tc.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc.learning_rate, weight_decay=tc.weight_decay)
    scheduler = None
    if tc.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=tc.scheduler_factor, patience=tc.scheduler_patience)
    elif tc.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tc.epochs)
    pos_weight = None
    if tc.class_weight == "balanced":
        n_pos = float((enc_train.labels == 1).sum()); n_neg = float((enc_train.labels == 0).sum())
        if n_pos > 0 and n_neg > 0:
            pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=tc.device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    history, best_loss, best_epoch, best_state, bad = [], float("inf"), 0, None, 0
    stopped_early, last_epoch = False, 0
    for epoch in range(1, tc.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for b in train_loader:
            b = {k: v.to(tc.device) for k, v in b.items()}
            optimizer.zero_grad()
            logit = model(b["job_idx"], b["job_mask"], b["cand_idx"], b["cand_mask"], b["numeric"])
            loss = loss_fn(logit, b["label"])
            loss.backward()
            if tc.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            optimizer.step()
            running += loss.item() * len(logit); seen += len(logit)
        val = evaluate(model, val_loader, tc.device)
        history.append({"epoch": epoch, "train_loss": running / max(seen, 1), "val_loss": val["loss"],
                        "val_accuracy": val["accuracy"], "val_auc": val["auc"], "lr": optimizer.param_groups[0]["lr"]})
        if verbose:
            print(f"epoch {epoch:3d} train {history[-1]['train_loss']:.4f} val {val['loss']:.4f} acc {val['accuracy']:.3f}")
        if scheduler is not None:
            scheduler.step(val["loss"]) if tc.scheduler == "plateau" else scheduler.step()
        last_epoch = epoch
        if val["loss"] < best_loss - tc.min_delta:
            best_loss, best_epoch, bad = val["loss"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= tc.early_stopping_patience:
                stopped_early = True
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    train_metrics, val_metrics = evaluate(model, train_eval_loader, tc.device), evaluate(model, val_loader, tc.device)
    path = None
    if checkpoint_path is not None:
        path = str(save_checkpoint(
            checkpoint_path, model, tc, pre, vocab.vocabulary_, vocab.min_count,
            label_info=label_info,
            metrics={"best_epoch": best_epoch, "train": train_metrics, "val": val_metrics}))
    return TrainResult(history, best_epoch, best_loss, last_epoch, stopped_early, train_metrics, val_metrics,
                       model.n_parameters(), time.time() - started, path, model, pre, mc, tc)


# --------------------------------------------------------------------------- command line
def main(argv=None) -> None:
    from project3.model.synthetic_pairs import generate_pairs, load_job_side, split_pairs, LABEL_SOURCE

    ap = argparse.ArgumentParser(description="Train the Project 3 matching model on proxy/synthetic pairs.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(MODEL_DIR / "matching_model_v1.pt"))
    ap.add_argument("--embedding-dim", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--class-weight", default="none", choices=["none", "balanced"])
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    vocab = load_vocabulary()
    jobs, job_stats = load_job_side()
    pairs, pair_stats = generate_pairs(jobs, vocab.vocabulary_, seed=a.seed)
    parts = split_pairs(pairs)
    mc = ModelConfig(vocab_size=vocab.size, embedding_dim=a.embedding_dim, dropout=a.dropout)
    tc = TrainConfig(seed=a.seed, epochs=a.epochs, class_weight=a.class_weight)
    info = {"label_source": LABEL_SOURCE, "is_synthetic": True, "job_stats": job_stats, "pair_stats": pair_stats,
            "warning": "trained on proxy/synthetic pairs; not real hiring outcomes"}
    res = train(parts["train"], parts["val"], vocab, mc, tc, a.out, info, verbose=not a.quiet)
    print(json.dumps({"checkpoint": res.checkpoint_path, "best_epoch": res.best_epoch, "stopped_epoch": res.stopped_epoch,
                      "train": res.train_metrics, "val": res.val_metrics, "parameters": res.n_parameters,
                      "pairs": pair_stats}, indent=2, default=float))


if __name__ == "__main__":
    main()
