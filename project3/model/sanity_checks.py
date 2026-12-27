"""Sanity checks to run BEFORE any tuning (Person 2).

1. memorise a tiny subset (a model that cannot even do this is broken),
2. shuffle the labels (performance must fall to chance, otherwise something leaks),
3. sensitivity: adding a missing required skill should raise the score, removing a matched one should lower it.

    python -m project3.model.sanity_checks
"""
from __future__ import annotations

import json
import random
from dataclasses import replace
from typing import Sequence

import numpy as np

from project3.model.config import ModelConfig, TrainConfig
from project3.model.dataset import PairExample, encode_pairs, PairDataset, make_loader
from project3.model.inference import MatchScorer, _validate_pair
from project3.model.masking import canonical_skills
from project3.model.train import evaluate, train


def memorize_small_subset(examples: Sequence[PairExample], vocab, n: int = 16, seed: int = 42) -> dict:
    """Train on `n` pairs (no dropout, no weight decay, no early stopping) and check it can fit them."""
    rng = random.Random(seed)
    subset = rng.sample(list(examples), min(n, len(examples)))
    if len({e.label for e in subset}) < 2:  # make sure both classes are present
        subset = [e for e in examples if e.label == 1][: n // 2] + [e for e in examples if e.label == 0][: n // 2]
    mc = ModelConfig(vocab_size=vocab.size, dropout=0.0, embedding_dim=16, hidden_sizes=(32, 16))
    tc = TrainConfig(seed=seed, epochs=400, batch_size=len(subset), learning_rate=1e-2, weight_decay=0.0,
                     scheduler="none", early_stopping_patience=400, min_delta=-1.0, grad_clip=0.0)
    res = train(subset, subset, vocab, mc, tc)
    return {"n": len(subset), "train_accuracy": res.train_metrics["accuracy"], "train_loss": res.train_metrics["loss"],
            "passed": res.train_metrics["accuracy"] >= 0.95}


def label_shuffle_check(train_ex: Sequence[PairExample], val_ex: Sequence[PairExample], test_ex: Sequence[PairExample],
                        vocab, seeds: Sequence[int] = (0, 1, 2, 3, 4)) -> dict:
    """Train on shuffled labels; ROC-AUC on the real test labels should be near 0.5.

    The test split is used ONLY here, as a leakage alarm, never to choose anything.
    """
    aucs, real = [], []
    for seed in seeds:
        rng = random.Random(seed)
        def shuffled(exs):
            labels = [e.label for e in exs]; rng.shuffle(labels)
            return [replace(e, label=l) for e, l in zip(exs, labels)]
        res = train(shuffled(train_ex), shuffled(val_ex), vocab, train_config=TrainConfig(seed=seed))
        enc = encode_pairs(test_ex, vocab, res.model_config.max_skills)
        aucs.append(evaluate(res.model, make_loader(PairDataset(enc, res.preprocessor), 256))["auc"])
        real_res = train(train_ex, val_ex, vocab, train_config=TrainConfig(seed=seed))
        real.append(evaluate(real_res.model, make_loader(PairDataset(enc, real_res.preprocessor), 256))["auc"])
    mean = float(np.mean(aucs))
    return {"seeds": list(seeds), "shuffled_auc_mean": mean, "shuffled_auc_values": [round(a, 3) for a in aucs],
            "real_label_auc_mean": float(np.mean(real)), "passed": 0.35 <= mean <= 0.65}


def sensitivity_check(scorer: MatchScorer, pairs: Sequence[PairExample]) -> dict:
    """Does the score move the right way when a required skill is added to / removed from the candidate?"""
    up_total = up_ok = down_total = down_ok = 0
    for ex in pairs:
        ex = _validate_pair(ex)
        job_c, _ = canonical_skills(ex.job_skills)
        cand_c, _ = canonical_skills(ex.candidate_skills)
        base = scorer.score(ex)["score"]
        for skill in sorted(set(job_c) - set(cand_c)):
            added = PairExampleCopy(ex, candidate_skills=list(ex.candidate_skills) + [skill])
            up_total += 1; up_ok += scorer.score(added)["score"] > base
        for skill in sorted(set(job_c) & set(cand_c)):
            down_total += 1; down_ok += scorer.score_with_skill_masked(ex, skill) < base
    return {"add_required_skill_raises_score": up_ok / up_total if up_total else None, "n_add": up_total,
            "remove_matched_skill_lowers_score": down_ok / down_total if down_total else None, "n_remove": down_total}


def PairExampleCopy(ex: PairExample, **changes) -> PairExample:
    return replace(ex, **changes)


def main() -> None:
    from project3.model.dataset import load_vocabulary
    from project3.model.synthetic_pairs import generate_pairs, load_job_side, split_pairs
    vocab = load_vocabulary()
    jobs, _ = load_job_side()
    parts = split_pairs(generate_pairs(jobs, vocab.vocabulary_)[0])
    out = {"memorize": memorize_small_subset(parts["train"], vocab),
           "label_shuffle": label_shuffle_check(parts["train"], parts["val"], parts["test"], vocab)}
    res = train(parts["train"], parts["val"], vocab)
    scorer = MatchScorer(res.model, res.preprocessor, vocab.vocabulary_, vocab.min_count)
    out["sensitivity"] = sensitivity_check(scorer, parts["val"])
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
