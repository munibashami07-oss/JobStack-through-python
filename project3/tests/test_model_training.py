"""Training loop, early stopping, checkpoints, reproducibility."""
import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
import torch

from project3.model.config import ModelConfig, TrainConfig
from project3.model.dataset import PairDataset, encode_pairs, make_loader
from project3.model.inference import MatchScorer, ModelLoadError, load_checkpoint
from project3.model.train import evaluate, train
from project3.tests._model_helpers import make_pairs, tiny_vocab

VOCAB = tiny_vocab()
TRAIN, VAL = make_pairs(80, seed=1), make_pairs(30, seed=2, split="val")


def _fit(**tc):
    return train(TRAIN, VAL, VOCAB, train_config=TrainConfig(epochs=tc.pop("epochs", 25), **tc))


def test_training_reduces_the_loss():
    res = _fit(epochs=30, early_stopping_patience=30)
    assert res.history[-1]["train_loss"] < res.history[0]["train_loss"]
    assert res.val_metrics["accuracy"] > 0.7


def test_history_records_every_epoch_with_metrics():
    res = _fit(epochs=5, early_stopping_patience=5)
    assert [h["epoch"] for h in res.history] == [1, 2, 3, 4, 5]
    assert all(np.isfinite(h["val_loss"]) and h["lr"] > 0 for h in res.history)


def test_early_stopping_stops_and_keeps_the_best_epoch():
    res = _fit(epochs=50, early_stopping_patience=2, min_delta=10.0)   # nothing beats epoch 1 by 10
    assert res.stopped_early and res.best_epoch == 1 and res.stopped_epoch == 3


def test_best_weights_are_restored():
    res = _fit(epochs=40, early_stopping_patience=5)
    enc = encode_pairs(VAL, VOCAB, res.model_config.max_skills)
    val = evaluate(res.model, make_loader(PairDataset(enc, res.preprocessor), 256))
    assert val["loss"] == pytest.approx(res.best_val_loss, abs=1e-6)
    assert res.best_val_loss == min(h["val_loss"] for h in res.history)


def test_same_seed_gives_identical_runs_and_other_seed_differs():
    a, b, c = _fit(seed=5, epochs=8), _fit(seed=5, epochs=8), _fit(seed=6, epochs=8)
    assert a.history == b.history
    assert a.history != c.history


@pytest.mark.parametrize("kw", [{"scheduler": "none"}, {"scheduler": "cosine"}, {"scheduler": "plateau"},
                                {"grad_clip": 0.0}, {"class_weight": "balanced"}])
def test_training_options_run(kw):
    res = _fit(epochs=4, early_stopping_patience=4, **kw)
    assert np.isfinite(res.val_metrics["loss"])


def test_balanced_class_weight_handles_imbalance():
    skewed = make_pairs(80, seed=3, positive_rate=0.15)
    res = train(skewed, VAL, VOCAB, train_config=TrainConfig(epochs=6, class_weight="balanced"))
    assert np.isfinite(res.train_metrics["loss"])


def test_unlabelled_or_empty_data_and_vocab_mismatch_are_rejected():
    unlabeled = [replace(p, label=None) for p in TRAIN[:5]]
    with pytest.raises(ValueError):
        train(unlabeled, VAL, VOCAB)
    with pytest.raises(ValueError):
        train([], VAL, VOCAB)
    with pytest.raises(ValueError):
        train(TRAIN, VAL, VOCAB, model_config=ModelConfig(vocab_size=VOCAB.size + 1))


def test_validation_data_is_never_used_to_fit_the_preprocessor():
    res = _fit(epochs=2)
    enc = encode_pairs(TRAIN, VOCAB)
    from project3.model.dataset import fit_preprocessor
    assert res.preprocessor.to_dict() == fit_preprocessor(enc).to_dict()


# ------------------------------------------------------------------ checkpoints
def test_checkpoint_reload_gives_identical_scores(tmp_path):
    path = tmp_path / "m.pt"
    res = train(TRAIN, VAL, VOCAB, train_config=TrainConfig(epochs=6), checkpoint_path=path,
                label_info={"label_source": "proxy_test"})
    assert path.exists() and path.with_suffix(".json").exists()
    pairs = [{"job_skills": p.job_skills, "candidate_skills": p.candidate_skills,
              "job_exp_years": p.job_exp_years, "candidate_exp_years": p.candidate_exp_years} for p in VAL]
    live = MatchScorer(res.model, res.preprocessor, VOCAB.vocabulary_, VOCAB.min_count).score_pairs(pairs)
    loaded = MatchScorer.from_checkpoint(path).score_pairs(pairs)
    assert [r["logit"] for r in live] == [r["logit"] for r in loaded]
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["label_info"]["label_source"] == "proxy_test" and meta["vocabulary"] == VOCAB.vocabulary_


def test_checkpoint_loads_in_a_fresh_process(tmp_path):
    path = tmp_path / "m.pt"
    train(TRAIN, VAL, VOCAB, train_config=TrainConfig(epochs=4), checkpoint_path=path)
    pair = {"job_skills": ["Python", "SQL"], "candidate_skills": ["Python"], "job_exp_years": 2, "candidate_exp_years": 1}
    here = MatchScorer.from_checkpoint(path).score(pair)["logit"]
    code = ("import json,sys;from project3.model.inference import MatchScorer;"
            f"print(MatchScorer.from_checkpoint({str(path)!r}).score({pair!r})['logit'])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert float(out.stdout.strip().splitlines()[-1]) == here


def test_bad_checkpoints_raise_a_clear_error(tmp_path):
    with pytest.raises(ModelLoadError):
        load_checkpoint(tmp_path / "missing.pt")
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a checkpoint")
    with pytest.raises(ModelLoadError):
        load_checkpoint(bad)
    path = tmp_path / "wrong.pt"
    torch.save({"schema_version": "other"}, path)
    with pytest.raises(ModelLoadError):
        load_checkpoint(path)
