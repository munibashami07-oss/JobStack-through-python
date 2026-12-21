"""Architecture: shapes, masking behaviour, configuration switches."""
import pytest
import torch

from project3.model.config import NUMERIC_DIM, ModelConfig, TrainConfig
from project3.model.masking import pad_sequences
from project3.model.network import MatchingNetwork


def _batch(pad_to=None):
    job, jm = pad_sequences([[2, 3, 4], [5], []], pad_to)
    cand, cm = pad_sequences([[2, 3], [6, 7], [4]], pad_to)
    torch.manual_seed(0)
    return job, jm, cand, cm, torch.randn(3, NUMERIC_DIM)


def _model(**kw):
    torch.manual_seed(1)
    return MatchingNetwork(ModelConfig(vocab_size=8, **kw)).eval()


def test_forward_returns_one_finite_score_per_pair():
    out = _model()(*_batch())
    assert out.shape == (3,) and torch.isfinite(out).all()


def test_gradients_reach_embeddings_and_head():
    m = _model().train()
    m(*_batch()).sum().backward()
    assert m.job_encoder.embedding.weight.grad is not None
    assert all(p.grad is not None for p in m.head.parameters())


def test_padding_length_does_not_change_the_score():
    m = _model()
    assert torch.allclose(m(*_batch()), m(*_batch(pad_to=25)), atol=1e-6)


def test_padding_embedding_values_do_not_change_the_score():
    m = _model()
    before = m(*_batch())
    with torch.no_grad():
        m.job_encoder.embedding.weight[0] = torch.randn(m.config.embedding_dim) * 1000
    assert torch.allclose(before, m(*_batch()), atol=1e-6)


@pytest.mark.parametrize("pooling", ["mean", "max"])
def test_skill_order_does_not_matter(pooling):
    m = _model(pooling=pooling)
    num = torch.randn(1, NUMERIC_DIM)
    a, am = pad_sequences([[2, 3, 4]]); b, bm = pad_sequences([[4, 2, 3]])
    assert torch.allclose(m(a, am, a, am, num), m(b, bm, b, bm, num), atol=1e-6)


@pytest.mark.parametrize("kw", [
    {"pooling": "max"}, {"norm": "layer"}, {"norm": "batch"}, {"activation": "gelu"}, {"activation": "tanh"},
    {"shared_encoder": False}, {"use_numeric": False}, {"use_skill_embeddings": False},
    {"hidden_sizes": (8,)}, {"hidden_sizes": ()}, {"embedding_dim": 4, "dropout": 0.0},
])
def test_every_configuration_builds_and_runs(kw):
    out = _model(**kw)(*_batch())
    assert out.shape == (3,) and torch.isfinite(out).all()


def test_separate_encoders_when_not_shared():
    assert _model(shared_encoder=False).job_encoder is not _model(shared_encoder=False).cand_encoder
    m = _model(shared_encoder=True)
    assert m.job_encoder is m.cand_encoder


def test_empty_skill_sets_are_fine():
    job, jm = pad_sequences([[]]); cand, cm = pad_sequences([[]])
    assert torch.isfinite(_model()(job, jm, cand, cm, torch.zeros(1, NUMERIC_DIM))).all()


def test_numeric_block_off_ignores_numeric_input():
    m = _model(use_numeric=False)
    a, am, b, bm, num = _batch()
    assert torch.allclose(m(a, am, b, bm, num), m(a, am, b, bm, num * 0 + 5), atol=1e-6)


def test_config_round_trip_and_validation():
    cfg = ModelConfig(vocab_size=15, hidden_sizes=(8, 4), dropout=0.1)
    assert ModelConfig.from_dict(cfg.to_dict()) == cfg
    for bad in [{"embedding_dim": 0}, {"pooling": "sum"}, {"activation": "x"}, {"norm": "x"}, {"dropout": 1.0},
                {"hidden_sizes": (0,)}, {"use_numeric": False, "use_skill_embeddings": False}, {"max_skills": 0}]:
        with pytest.raises(ValueError):
            ModelConfig(vocab_size=3, **bad)
    with pytest.raises(ValueError):
        ModelConfig.from_dict({"vocab_size": 3, "nonsense": 1})
    for bad in [{"scheduler": "x"}, {"class_weight": "x"}, {"epochs": 0}, {"learning_rate": 0}, {"early_stopping_patience": 0}]:
        with pytest.raises(ValueError):
            TrainConfig(**bad)
    assert TrainConfig.from_dict(TrainConfig(seed=7).to_dict()).seed == 7
