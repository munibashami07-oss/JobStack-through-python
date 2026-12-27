"""Pair encoding, numeric preprocessing (fit on train only) and the DataLoader."""
import math

import numpy as np
import pytest

from project3.model.config import NAN_ABLE_FEATURES, NUMERIC_DIM, NUMERIC_FEATURES
from project3.features.feature_engineering import skill_overlap_features
from project3.model.dataset import (
    NumericPreprocessor, PairDataset, PairExample, checkpoint_compatibility_numeric_features,
    collate, encode_pairs, fit_preprocessor, load_demo_pairs, load_vocabulary, make_loader,
    pair_numeric_features,
)
from project3.tests._model_helpers import make_pairs, tiny_vocab


def test_numeric_features_match_person1_demo_records():
    """The numeric block must agree with the overlap Person 1 stored in the demo pairs."""
    vocab = load_vocabulary()
    import json
    from project3.model.config import DEMO_PAIRS_PATH
    records = {r["pair_id"]: r for r in json.loads(DEMO_PAIRS_PATH.read_text(encoding="utf-8"))}
    for ex in load_demo_pairs():
        f = pair_numeric_features(ex.job_skills, ex.candidate_skills, ex.job_exp_years, ex.candidate_exp_years, vocab)
        assert f["f_overlap_required"] == pytest.approx(records[ex.pair_id]["overlap_required"])
        assert f["f_n_missing_required"] == records[ex.pair_id]["n_missing_required"]


def test_checkpoint_compatibility_counts_rare_canonical_but_not_unresolved_skills():
    vocab = tiny_vocab()
    job_skills = ["Python", ".NET", "Haskell", ".NET"]
    candidate_skills = ["Python", ".NET", "Unlisted Tool"]

    features = checkpoint_compatibility_numeric_features(
        job_skills, candidate_skills, 3, 4, vocab
    )

    assert list(features) == NUMERIC_FEATURES
    assert features["f_overlap_required"] == 1.0
    assert features["f_n_missing_required"] == 0.0
    assert features["f_n_job_skills"] == 2.0
    assert features["f_n_candidate_skills"] == 2.0
    assert features["f_exp_compat"] == 1.0
    assert features["f_candidate_exp_years"] == 4.0
    assert features["f_job_exp_years"] == 3.0


def test_application_features_keep_supported_counts_and_explain_excluded_skills():
    vocab = tiny_vocab()
    result = skill_overlap_features(
        ["Python", ".NET", "Haskell"],
        ["Python", ".NET", "Unlisted Tool"],
        vocab,
    )

    assert result["n_job_skills"] == 1
    assert result["n_candidate_skills"] == 1
    assert result["overlap_required"] == 1.0
    assert sum(result["job_vec"]) == 1
    assert sum(result["cand_vec"]) == 1
    assert ".NET" in result["job_excluded_skills"]
    assert ".NET" in result["candidate_excluded_skills"]
    assert "Haskell" in result["job_unmapped_skills"]
    assert "Unlisted Tool" in result["candidate_unmapped_skills"]


def test_pair_encoding_uses_checkpoint_compatibility_feature_order_and_values():
    vocab = tiny_vocab()
    example = PairExample(
        "p", "j", ["Python", ".NET", "Haskell"], ["Python", ".NET"],
        job_exp_years=None, candidate_exp_years=3,
    )
    encoded = encode_pairs(
        [example],
        vocab,
        numeric_feature_fn=checkpoint_compatibility_numeric_features,
    )

    assert encoded.numeric_raw.shape == (1, 7)
    assert encoded.numeric_raw[0, :4].tolist() == [1.0, 0.0, 2.0, 2.0]
    assert np.isnan(encoded.numeric_raw[0, 4])
    assert encoded.numeric_raw[0, 5] == 3.0
    assert np.isnan(encoded.numeric_raw[0, 6])


def test_demo_pairs_are_marked_synthetic():
    assert all(p.is_synthetic and p.label_source == "synthetic_demo" for p in load_demo_pairs())


def test_encoding_shapes_and_labels():
    enc = encode_pairs(make_pairs(10), tiny_vocab())
    assert len(enc) == 10 and enc.numeric_raw.shape == (10, len(NUMERIC_FEATURES))
    assert set(enc.labels.tolist()) <= {0.0, 1.0}


def test_unlabelled_pairs_get_nan_label():
    ex = PairExample("p", "j", ["Python"], ["Python"])
    assert math.isnan(encode_pairs([ex], tiny_vocab()).labels[0])


def test_preprocessor_uses_only_training_statistics():
    train = np.array([[1.0, 0, 2, 3, 1.0, 2.0, 1.0], [0.0, 2, 4, 3, -1.0, 4.0, 3.0]])
    other = np.array([[0.5, 1, 10, 30, 9.0, 40.0, 30.0]])
    pre = NumericPreprocessor().fit(train)
    before = pre.transform(other)
    assert pre.to_dict()["mean"] == NumericPreprocessor().fit(train).to_dict()["mean"]
    pre.fit(train)  # fitting again on the same train data changes nothing, `other` never influenced it
    assert np.allclose(before, pre.transform(other))
    assert np.allclose(pre.transform(train)[:, :7].mean(axis=0), 0.0, atol=1e-6)


def test_missing_values_are_imputed_and_flagged():
    pre = NumericPreprocessor().fit(np.array([[1.0, 0, 2, 3, 1.0, 2.0, 1.0], [0.0, 2, 4, 3, 3.0, 4.0, 3.0]]))
    raw = np.array([[1.0, 0, 2, 3, np.nan, np.nan, np.nan]])
    out = pre.transform(raw)
    assert out.shape == (1, NUMERIC_DIM) and np.isfinite(out).all()
    assert out[0, len(NUMERIC_FEATURES):].tolist() == [1.0] * len(NAN_ABLE_FEATURES)


def test_checkpoint_preprocessor_preserves_saved_statistics_and_returns_float32_ten_features():
    import json
    from project3.model.config import MODEL_DIR

    metadata = json.loads((MODEL_DIR / "matching_model_tuned.json").read_text(encoding="utf-8"))
    pre = NumericPreprocessor.from_dict(metadata["preprocessor"])
    saved_statistics = pre.to_dict()
    raw = np.array([[1.0, 0.0, 2.0, 2.0, np.nan, np.nan, 4.0]])

    out = pre.transform(raw)

    assert out.shape == (1, NUMERIC_DIM)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert out[0, len(NUMERIC_FEATURES):].tolist() == [1.0, 1.0, 0.0]
    assert pre.to_dict() == saved_statistics


def test_all_missing_column_does_not_break_fit():
    raw = np.array([[1.0, 0, 2, 3, np.nan, np.nan, np.nan], [0.0, 1, 2, 3, np.nan, np.nan, np.nan]])
    assert np.isfinite(NumericPreprocessor().fit(raw).transform(raw)).all()


def test_preprocessor_round_trip_and_errors():
    raw = np.random.default_rng(0).normal(size=(6, len(NUMERIC_FEATURES)))
    pre = NumericPreprocessor().fit(raw)
    assert np.allclose(pre.transform(raw), NumericPreprocessor.from_dict(pre.to_dict()).transform(raw))
    with pytest.raises(RuntimeError):
        NumericPreprocessor().transform(raw)
    with pytest.raises(ValueError):
        pre.transform(raw[:, :3])
    with pytest.raises(ValueError):
        NumericPreprocessor.from_dict({**pre.to_dict(), "features": ["other"]})


@pytest.mark.parametrize("years", [-1, 61, True, "3"])
def test_invalid_experience_is_rejected(years):
    ex = PairExample("p", "j", ["Python"], ["Python"], candidate_exp_years=years)
    with pytest.raises(ValueError):
        encode_pairs([ex], tiny_vocab())


def test_collate_pads_to_longest_in_batch_and_masks():
    vocab = tiny_vocab()
    enc = encode_pairs([PairExample("a", "j", ["Python", "SQL", "Git"], ["Python"]),
                        PairExample("b", "j", ["Python"], ["Python", "SQL"])], vocab)
    ds = PairDataset(enc, fit_preprocessor(enc))
    b = collate([ds[0], ds[1]])
    assert b["job_idx"].shape == (2, 3) and b["cand_idx"].shape == (2, 2)
    assert b["job_mask"].sum(dim=1).tolist() == [3, 1] and b["numeric"].shape == (2, NUMERIC_DIM)


def test_loader_shuffle_is_reproducible_for_a_seed():
    enc = encode_pairs(make_pairs(30), tiny_vocab())
    ds = PairDataset(enc, fit_preprocessor(enc))
    order = lambda seed: [b["label"].tolist() for b in make_loader(ds, 8, shuffle=True, seed=seed)]
    assert order(3) == order(3) and order(3) != order(4)
