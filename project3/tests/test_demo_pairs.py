"""Tests for project3/features/demo_pairs.py"""
import pytest
import json
from pathlib import Path
from project3.features.skill_vocab import SkillVocabulary
from project3.features.demo_pairs import generate_demo_pairs
from project3.features.feature_engineering import skill_overlap_features, exp_compat


@pytest.fixture(scope="module")
def demo_vocab():
    v = SkillVocabulary(min_count=1)
    v.fit([
        ["Python", "SQL", "Pandas", "Docker", "Git", "React",
         "JavaScript", "TypeScript", "Node.js", "AWS", "Linux",
         "Communication", "Problem Solving", "Excel"],
    ])
    return v


@pytest.fixture(scope="module")
def demo_pairs(demo_vocab):
    return generate_demo_pairs(demo_vocab)


def test_generates_nine_pairs(demo_pairs):
    assert len(demo_pairs) == 9


def test_all_pairs_are_synthetic(demo_pairs):
    assert all(p.is_synthetic for p in demo_pairs)


def test_all_label_sources_are_synthetic_demo(demo_pairs):
    assert all(p.label_source == "synthetic_demo" for p in demo_pairs)


def test_all_pairs_have_binary_labels(demo_pairs):
    for p in demo_pairs:
        assert p.label in (0, 1)


def test_pair_ids_unique(demo_pairs):
    ids = [p.pair_id for p in demo_pairs]
    assert len(ids) == len(set(ids))


def test_strong_matches_all_have_label_one(demo_pairs):
    strong = [p for p in demo_pairs if p.pair_id.startswith("strong")]
    assert all(p.label == 1 for p in strong)
    assert len(strong) == 3


def test_weak_matches_all_have_label_zero(demo_pairs):
    weak = [p for p in demo_pairs if p.pair_id.startswith("weak")]
    assert all(p.label == 0 for p in weak)
    assert len(weak) == 3


def test_strong_match_has_high_overlap(demo_pairs):
    strong = [p for p in demo_pairs if p.pair_id.startswith("strong")]
    for p in strong:
        assert p.overlap_required == pytest.approx(1.0), (
            f"{p.pair_id}: overlap={p.overlap_required}, "
            f"missing={p.missing_skills}"
        )


def test_weak_match_has_low_overlap(demo_pairs):
    weak = [p for p in demo_pairs if p.pair_id.startswith("weak")]
    for p in weak:
        assert p.overlap_required < 0.5, (
            f"{p.pair_id}: overlap={p.overlap_required} should be < 0.5"
        )


def test_candidate_ids_contain_synthetic_prefix(demo_pairs):
    for p in demo_pairs:
        assert p.candidate_id.startswith("SYNTHETIC_")


def test_no_real_data_mixed_in(demo_pairs):
    """Confirm none of the demo pair job_ids reference real posting_ids."""
    for p in demo_pairs:
        assert p.job_id.startswith("demo_job_")


def test_saved_demo_pairs_reconstruct_from_saved_vocabulary():
    repo = Path(__file__).resolve().parents[2]
    vocab_data = json.loads(
        (repo / "project3/data/processed/skill_vocabulary.json").read_text(encoding="utf-8")
    )
    vocab = SkillVocabulary(min_count=vocab_data["min_count"])
    vocab.vocabulary_ = list(vocab_data["vocabulary"])
    vocab._index = {name: i for i, name in enumerate(vocab.vocabulary_)}
    vocab._is_fitted = True

    records = json.loads(
        (repo / "project3/data/demo/demo_pairs_SYNTHETIC.json").read_text(encoding="utf-8")
    )
    assert len(records) == 9

    for record in records:
        overlap = skill_overlap_features(
            record["job_skills"], record["candidate_skills"], vocab
        )
        exp = exp_compat(record["candidate_exp_years"], record["job_exp_years"])

        assert record["overlap_required"] == pytest.approx(overlap["overlap_required"])
        assert record["n_missing_required"] == overlap["n_missing_required"]
        assert record["n_matched"] == overlap["n_matched"]
        assert record["n_job_skills"] == overlap["n_job_skills"]
        assert record["n_candidate_skills"] == overlap["n_candidate_skills"]
        assert record["matched_skills"] == overlap["matched_skills"]
        assert record["missing_skills"] == overlap["missing_skills"]
        assert record["job_excluded_skills"] == overlap["job_excluded_skills"]
        assert record["candidate_excluded_skills"] == overlap["candidate_excluded_skills"]
        assert record["job_vec"] == overlap["job_vec"]
        assert record["cand_vec"] == overlap["cand_vec"]
        assert len(record["job_vec"]) == 15
        assert len(record["cand_vec"]) == 15
        if exp is None:
            assert record["exp_compat"] is None
        else:
            assert record["exp_compat"] == pytest.approx(exp)
