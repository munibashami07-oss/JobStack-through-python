"""Tests for project3/features/demo_pairs.py"""
import pytest
from project3.features.skill_vocab import SkillVocabulary
from project3.features.demo_pairs import generate_demo_pairs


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
