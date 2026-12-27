"""Tests for project3/features/feature_engineering.py"""
import math
import pytest
import numpy as np

from project3.features.feature_engineering import (
    exp_compat, experience_band, skill_overlap_features,
    build_numeric_feature_vector, parse_job_skills_column,
    parse_pipe_skills_column,
)
from project3.features.skill_vocab import SkillVocabulary


@pytest.fixture
def vocab():
    v = SkillVocabulary(min_count=1)
    v.fit([["Python", "SQL", "React", "Docker", "Git", "Communication"]])
    return v


# ---------------------------------------------------------------------------
# exp_compat
# ---------------------------------------------------------------------------

def test_exp_compat_positive():
    assert exp_compat(5.0, 3.0) == pytest.approx(2.0)


def test_exp_compat_negative():
    assert exp_compat(1.0, 4.0) == pytest.approx(-3.0)


def test_exp_compat_exact():
    assert exp_compat(3.0, 3.0) == pytest.approx(0.0)


def test_exp_compat_clamped_high():
    assert exp_compat(20.0, 0.0) == pytest.approx(10.0)


def test_exp_compat_clamped_low():
    assert exp_compat(0.0, 20.0) == pytest.approx(-10.0)


def test_exp_compat_candidate_none():
    assert exp_compat(None, 3.0) is None


def test_exp_compat_job_none():
    assert exp_compat(3.0, None) is None


def test_exp_compat_both_none():
    assert exp_compat(None, None) is None


# ---------------------------------------------------------------------------
# experience_band
# ---------------------------------------------------------------------------

def test_band_entry():
    assert experience_band(0.5) == "entry"


def test_band_junior():
    assert experience_band(2.0) == "junior"


def test_band_mid():
    assert experience_band(5.0) == "mid"


def test_band_senior():
    assert experience_band(8.0) == "senior"


def test_band_none_is_unknown():
    assert experience_band(None) == "unknown"


def test_band_nan_is_unknown():
    assert experience_band(float("nan")) == "unknown"


# ---------------------------------------------------------------------------
# skill_overlap_features
# ---------------------------------------------------------------------------

def test_overlap_full_match(vocab):
    result = skill_overlap_features(["Python", "SQL"], ["Python", "SQL", "Git"], vocab)
    assert result["overlap_required"] == pytest.approx(1.0)
    assert result["n_missing_required"] == 0


def test_overlap_no_match(vocab):
    result = skill_overlap_features(["Python", "SQL"], ["Communication"], vocab)
    assert result["overlap_required"] == pytest.approx(0.0)
    assert result["n_missing_required"] == 2


def test_overlap_partial(vocab):
    result = skill_overlap_features(["Python", "SQL", "Docker"], ["Python"], vocab)
    assert 0.0 < result["overlap_required"] < 1.0
    assert result["n_missing_required"] == 2


def test_job_vec_length(vocab):
    result = skill_overlap_features(["Python"], ["SQL"], vocab)
    assert len(result["job_vec"]) == vocab.size
    assert len(result["cand_vec"]) == vocab.size


def test_overlap_empty_job_skills(vocab):
    result = skill_overlap_features([], ["Python"], vocab)
    assert result["overlap_required"] == 0.0


def test_overlap_counts_only_vocabulary_supported_skills():
    v = SkillVocabulary(min_count=3)
    v.fit([
        ["Python", "SQL", "Pandas"],
        ["Python", "SQL"],
        ["Python", "SQL"],
    ])
    result = skill_overlap_features(
        ["Python", "SQL", "Pandas", "Django"],
        ["Python", "Docker"],
        v,
    )
    assert result["n_job_skills"] == 2
    assert result["n_candidate_skills"] == 1
    assert result["n_missing_required"] == 1
    assert result["overlap_required"] == pytest.approx(0.5)
    assert len(result["job_vec"]) == v.size
    assert len(result["cand_vec"]) == v.size
    assert sum(result["job_vec"]) == 2
    assert sum(result["cand_vec"]) == 1
    assert "Pandas" in result["job_excluded_skills"]
    assert "Django" in result["job_excluded_skills"]
    assert "Docker" in result["candidate_excluded_skills"]


# ---------------------------------------------------------------------------
# build_numeric_feature_vector
# ---------------------------------------------------------------------------

def test_numeric_vector_keys():
    vec = build_numeric_feature_vector(0.5, 2, 4, 3, 1.0, 4.0, 3.0)
    expected = {
        "f_overlap_required", "f_n_missing_required", "f_n_job_skills",
        "f_n_candidate_skills", "f_exp_compat", "f_candidate_exp_years",
        "f_job_exp_years",
    }
    assert set(vec.keys()) == expected


def test_numeric_vector_nan_for_unknown():
    vec = build_numeric_feature_vector(0.5, 2, 4, 3, None, None, None)
    assert math.isnan(vec["f_exp_compat"])
    assert math.isnan(vec["f_candidate_exp_years"])
    assert math.isnan(vec["f_job_exp_years"])


# ---------------------------------------------------------------------------
# parse_job_skills_column
# ---------------------------------------------------------------------------

def test_parse_list_string():
    result = parse_job_skills_column("['Python', 'SQL', 'React']")
    assert "Python" in result
    assert "SQL" in result
    assert len(result) == 3


def test_parse_actual_list():
    result = parse_job_skills_column(["Python", "SQL"])
    assert result == ["Python", "SQL"]


def test_parse_empty_list_string():
    result = parse_job_skills_column("[]")
    assert result == []


def test_parse_none_returns_empty():
    assert parse_job_skills_column(None) == []


def test_parse_nan_returns_empty():
    assert parse_job_skills_column(float("nan")) == []


# ---------------------------------------------------------------------------
# parse_pipe_skills_column
# ---------------------------------------------------------------------------

def test_parse_pipe_string():
    result = parse_pipe_skills_column("Python|SQL|React")
    assert result == ["Python", "SQL", "React"]


def test_parse_pipe_none():
    assert parse_pipe_skills_column(None) == []
