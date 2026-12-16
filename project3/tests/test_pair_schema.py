"""Tests for project3/features/pair_schema.py"""
import pytest
from pydantic import ValidationError
from project3.features.pair_schema import CandidatePairRecord


def _base_kwargs(**overrides):
    defaults = dict(
        pair_id="p_01",
        job_id="job_01",
        candidate_id="cand_01",
        job_title="Python Developer",
        job_skills=["Python", "SQL"],
        label_source="none",
        is_synthetic=True,
    )
    defaults.update(overrides)
    return defaults


def test_valid_pair_no_label():
    r = CandidatePairRecord(**_base_kwargs())
    assert r.label is None
    assert r.label_source == "none"


def test_valid_synthetic_demo_pair():
    r = CandidatePairRecord(**_base_kwargs(
        label=1,
        label_source="synthetic_demo",
        is_synthetic=True,
    ))
    assert r.label == 1
    assert r.is_synthetic is True


def test_overlap_out_of_range_raises():
    with pytest.raises(ValidationError):
        CandidatePairRecord(**_base_kwargs(overlap_required=1.5))


def test_invalid_label_raises():
    with pytest.raises(ValidationError):
        CandidatePairRecord(**_base_kwargs(
            label=2,
            label_source="synthetic_demo",
        ))


def test_label_without_source_raises():
    with pytest.raises(ValidationError):
        CandidatePairRecord(**_base_kwargs(label=1, label_source="none"))


def test_synthetic_demo_requires_is_synthetic_true():
    with pytest.raises(ValidationError):
        CandidatePairRecord(**_base_kwargs(
            label=1,
            label_source="synthetic_demo",
            is_synthetic=False,
        ))


def test_invalid_split_raises():
    with pytest.raises(ValidationError):
        CandidatePairRecord(**_base_kwargs(split="holdout"))


def test_invalid_label_source_raises():
    with pytest.raises(ValidationError):
        CandidatePairRecord(**_base_kwargs(
            label=1,
            label_source="made_up_source",
        ))


def test_proxy_label_source_accepted():
    r = CandidatePairRecord(**_base_kwargs(
        label=0,
        label_source="proxy_skill_overlap_threshold",
        is_synthetic=True,
    ))
    assert r.label_source == "proxy_skill_overlap_threshold"


def test_overlap_zero_is_valid():
    r = CandidatePairRecord(**_base_kwargs(overlap_required=0.0))
    assert r.overlap_required == 0.0


def test_overlap_one_is_valid():
    r = CandidatePairRecord(**_base_kwargs(overlap_required=1.0))
    assert r.overlap_required == 1.0
