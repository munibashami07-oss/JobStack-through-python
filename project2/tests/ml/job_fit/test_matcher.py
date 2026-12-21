"""Tests for the job-fit matcher (Person 4).

fixtures/cases.json holds sample candidate/job inputs with HAND-COMPUTED expected outputs
(the arithmetic is written in methodology.md), so the tests check the code against the formula.
"""
import json
import pathlib
import random

import pytest
from pydantic import ValidationError

from project2.src.ml.job_fit.explanations import explain, prioritize_gaps
from project2.src.ml.job_fit.matcher import (
    DEFAULT_JOBS_PATH, FitWeights, JobNotFoundError, build_demand_index, fit_for_job_id,
    job_from_record, load_jobs, match, parse_experience_years, rank_jobs,
)
from project2.src.ml.job_fit.schemas import CandidateProfile, JobRequirements

CASES = json.loads((pathlib.Path(__file__).parent / "fixtures" / "cases.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_documented_cases(case):
    result = match(CandidateProfile(**case["candidate"]), JobRequirements(**case["job"]))
    exp = case["expected"]
    assert result.score == exp["score"]
    assert result.score_label == exp["score_label"]
    assert result.matched_skills == exp["matched_skills"]
    assert result.missing_required == exp["missing_required"]
    assert result.missing_preferred == exp["missing_preferred"]
    assert result.experience_status == exp["experience_status"]
    assert result.confidence == exp["confidence"]
    if "experience_fit" in exp:
        assert result.experience_fit == pytest.approx(exp["experience_fit"], abs=1e-4)
    if "gap_order" in exp:
        assert [g.skill for g in result.gap_priorities] == exp["gap_order"]
    if "unknown_candidate_skills" in exp:
        assert result.unknown_candidate_skills == exp["unknown_candidate_skills"]
    if "note_contains" in exp:
        assert any(exp["note_contains"] in n for n in result.notes)
    assert "NOT a hiring decision" in result.disclaimer


def test_score_is_always_between_0_and_100_or_none():
    rng = random.Random(0)
    pool = ["Python", "SQL", "Git", "AWS", "Docker", "Java", "React"]
    for _ in range(300):
        cand = CandidateProfile(skills=rng.sample(pool, rng.randint(0, 5)), experience_years=rng.choice([None, 0, 1, 5]))
        job = JobRequirements(job_id="x", required_skills=rng.sample(pool, rng.randint(0, 4)),
                              preferred_skills=rng.sample(pool, rng.randint(0, 3)),
                              min_experience_years=rng.choice([None, 0, 2, 4]))
        s = match(cand, job).score
        assert s is None or 0.0 <= s <= 100.0


def test_more_matched_skills_never_lowers_the_score():
    job = JobRequirements(job_id="x", required_skills=["Python", "SQL", "Git", "AWS"])
    scores = [match(CandidateProfile(skills=s), job).score
              for s in ([], ["Python"], ["Python", "SQL"], ["Python", "SQL", "Git"], ["Python", "SQL", "Git", "AWS"])]
    assert scores == sorted(scores) and scores[0] == 0.0 and scores[-1] == 100.0


def test_custom_weights_change_the_score_and_are_validated():
    cand = CandidateProfile(skills=["Python"], experience_years=0)
    job = JobRequirements(job_id="x", required_skills=["Python", "SQL"], min_experience_years=2)
    default = match(cand, job).score                       # (0.7*0.5 + 0.15*0)/0.85
    skills_only = match(cand, job, FitWeights(1, 0, 0)).score
    assert default == pytest.approx(41.2, abs=0.05) and skills_only == 50.0
    with pytest.raises(ValueError):
        FitWeights(-1, 0.5, 0.5)
    with pytest.raises(ValueError):
        FitWeights(0, 0, 0)


def test_components_weights_add_up_to_one():
    r = match(CandidateProfile(skills=["Python"], experience_years=1),
              JobRequirements(job_id="x", required_skills=["Python", "SQL"], preferred_skills=["Git"], min_experience_years=2))
    assert sum(c.weight_used for c in r.components) == pytest.approx(1.0, abs=1e-3)
    assert {c.name for c in r.components} == {"required_skills", "preferred_skills", "experience"}


# ----------------------------------------------------------------- gaps and explanations
def test_gap_priority_rules():
    gaps = prioritize_gaps(["Docker", "AWS"], ["Linux", "Git"], demand={"Docker": 9, "AWS": 3, "Git": 1, "Linux": 5})
    assert [(g.skill, g.tier, g.priority) for g in gaps] == [
        ("Docker", "required", 1), ("AWS", "required", 2), ("Linux", "preferred", 3), ("Git", "preferred", 4)]
    assert "9 postings" in gaps[0].reason
    same_again = prioritize_gaps(["AWS", "Docker"], ["Git", "Linux"], demand={"Docker": 9, "AWS": 3, "Git": 1, "Linux": 5})
    assert [g.skill for g in same_again] == [g.skill for g in gaps]  # input order does not matter


def test_gap_priority_without_demand_is_alphabetical():
    assert [g.skill for g in prioritize_gaps(["SQL", "AWS"], [])] == ["AWS", "SQL"]


def test_explanation_text_mentions_formula_pieces_and_disclaimer():
    case = next(c for c in CASES if c["name"] == "partial_match")
    text = explain(match(CandidateProfile(**case["candidate"]), JobRequirements(**case["job"])))
    for piece in ("47.5", "required_skills", "preferred_skills", "experience", "Learn next", "NOT a hiring decision"):
        assert piece in text
    no_score = explain(match(CandidateProfile(skills=["Python"]), JobRequirements(job_id="x")))
    assert "not available" in no_score


# ----------------------------------------------------------------- experience parsing
@pytest.mark.parametrize("value, expected", [
    ("< 1 Year", 0.0), ("Job for Fresh Graduates", 0.0), ("Job for Students", 0.0),
    ("1 Year Job Exp.", 1.0), ("2 Years Job Exp.", 2.0), ("15 Years Job Exp.", 15.0),
    ("3-5 years", 3.0), ("5+ years", 5.0), (None, None), (float("nan"), None), ("", None), ("senior", None),
])
def test_parse_experience_years(value, expected):
    assert parse_experience_years(value) == expected


def test_parser_agrees_with_person_1():
    pytest.importorskip("sklearn")
    import math
    from project2.src.ml.data_preparation.features import parse_experience_years as p1
    for v in ["< 1 Year", "1 Year Job Exp.", "5 Years Job Exp.", "Job for Fresh Graduates", "Job for Students", None, "", "x"]:
        theirs, mine = p1(v), parse_experience_years(v)
        assert (mine is None and math.isnan(theirs)) or mine == theirs


# ----------------------------------------------------------------- schemas and API contract
def test_schema_rejects_bad_input():
    with pytest.raises(ValidationError):
        CandidateProfile(skills=["Python"], experience_years=-1)
    with pytest.raises(ValidationError):
        CandidateProfile(skills=[123])
    with pytest.raises(ValidationError):
        CandidateProfile()  # skills is required
    assert CandidateProfile(skills=["  Python  ", "", "  "]).skills == ["Python"]


def test_fit_for_job_id_contract():
    jobs = [JobRequirements(job_id="src:1", title="DE", required_skills=["Python", "SQL"]),
            JobRequirements(job_id="src:2", required_skills=["Java"])]
    out = fit_for_job_id({"skills": ["python"]}, "src:1", jobs)
    assert out["job_id"] == "src:1" and out["score"] == 50.0 and out["missing_required"] == ["SQL"]
    json.dumps(out)  # JSON-ready
    with pytest.raises(JobNotFoundError):
        fit_for_job_id({"skills": ["python"]}, "nope", jobs)
    with pytest.raises(ValidationError):
        fit_for_job_id({"skills": "python"}, "src:1", jobs)


def test_rank_jobs_order_and_filters():
    jobs = [JobRequirements(job_id="a", required_skills=["Python", "SQL"]),
            JobRequirements(job_id="b", required_skills=["Python"]),
            JobRequirements(job_id="c", required_skills=["Java", "Spring"]),
            JobRequirements(job_id="d")]
    ranked = rank_jobs(CandidateProfile(skills=["Python", "SQL"]), jobs, top_n=10)
    assert [r.job_id for r in ranked] == ["a", "b", "c"]            # job d has no skills -> skipped
    assert [r.job_id for r in rank_jobs(CandidateProfile(skills=["Python"]), jobs, min_job_skills=2)] == ["a", "c"]
    assert len(rank_jobs(CandidateProfile(skills=["Python"]), jobs, top_n=1)) == 1


# ----------------------------------------------------------------- real Project 1 data
def test_job_from_record_handles_missing_values():
    job = job_from_record({"source": "kaggle_pk", "posting_id": "7", "title": "T", "standardized_title": None,
                           "extracted_skills": ["Python"], "experience": float("nan")})
    assert job.job_id == "kaggle_pk:7" and job.title == "T" and job.min_experience_years is None


@pytest.mark.skipif(not DEFAULT_JOBS_PATH.exists(), reason="Project 1 data not available")
def test_real_data_loads_and_ranks():
    jobs = load_jobs()
    assert len({j.job_id for j in jobs}) == len(jobs)               # (source, posting_id) is unique
    assert build_demand_index(jobs)
    ranked = rank_jobs(CandidateProfile(skills=["Python", "SQL", "AWS"], experience_years=2), jobs, top_n=5, min_job_skills=2)
    assert ranked and [r.score for r in ranked] == sorted((r.score for r in ranked), reverse=True)
