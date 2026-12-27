"""Schema validation tests for project3.inference.schemas (Person 4)."""
import pytest
from pydantic import ValidationError

from project3.inference.errors import InvalidMatchInput
from project3.inference.schemas import (
    LIMITATIONS,
    SCORE_SEMANTICS,
    MatchHealth,
    MatchModelInfo,
    MatchPredictRequest,
    MatchPredictResponse,
    parse_request,
)

VALID = {
    "candidate_id": "SYNTHETIC_strong_01",
    "job_id": "demo_job_strong_01",
    "candidate_skills": ["Python", "SQL", "Git", "JavaScript", "React"],
    "candidate_experience_years": 4,
    "role": "Python Data Engineer",
}


# ------------------------------------------------------------------ request
def test_valid_request_parses_with_strict_types():
    req = parse_request(VALID)
    assert req.candidate_id == "SYNTHETIC_strong_01"
    assert req.candidate_experience_years == 4
    assert req.candidate_skills == VALID["candidate_skills"]


def test_minimal_request_with_only_identifiers_parses():
    req = parse_request({"candidate_id": "SYNTHETIC_weak_03", "job_id": "demo_job_weak_03"})
    assert req.candidate_skills is None and req.candidate_experience_years is None


@pytest.mark.parametrize("mutation", [
    {"bogus_field": 1},                       # unknown field -> forbidden
    {"candidate_id": ""},                      # blank identifier
    {"job_id": "x" * 201},                    # over-length identifier
    {"candidate_experience_years": "3"},      # number sent as text
    {"candidate_experience_years": True},     # boolean is not a number
    {"candidate_experience_years": -1},        # below 0
    {"candidate_experience_years": 51},       # above 50
    {"skills": ["Python"]},                   # misspelled optional field (unknown)
    {"candidate_skills": "Python|SQL"},       # API wants a list, not a pipe string
    {"candidate_skills": [1, 2]},             # non-string skill items
])
def test_invalid_requests_are_rejected(mutation):
    payload = {**VALID, **mutation}
    with pytest.raises(InvalidMatchInput):
        parse_request(payload)


@pytest.mark.parametrize("missing", ["candidate_id", "job_id"])
def test_missing_identifier_is_rejected(missing):
    payload = {k: v for k, v in VALID.items() if k != missing}
    with pytest.raises(InvalidMatchInput):
        parse_request(payload)


def test_role_whitespace_is_stripped():
    req = parse_request({**VALID, "role": "  Data Engineer  "})
    assert req.role == "Data Engineer"


# ------------------------------------------------------------------ response
def _response_payload(**overrides):
    payload = {
        "candidate_id": "SYNTHETIC_strong_01",
        "job_id": "demo_job_strong_01",
        "pair_id": "strong_01",
        "compatibility_score": 1.0,
        "model_logit": 3.25,
        "matched_skills": ["Git", "JavaScript", "Python", "SQL"],
        "missing_skills": [],
        "contributing_features": [
            {"feature": "f_overlap_required", "value": 1.0, "direction": "positive",
             "explanation": "Candidate holds 4 of 4 required skills (overlap 1.00)."},
        ],
        "experience": {"candidate_years": 4.0, "job_minimum_years": 3.0,
                        "band": "junior", "compat_years": 1.0},
        "warnings": [],
        "model": {"name": "matching_model_tuned", "available": True,
                  "artifact_status": "loaded"},
        "data_provenance": {"job_source": "jobs_featurised.csv",
                            "vocabulary": "skill_vocabulary.json",
                            "labels": "synthetic_demo_only"},
        "is_synthetic": True,
    }
    payload.update(overrides)
    return payload


def test_full_response_validates_and_defaults_fill():
    resp = MatchPredictResponse.model_validate(_response_payload())
    assert resp.score_semantics == SCORE_SEMANTICS
    assert resp.score_source == "trained_model"
    assert resp.model_logit == 3.25
    assert resp.limitations == list(LIMITATIONS)
    assert resp.is_synthetic is True


def test_response_rejects_score_out_of_bounds():
    with pytest.raises(ValidationError):
        MatchPredictResponse.model_validate(_response_payload(compatibility_score=1.5))
    with pytest.raises(ValidationError):
        MatchPredictResponse.model_validate(_response_payload(compatibility_score=-0.01))


def test_response_rejects_unknown_fields_and_bad_direction():
    with pytest.raises(ValidationError):
        MatchPredictResponse.model_validate(_response_payload(bogus="x"))
    bad_feature = {"feature": "f_x", "value": 1.0, "direction": "upwards",
                   "explanation": "text"}
    with pytest.raises(ValidationError):
        MatchPredictResponse.model_validate(
            _response_payload(contributing_features=[bad_feature]))


def test_health_and_model_info_shapes_validate():
    health = MatchHealth.model_validate({
        "status": "unavailable", "available": False, "model": "matching_model_tuned",
        "file_exists": False, "loadable": False, "vocabulary_loadable": True,
        "message": "No trained matching artifact exists yet; interim scoring only.",
    })
    assert health.status == "unavailable"
    info = MatchModelInfo.model_validate({"model": "matching_model_tuned",
                                         "interim_score": {"formula": "f"}})
    assert info.evaluation.status == "pending" and info.evaluation.value is None
    assert info.algorithm == "PyTorch MatchingNetwork (p3-model-1)"
    assert "NOT" in " ".join(info.limitations) or "not" in " ".join(info.limitations)
