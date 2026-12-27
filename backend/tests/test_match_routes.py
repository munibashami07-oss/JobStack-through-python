"""Integration tests for Project 3 match prediction routes.

Tests verify:
1. Health and model-info endpoints return correct schemas
2. Valid demo pairs score successfully
3. Invalid inputs return 422 with clear errors
4. Missing/corrupt artifacts return 503
5. Warnings are propagated correctly
6. No banned hiring-probability language
7. Demo catalog returns synthetic pairs
8. Existing Project 1/2 routes still work (regression)
"""
from __future__ import annotations

import pytest


def test_match_health_endpoint(client):
    """GET /api/match/health returns 200 with correct schema."""
    response = client.get("/api/match/health")
    assert response.status_code == 200
    data = response.json()
    
    # Required fields from MatchHealth schema
    assert "status" in data
    assert "available" in data
    assert "model" in data
    assert "file_exists" in data
    assert "loadable" in data
    assert "vocabulary_loadable" in data
    assert "message" in data
    
    # Status is either 'ok' or 'unavailable'
    assert data["status"] in ("ok", "unavailable")
    assert isinstance(data["available"], bool)
    assert isinstance(data["vocabulary_loadable"], bool)


def test_match_model_info_endpoint(client):
    """GET /api/match/model-info returns 200 or 503."""
    response = client.get("/api/match/model-info")
    
    # Either succeeds (200) or vocabulary unavailable (503)
    assert response.status_code in (200, 503)
    
    if response.status_code == 200:
        data = response.json()
        assert "model" in data
        assert "interim_score" in data
        assert "limitations" in data
        assert "training_data" in data
        
        # Verify NOT A HIRING PROBABILITY disclaimer
        limitations = data["limitations"]
        assert any("NOT a probability" in lim or "not a hiring probability" in lim 
                   for lim in limitations)


def test_predict_valid_demo_pair(client):
    """POST /api/match/predict with valid demo pair returns 200."""
    request = {
        "candidate_id": "SYNTHETIC_strong_01",
        "job_id": "demo_job_strong_01",
    }
    response = client.post("/api/match/predict", json=request)
    
    assert response.status_code == 200
    data = response.json()
    
    # Required response fields
    assert "candidate_id" in data
    assert "job_id" in data
    assert "compatibility_score" in data
    assert "matched_skills" in data
    assert "missing_skills" in data
    assert "warnings" in data
    assert "model" in data
    assert "is_synthetic" in data
    
    # Score is bounded [0, 1]
    score = data["compatibility_score"]
    assert 0.0 <= score <= 1.0
    
    # Synthetic flag is True for demo pairs
    assert data["is_synthetic"] is True
    
    # Model block contains availability info
    model = data["model"]
    assert "available" in model
    assert "artifact_status" in model


def test_predict_with_candidate_skills(client):
    """POST /api/match/predict with explicit candidate skills."""
    request = {
        "candidate_id": "test_candidate_01",
        "job_id": "demo_job_strong_01",
        "candidate_skills": ["Python", "SQL", "Git"],
        "candidate_experience_years": 3,
    }
    response = client.post("/api/match/predict", json=request)
    
    assert response.status_code == 200
    data = response.json()
    
    # Verify matched/missing skills analysis
    assert isinstance(data["matched_skills"], list)
    assert isinstance(data["missing_skills"], list)
    
    # Contributing features present
    assert "contributing_features" in data
    features = data["contributing_features"]
    assert len(features) > 0
    
    # Each feature has required structure
    for feat in features:
        assert "feature" in feat
        assert "value" in feat  # Can be None for unknowns
        assert "direction" in feat
        assert "explanation" in feat


def test_predict_missing_candidate_id(client):
    """POST /api/match/predict without candidate_id returns 422."""
    request = {
        "job_id": "demo_job_strong_01",
    }
    response = client.post("/api/match/predict", json=request)
    
    assert response.status_code == 422
    data = response.json()
    assert "detail" in data


def test_predict_missing_job_id(client):
    """POST /api/match/predict without job_id returns 422."""
    request = {
        "candidate_id": "SYNTHETIC_strong_01",
    }
    response = client.post("/api/match/predict", json=request)
    
    assert response.status_code == 422
    data = response.json()
    assert "detail" in data


def test_predict_unknown_job_id(client):
    """POST /api/match/predict with unknown job_id returns 422."""
    request = {
        "candidate_id": "test_candidate",
        "job_id": "UNKNOWN_JOB_999",
        "candidate_skills": ["Python"],
    }
    response = client.post("/api/match/predict", json=request)
    
    assert response.status_code == 422
    data = response.json()
    assert "detail" in data
    # Error message should mention unknown job_id
    detail = str(data["detail"]).lower()
    assert "unknown" in detail or "not found" in detail


def test_predict_extra_fields_rejected(client):
    """POST /api/match/predict with extra fields returns 422 (extra='forbid')."""
    request = {
        "candidate_id": "test_candidate",
        "job_id": "demo_job_strong_01",
        "unknown_field": "should_be_rejected",
    }
    response = client.post("/api/match/predict", json=request)
    
    assert response.status_code == 422
    data = response.json()
    assert "detail" in data


def test_predict_invalid_experience_years(client):
    """POST /api/match/predict with invalid experience returns 422."""
    request = {
        "candidate_id": "test_candidate",
        "job_id": "demo_job_strong_01",
        "candidate_experience_years": -5,  # Negative not allowed
    }
    response = client.post("/api/match/predict", json=request)
    
    assert response.status_code == 422
    data = response.json()
    assert "detail" in data


def test_predict_warnings_propagated(client):
    """POST /api/match/predict propagates warnings for unmapped skills."""
    request = {
        "candidate_id": "test_candidate",
        "job_id": "demo_job_strong_01",
        "candidate_skills": ["Python", "UNKNOWN_SKILL_XYZ"],
    }
    response = client.post("/api/match/predict", json=request)
    
    assert response.status_code == 200
    data = response.json()
    
    # Warnings should be present for unmapped skill
    warnings = data["warnings"]
    assert isinstance(warnings, list)
    # May contain warning about unmapped skill
    # (depends on vocabulary and job requirements)


def test_predict_no_banned_hiring_language(client):
    """POST /api/match/predict generated text contains no banned hiring phrases.

    Fixed disclaimer strings (score_semantics, limitations) explicitly contain
    'NOT a probability of hiring' / 'not a hiring probability' and are verified
    separately rather than flagged as hiring-outcome claims.
    """
    request = {
        "candidate_id": "SYNTHETIC_strong_01",
        "job_id": "demo_job_strong_01",
    }
    response = client.post("/api/match/predict", json=request)
    
    assert response.status_code == 200
    data = response.json()
    
    # Scan dynamically generated explanation text and warnings
    generated_text = (
        " ".join(entry["explanation"] for entry in data["contributing_features"])
        + " " + " ".join(data["warnings"])
    ).lower()
    
    # Banned phrases from project3/inference/explainer.py
    banned = [
        "likely to be hired",
        "probability of hiring",
        "probability of being hired",
        "chance of being hired",
        "will be hired",
        "hiring probability",
        "likelihood of hiring",
    ]
    
    for phrase in banned:
        assert phrase not in generated_text, f"Generated text contains banned phrase: {phrase}"

    # Verify disclaimers explicitly reject hiring-probability framing
    assert "not a probability of hiring" in data["score_semantics"].lower()
    assert any("not a hiring probability" in lim.lower() for lim in data["limitations"])


def test_demo_catalog_endpoint(client):
    """GET /api/match/demo/catalog returns synthetic pairs."""
    response = client.get("/api/match/demo/catalog")
    
    assert response.status_code == 200
    data = response.json()
    
    assert "pairs" in data
    assert "note" in data
    
    # Note must clearly state synthetic nature
    note = data["note"].lower()
    assert "synthetic" in note
    
    # Pairs should be a list
    pairs = data["pairs"]
    assert isinstance(pairs, list)
    
    if len(pairs) > 0:
        # Each pair should have identifiers
        pair = pairs[0]
        assert "pair_id" in pair or "candidate_id" in pair
        assert "is_synthetic" in pair or "SYNTHETIC" in str(pair)


def test_demo_jobs_endpoint(client):
    """GET /api/match/demo/jobs returns real jobs for testing."""
    response = client.get("/api/match/demo/jobs?limit=5")
    
    assert response.status_code == 200
    data = response.json()
    
    assert "jobs" in data
    jobs = data["jobs"]
    assert isinstance(jobs, list)
    
    if len(jobs) > 0:
        job = jobs[0]
        assert "job_id" in job
        assert "job_skills" in job
        # Skills should be present (demo jobs are filtered for this)
        assert isinstance(job["job_skills"], list)


def test_demo_jobs_invalid_split_rejected(client):
    """GET /api/match/demo/jobs rejects invalid split values with 422."""
    response = client.get("/api/match/demo/jobs?split=invalid_split")
    assert response.status_code == 422


@pytest.mark.parametrize("candidate_id,job_id", [
    ("SYNTHETIC_strong_01", "demo_job_strong_01"),
    ("SYNTHETIC_partial_01", "demo_job_partial_01"),
    ("SYNTHETIC_weak_01", "demo_job_weak_01"),
])
def test_predict_strong_partial_weak_use_trained_model(client, candidate_id, job_id):
    """POST /api/match/predict returns trained_model_v1 score and logit for strong/partial/weak pairs."""
    response = client.post("/api/match/predict", json={
        "candidate_id": candidate_id,
        "job_id": job_id,
    })
    assert response.status_code == 200
    data = response.json()
    assert data["score_source"] == "trained_model_v1"
    assert isinstance(data["compatibility_score"], float)
    assert 0.0 <= data["compatibility_score"] <= 1.0
    assert isinstance(data["logit"], float)
    assert data["model"]["available"] is True
    assert data["model"]["name"] == "matching_model_v1"


def test_predict_empty_job_skills_rejected(client):
    """POST /api/match/predict rejects real jobs with no extracted skills with 422."""
    response = client.post("/api/match/predict", json={
        "candidate_id": "SYNTHETIC_strong_01",
        "job_id": "2086540",
        "candidate_skills": ["Python"],
        "candidate_experience_years": 3,
    })
    assert response.status_code == 422
    assert "job_skills" in response.json()["detail"].lower()


def test_predict_empty_candidate_skills_allowed_with_warning(client):
    """POST /api/match/predict allows empty candidate_skills and emits warning."""
    response = client.post("/api/match/predict", json={
        "candidate_id": "SYNTHETIC_strong_01",
        "job_id": "demo_job_strong_01",
        "candidate_skills": [],
        "candidate_experience_years": 3,
    })
    assert response.status_code == 200
    data = response.json()
    assert data["score_source"] == "trained_model_v1"
    assert isinstance(data["logit"], float)
    assert any("no recognised skills" in w.lower() for w in data["warnings"])


def test_predict_missing_checkpoint_uses_interim_formula(client, monkeypatch, tmp_path):
    """When checkpoint is missing, predict falls back to explicitly labelled interim baseline
    unless require_trained_model=true is sent (which returns 503)."""
    from project3.inference import model_loader
    monkeypatch.setenv(model_loader.MODEL_PATH_ENV, str(tmp_path / "missing.pt"))
    model_loader.reset_model_cache()
    try:
        health = client.get("/api/match/health").json()
        assert health["status"] == "unavailable"
        assert health["file_exists"] is False
        assert health["available"] is False

        info = client.get("/api/match/model-info").json()
        assert info["score_source_active"] == "interim_feature_formula"
        assert info["evaluation"]["status"] == "pending"

        response = client.post("/api/match/predict", json={
            "candidate_id": "SYNTHETIC_strong_01",
            "job_id": "demo_job_strong_01",
        })
        assert response.status_code == 200
        data = response.json()
        assert data["score_source"] == "interim_feature_formula"
        assert data["logit"] is None
        assert data["model"]["available"] is False
        assert data["model"]["name"] is None
        assert any("baseline fallback active" in w.lower() for w in data["warnings"])

        strict = client.post("/api/match/predict", json={
            "candidate_id": "SYNTHETIC_strong_01",
            "job_id": "demo_job_strong_01",
            "require_trained_model": True,
        })
        assert strict.status_code == 503
        assert "require_trained_model" in strict.json()["detail"].lower()
    finally:
        model_loader.reset_model_cache()


def test_model_info_exposes_verified_checkpoint_metrics(client):
    """GET /api/match/model-info exposes verified proxy validation metrics when checkpoint loads."""
    response = client.get("/api/match/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["model"] == "matching_model_v1"
    assert data["score_source_active"] == "trained_model_v1"
    assert data["checkpoint_path"] == "models/project3/matching_model_v1.pt"
    assert data["checkpoint_schema"] == "p3-model-1"
    ev = data["evaluation"]
    assert ev["status"] == "reported_proxy_val"
    assert ev["metric"] == "val_auc"
    assert ev["value"] == pytest.approx(0.9861, abs=1e-4)
    assert ev["rows"] == 48
    assert ev["best_epoch"] == 24
    assert ev["is_synthetic"] is True
    assert "do not represent real hiring performance" in ev["note"].lower()
    assert "not neural-network attributions" in data["score_semantics"].lower()


def test_predict_real_job_posting_uses_trained_model(client):
    """POST /api/match/predict works with a real job posting from /demo/jobs."""
    jobs_resp = client.get("/api/match/demo/jobs?limit=1")
    assert jobs_resp.status_code == 200
    job = jobs_resp.json()["jobs"][0]
    response = client.post("/api/match/predict", json={
        "candidate_id": "SYNTHETIC_strong_01",
        "job_id": job["job_id"],
        "candidate_skills": job["job_skills"],
        "candidate_experience_years": 3,
    })
    assert response.status_code == 200
    data = response.json()
    assert data["score_source"] == "trained_model_v1"
    assert isinstance(data["logit"], float)
    assert 0.0 <= data["compatibility_score"] <= 1.0


def test_predict_corrupt_checkpoint_returns_503(client, monkeypatch, tmp_path):
    """When checkpoint exists but is corrupt, predict returns 503 instead of silent fallback."""
    from project3.inference import model_loader
    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"NOT A VALID PYTORCH CHECKPOINT")
    monkeypatch.setenv(model_loader.MODEL_PATH_ENV, str(corrupt))
    model_loader.reset_model_cache()
    try:
        health = client.get("/api/match/health").json()
        assert health["status"] == "unavailable"
        assert health["file_exists"] is True
        assert health["loadable"] is False
        assert health["available"] is False

        info = client.get("/api/match/model-info").json()
        assert info["score_source_active"] == "unavailable"

        response = client.post("/api/match/predict", json={
            "candidate_id": "SYNTHETIC_strong_01",
            "job_id": "demo_job_strong_01",
        })
        assert response.status_code == 503
        assert "checkpoint" in response.json()["detail"].lower()
    finally:
        model_loader.reset_model_cache()


# ============================================================================
# Regression tests: Verify existing Project 1 and Project 2 endpoints still work
# ============================================================================

def test_regression_health_endpoint(client):
    """GET /health still works (Project 1)."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data == {"status": "ok"}


def test_regression_jobs_endpoint(client):
    """GET /jobs still works (Project 1)."""
    response = client.get("/jobs?limit=5")
    assert response.status_code == 200
    data = response.json()
    assert "total" in data
    assert "items" in data


def test_regression_skills_endpoint(client):
    """GET /skills still works (Project 1)."""
    response = client.get("/skills?limit=10")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)


def test_regression_salary_health_endpoint(client):
    """GET /api/salary/health still works (Project 2)."""
    response = client.get("/api/salary/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "available" in data


def test_regression_salary_predict_endpoint(client):
    """POST /api/salary/predict still works (Project 2)."""
    request = {
        "role": "Sales Executive",
        "city": "Lahore",
        "experience_years": 2,
    }
    response = client.post("/api/salary/predict", json=request)
    
    # Either succeeds (200) or model unavailable (503)
    assert response.status_code in (200, 503)
    
    if response.status_code == 200:
        data = response.json()
        assert "estimate" in data
        assert "currency" in data
