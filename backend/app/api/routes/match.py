"""Match prediction routes (Project 3). Mounted at /api/match in main.py.

    GET  /api/match/health          is the matching model available?
    GET  /api/match/model-info      model metadata, limitations, evaluation status
    POST /api/match/predict         compatibility score for one candidate-job pair
    GET  /api/match/demo/catalog    synthetic demo pairs (clearly marked)
    GET  /api/match/demo/jobs       real jobs for demo matching

The prediction itself is done by backend/app/services/match_service.py (wrapping
Person 4's inference service). These routes only validate the request, call the
service and translate typed errors:

    InvalidMatchInput          -> 422  (missing fields, wrong types, unknown job_id)
    MatchArtifactUnavailable  -> 503  (vocabulary or model unavailable)
    MatchPredictionError      -> 500  (prediction failed, banned phrases)
    anything unexpected       -> 500  (details are logged, never sent to client)
"""
from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from ...schemas.match import (
    ErrorResponse,
    MatchHealth,
    MatchModelInfo,
    MatchPredictRequest,
    MatchPredictResponse,
)
from ...services import match_service

logger = logging.getLogger(__name__)
router = APIRouter()

_ERRORS = {
    422: {
        "model": ErrorResponse,
        "description": "Invalid input (missing required fields, wrong types, unknown job_id). "
                      "`detail` is a string from the service, or a list of field errors from validation.",
    },
    500: {"model": ErrorResponse, "description": "Match prediction failed"},
    503: {"model": ErrorResponse, "description": "Matching model or vocabulary unavailable"},
}


@router.get("/health", response_model=MatchHealth)
def match_health():
    """Report whether the matching model can be used. Always answers 200; read the `available` flag.
    
    The model is available only when both the vocabulary and trained artifact load successfully.
    While the trained model is unavailable, the interim feature-based formula is used for scoring.
    """
    return match_service.model_health()


@router.get("/model-info", response_model=MatchModelInfo, responses={503: _ERRORS[503], 500: _ERRORS[500]})
def match_model_info():
    """Describe the active matching model: features, baseline formula, limitations, and checkpoint metrics.

    Important notes:
    - `compatibility_score` is a compatibility proxy, NOT a hiring probability.
    - When `matching_model_v1.pt` is loaded, `evaluation` exposes the proxy validation/train
      metrics stored in the checkpoint (`status='reported_proxy_val'`). Held-out test metrics
      are not embedded in the checkpoint and are not fabricated.
    - All demonstrated matches use synthetic candidate profiles; no real candidate data exists.
    """
    try:
        info = match_service.model_info()
    except match_service.MatchArtifactUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc) or "Matching vocabulary is not available")
    except match_service.MatchPredictionError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception:
        logger.exception("Unexpected error in match model-info")
        raise HTTPException(status_code=500, detail="Could not retrieve match model information")
    return info


@router.post("/predict", response_model=MatchPredictResponse, responses=_ERRORS)
def predict_match(request: MatchPredictRequest):
    """Score one candidate-job pair and return compatibility score with full explanations.
    
    Required fields:
    - candidate_id: Identifier (demo ids have SYNTHETIC_ prefix)
    - job_id: Job identifier (demo_job_* or real posting_id from jobs_featurised.csv)
    
    Optional fields:
    - candidate_skills: List of skill names (encoded with frozen 15-skill vocabulary)
    - candidate_experience_years: Total experience in years (0-50)
    - role: Display-only job title echo (not used in scoring)
    - require_trained_model: If true, return 503 when checkpoint is missing instead of using baseline formula

    Response includes:
    - compatibility_score: Bounded [0,1] compatibility proxy (NOT a hiring probability)
    - logit: Raw neural network output when score_source='trained_model_v1'; null for baseline formula
    - score_source: 'trained_model_v1' (primary) or 'interim_feature_formula' (missing-checkpoint baseline only)
    - matched_skills/missing_skills: Canonical skill overlap analysis
    - contributing_features: Deterministic descriptive feature summaries (not neural-network attributions)
    - warnings: Unmapped skills, unknown experience, baseline fallback notices
    - model: Availability status for matching_model_v1
    - is_synthetic: True when candidate is a synthetic demo profile

    A corrupt or unloadable checkpoint always returns HTTP 503 (never falls back to the baseline formula).
    See /model-info for checkpoint metadata, baseline formula, and limitations.
    """
    try:
        result = match_service.predict_match(request.model_dump())
    except match_service.InvalidMatchInput as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except match_service.MatchArtifactUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc) or "Matching vocabulary is not available")
    except match_service.MatchPredictionError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception:
        logger.exception("Unexpected error in match prediction")
        raise HTTPException(status_code=500, detail="Match prediction failed")
    return result


@router.get("/demo/catalog", responses={500: _ERRORS[500]})
def demo_catalog():
    """List available synthetic demo pairs for testing.
    
    All returned candidates are clearly marked as SYNTHETIC. They are demonstration
    profiles only and must never be presented as real candidates or hiring outcomes.
    
    Returns 9 synthetic pairs with varying overlap and experience compatibility.
    """
    try:
        catalog = match_service.demo_catalog()
    except match_service.MatchPredictionError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception:
        logger.exception("Unexpected error loading demo catalog")
        raise HTTPException(status_code=500, detail="Could not load demo catalog")
    return catalog


@router.get("/demo/jobs", responses={500: _ERRORS[500]})
def demo_jobs(
    limit: int = Query(20, ge=1, le=100, description="Maximum number of jobs to return"),
    split: Literal["train", "val", "test"] = Query("train", description="Dataset split: train, val, or test"),
):
    """Suggest real jobs with extracted skills for demo matching.
    
    Returns jobs from the featurised dataset that have at least one skill extracted.
    Use these jobs with synthetic candidate profiles for testing.
    
    Default returns training-split jobs to avoid leaking held-out test data.
    """
    try:
        jobs = match_service.demo_job_candidates(limit=limit, split=split)
    except match_service.MatchPredictionError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception:
        logger.exception("Unexpected error loading demo jobs")
        raise HTTPException(status_code=500, detail="Could not load demo jobs")
    return jobs
