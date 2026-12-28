"""Match prediction service: wraps Person 4's inference service for FastAPI backend.

Callable from Python, no web framework needed:

    from backend.app.services import match_service
    match_service.predict_match({
        "candidate_id": "SYNTHETIC_strong_01",
        "job_id": "demo_job_strong_01",
        "candidate_skills": ["Python", "SQL"]
    })

This module wraps project3.inference.match_service and translates its typed exceptions
into HTTP-appropriate errors. It does not duplicate inference logic or model loading.
All scoring, explanation and model management happens in Person 4's inference package.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Ensure project3 is importable (backend/app/services/match_service.py -> repository root)
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# Import Person 4's inference service and error types
try:
    from project3.inference import match_service as inference_service
    from project3.inference.errors import (
        InvalidMatchInput,
        MatchArtifactUnavailable,
        MatchPredictionError,
        MatchServiceError,
    )
except ImportError as exc:
    logger.error("Could not import project3.inference: %s", exc)
    raise ImportError(
        "Project 3 inference package not available. "
        "Ensure project3/ is in PYTHONPATH and dependencies are installed."
    ) from exc


# Re-export error types for route handlers
__all__ = [
    "predict_match",
    "model_health",
    "model_info",
    "demo_catalog",
    "InvalidMatchInput",
    "MatchArtifactUnavailable",
    "MatchPredictionError",
    "MatchServiceError",
]


def predict_match(data: dict[str, Any]) -> dict:
    """Score one candidate-job pair with full explanations.
    
    Parameters
    ----------
    data : dict
        Request payload with candidate_id, job_id, and optional skills/experience.
        
    Returns
    -------
    dict
        Full match response with compatibility_score, matched_skills, missing_skills,
        warnings, explanations, and model availability status.
        
    Raises
    ------
    InvalidMatchInput
        Missing required fields, wrong types, unknown job_id (HTTP 422).
    MatchArtifactUnavailable
        Vocabulary or model artifacts unavailable (HTTP 503).
    MatchPredictionError
        Prediction failed or banned phrases detected (HTTP 500).
        
    Notes
    -----
    This function delegates entirely to project3.inference.match_service.predict_match().
    It does not duplicate scoring logic or model loading.
    """
    try:
        result = inference_service.predict_match(data)
    except (InvalidMatchInput, MatchArtifactUnavailable, MatchPredictionError):
        # Let typed exceptions propagate to route handlers
        raise
    except Exception as exc:
        # Unexpected errors are logged and wrapped
        logger.exception("Unexpected error in match prediction")
        raise MatchPredictionError(f"Match prediction failed: {exc}") from exc
    return result


def model_health() -> dict:
    """Return model and vocabulary availability status.
    
    Returns
    -------
    dict
        Health status with keys: status, available, model, file_exists, loadable,
        vocabulary_loadable, message.
        
    Notes
    -----
    Never raises. Always returns a dict even if inference package fails.
    """
    try:
        status = inference_service.model_health()
    except Exception as exc:
        logger.exception("Match model health check failed")
        # Return degraded status instead of raising
        status = {
            "status": "unavailable",
            "available": False,
            "model": "unknown",
            "file_exists": False,
            "loadable": False,
            "vocabulary_loadable": False,
            "message": f"Health check failed: {exc}",
        }
    return status


def model_info() -> dict:
    """Describe the matching model: algorithm, features, limitations, evaluation.
    
    Returns
    -------
    dict
        Model metadata including interim_score formula, limitations, training_data.
        
    Raises
    ------
    MatchArtifactUnavailable
        Vocabulary unavailable (HTTP 503).
    MatchPredictionError
        Unexpected failure reading model info (HTTP 500).
        
    Notes
    -----
    Evaluation metrics from Person 3 are reported as "pending" until available.
    """
    try:
        info = inference_service.model_info()
    except MatchArtifactUnavailable:
        raise
    except Exception as exc:
        logger.exception("Could not retrieve match model information")
        raise MatchPredictionError(f"Could not retrieve match model information: {exc}") from exc
    return info


def demo_catalog() -> dict:
    """List available synthetic demo pairs for testing.
    
    Returns
    -------
    dict
        Catalog with 'pairs' list and 'note' about synthetic nature.
        
    Raises
    ------
    MatchPredictionError
        Demo file unreadable (HTTP 500).
        
    Notes
    -----
    All returned pairs are clearly marked as synthetic. Never present them as
    real candidates or hiring outcomes.
    """
    try:
        from project3.inference.demo_service import demo_catalog as get_catalog
        pairs = get_catalog()
        return {
            "pairs": pairs,
            "note": "All candidates are SYNTHETIC demonstration profiles. No real candidate data exists.",
        }
    except Exception as exc:
        logger.exception("Could not load demo catalog")
        raise MatchPredictionError(f"Could not load demo catalog: {exc}") from exc


def demo_job_candidates(limit: int = 20, split: str = "train") -> dict:
    """Suggest real jobs with skills for demo matching.
    
    Parameters
    ----------
    limit : int
        Maximum number of jobs to return (default 20).
    split : str
        Dataset split to use: 'train', 'val', or 'test' (default 'train').
        
    Returns
    -------
    dict
        Jobs list with job_id, job_title, job_skills, job_experience_years, split.
        
    Raises
    ------
    MatchPredictionError
        Jobs file unreadable (HTTP 500).
    """
    try:
        from project3.inference.demo_service import demo_job_candidates as get_jobs
        jobs = get_jobs(limit=limit, split=split)
        return {
            "jobs": jobs,
            "note": f"Real jobs from {split} split. Pair with synthetic candidate profiles for testing.",
        }
    except Exception as exc:
        logger.exception("Could not load demo job candidates")
        raise MatchPredictionError(f"Could not load demo job candidates: {exc}") from exc
