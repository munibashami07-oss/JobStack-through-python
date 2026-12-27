"""Model artifact loading for Project 3 matching (Person 4).

Design mirrors backend/app/services/salary_service.py:

* lazy, thread-safe, cached loader,
* typed MatchArtifactUnavailable for every failure mode (missing artifact,
  incompatible version, corrupt/unloadable artifact),
* an environment-variable override for the artifact path so tests can point
  at temp copies without touching real files,
* a cheap model_status() that never raises.

This loader loads Person 2's PyTorch MatchScorer from matching_model_v1.pt.
The checkpoint is self-contained: it holds the architecture config, trained
weights, vocabulary, and fitted numeric preprocessor. If the checkpoint is
missing, incompatible, or corrupt, model_status() reports unavailable and
match_service.py MUST NOT silently fall back to the interim formula.
"""
from __future__ import annotations

import threading
from pathlib import Path

from .errors import MatchArtifactUnavailable

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "project3" / "matching_model_v1.pt"

MODEL_PATH_ENV = "JOBSTACK_MATCH_MODEL"

TRAINED_MODEL_NAME = "matching_model_v1"
INTERIM_MODEL_NAME = "match_interim"

_lock = threading.Lock()
_scorer = None


def reset_model_cache() -> None:
    """Forget the cached scorer (used by tests; harmless otherwise)."""
    global _scorer
    with _lock:
        _scorer = None


def _model_path() -> Path:
    import os
    override = os.environ.get(MODEL_PATH_ENV)
    return Path(override) if override else DEFAULT_MODEL_PATH


def load_model():
    """Load Person 2's trained MatchScorer once, or raise MatchArtifactUnavailable.

    Returns a MatchScorer instance that provides:
    - scorer.score(pair) -> dict with score, logit, matched_skills, missing_skills, warnings
    - scorer.meta -> checkpoint metadata (metrics, label_info, created_utc, etc.)
    """
    global _scorer
    if _scorer is not None:
        return _scorer
    with _lock:
        if _scorer is not None:
            return _scorer

        checkpoint_path = _model_path()
        if not checkpoint_path.is_file():
            raise MatchArtifactUnavailable(f"checkpoint not found: {checkpoint_path}")

        try:
            # Import Person 2's MatchScorer and error types
            from project3.model.inference import MatchScorer, ModelLoadError
        except ImportError as exc:
            raise MatchArtifactUnavailable(
                f"could not import MatchScorer from project3.model.inference: {exc}") from exc

        try:
            scorer = MatchScorer.from_checkpoint(checkpoint_path)
        except ModelLoadError as exc:
            # Person 2's specific errors (missing file, schema mismatch, corrupt checkpoint)
            raise MatchArtifactUnavailable(f"checkpoint loading failed: {exc}") from exc
        except Exception as exc:
            # Unexpected errors (missing torch, incompatible Python, etc.)
            raise MatchArtifactUnavailable(
                f"unexpected error loading {checkpoint_path.name}: {exc}") from exc

        _scorer = scorer
        return _scorer


def model_status() -> dict:
    """Cheap, non-raising health snapshot for Person 2's checkpoint."""
    checkpoint_path = _model_path()
    status = {
        "model": INTERIM_MODEL_NAME,
        "path": str(checkpoint_path),
        "file_exists": checkpoint_path.is_file(),
        "loadable": False,
        "available": False,
        "artifact_status": "checkpoint not found",
        "message": "Interim feature-formula scoring is active; the trained model is not yet available.",
    }
    
    if not checkpoint_path.is_file():
        status["artifact_status"] = "checkpoint not found"
        status["message"] = f"Checkpoint not found at {checkpoint_path}; interim formula only."
        return status
    
    # Checkpoint exists; try loading it
    try:
        scorer = load_model()
        status.update(
            model=TRAINED_MODEL_NAME,
            loadable=True,
            available=True,
            artifact_status="loaded",
            message=f"Trained model {TRAINED_MODEL_NAME} loaded successfully"
        )
        # Attach metadata from checkpoint
        if hasattr(scorer, 'meta'):
            status["checkpoint_created"] = scorer.meta.get("created_utc")
            status["checkpoint_schema"] = scorer.meta.get("schema_version")
            if "metrics" in scorer.meta:
                val_metrics = scorer.meta["metrics"].get("val", {})
                status["val_auc"] = val_metrics.get("auc")
                status["val_accuracy"] = val_metrics.get("accuracy")
    except MatchArtifactUnavailable as exc:
        status["artifact_status"] = f"unusable checkpoint: {str(exc)}"
        status["message"] = str(exc)
        status["loadable"] = False
    
    return status
