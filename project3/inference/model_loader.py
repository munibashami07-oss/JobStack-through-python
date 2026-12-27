"""Cached loading of Person 2's tuned Project 3 PyTorch scorer."""
from __future__ import annotations

import threading
from pathlib import Path

from .errors import MatchArtifactUnavailable

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "models" / "project3"
DEFAULT_MODEL_PATH = MODEL_DIR / "matching_model_tuned.pt"
MODEL_PATH_ENV = "JOBSTACK_MATCH_MODEL"
MODEL_NAME = "matching_model_tuned"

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


def _load_scorer(path: Path):
    """Import PyTorch lazily and translate checkpoint failures to the service error."""
    try:
        from project3.model.inference import MatchScorer, ModelLoadError
    except ImportError as exc:
        raise MatchArtifactUnavailable(f"PyTorch model dependencies are unavailable: {exc}") from exc

    try:
        return MatchScorer.from_checkpoint(path)
    except ModelLoadError as exc:
        raise MatchArtifactUnavailable(f"could not load tuned matching checkpoint {path.name}: {exc}") from exc


def load_model():
    """Load and cache the tuned neural scorer, or raise MatchArtifactUnavailable."""
    global _scorer
    if _scorer is not None:
        return _scorer
    with _lock:
        if _scorer is not None:
            return _scorer

        checkpoint = _model_path()
        if not checkpoint.is_file():
            raise MatchArtifactUnavailable(f"trained matching checkpoint not found: {checkpoint}")
        _scorer = _load_scorer(checkpoint)
        return _scorer


def model_status() -> dict:
    """Return a non-raising status snapshot for the tuned checkpoint."""
    checkpoint = _model_path()
    status = {
        "model": MODEL_NAME,
        "path": str(checkpoint),
        "file_exists": checkpoint.is_file(),
        "loadable": False,
        "available": False,
        "artifact_status": "checkpoint absent",
        "message": "The tuned matching checkpoint is not available.",
    }
    if not checkpoint.is_file():
        return status
    try:
        load_model()
    except MatchArtifactUnavailable as exc:
        status.update(
            artifact_status=f"unusable checkpoint: {exc}",
            message=str(exc),
        )
        return status
    status.update(
        loadable=True,
        available=True,
        artifact_status="loaded",
        message="Tuned PyTorch matching model is ready.",
    )
    return status
