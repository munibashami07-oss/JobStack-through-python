"""Model artifact loading for Project 3 matching (Person 4).

Design mirrors backend/app/services/salary_service.py:

* lazy, thread-safe, cached loader,
* typed MatchArtifactUnavailable for every failure mode (missing artifact,
  missing contract, malformed contract, corrupt/unloadable artifact),
* an environment-variable override for the artifact path so tests can point
  at temp copies without touching real files,
* a cheap model_status() that never raises.

Crucially, this loader REFUSES to treat any file as the trained model until
Person 2's contract ships alongside it. A bare artifact with no
model_contract.json is reported as unavailable with an explicit
"pending Person 2 model contract" status — availability is never inferred,
guessed, or fabricated.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from .errors import MatchArtifactUnavailable

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "project3" / "models" / "matching"
DEFAULT_MODEL_PATH = MODEL_DIR / "match_model.joblib"
DEFAULT_CONTRACT_PATH = MODEL_DIR / "model_contract.json"

MODEL_PATH_ENV = "JOBSTACK_MATCH_MODEL"
CONTRACT_PATH_ENV = "JOBSTACK_MATCH_MODEL_CONTRACT"

INTERIM_MODEL_NAME = "match_interim"
PENDING_CONTRACT_STATUS = "pending Person 2 model contract"

REQUIRED_CONTRACT_KEYS = ("input_order", "output_semantics", "artifact_format")

_lock = threading.Lock()
_model = None


def reset_model_cache() -> None:
    """Forget the cached model (used by tests; harmless otherwise)."""
    global _model
    with _lock:
        _model = None


def _model_path() -> Path:
    import os
    override = os.environ.get(MODEL_PATH_ENV)
    return Path(override) if override else DEFAULT_MODEL_PATH


def _contract_path() -> Path:
    import os
    override = os.environ.get(CONTRACT_PATH_ENV)
    return Path(override) if override else DEFAULT_CONTRACT_PATH


def _load_contract(path: Path) -> dict:
    """Read and structurally validate Person 2's contract file."""
    if not path.is_file():
        raise MatchArtifactUnavailable(f"model contract not found: {PENDING_CONTRACT_STATUS}")
    try:
        contract = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MatchArtifactUnavailable(f"model contract unreadable at {path}: {exc}") from exc
    if not isinstance(contract, dict):
        raise MatchArtifactUnavailable("model contract must be a JSON object")
    missing = [key for key in REQUIRED_CONTRACT_KEYS if key not in contract]
    if missing:
        raise MatchArtifactUnavailable(
            f"model contract missing required key(s): {missing}; {PENDING_CONTRACT_STATUS}")
    return contract


def load_model():
    """Load the trained matching model once, or raise MatchArtifactUnavailable.

    Availability requires BOTH the artifact and its contract; anything less is
    reported honestly as unavailable rather than degraded.
    """
    global _model
    if _model is not None:
        return _model
    with _lock:
        if _model is not None:
            return _model

        artifact = _model_path()
        if not artifact.is_file():
            raise MatchArtifactUnavailable(f"trained matching artifact not found: {artifact}")

        contract = _load_contract(_contract_path())

        try:
            import joblib
            model = joblib.load(artifact)
        except Exception as exc:  # import errors, corrupt pickles, ABI mismatches
            raise MatchArtifactUnavailable(f"could not load matching artifact {artifact.name}: {exc}") from exc

        if not hasattr(model, "predict"):
            raise MatchArtifactUnavailable(f"{artifact.name} is not a model with a predict interface")

        model.match_contract = contract  # surfaced for Person 4's future wiring
        _model = model
        return _model


def model_status() -> dict:
    """Cheap, non-raising health snapshot for the match artifact."""
    artifact = _model_path()
    contract = _contract_path()
    status = {
        "model": INTERIM_MODEL_NAME,
        "path": str(artifact),
        "file_exists": artifact.is_file(),
        "loadable": False,
        "available": False,
        "artifact_status": PENDING_CONTRACT_STATUS,
        "message": "Interim feature-formula scoring is active; the trained model is not yet available.",
    }
    if not artifact.is_file():
        status["artifact_status"] = "trained artifact absent"
        status["message"] = "No trained matching artifact exists yet; interim scoring only."
        return status
    if not contract.is_file():
        status["artifact_status"] = PENDING_CONTRACT_STATUS
        status["message"] = "Artifact present but its contract is missing; refusing to use it."
        return status
    try:
        load_model()
    except MatchArtifactUnavailable as exc:
        status["artifact_status"] = f"unusable artifact or contract: {exc}"
        status["message"] = str(exc)
        return status
    status.update(loadable=True, available=True,
                  artifact_status="loaded",
                  message="Trained matching model is ready")
    return status
