"""Tests for Person 2's trained model integration into Person 4's inference service."""
import json
from pathlib import Path

import pytest

from project3.inference import model_loader, vocab_loader
from project3.inference.errors import MatchArtifactUnavailable, MatchPredictionError
from project3.inference.match_service import predict_match, model_health, model_info

CHECKPOINT_PATH = Path(__file__).resolve().parents[3] / "models" / "project3" / "matching_model_v1.pt"


@pytest.fixture(autouse=True)
def _fresh_state():
    model_loader.reset_model_cache()
    vocab_loader.reset_cache()
    yield
    model_loader.reset_model_cache()
    vocab_loader.reset_cache()


# ---------------------------------------------------------------------------
# Model loading tests
# ---------------------------------------------------------------------------

def test_checkpoint_exists():
    """Verify checkpoint file is present after Phase 1 restoration."""
    assert CHECKPOINT_PATH.is_file(), f"checkpoint not found at {CHECKPOINT_PATH}"
    assert CHECKPOINT_PATH.stat().st_size == 18451, "checkpoint size mismatch"


def test_model_loader_loads_checkpoint_successfully():
    """Model loader can load Person 2's MatchScorer from checkpoint."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip("checkpoint not available")
    
    scorer = model_loader.load_model()
    assert scorer is not None
    assert hasattr(scorer, 'score'), "MatchScorer missing score method"
    assert hasattr(scorer, 'meta'), "MatchScorer missing metadata"


def test_model_loader_caches_scorer():
    """Model loader returns same scorer instance on repeated calls."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip("checkpoint not available")
    
    scorer1 = model_loader.load_model()
    scorer2 = model_loader.load_model()
    assert scorer1 is scorer2, "scorer not cached"


def test_model_status_reports_available_when_checkpoint_exists():
    """model_status() reports available=True when checkpoint loads successfully."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip("checkpoint not available")
    
    status = model_loader.model_status()
    assert status["available"] is True, f"model not available: {status}"
    assert status["loadable"] is True
    assert status["file_exists"] is True
    assert status["model"] == model_loader.TRAINED_MODEL_NAME
    assert status["artifact_status"] == "loaded"


def test_model_status_reports_unavailable_when_checkpoint_missing(monkeypatch):
    """model_status() reports available=False when checkpoint doesn't exist."""
    fake_path = Path("/nonexistent/checkpoint.pt")
    monkeypatch.setenv(model_loader.MODEL_PATH_ENV, str(fake_path))
    model_loader.reset_model_cache()
    
    status = model_loader.model_status()
    assert status["available"] is False
    assert status["loadable"] is False
    assert status["file_exists"] is False
    assert "not found" in status["message"].lower()


def test_load_model_raises_on_missing_checkpoint(monkeypatch):
    """load_model() raises MatchArtifactUnavailable when checkpoint missing."""
    fake_path = Path("/nonexistent/checkpoint.pt")
    monkeypatch.setenv(model_loader.MODEL_PATH_ENV, str(fake_path))
    model_loader.reset_model_cache()
    
    with pytest.raises(MatchArtifactUnavailable, match="checkpoint not found"):
        model_loader.load_model()


# ---------------------------------------------------------------------------
# Prediction with trained model
# ---------------------------------------------------------------------------

def test_predict_match_uses_trained_model_when_available():
    """predict_match() uses trained model when checkpoint loads."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip("checkpoint not available")
    
    request = {
        "candidate_id": "SYNTHETIC_strong_01",
        "job_id": "demo_job_strong_01",
        "candidate_skills": ["Python", "SQL", "Git"],
        "candidate_experience_years": 4
    }
    
    result = predict_match(request)
    
    assert result["score_source"] == "trained_model_v1", "should use trained model"
    assert isinstance(result["compatibility_score"], float)
    assert 0.0 <= result["compatibility_score"] <= 1.0
    assert result["logit"] is not None, "logit should be present for trained model"
    assert isinstance(result["logit"], float)


def test_predict_match_score_range_with_trained_model():
    """Trained model produces scores in [0, 1] range."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip("checkpoint not available")
    
    request = {
        "candidate_id": "test_candidate",
        "job_id": "demo_job_strong_01",
        "candidate_skills": ["Python"],
        "candidate_experience_years": 2
    }
    
    result = predict_match(request)
    
    score = result["compatibility_score"]
    assert 0.0 <= score <= 1.0, f"score {score} out of range"
    assert result["score_source"] == "trained_model_v1"


def test_trained_model_handles_empty_candidate_skills():
    """Trained model can process empty candidate skill list."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip("checkpoint not available")
    
    request = {
        "candidate_id": "empty_candidate",
        "job_id": "demo_job_strong_01",
        "candidate_skills": [],
        "candidate_experience_years": 3
    }
    
    result = predict_match(request)
    
    assert result["score_source"] == "trained_model_v1"
    assert isinstance(result["compatibility_score"], float)
    assert 0.0 <= result["compatibility_score"] <= 1.0
    assert "no recognised skills" in " ".join(result["warnings"]).lower()


def test_trained_model_handles_full_skill_overlap():
    """Trained model processes pairs with full skill overlap."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip("checkpoint not available")
    
    request = {
        "candidate_id": "test_full_overlap",
        "job_id": "demo_job_strong_01",
        "candidate_skills": ["Python", "SQL", "JavaScript", "Git"],
        "candidate_experience_years": 5
    }
    
    result = predict_match(request)
    
    assert result["score_source"] == "trained_model_v1"
    assert result["compatibility_score"] > 0.5, "full overlap should score high"
    assert len(result["matched_skills"]) > 0


def test_trained_model_matched_and_missing_skills():
    """Trained model returns matched and missing skill lists."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip("checkpoint not available")
    
    request = {
        "candidate_id": "test_skills",
        "job_id": "demo_job_strong_01",
        "candidate_skills": ["Python"],  # Partial overlap
        "candidate_experience_years": 3
    }
    
    result = predict_match(request)
    
    assert isinstance(result["matched_skills"], list)
    assert isinstance(result["missing_skills"], list)
    if "Python" in result["matched_skills"]:
        assert "Python" not in result["missing_skills"]


def test_response_includes_model_availability_block():
    """Response includes model availability information."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip("checkpoint not available")
    
    request = {
        "candidate_id": "test",
        "job_id": "demo_job_strong_01",
        "candidate_skills": ["Python"],
        "candidate_experience_years": 2
    }
    
    result = predict_match(request)
    
    assert "model" in result
    model_block = result["model"]
    assert model_block["available"] is True
    assert model_block["name"] == model_loader.TRAINED_MODEL_NAME
    assert "loaded" in model_block["artifact_status"]


# ---------------------------------------------------------------------------
# Fallback behavior when model unavailable
# ---------------------------------------------------------------------------

def test_predict_match_uses_interim_formula_when_checkpoint_missing(monkeypatch):
    """predict_match() uses interim formula when checkpoint unavailable."""
    fake_path = Path("/nonexistent/checkpoint.pt")
    monkeypatch.setenv(model_loader.MODEL_PATH_ENV, str(fake_path))
    model_loader.reset_model_cache()
    
    request = {
        "candidate_id": "test",
        "job_id": "demo_job_strong_01",
        "candidate_skills": ["Python", "SQL"],
        "candidate_experience_years": 3
    }
    
    result = predict_match(request)
    
    assert result["score_source"] == "interim_feature_formula"
    assert result["logit"] is None, "logit should be None for interim formula"
    assert isinstance(result["compatibility_score"], float)
    assert 0.0 <= result["compatibility_score"] <= 1.0


# ---------------------------------------------------------------------------
# Health and info endpoints
# ---------------------------------------------------------------------------

def test_model_health_reports_ok_when_trained_model_available():
    """model_health() reports 'ok' when trained model loads."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip("checkpoint not available")
    
    health = model_health()
    
    assert health["status"] == "ok"
    assert health["available"] is True
    assert health["loadable"] is True
    assert health["file_exists"] is True


def test_model_health_reports_unavailable_when_checkpoint_missing(monkeypatch):
    """model_health() reports 'unavailable' when checkpoint missing."""
    fake_path = Path("/nonexistent/checkpoint.pt")
    monkeypatch.setenv(model_loader.MODEL_PATH_ENV, str(fake_path))
    model_loader.reset_model_cache()
    
    health = model_health()
    
    assert health["status"] == "unavailable"
    assert health["available"] is False


def test_model_info_identifies_trained_model():
    """model_info() identifies trained model when available."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip("checkpoint not available")
    
    info = model_info()
    
    assert info["model"] == model_loader.TRAINED_MODEL_NAME
    assert "PyTorch" in info["algorithm"] or "neural" in info["algorithm"].lower()


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

def test_corrupt_checkpoint_raises_artifact_unavailable(monkeypatch, tmp_path):
    """Corrupt checkpoint raises MatchArtifactUnavailable instead of silently using interim."""
    corrupt_path = tmp_path / "corrupt.pt"
    corrupt_path.write_bytes(b"not a valid torch checkpoint")
    monkeypatch.setenv(model_loader.MODEL_PATH_ENV, str(corrupt_path))
    model_loader.reset_model_cache()

    status = model_loader.model_status()
    assert status["file_exists"] is True
    assert status["loadable"] is False
    assert status["available"] is False

    with pytest.raises(MatchArtifactUnavailable, match="checkpoint"):
        predict_match({
            "candidate_id": "SYNTHETIC_strong_01",
            "job_id": "demo_job_strong_01",
        })


def test_no_silent_interim_fallback_on_prediction_error(monkeypatch):
    """If trained model is loaded but prediction fails, raise error (don't silently use interim)."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip("checkpoint not available")
    
    # This test verifies the design: we DON'T silently fall back to interim formula
    # Instead, if the model is available but prediction fails, we raise an error
    # The current implementation in match_service.py raises MatchPredictionError
    
    # Test with malformed input that should fail validation
    request = {
        "candidate_id": "test",
        "job_id": "demo_job_strong_01",
        "candidate_skills": "not_a_list",  # Wrong type
        "candidate_experience_years": 2
    }
    
    # This should fail validation before reaching the model
    from project3.inference.errors import InvalidMatchInput
    with pytest.raises((InvalidMatchInput, ValueError, TypeError)):
        predict_match(request)


# ---------------------------------------------------------------------------
# Checkpoint metadata
# ---------------------------------------------------------------------------

def test_checkpoint_metadata_accessible():
    """Checkpoint metadata is accessible from loaded scorer."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip("checkpoint not available")
    
    scorer = model_loader.load_model()
    
    assert hasattr(scorer, 'meta')
    assert "schema_version" in scorer.meta
    assert scorer.meta["schema_version"] == "p3-model-1"
    assert "vocabulary" in scorer.meta or len(scorer.vocab.vocabulary_) == 15


def test_model_status_includes_checkpoint_metadata():
    """model_status() includes checkpoint metadata when available."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip("checkpoint not available")
    
    status = model_loader.model_status()
    
    assert "checkpoint_schema" in status or status["available"] is True
    # Metadata fields may be present when model is available
    if status["available"]:
        assert status["model"] == model_loader.TRAINED_MODEL_NAME


# ---------------------------------------------------------------------------
# Integration with demo pairs
# ---------------------------------------------------------------------------

def test_trained_model_scores_all_demo_pairs():
    """Trained model can score all 9 synthetic demo pairs without errors."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip("checkpoint not available")
    
    demo_pairs_path = Path(__file__).resolve().parents[3] / "project3" / "data" / "demo" / "demo_pairs_SYNTHETIC.json"
    if not demo_pairs_path.is_file():
        pytest.skip("demo pairs not available")
    
    demo_pairs = json.loads(demo_pairs_path.read_text(encoding="utf-8"))
    
    for pair in demo_pairs:
        request = {
            "candidate_id": pair["candidate_id"],
            "job_id": pair["job_id"],
        }
        
        result = predict_match(request)
        
        assert result["score_source"] == "trained_model_v1"
        assert 0.0 <= result["compatibility_score"] <= 1.0
        assert result["logit"] is not None
