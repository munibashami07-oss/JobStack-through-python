"""Explainability wording, interim-score and service behaviour tests (Person 4)."""
import json
from pathlib import Path

import pytest

from project3.inference import explainer, model_loader, vocab_loader
from project3.inference.demo_service import demo_catalog, demo_candidate_profiles, demo_job_candidates
from project3.inference.errors import InvalidMatchInput, MatchArtifactUnavailable
from project3.inference.features_io import build_pair_features
from project3.inference.match_service import model_health, model_info, predict_match
from project3.inference.model_loader import (
    MODEL_PATH_ENV,
    reset_model_cache,
)
from project3.inference.schemas import MatchPredictResponse

DEMO_PATH = Path(__file__).resolve().parents[2] / "data" / "demo" / "demo_pairs_SYNTHETIC.json"


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.delenv(MODEL_PATH_ENV, raising=False)
    model_loader.reset_model_cache()
    vocab_loader.reset_cache()
    yield
    model_loader.reset_model_cache()
    vocab_loader.reset_cache()


@pytest.fixture
def _missing_checkpoint(monkeypatch, tmp_path):
    """Force the explicit missing-checkpoint interim baseline mode."""
    monkeypatch.setenv(MODEL_PATH_ENV, str(tmp_path / "missing_checkpoint.pt"))
    model_loader.reset_model_cache()


# ------------------------------------------------------------------ explainer wording
def _built(job_skills, cand_skills, cand_exp, job_exp):
    return build_pair_features(job_skills, cand_skills, cand_exp, job_exp,
                               vocab_loader.load_vocabulary())


def test_full_overlap_explanation_references_actual_counts():
    built = _built(["Python", "SQL"], ["Python", "SQL", "React"], 4.0, 3.0)
    entries = {e["feature"]: e for e in explainer.explain_pair(built)}
    overlap = entries["f_overlap_required"]
    assert overlap["value"] == 1.0 and overlap["direction"] == "positive"
    assert "2 of 2 vocabulary-encodable required skills (overlap 1.00)" in overlap["explanation"]
    assert entries["f_n_missing_required"]["direction"] == "neutral"
    assert "No vocabulary-encodable required skills are missing (0 missing)" in entries["f_n_missing_required"]["explanation"]
    assert entries["f_exp_compat"]["value"] == 1.0 and entries["f_exp_compat"]["direction"] == "positive"
    assert "exceeds the job minimum by 1.0 year(s)" in entries["f_exp_compat"]["explanation"]
    assert entries["f_n_job_skills"]["value"] == 2.0
    assert "requires 2 vocabulary-encodable skill(s)" in entries["f_n_job_skills"]["explanation"]
    assert entries["f_n_candidate_skills"]["value"] == 3.0
    assert "holds 3 vocabulary-encodable skill(s)" in entries["f_n_candidate_skills"]["explanation"]


def test_zero_overlap_and_missing_counts_are_stated():
    built = _built(["Python", "SQL"], ["Communication"], 1.0, 3.0)
    entries = {e["feature"]: e for e in explainer.explain_pair(built)}
    assert entries["f_overlap_required"]["value"] == 0.0
    assert entries["f_overlap_required"]["direction"] == "neutral"
    assert "0 of 2 vocabulary-encodable required skills (overlap 0.00)" in entries["f_overlap_required"]["explanation"]
    missing = entries["f_n_missing_required"]
    assert missing["value"] == 2.0 and missing["direction"] == "negative"
    assert "missing 2 vocabulary-encodable required skill(s)" in missing["explanation"]


def test_rare_required_skills_are_excluded_from_score_but_still_explained():
    """Dual-rule honesty: rare requireds never inflate the model-facing ratio,
    yet the explanation names them and the FULL counters keep them visible."""
    built = _built(["Python", "SQL", "Pandas"], ["Python", "React"], 2.5, 2.0)
    entries = {e["feature"]: e for e in explainer.explain_pair(built)}
    overlap = entries["f_overlap_required"]
    assert built["overlap_ratio"] == pytest.approx(0.5)          # 1 of 2 encodable
    assert built["required_outside_vocab"] == ["Pandas"]
    assert "1 of 2 vocabulary-encodable required skills (overlap 0.50)" in overlap["explanation"]
    assert "1 further required skill(s) sit outside the encodable vocabulary" in overlap["explanation"]
    assert "Pandas" in overlap["explanation"]
    missing = entries["f_n_missing_required"]
    assert missing["value"] == 1.0 and missing["direction"] == "negative"
    assert "A further 1 missing required skill(s) are outside" in missing["explanation"]
    assert built["n_missing_full"] == 2 and "Pandas" in built["missing"]


def test_negative_experience_wording_uses_actual_delta():
    built = _built(["Python"], ["Python"], 1.5, 3.0)   # compat = -1.5
    entries = {e["feature"]: e for e in explainer.explain_pair(built)}
    exp = entries["f_exp_compat"]
    assert exp["value"] == -1.5 and exp["direction"] == "negative"
    assert "1.5 year(s) below the job minimum" in exp["explanation"]


def test_unknown_experience_is_stated_not_imputed():
    built = _built(["Python"], ["Python"], None, 3.0)
    entries = {e["feature"]: e for e in explainer.explain_pair(built)}
    exp = entries["f_exp_compat"]
    assert exp["value"] is None and exp["direction"] == "context"
    assert "unavailable" in exp["explanation"] and "0.5" in exp["explanation"]
    cand = entries["f_candidate_exp_years"]
    assert cand["value"] is None and "unknown" in cand["explanation"] and "never guessed" in cand["explanation"]
    job = entries["f_job_exp_years"]
    assert job["value"] == 3.0 and "at least 3.0 year(s)" in job["explanation"]


def test_unknown_job_experience_is_stated():
    built = _built(["Python"], ["Python"], 4.0, None)
    entries = {e["feature"]: e for e in explainer.explain_pair(built)}
    assert entries["f_job_exp_years"]["value"] is None
    assert "requirement is unknown" in entries["f_job_exp_years"]["explanation"]


def test_candidate_band_appears_in_experience_feature_text():
    built = _built(["Python"], ["Python"], 4.0, 2.0)   # band 'mid' at 4 years
    entries = {e["feature"]: e for e in explainer.explain_pair(built)}
    assert "band 'mid'" in entries["f_candidate_exp_years"]["explanation"]


def test_unmapped_skills_produce_named_warnings():
    built = _built(["Python", "SQL"], ["Python", "Haskell", "Django"], 2.0, 2.0)
    warnings = explainer.skill_warnings(built)
    joined = " ".join(warnings)
    assert "Haskell" in joined            # unmapped candidate skill
    assert "Django" in joined             # candidate skill resolving to a rare canonical skill


def test_no_required_skills_case_is_contextual():
    built = _built([], ["Python"], 2.0, None)
    entries = {e["feature"]: e for e in explainer.explain_pair(built)}
    assert "lists no required skills" in entries["f_overlap_required"]["explanation"]
    assert entries["f_overlap_required"]["direction"] == "neutral"


# ------------------------------------------------------------------ interim score
def test_interim_score_matches_documented_formula():
    cases = [
        (_built(["Python", "SQL", "Git", "JavaScript"], ["Python", "SQL", "Git", "JavaScript", "React"], 4.0, 3.0), 1.0),
        (_built(["Python", "SQL", "Excel", "Pandas"], ["SQL", "Excel"], 2.5, 2.0), 0.7667),  # encodable 2/3 matched
        (_built(["JavaScript", "React", "Node.js", "SQL"], ["JavaScript", "React"], 2.0, 3.0), 0.59),
        (_built(["Python", "Django", "SQL", "Docker"], ["Python", "SQL"], 1.5, 3.0), 0.91),   # encodable 2/2 matched
        (_built(["Python", "SQL", "Pandas", "Docker", "AWS"], ["Communication", "Excel"], 1.0, 5.0), 0.06),
        (_built(["AWS", "Docker", "Linux", "Python"], ["Communication"], 0.5, 6.0), 0.0),
        (_built(["TypeScript", "React", "Node.js"], ["Problem Solving"], None, 2.0), 0.15),
        (_built([], [], None, None), 0.15),                                                  # empty skills + unknown experience
    ]
    for built, expected in cases:
        score, _notes = explainer.interim_score(built)
        assert score == pytest.approx(expected, abs=1e-9)


def test_unknown_experience_adds_honest_note():
    # 0 overlap (empty job skills), unknown experience → score = 0.7*0 + 0.3*0.5 = 0.15
    _built_pair = _built([], ["Python"], None, 2.0)
    score, notes = explainer.interim_score(_built_pair)
    assert score == pytest.approx(0.15, abs=1e-9)
    assert any("experience_years is unknown" in n and "0.5" in n for n in notes)


# ------------------------------------------------------------------ service behaviour
def _predict_ids(candidate_id, job_id, **extra):
    return predict_match({"candidate_id": candidate_id, "job_id": job_id, **extra})


@pytest.mark.parametrize("pair_id,expected_score", [
    ("strong_01", 1.0), ("strong_02", 1.0), ("strong_03", 1.0),
    ("partial_01", 0.59), ("partial_02", 0.7667), ("partial_03", 0.91),
    ("weak_01", 0.06), ("weak_02", 0.0), ("weak_03", 0.15),
])
def test_service_scores_every_demo_pair_with_expected_interim_value(_missing_checkpoint, pair_id, expected_score):
    record = next(r for r in json.loads(DEMO_PATH.read_text(encoding="utf-8")) if r["pair_id"] == pair_id)
    response = _predict_ids(record["candidate_id"], record["job_id"])
    assert response["pair_id"] == pair_id
    assert response["compatibility_score"] == pytest.approx(expected_score, abs=1e-9)
    assert response["logit"] is None
    assert set(response["matched_skills"]) == set(record["matched_skills"])
    assert set(response["missing_skills"]) == set(record["missing_skills"])
    assert response["model"]["available"] is False
    assert response["score_source"] == "interim_feature_formula"
    assert any("baseline fallback active" in w.lower() for w in response["warnings"])
    assert response["is_synthetic"] is True
    MatchPredictResponse.model_validate(response)


def test_service_reports_missing_checkpoint_status_and_semantics(_missing_checkpoint):
    response = _predict_ids("SYNTHETIC_strong_01", "demo_job_strong_01")
    assert response["model"]["name"] is None
    assert response["model"]["artifact_status"] == "checkpoint not found"
    assert response["logit"] is None
    assert "NOT a probability of hiring" in response["score_semantics"]
    assert len(response["limitations"]) >= 4
    assert response["data_provenance"]["labels"] == "synthetic_demo_only"


def test_service_unknown_experience_case_is_explicit(_missing_checkpoint):
    response = _predict_ids("SYNTHETIC_weak_03", "demo_job_weak_03")
    assert response["experience"]["candidate_years"] is None
    assert response["experience"]["compat_years"] is None
    entry = next(e for e in response["contributing_features"] if e["feature"] == "f_exp_compat")
    assert entry["value"] is None and "unavailable" in entry["explanation"]
    assert any("experience_years is unknown" in w for w in response["warnings"])


def test_service_unmapped_candidate_skill_is_warned_and_excluded(_missing_checkpoint):
    response = _predict_ids("SYNTHETIC_strong_02", "demo_job_strong_02",
                            candidate_skills=["JavaScript", "React", "TypeScript", "Haskell"],
                            candidate_experience_years=3)
    assert set(response["matched_skills"]) == {"JavaScript", "React", "TypeScript"}
    assert response["missing_skills"] == []
    assert any("Haskell" in w for w in response["warnings"])
    assert response["compatibility_score"] == pytest.approx(1.0, abs=1e-9)


def test_service_real_job_posting_path_and_pair_id(_missing_checkpoint):
    response = _predict_ids("SYNTHETIC_strong_01", "2091130",
                            candidate_skills=["Python", "SQL"],
                            candidate_experience_years=5)
    assert response["pair_id"] == "SYNTHETIC_strong_01__2091130"
    assert response["is_synthetic"] is True
    assert "Python" in response["matched_skills"]
    assert any("experience_years is unknown" in w for w in response["warnings"])
    assert response["model"]["available"] is False


def test_service_rejects_unknown_job_and_bad_requests():
    with pytest.raises(InvalidMatchInput, match="unknown job_id"):
        _predict_ids("SYNTHETIC_strong_01", "not_a_real_job")
    with pytest.raises(InvalidMatchInput, match="unknown demo job_id"):
        _predict_ids("SYNTHETIC_strong_01", "demo_job_missing")
    with pytest.raises(InvalidMatchInput):
        predict_match({"candidate_id": "SYNTHETIC_strong_01", "job_id": "demo_job_strong_01", "bogus": 1})
    with pytest.raises(InvalidMatchInput):
        predict_match({"candidate_id": "SYNTHETIC_strong_01"})


def test_service_role_is_display_only_warning():
    response = _predict_ids("SYNTHETIC_strong_01", "demo_job_strong_01", role="Data Engineer")
    assert any("display-only" in w for w in response["warnings"])


def test_score_source_matches_actual_scorer_used(monkeypatch, tmp_path):
    """score_source must report 'interim_feature_formula' when checkpoint is missing
    (with logit=None) and 'trained_model_v1' only when the real checkpoint runs."""
    # Case 1: trained model active (default checkpoint present)
    trained_response = _predict_ids("SYNTHETIC_strong_01", "demo_job_strong_01")
    assert trained_response["score_source"] == "trained_model_v1"
    assert isinstance(trained_response["logit"], float)
    assert trained_response["model"]["available"] is True
    assert "not neural-network attributions" in trained_response["score_semantics"].lower()

    # Case 2: checkpoint missing -> interim baseline only, logit is None
    monkeypatch.setenv(MODEL_PATH_ENV, str(tmp_path / "missing.pt"))
    model_loader.reset_model_cache()
    baseline_response = _predict_ids("SYNTHETIC_strong_01", "demo_job_strong_01")
    assert baseline_response["score_source"] == "interim_feature_formula"
    assert baseline_response["logit"] is None
    assert baseline_response["model"]["available"] is False
    assert any("not by a trained ml model" in w.lower() for w in baseline_response["warnings"])

    # Case 3: client requires trained model when checkpoint is missing -> raises
    with pytest.raises(MatchArtifactUnavailable, match="require_trained_model"):
        predict_match({
            "candidate_id": "SYNTHETIC_strong_01",
            "job_id": "demo_job_strong_01",
            "require_trained_model": True,
        })


def test_service_language_stays_within_banned_phrase_policy():
    """Generated explanations and warnings must not contain banned hiring-outcome phrases.

    The fixed disclaimer text (score_semantics, limitations) correctly contains
    'NOT a probability of hiring' — that is the official disclaimer, not a banned claim.
    We only scan the dynamically-generated parts.
    """
    for record in demo_catalog():
        response = _predict_ids(record["candidate_id"], record["job_id"])
        # Scan only generated text: explanations + warnings
        generated = (
            " ".join(e["explanation"] for e in response["contributing_features"])
            + " " + " ".join(response["warnings"])
        )
        assert explainer.assert_no_banned_language(generated) == [], (
            f"Banned phrase in {record['pair_id']} generated text: {generated[:200]}"
        )


def test_health_and_model_info_report_active_checkpoint_state():
    health = model_health()
    assert health["status"] == "ok" and health["available"] is True
    assert health["vocabulary_loadable"] is True and health["loadable"] is True
    assert health["model"] == model_loader.TRAINED_MODEL_NAME
    info = model_info()
    assert info["score_source_active"] == "trained_model_v1"
    assert info["checkpoint_path"] == "models/project3/matching_model_v1.pt"
    assert info["checkpoint_schema"] == "p3-model-1"
    assert info["evaluation"]["status"] == "reported_proxy_val"
    assert info["evaluation"]["metric"] == "val_auc"
    assert info["evaluation"]["value"] == pytest.approx(0.9861, abs=1e-4)
    assert info["evaluation"]["rows"] == 48
    assert info["evaluation"]["is_synthetic"] is True
    assert "0.7" in info["interim_score"]["formula"]


def test_health_and_model_info_report_missing_checkpoint_state(_missing_checkpoint):
    health = model_health()
    assert health["status"] == "unavailable" and health["available"] is False
    assert health["vocabulary_loadable"] is True and health["loadable"] is False
    assert health["file_exists"] is False
    info = model_info()
    assert info["score_source_active"] == "interim_feature_formula"
    assert info["evaluation"]["status"] == "pending" and info["evaluation"]["value"] is None
    assert "baseline" in info["algorithm"].lower()
    assert "0.7" in info["interim_score"]["formula"]


def test_demo_catalog_and_candidate_profiles_are_synthetic():
    catalog = demo_catalog()
    assert len(catalog) == 9
    assert {c["label"] for c in catalog} == {0, 1}
    profiles = demo_candidate_profiles()
    assert len(profiles) == 9
    assert all(p["is_synthetic"] and p["candidate_id"].startswith("SYNTHETIC_") for p in profiles)


def test_demo_job_candidates_use_train_split_with_skills():
    jobs = demo_job_candidates(limit=10)
    assert jobs and len(jobs) <= 10
    assert all(j["split"] == "train" and j["job_skills"] for j in jobs)
    assert all(len(j["job_id"]) > 0 and not j["job_id"].startswith("demo_job_") for j in jobs)


# ------------------------------------------------------------------ PyTorch loader paths
def test_loader_default_checkpoint_loads_and_caches():
    scorer1 = model_loader.load_model()
    scorer2 = model_loader.load_model()
    assert scorer1 is scorer2
    assert scorer1.model.training is False
    assert not any(p.requires_grad for p in scorer1.model.parameters())
    status = model_loader.model_status()
    assert status["available"] is True and status["loadable"] is True
    assert status["artifact_status"] == "loaded"
    assert status["model"] == model_loader.TRAINED_MODEL_NAME


def test_loader_missing_checkpoint_path_is_typed_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv(MODEL_PATH_ENV, str(tmp_path / "missing.pt"))
    with pytest.raises(MatchArtifactUnavailable, match="checkpoint not found"):
        model_loader.load_model()
    status = model_loader.model_status()
    assert status["file_exists"] is False and status["loadable"] is False and status["available"] is False


def test_loader_corrupt_checkpoint_is_typed_unavailable(tmp_path, monkeypatch):
    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"this is not a PyTorch checkpoint")
    monkeypatch.setenv(MODEL_PATH_ENV, str(corrupt))
    with pytest.raises(MatchArtifactUnavailable, match="checkpoint loading failed"):
        model_loader.load_model()
    status = model_loader.model_status()
    assert status["file_exists"] is True and status["loadable"] is False and status["available"] is False


def test_loader_wrong_schema_checkpoint_is_rejected(tmp_path, monkeypatch):
    import torch
    bad = tmp_path / "wrong_schema.pt"
    torch.save({"schema_version": "obsolete-0"}, bad)
    monkeypatch.setenv(MODEL_PATH_ENV, str(bad))
    with pytest.raises(MatchArtifactUnavailable, match="schema"):
        model_loader.load_model()
    status = model_loader.model_status()
    assert status["file_exists"] is True and status["loadable"] is False and status["available"] is False
