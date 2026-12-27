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
    DEFAULT_MODEL_PATH,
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
    real_loader = model_loader._load_scorer
    monkeypatch.setattr(model_loader, "_load_scorer", lambda _path: _FakeScorer())
    yield real_loader
    model_loader.reset_model_cache()
    vocab_loader.reset_cache()


class _FakeScorer:
    """Controlled scorer for service tests; never substitutes a formula in production."""

    def score(self, pair):
        job = set(pair["job_skills"])
        candidate = set(pair["candidate_skills"])
        vocab = vocab_loader.load_vocabulary()
        _, job_unmapped = vocab.encode(pair["job_skills"])
        _, candidate_unmapped = vocab.encode(pair["candidate_skills"])
        unmapped_job = sorted(set(job_unmapped))
        unmapped_candidate = sorted(set(candidate_unmapped))
        warnings = []
        if unmapped_job or unmapped_candidate:
            warnings.append("some skills are not in the model vocabulary and were treated as unknown")
        if not candidate:
            warnings.append("the candidate has no recognised skills")
        return {
            "score": 0.7312,
            "logit": 1.0023,
            "matched_skills": sorted(job & candidate),
            "missing_skills": sorted(job - candidate),
            "unmapped_job_skills": unmapped_job,
            "unmapped_candidate_skills": unmapped_candidate,
            "warnings": warnings,
        }


# ------------------------------------------------------------------ explainer wording
def _built(job_skills, cand_skills, cand_exp, job_exp):
    return build_pair_features(job_skills, cand_skills, cand_exp, job_exp,
                               vocab_loader.load_vocabulary())


def test_full_overlap_explanation_references_actual_counts():
    built = _built(["Python", "SQL"], ["Python", "SQL", "React"], 4.0, 3.0)
    entries = {e["feature"]: e for e in explainer.explain_pair(built)}
    overlap = entries["f_overlap_required"]
    assert overlap["value"] == 1.0 and overlap["direction"] == "positive"
    assert "2 of 2 required skills (overlap 1.00)" in overlap["explanation"]
    assert entries["f_n_missing_required"]["direction"] == "neutral"
    assert "No required skills are missing (0 missing)" in entries["f_n_missing_required"]["explanation"]
    assert entries["f_exp_compat"]["value"] == 1.0 and entries["f_exp_compat"]["direction"] == "positive"
    assert "exceeds the job minimum by 1.0 year(s)" in entries["f_exp_compat"]["explanation"]
    assert entries["f_n_job_skills"]["value"] == 2.0 and "requires 2 skill(s)" in entries["f_n_job_skills"]["explanation"]


def test_zero_overlap_and_missing_counts_are_stated():
    built = _built(["Python", "SQL"], ["Communication"], 1.0, 3.0)
    entries = {e["feature"]: e for e in explainer.explain_pair(built)}
    assert entries["f_overlap_required"]["value"] == 0.0
    assert entries["f_overlap_required"]["direction"] == "neutral"
    assert "0 of 2 required skills (overlap 0.00)" in entries["f_overlap_required"]["explanation"]
    missing = entries["f_n_missing_required"]
    assert missing["value"] == 2.0 and missing["direction"] == "negative"
    assert "missing 2 required skill(s)" in missing["explanation"]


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
    assert "unavailable" in exp["explanation"]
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
        (_built(["Python", "SQL", "Excel", "Pandas"], ["SQL", "Excel"], 2.5, 2.0), 0.7667),
        (_built(["JavaScript", "React", "Node.js", "SQL"], ["JavaScript", "React"], 2.0, 3.0), 0.59),
        (_built(["Python", "Django", "SQL", "Docker"], ["Python", "SQL"], 1.5, 3.0), 0.91),
        (_built(["Python", "SQL", "Pandas", "Docker", "AWS"], ["Communication", "Excel"], 1.0, 5.0), 0.06),
        (_built(["AWS", "Docker", "Linux", "Python"], ["Communication"], 0.5, 6.0), 0.0),
        (_built(["TypeScript", "React", "Node.js"], ["Problem Solving"], None, 2.0), 0.15),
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


@pytest.mark.parametrize("pair_id", [
    "strong_01", "strong_02", "strong_03",
    "partial_01", "partial_02", "partial_03",
    "weak_01", "weak_02", "weak_03",
])
def test_service_uses_trained_scorer_for_every_demo_pair(pair_id):
    record = next(r for r in json.loads(DEMO_PATH.read_text(encoding="utf-8")) if r["pair_id"] == pair_id)
    response = _predict_ids(record["candidate_id"], record["job_id"])
    assert response["pair_id"] == pair_id
    assert response["compatibility_score"] == pytest.approx(0.7312)
    assert response["model_logit"] == pytest.approx(1.0023)
    assert set(response["matched_skills"]) == set(record["matched_skills"])
    assert set(record["missing_skills"]).issubset(response["missing_skills"])
    assert set(response["missing_skills"]) - set(record["missing_skills"]) <= set(response["job_excluded_skills"])
    assert response["model"]["available"] is True
    assert response["score_source"] == "trained_model"
    assert response["is_synthetic"] is True
    assert any("not explanations of the trained model" in warning for warning in response["warnings"])
    MatchPredictResponse.model_validate(response)


def test_service_reports_trained_model_status_and_score_semantics():
    response = _predict_ids("SYNTHETIC_strong_01", "demo_job_strong_01")
    assert response["model"]["name"] == "matching_model_tuned"
    assert response["model"]["artifact_status"] == "loaded"
    assert "NOT a probability of" in response["score_semantics"]
    assert len(response["limitations"]) >= 4
    assert response["data_provenance"]["labels"] == "synthetic_demo_only"


def test_service_unknown_experience_case_is_explicit():
    response = _predict_ids("SYNTHETIC_weak_03", "demo_job_weak_03")
    assert response["experience"]["candidate_years"] is None
    assert response["experience"]["compat_years"] is None
    entry = next(e for e in response["contributing_features"] if e["feature"] == "f_exp_compat")
    assert entry["value"] is None and "unavailable" in entry["explanation"]


def test_service_unmapped_candidate_skill_is_warned_and_excluded():
    response = _predict_ids("SYNTHETIC_strong_02", "demo_job_strong_02",
                            candidate_skills=["JavaScript", "React", "TypeScript", "Haskell"],
                            candidate_experience_years=3)
    assert set(response["matched_skills"]) == {"JavaScript", "React", "TypeScript"}
    assert response["missing_skills"] == []
    assert any("Haskell" in w for w in response["warnings"])
    assert any("treated as unknown by the model" in w and "Haskell" in w for w in response["warnings"])
    assert response["compatibility_score"] == pytest.approx(0.7312)


def test_service_real_job_posting_path_and_pair_id():
    response = _predict_ids("SYNTHETIC_strong_01", "2091130",
                            candidate_skills=["Python", "SQL"],
                            candidate_experience_years=5)
    assert response["pair_id"] == "SYNTHETIC_strong_01__2091130"
    assert response["is_synthetic"] is True
    assert "Python" in response["matched_skills"]
    assert response["model"]["available"] is True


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


def test_empty_job_skills_are_invalid_input_before_model_load(monkeypatch):
    monkeypatch.setattr(
        "project3.inference.match_service._resolve_pair",
        lambda _request: {
            "job_skills": [" ", ""], "job_exp_years": None,
            "candidate_skills": [], "candidate_exp_years": None,
            "pair_id": "empty", "is_synthetic": True, "demo_record": None,
        },
    )
    with pytest.raises(InvalidMatchInput, match="job_skills must contain at least one skill"):
        _predict_ids("SYNTHETIC_empty", "demo_job_empty")


def test_empty_candidate_skills_keep_scorer_warning():
    response = predict_match({
        "candidate_id": "SYNTHETIC_strong_01",
        "job_id": "demo_job_strong_01",
        "candidate_skills": [],
        "candidate_experience_years": None,
    })
    assert "the candidate has no recognised skills" in response["warnings"]


def test_model_load_failure_never_falls_back_to_interim_formula(monkeypatch):
    def unavailable():
        raise MatchArtifactUnavailable("checkpoint unavailable")

    monkeypatch.setattr(model_loader, "load_model", unavailable)
    monkeypatch.setattr(
        explainer, "interim_score",
        lambda _built: pytest.fail("interim formula must never run"),
    )
    with pytest.raises(MatchArtifactUnavailable, match="checkpoint unavailable"):
        _predict_ids("SYNTHETIC_strong_01", "demo_job_strong_01")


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


def test_health_and_model_info_report_loaded_model():
    health = model_health()
    assert health["status"] == "ok" and health["available"] is True
    assert health["vocabulary_loadable"] is True and health["loadable"] is True
    info = model_info()
    assert info["evaluation"]["status"] == "pending" and info["evaluation"]["value"] is None
    assert info["algorithm"] == "PyTorch MatchingNetwork (p3-model-1)"
    assert "0.7" in info["interim_score"]["formula"]
    assert "historical formula only" in info["interim_score"]["source"]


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


def test_loader_defaults_to_tuned_checkpoint():
    assert model_loader.DEFAULT_MODEL_PATH == DEFAULT_MODEL_PATH
    assert DEFAULT_MODEL_PATH.name == "matching_model_tuned.pt"
    assert DEFAULT_MODEL_PATH.is_file()


def test_loader_caches_scorer_once(tmp_path, monkeypatch, _fresh_state):
    from unittest.mock import Mock

    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"checkpoint marker")
    monkeypatch.setenv(MODEL_PATH_ENV, str(checkpoint))
    factory = Mock(return_value=_FakeScorer())
    monkeypatch.setattr(model_loader, "_load_scorer", factory)
    model_loader.reset_model_cache()

    first = model_loader.load_model()
    second = model_loader.load_model()

    assert first is second
    factory.assert_called_once_with(checkpoint)


def test_loader_missing_checkpoint_is_typed_unavailable(tmp_path, monkeypatch, _fresh_state):
    monkeypatch.setenv(MODEL_PATH_ENV, str(tmp_path / "missing.pt"))
    with pytest.raises(MatchArtifactUnavailable, match="checkpoint not found"):
        model_loader.load_model()


def test_loader_corrupt_checkpoint_is_typed_unavailable(tmp_path, monkeypatch, _fresh_state):
    import sys
    from types import ModuleType

    checkpoint = tmp_path / "corrupt.pt"
    checkpoint.write_bytes(b"not a torch checkpoint")

    class ModelLoadError(RuntimeError):
        pass

    class FakeScorer:
        @classmethod
        def from_checkpoint(cls, _path):
            raise ModelLoadError("could not read checkpoint")

    fake_module = ModuleType("project3.model.inference")
    fake_module.MatchScorer = FakeScorer
    fake_module.ModelLoadError = ModelLoadError
    monkeypatch.setitem(sys.modules, "project3.model.inference", fake_module)
    monkeypatch.setenv(MODEL_PATH_ENV, str(checkpoint))
    monkeypatch.setattr(model_loader, "_load_scorer", _fresh_state)
    model_loader.reset_model_cache()

    with pytest.raises(MatchArtifactUnavailable, match="could not load tuned matching checkpoint"):
        model_loader.load_model()


def test_tuned_checkpoint_runs_through_service_when_torch_is_available(monkeypatch, _fresh_state):
    pytest.importorskip("torch")
    monkeypatch.setattr(model_loader, "_load_scorer", _fresh_state)
    model_loader.reset_model_cache()

    response = _predict_ids("SYNTHETIC_strong_01", "demo_job_strong_01")

    assert response["score_source"] == "trained_model"
    assert response["model"]["available"] is True
    assert response["model_logit"] is not None
    assert 0.0 <= response["compatibility_score"] <= 1.0
