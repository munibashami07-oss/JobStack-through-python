"""Match-result orchestration service (Person 4).

Pipeline for one request:

    parse/validate (schemas.parse_request)
      -> resolve job side   (synthetic demo record OR real posting in jobs_featurised.csv)
      -> resolve candidate side (request overrides, else the synthetic demo record)
      -> rebuild Person 1 features via features_io (frozen vocabulary)
      -> explain via explainer (wording tables + honesty warnings)
      -> interim deterministic score (documented formula only)
      -> attach honest model-availability block from model_loader
      -> validate the full response against schemas.MatchPredictResponse

The trained neural model is NOT used anywhere here. While the artifact and
its contract are absent the response reports model.available=false and
score_source="interim_feature_formula", exactly as agreed. No metric, label
or availability value is ever fabricated.
"""
from __future__ import annotations

from . import explainer, model_loader, vocab_loader
from .demo_service import (
    LABELS_SOURCE,
    VOCAB_SOURCE,
    JOBS_SOURCE,
    demo_catalog,
    demo_candidate_profiles,
    demo_job_candidates,
    get_demo_pair,
)
from .errors import InvalidMatchInput, MatchPredictionError
from .features_io import build_pair_features, get_job
from .schemas import (
    LIMITATIONS,
    SCORE_SEMANTICS,
    MatchModelInfo,
    MatchPredictResponse,
    parse_request,
)


def _resolve_pair(request) -> dict:
    """Return job-side and candidate-side inputs plus demo linkage metadata."""
    candidate_skills = request.candidate_skills
    candidate_exp = request.candidate_experience_years
    candidate_exp = float(candidate_exp) if candidate_exp is not None else None

    demo_record = get_demo_pair(request.job_id, request.candidate_id)
    if demo_record is None and request.job_id.startswith("demo_job_"):
        raise InvalidMatchInput(
            f"unknown demo job_id: {request.job_id}; expected one of the "
            f"demo_job_* ids in project3/data/demo/demo_pairs_SYNTHETIC.json")

    if demo_record is not None:
        job_skills = list(demo_record.get("job_skills") or [])
        job_exp = demo_record.get("job_exp_years")
        job_exp = float(job_exp) if job_exp is not None else None
        pair_id = demo_record.get("pair_id")
        is_synthetic = bool(demo_record.get("is_synthetic", True))
        if candidate_skills is None:
            candidate_skills = list(demo_record.get("candidate_skills") or [])
        if candidate_exp is None:
            candidate_exp = demo_record.get("candidate_exp_years")
            candidate_exp = float(candidate_exp) if candidate_exp is not None else None
        return {
            "job_skills": job_skills, "job_exp_years": job_exp,
            "candidate_skills": list(candidate_skills or []),
            "candidate_exp_years": candidate_exp,
            "pair_id": pair_id, "is_synthetic": is_synthetic,
            "demo_record": demo_record,
        }

    job = get_job(request.job_id)
    if job is None:
        raise InvalidMatchInput(
            f"unknown job_id: {request.job_id}; expected a demo_job_* id or a posting_id "
            f"present in {JOBS_SOURCE}")

    # Candidate side may still come from a synthetic demo profile when the id matches one.
    candidate_demo = None
    if candidate_skills is None or candidate_exp is None:
        for record in demo_catalog():
            if record.get("candidate_id") == request.candidate_id:
                candidate_demo = get_demo_pair(record["job_id"], request.candidate_id)
                break
    if candidate_skills is None:
        candidate_skills = list((candidate_demo or {}).get("candidate_skills") or [])
    if candidate_exp is None and candidate_demo is not None:
        raw = (candidate_demo or {}).get("candidate_exp_years")
        candidate_exp = float(raw) if raw is not None else None

    return {
        "job_skills": list(job["job_skills"] or []),
        "job_exp_years": job["job_exp_years"],
        "candidate_skills": list(candidate_skills or []),
        "candidate_exp_years": candidate_exp,
        "pair_id": f"{request.candidate_id}__{request.job_id}",
        "is_synthetic": request.candidate_id.startswith("SYNTHETIC_"),
        "demo_record": None,
    }


def predict_match(data: object) -> dict:
    """Score one candidate-job pair and return the full agreed response dict."""
    request = parse_request(data)

    resolved = _resolve_pair(request)
    vocab = vocab_loader.load_vocabulary()

    built = build_pair_features(
        resolved["job_skills"],
        resolved["candidate_skills"],
        resolved["candidate_exp_years"],
        resolved["job_exp_years"],
        vocab,
    )

    score, score_notes = explainer.interim_score(built)
    # score_source is always "interim_feature_formula" here because this service
    # only calls explainer.interim_score(). It stays "interim_feature_formula"
    # regardless of model_loader.model_status(), because a loaded artifact is not
    # used anywhere in this code path yet. That prevents the response from
    # falsely claiming "trained_model" while the formula drives the number.
    # When Person 2's model-call branch is actually wired in, this line changes.
    score_source = "interim_feature_formula"
    warnings = explainer.skill_warnings(built) + list(score_notes)
    if not resolved["candidate_skills"] and resolved["candidate_exp_years"] is None:
        warnings.append("candidate supplied no skills and no experience; overlap and experience terms "
                        "are scored as zero/neutral rather than guessed")
    if request.role:
        warnings.append("role is display-only and does not affect the compatibility score")

    status = model_loader.model_status()
    model_block = {
        "name": status["model"] if status.get("available") else None,
        "available": bool(status.get("available")),
        "artifact_status": status.get("artifact_status", "unknown"),
    }

    response_payload = {
        "candidate_id": request.candidate_id,
        "job_id": request.job_id,
        "pair_id": resolved["pair_id"],
        "compatibility_score": score,
        "score_semantics": SCORE_SEMANTICS,
        "score_source": score_source,
        "matched_skills": built["matched"],
        "missing_skills": built["missing"],
        "contributing_features": explainer.explain_pair(built),
        "experience": explainer.experience_detail(built),
        "warnings": warnings,
        "model": model_block,
        "data_provenance": {
            "job_source": JOBS_SOURCE,
            "vocabulary": VOCAB_SOURCE,
            "labels": LABELS_SOURCE,
        },
        "limitations": list(LIMITATIONS),
        "is_synthetic": resolved["is_synthetic"],
    }

    response = MatchPredictResponse.model_validate(response_payload)
    response_dict = response.model_dump()

    # Check only the generated explanation text — not the fixed limitation/semantics strings,
    # which are already the official "NOT a probability" disclaimers.
    explanation_text = " ".join(
        entry["explanation"] for entry in response_dict["contributing_features"]
    ) + " " + " ".join(response_dict["warnings"])
    banned = explainer.assert_no_banned_language(explanation_text)
    if banned:
        raise MatchPredictionError(f"explanation text violated banned-phrase policy: {banned}")

    return response_dict


def model_health() -> dict:
    """MatchHealth-shaped snapshot combining artifact and vocabulary state."""
    artifact = model_loader.model_status()
    vocabulary = vocab_loader.vocabulary_status()
    available = bool(artifact.get("available")) and bool(vocabulary.get("loadable"))
    return {
        "status": "ok" if available else "unavailable",
        "available": available,
        "model": artifact.get("model"),
        "file_exists": artifact.get("file_exists", False),
        "loadable": artifact.get("loadable", False),
        "vocabulary_loadable": vocabulary.get("loadable", False),
        "message": artifact.get("message", ""),
    }


def model_info() -> dict:
    """MatchModelInfo-shaped payload; every Person 3 metric stays pending."""
    info = MatchModelInfo(
        model=model_loader.model_status()["model"],
        interim_score={
            "formula": "score = clip(0.7 * f_overlap_required + 0.3 * fit, 0, 1)",
            "fit_rule": "1.0 when exp_compat >= 0; 0.5 when unknown; "
                        "max(0, 1 + exp_compat/5) when negative",
            "rounding": 4,
            "source": "interim_feature_formula until the Person 2 artifact and contract load",
        },
    )
    return info.model_dump()
