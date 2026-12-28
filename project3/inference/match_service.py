"""Match-result orchestration service (Person 4).

Pipeline for one request:

    parse/validate (schemas.parse_request)
      -> resolve job side   (synthetic demo record OR real posting in jobs_featurised.csv)
      -> resolve candidate side (request overrides, else the synthetic demo record)
      -> rebuild Person 1 features via features_io (frozen vocabulary)
      -> score via Person 2's cached MatchScorer
      -> describe Person 1 features without claiming model attribution
      -> validate the full response against schemas.MatchPredictResponse

The trained neural model is required. A missing or unusable checkpoint raises
MatchArtifactUnavailable; inference never falls back to an interim formula.
"""
from __future__ import annotations

import math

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
from .errors import InvalidMatchInput, MatchArtifactUnavailable, MatchPredictionError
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
        job_demo = get_demo_pair(request.job_id)
        if job_demo is None:
            raise InvalidMatchInput(
                f"unknown demo job_id: {request.job_id}; expected one of the "
                f"demo_job_* ids in project3/data/demo/demo_pairs_SYNTHETIC.json")
        job_exp = job_demo.get("job_exp_years")
        return {
            "job_skills": list(job_demo.get("job_skills") or []),
            "job_exp_years": float(job_exp) if job_exp is not None else None,
            "candidate_skills": list(candidate_skills or []),
            "candidate_exp_years": candidate_exp,
            "pair_id": f"{request.candidate_id}__{request.job_id}",
            "is_synthetic": request.candidate_id.startswith("SYNTHETIC_"),
            "demo_record": None,
        }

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
    if not any(
        isinstance(skill, str) and skill.strip()
        for skill in resolved["job_skills"]
    ):
        raise InvalidMatchInput("job_skills must contain at least one skill")
    vocab = vocab_loader.load_vocabulary()

    built = build_pair_features(
        resolved["job_skills"],
        resolved["candidate_skills"],
        resolved["candidate_exp_years"],
        resolved["job_exp_years"],
        vocab,
    )

    scorer = model_loader.load_model()
    try:
        model_result = scorer.score({
            "pair_id": resolved["pair_id"],
            "job_id": request.job_id,
            "job_skills": resolved["job_skills"],
            "candidate_skills": resolved["candidate_skills"],
            "job_exp_years": resolved["job_exp_years"],
            "candidate_exp_years": resolved["candidate_exp_years"],
        })
    except ValueError as exc:
        from project3.model.inference import InvalidPairInput
        if isinstance(exc, InvalidPairInput):
            raise InvalidMatchInput(str(exc)) from exc
        raise

    score = model_result["score"]
    logit = model_result["logit"]
    if not isinstance(score, (int, float)) or not isinstance(logit, (int, float)):
        raise MatchPredictionError("trained model returned a non-numeric score or logit")
    if not (0.0 <= float(score) <= 1.0) or not math.isfinite(float(logit)):
        raise MatchPredictionError("trained model returned an invalid score or logit")

    warnings = explainer.skill_warnings(built) + list(model_result["warnings"])
    if model_result["unmapped_job_skills"]:
        warnings.append(
            "job skills treated as unknown by the model: "
            + ", ".join(sorted(set(model_result["unmapped_job_skills"])))
        )
    if model_result["unmapped_candidate_skills"]:
        warnings.append(
            "candidate skills treated as unknown by the model: "
            + ", ".join(sorted(set(model_result["unmapped_candidate_skills"])))
        )
    warnings.append(
        "Feature descriptions are application-facing summaries, not explanations of the trained model's score."
    )
    if request.role:
        warnings.append("role is display-only and does not affect the compatibility score")

    model_block = {
        "name": model_loader.MODEL_NAME,
        "available": True,
        "artifact_status": "loaded",
    }

    response_payload = {
        "candidate_id": request.candidate_id,
        "job_id": request.job_id,
        "pair_id": resolved["pair_id"],
        "compatibility_score": score,
        "model_logit": logit,
        "score_semantics": SCORE_SEMANTICS,
        "score_source": "trained_model",
        "matched_skills": model_result["matched_skills"],
        "missing_skills": model_result["missing_skills"],
        "job_excluded_skills": built["job_excluded"],
        "candidate_excluded_skills": built["candidate_excluded"],
        "job_unmapped_skills": built["job_unmapped"],
        "candidate_unmapped_skills": built["candidate_unmapped"],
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
    """MatchModelInfo-shaped payload; evaluation metrics remain pending."""
    info = MatchModelInfo(
        model=model_loader.model_status()["model"],
        interim_score={
            "formula": "score = clip(0.7 * f_overlap_required + 0.3 * fit, 0, 1)",
            "fit_rule": "1.0 when exp_compat >= 0; 0.5 when unknown; "
                        "max(0, 1 + exp_compat/5) when negative",
            "rounding": 4,
            "source": "historical formula only; predict_match requires the tuned trained model",
        },
    )
    return info.model_dump()
