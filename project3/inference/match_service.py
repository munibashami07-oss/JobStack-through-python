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
from .errors import InvalidMatchInput, MatchArtifactUnavailable, MatchPredictionError
from .features_io import build_pair_features, get_job
from .schemas import (
    LIMITATIONS,
    SCORE_SEMANTICS,
    TRAINED_SCORE_SEMANTICS,
    MatchEvaluation,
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
        job_exp = float(job_exp) if job_exp is not None else None
        return {
            "job_skills": list(job_demo.get("job_skills") or []),
            "job_exp_years": job_exp,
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
    if not [s for s in resolved["job_skills"] if isinstance(s, str) and s.strip()]:
        raise InvalidMatchInput("job_skills must contain at least one skill")

    vocab = vocab_loader.load_vocabulary()

    built = build_pair_features(
        resolved["job_skills"],
        resolved["candidate_skills"],
        resolved["candidate_exp_years"],
        resolved["job_exp_years"],
        vocab,
    )

    # Attempt to use trained model; fall back to interim formula ONLY when checkpoint is absent.
    # If a checkpoint file exists but is corrupt/incompatible, fail loudly with MatchArtifactUnavailable.
    status = model_loader.model_status()
    score = None
    logit = None
    score_source = "interim_feature_formula"
    score_notes = []
    model_matched_skills = None
    model_missing_skills = None
    model_warnings = []

    if status.get("available"):
        # Trained model is loaded; use it
        try:
            scorer = model_loader.load_model()
            pair_input = {
                "job_skills": resolved["job_skills"],
                "candidate_skills": resolved["candidate_skills"],
                "job_exp_years": resolved["job_exp_years"],
                "candidate_exp_years": resolved["candidate_exp_years"],
                "pair_id": resolved["pair_id"],
                "job_id": request.job_id,
            }
            model_result = scorer.score(pair_input)
            score = model_result["score"]
            logit = model_result["logit"]
            score_source = "trained_model_v1"
            # Use model's skill lists (canonical full lists) when available
            model_matched_skills = model_result.get("matched_skills", [])
            model_missing_skills = model_result.get("missing_skills", [])
            model_warnings = model_result.get("warnings", [])
        except ValueError as exc:
            raise InvalidMatchInput(str(exc)) from exc
        except Exception as exc:
            # Model loading succeeded but prediction failed - this is an error, not a fallback case
            raise MatchPredictionError(f"trained model prediction failed: {exc}") from exc
    elif status.get("file_exists"):
        raise MatchArtifactUnavailable(
            f"trained model checkpoint exists but cannot be loaded: {status.get('message', 'unknown error')}"
        )
    elif request.require_trained_model:
        raise MatchArtifactUnavailable(
            "trained model checkpoint is missing and require_trained_model=true was requested"
        )
    else:
        # Checkpoint absent; use interim baseline formula explicitly (never claimed as ML)
        score, score_notes = explainer.interim_score(built)
        score_notes = list(score_notes) + [
            "baseline fallback active: trained model checkpoint is missing; "
            "compatibility_score was computed by the deterministic interim_feature_formula, "
            "NOT by a trained ML model"
        ]
        score_source = "interim_feature_formula"

    warnings = explainer.skill_warnings(built) + list(score_notes) + model_warnings
    if not resolved["candidate_skills"] and resolved["candidate_exp_years"] is None:
        warnings.append("candidate supplied no skills and no experience; overlap and experience terms "
                        "are scored as zero/neutral rather than guessed")
    if request.role:
        warnings.append("role is display-only and does not affect the compatibility score")

    model_block = {
        "name": status["model"] if status.get("available") else None,
        "available": bool(status.get("available")),
        "artifact_status": status.get("artifact_status", "unknown"),
    }

    # Use model's skill lists if available (vocabulary-encoded), else Person 4's full lists
    matched_skills = model_matched_skills if model_matched_skills is not None else built["matched"]
    missing_skills = model_missing_skills if model_missing_skills is not None else built["missing"]

    response_payload = {
        "candidate_id": request.candidate_id,
        "job_id": request.job_id,
        "pair_id": resolved["pair_id"],
        "compatibility_score": score,
        "logit": logit,  # None when interim formula used
        "score_semantics": TRAINED_SCORE_SEMANTICS if score_source == "trained_model_v1" else SCORE_SEMANTICS,
        "score_source": score_source,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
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


def _round_metric(value) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), 4)
    return None


def model_info() -> dict:
    """MatchModelInfo-shaped payload exposing verified checkpoint metadata when loaded."""
    status = model_loader.model_status()
    model_name = status.get("model", model_loader.INTERIM_MODEL_NAME)
    evaluation = MatchEvaluation()
    checkpoint_path: str | None = None
    checkpoint_schema: str | None = None
    created_utc: str | None = None
    score_source_active = "interim_feature_formula"
    score_semantics = SCORE_SEMANTICS
    training_data = (
        "job side: project3/data/processed/jobs_featurised.csv (300 rows); "
        "demo pairs: project3/data/demo/demo_pairs_SYNTHETIC.json (9 synthetic pairs)"
    )

    if model_name == model_loader.TRAINED_MODEL_NAME and status.get("available"):
        score_source_active = "trained_model_v1"
        score_semantics = TRAINED_SCORE_SEMANTICS
        algorithm_desc = "PyTorch neural network (MatchingNetwork) with skill embeddings and numeric features"
        checkpoint_path = "models/project3/matching_model_v1.pt"
        try:
            scorer = model_loader.load_model()
            meta = getattr(scorer, "meta", {}) or {}
            checkpoint_schema = meta.get("schema_version")
            created_utc = meta.get("created_utc")
            ckpt_file = meta.get("checkpoint")
            if ckpt_file:
                from pathlib import Path
                try:
                    checkpoint_path = str(Path(ckpt_file).resolve().relative_to(model_loader.REPO_ROOT)).replace("\\", "/")
                except Exception:
                    checkpoint_path = str(ckpt_file)

            metrics = meta.get("metrics") or {}
            val_metrics = metrics.get("val") or {}
            train_metrics = metrics.get("train") or {}
            label_info = meta.get("label_info") or {}
            job_stats = label_info.get("job_stats") or {}
            pair_stats = label_info.get("pair_stats") or {}

            val_auc = _round_metric(val_metrics.get("auc"))
            if val_auc is not None:
                algorithm_desc += f" (val_auc={val_auc:.4f})"

            if val_auc is not None:
                val_n = val_metrics.get("n")
                best_epoch = metrics.get("best_epoch")
                evaluation = MatchEvaluation(
                    metric="val_auc",
                    value=val_auc,
                    rows=int(val_n) if isinstance(val_n, int) and not isinstance(val_n, bool) else None,
                    unit="ROC-AUC (0-1, proxy validation split)",
                    status="reported_proxy_val",
                    best_epoch=int(best_epoch) if isinstance(best_epoch, int) and not isinstance(best_epoch, bool) else None,
                    val_accuracy=_round_metric(val_metrics.get("accuracy")),
                    val_loss=_round_metric(val_metrics.get("loss")),
                    train_auc=_round_metric(train_metrics.get("auc")),
                    train_accuracy=_round_metric(train_metrics.get("accuracy")),
                    train_loss=_round_metric(train_metrics.get("loss")),
                    train_rows=int(train_metrics["n"]) if isinstance(train_metrics.get("n"), int) and not isinstance(train_metrics.get("n"), bool) else None,
                    label_source=label_info.get("label_source"),
                    is_synthetic=bool(label_info["is_synthetic"]) if "is_synthetic" in label_info else None,
                    note=(
                        "Validation and training metrics are copied verbatim from matching_model_v1.pt "
                        "(proxy/synthetic same-origin sampling split). Held-out test metrics are not "
                        "embedded in the checkpoint. These metrics do NOT represent real hiring performance."
                    ),
                )
            else:
                evaluation = MatchEvaluation(
                    note="Checkpoint loaded, but no validation ROC-AUC metric was embedded in metadata."
                )

            if label_info:
                jobs_total = job_stats.get("jobs_total")
                jobs_used = job_stats.get("jobs_used")
                jobs_skipped = job_stats.get("jobs_skipped_few_skills")
                tr_p = (pair_stats.get("train") or {}).get("pairs")
                va_p = (pair_stats.get("val") or {}).get("pairs")
                te_p = (pair_stats.get("test") or {}).get("pairs")
                training_data = (
                    f"label_source={label_info.get('label_source', 'unknown')} "
                    f"(is_synthetic={label_info.get('is_synthetic', True)}); "
                    f"jobs_used={jobs_used}/{jobs_total} (skipped_few_skills={jobs_skipped}); "
                    f"pairs: train={tr_p}, val={va_p}, test={te_p} — proxy/synthetic pairs, not real hiring outcomes."
                )
        except Exception:
            evaluation = MatchEvaluation(
                note="Checkpoint metadata could not be read."
            )
    elif status.get("file_exists"):
        score_source_active = "unavailable"
        algorithm_desc = "trained checkpoint present but failed to load; prediction endpoint returns HTTP 503"
        evaluation = MatchEvaluation(
            note="Checkpoint exists on disk but could not be loaded; no evaluation metrics available."
        )
    else:
        algorithm_desc = "interim feature-based baseline formula (trained checkpoint missing)"
        evaluation = MatchEvaluation(
            note="Trained checkpoint is missing; /api/match/predict uses interim_feature_formula unless require_trained_model=true."
        )

    info = MatchModelInfo(
        model=model_name,
        algorithm=algorithm_desc,
        checkpoint_path=checkpoint_path,
        checkpoint_schema=checkpoint_schema,
        created_utc=created_utc,
        score_source_active=score_source_active,
        score_semantics=score_semantics,
        interim_score={
            "formula": "score = clip(0.7 * f_overlap_required + 0.3 * fit, 0, 1)",
            "fit_rule": "1.0 when exp_compat >= 0; 0.5 when unknown; "
                        "max(0, 1 + exp_compat/5) when negative",
            "rounding": 4,
            "source": "baseline fallback used ONLY when the checkpoint file is missing and require_trained_model=false (never claimed as an ML prediction)",
        },
        evaluation=evaluation,
        training_data=training_data,
    )
    return info.model_dump()
