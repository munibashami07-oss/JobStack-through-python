"""Salary prediction: loads the trained Ridge model from Project 2 and predicts annual PKR pay.

Callable from Python, no web framework needed:

    from backend.app.services import salary_service
    salary_service.predict_salary({"role": "Sales Executive", "city": "Lahore",
                                   "experience_years": 2, "skills": ["Communication", "CRM"]})

The model is `project2/models/salary/ridge_final.joblib`, a full scikit-learn Pipeline
(imputers, one-hot encoders, skills multi-hot and the Ridge regressor), so all preprocessing is
applied by the model itself. This module only validates and cleans the input, builds the one-row
table with the column names the model was trained on, and turns failures into clear errors.
It never trains, edits or replaces the model.
"""
from __future__ import annotations

import logging
import math
import os
import sys
import threading
import warnings
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# backend/app/services/salary_service.py -> repository root (same location locally and when deployed
# from the repository root, which is how the backend is started: `uvicorn backend.app.main:app`).
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = REPO_ROOT / "project2" / "models" / "salary" / "ridge_final.joblib"
MODEL_PATH_ENV = "JOBSTACK_SALARY_MODEL"  # optional override (set by the server admin, never by a request)
MODEL_NAME = "ridge_final"
CURRENCY, PERIOD = "PKR", "year"

# Test-set MAE of this model: project2/reports/evaluation/final_evaluation.md (21 held-out rows).
TEST_MAE_PKR_PER_YEAR = 361_052
# Largest value seen in the 89 training rows; above it the model extrapolates.
TRAIN_EXPERIENCE_MAX = 8
MAX_EXPERIENCE_YEARS = 50
MAX_TEXT_LENGTH = 200
MAX_SKILLS = 50
NOTE = ("Advertised-salary estimate for sales-type roles on Rozee.pk, in PKR per year. "
        "Small training set; the typical error is large.")

TEXT_FIELDS = ("category", "city", "employment_type")  # optional categorical inputs
# Every training row had an employment_type (71 Full Time/Permanent, 16 First Shift (Day), 2 Internship),
# so the model has no "missing" value for it: a missing or unseen value lands in the rare group,
# which is the Internship group, and the estimate drops by roughly 30%.
RARE_EMPLOYMENT_WARNING = ("The model has no value for a missing/unknown employment_type and treats it like the rare "
                           "'Internship' group, which lowers the estimate. Send employment_type, "
                           "e.g. 'Full Time/Permanent'.")


class SalaryServiceError(Exception):
    """Base class for every error raised by this service."""


class InvalidSalaryInput(SalaryServiceError, ValueError):
    """The job data is missing a required field or has a wrong type or value (HTTP 422/400)."""


class SalaryModelUnavailable(SalaryServiceError):
    """The trained model cannot be found or loaded (HTTP 503)."""


class SalaryPredictionError(SalaryServiceError):
    """The model failed or returned an unusable number (HTTP 500)."""


_lock = threading.Lock()
_model = None


# --------------------------------------------------------------------------- model loading
def _model_path() -> Path:
    override = os.environ.get(MODEL_PATH_ENV)
    return Path(override) if override else DEFAULT_MODEL_PATH


def _ensure_project2_importable() -> None:
    """The saved model references classes in `project2.*`, so the repo root must be importable."""
    try:
        import project2  # noqa: F401
    except ImportError:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))


def _feature_names() -> list[str]:
    """Input columns the model expects, taken from Project 2's own config (single source of truth)."""
    try:
        _ensure_project2_importable()
        from project2.src.ml.salary_prediction.config import FEATURES
    except Exception as exc:  # ImportError, or a broken environment
        raise SalaryModelUnavailable(f"Cannot import the Project 2 salary config: {exc}") from exc
    return list(FEATURES)


def load_model():
    """Load the trained model once and cache it. Raises SalaryModelUnavailable on any problem."""
    global _model
    if _model is not None:
        return _model
    with _lock:
        if _model is not None:
            return _model
        path = _model_path()
        if not path.is_file():
            raise SalaryModelUnavailable(f"Salary model file not found: {path}")
        try:
            _ensure_project2_importable()
            import joblib
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = joblib.load(path)
            for w in caught:  # e.g. scikit-learn version differs from the one that saved the model
                logger.warning("while loading %s: %s", path.name, w.message)
        except Exception as exc:
            logger.exception("Could not load salary model %s", path)
            raise SalaryModelUnavailable(f"Could not load salary model {path.name}: {exc}") from exc
        if not hasattr(model, "predict"):
            raise SalaryModelUnavailable(f"{path.name} is not a fitted model")
        expected = _feature_names()
        trained_on = list(getattr(model, "feature_names_in_", expected))
        if trained_on != expected:
            raise SalaryModelUnavailable(
                f"Model was trained on {trained_on} but the Project 2 config expects {expected}")
        _model = model
        logger.info("Loaded salary model from %s", path)
        return _model


def reset_model_cache() -> None:
    """Forget the cached model (used by tests; harmless in production)."""
    global _model
    with _lock:
        _model = None


def _known_values(model) -> dict[str, set[str]]:
    """Category and skill values seen in training, read from the fitted model (best effort)."""
    out: dict[str, set[str]] = {}
    try:
        pre = model.named_steps["pre"]
        cat = pre.named_transformers_["cat"]
        encoder = cat.named_steps["oh"]
        cat_cols = list(next(cols for name, _t, cols in pre.transformers_ if name == "cat"))
        for col, values in zip(cat_cols, encoder.categories_):
            out[col] = {str(v) for v in values if str(v) != "missing"}
        out["skills"] = {str(s) for s in pre.named_transformers_["skills"].vocabulary_}
    except Exception:  # introspection is only used for friendlier warnings
        logger.debug("Could not read the training values from the model", exc_info=True)
    return out


def _canonical(value: str, known: set[str]) -> str | None:
    """Exact training spelling of `value` (case-insensitive match), or None if it was never seen."""
    lowered = {k.lower(): k for k in known}
    return lowered.get(value.lower())


# --------------------------------------------------------------------------- input validation
def _clean_text(name: str, value: Any, required: bool = False) -> str | None:
    if value is None:
        if required:
            raise InvalidSalaryInput(f"'{name}' is required")
        return None
    if not isinstance(value, str):
        raise InvalidSalaryInput(f"'{name}' must be a string")
    text = " ".join(value.split())
    if not text:
        if required:
            raise InvalidSalaryInput(f"'{name}' is required")
        return None
    if len(text) > MAX_TEXT_LENGTH:
        raise InvalidSalaryInput(f"'{name}' is longer than {MAX_TEXT_LENGTH} characters")
    return text


def _clean_experience(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidSalaryInput("'experience_years' must be a number")
    if not math.isfinite(value) or value < 0 or value > MAX_EXPERIENCE_YEARS:
        raise InvalidSalaryInput(f"'experience_years' must be between 0 and {MAX_EXPERIENCE_YEARS}")
    return float(value)


def _clean_skills(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items: list = value.split("|")
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        raise InvalidSalaryInput("'skills' must be a list of strings or a 'A|B' string")
    if len(items) > MAX_SKILLS:
        raise InvalidSalaryInput(f"'skills' can have at most {MAX_SKILLS} items")
    cleaned: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise InvalidSalaryInput("every skill must be a string")
        skill = item.strip()
        if "|" in skill:
            raise InvalidSalaryInput("a skill name cannot contain '|'")
        if len(skill) > MAX_TEXT_LENGTH:
            raise InvalidSalaryInput(f"a skill name is longer than {MAX_TEXT_LENGTH} characters")
        if skill and skill not in cleaned:
            cleaned.append(skill)
    return cleaned


def _build_row(job: Mapping[str, Any], known: dict[str, set[str]]) -> tuple[dict, list[str]]:
    """Validate `job` and return (model input row, warnings). The input is never modified."""
    if not isinstance(job, Mapping):
        raise InvalidSalaryInput("job must be a dict")
    warnings_: list[str] = []
    row: dict[str, Any] = {"role": _clean_text("role", job.get("role"), required=True)}

    for field in TEXT_FIELDS:
        value = _clean_text(field, job.get(field))
        if value is not None and known.get(field):
            canonical = _canonical(value, known[field])
            if canonical is None:
                warnings_.append(f"{field} '{value}' was not seen in training and is treated as unknown")
                if field == "employment_type":
                    warnings_.append(RARE_EMPLOYMENT_WARNING)
            else:
                value = canonical
        elif value is None and field == "employment_type":
            warnings_.append("employment_type was not given. " + RARE_EMPLOYMENT_WARNING)
        # Missing values must be NaN, exactly as in the training table: scikit-learn's imputers do
        # not treat None as missing, which would silently give a different (wrong) estimate.
        row[field] = np.nan if value is None else value

    experience = _clean_experience(job.get("experience_years"))
    if experience is not None and experience > TRAIN_EXPERIENCE_MAX:
        warnings_.append(f"experience_years {experience:g} is above the training range "
                         f"(0-{TRAIN_EXPERIENCE_MAX}); the estimate is unreliable")
    row["experience_years"] = np.nan if experience is None else experience

    skills = _clean_skills(job.get("skills"))
    if known.get("skills"):
        kept: list[str] = []
        for skill in skills:
            canonical = _canonical(skill, known["skills"])
            if canonical is None:
                warnings_.append(f"skill '{skill}' is not in the model's skill list and is ignored")
            elif canonical not in kept:
                kept.append(canonical)
        skills = kept
    # n_skills is derived here (as in training), so a client cannot send an inconsistent value.
    row["n_skills"] = len(skills)
    row["skills"] = "|".join(skills)
    return row, warnings_


# --------------------------------------------------------------------------- public API
def predict_salary(job: Mapping[str, Any]) -> dict:
    """Predict the advertised annual salary (PKR) for one job.

    Input keys: role (required, text); category, city, employment_type (optional text);
    experience_years (optional number 0-50); skills (optional list of names or 'A|B' string).
    Other keys are ignored.

    Returns {"estimate", "currency", "period", "model", "typical_error", "note", "warnings"}.
    Raises InvalidSalaryInput, SalaryModelUnavailable or SalaryPredictionError.
    """
    model = load_model()
    row, warnings_ = _build_row(job, _known_values(model))
    frame = pd.DataFrame([row], columns=_feature_names())
    try:
        raw = float(model.predict(frame)[0])
    except Exception as exc:
        logger.exception("Salary prediction failed")
        raise SalaryPredictionError(f"Salary prediction failed: {exc}") from exc
    if not math.isfinite(raw) or raw <= 0:
        raise SalaryPredictionError(f"Model returned an invalid salary: {raw!r}")
    return {
        "estimate": round(raw, -4),  # nearest 10,000 PKR, same rounding as project2 predict.py
        "currency": CURRENCY,
        "period": PERIOD,
        "model": MODEL_NAME,
        "typical_error": TEST_MAE_PKR_PER_YEAR,  # PKR per year, mean absolute error on held-out data
        "note": NOTE,
        "warnings": warnings_,
    }


def get_input_spec() -> dict:
    """Describe the accepted input (for API docs and frontend dropdowns). Needs the model loaded."""
    known = _known_values(load_model())
    return {
        "required": ["role"],
        "optional": [*TEXT_FIELDS, "experience_years", "skills"],
        "values": {k: sorted(known.get(k, ())) for k in (*TEXT_FIELDS, "skills")},
        "experience_years": {"min": 0, "max": MAX_EXPERIENCE_YEARS, "trained_up_to": TRAIN_EXPERIENCE_MAX},
        "output": {"currency": CURRENCY, "period": PERIOD},
    }


def model_status() -> dict:
    """Cheap health information: does the model file exist, and can it be loaded."""
    path = _model_path()
    status = {"model": MODEL_NAME, "path": str(path), "file_exists": path.is_file(), "loadable": False}
    try:
        load_model()
        status["loadable"] = True
    except SalaryServiceError as exc:
        status["error"] = str(exc)
    return status
