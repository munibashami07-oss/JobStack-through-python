"""Salary prediction routes (Project 2). Mounted at /api/salary in main.py.

    GET  /api/salary/health       is the salary model available?
    GET  /api/salary/model-info   which model, what unit, how accurate, what input it accepts
    POST /api/salary/predict      predicted ANNUAL salary in PKR for one job (JSON body)

The prediction itself is done by `backend/app/services/salary_service.py` (Person 1). These routes
only validate the request, call `salary_service.predict_salary(dict)` and translate its errors:

    InvalidSalaryInput      -> 422  (message explains what is wrong)
    SalaryModelUnavailable  -> 503
    SalaryPredictionError   -> 500
    anything unexpected     -> 500  (details are logged, never sent to the client)
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from ...schemas.salary import (
    ErrorResponse,
    SalaryHealth,
    SalaryModelInfo,
    SalaryPredictRequest,
    SalaryPredictResponse,
)
from ...services import salary_service

logger = logging.getLogger(__name__)
router = APIRouter()

# Figures from project2/reports/evaluation/final_evaluation.md (update if the model is retrained).
# MAE and the model name come from the service itself so they cannot drift apart.
TEST_RMSE_PKR_PER_YEAR = 572_801
TEST_ROWS = 21
CV_MAE_PKR_PER_YEAR = 634_125
TRAINING_ROWS = 89

LIMITATIONS = [
    "Trained on 110 sales-type postings from Rozee.pk (Aug-Dec 2026). Do not use it for other occupations.",
    "The job title (`role`) has no effect on the estimate: every title appears fewer than 5 times in the "
    "training data, so all titles are pooled. Category, city, employment type, experience and skills are used.",
    "Typical error is about 361,000 PKR per year, on estimates of roughly 400,000 to 2,000,000.",
    "A missing employment_type is treated like the rare 'Internship' group and lowers the estimate by about 30%.",
    "Skills carry little signal (for example 'Sales' appears in every training row).",
    f"experience_years above {salary_service.TRAIN_EXPERIENCE_MAX} is outside the training range.",
]

_ERRORS = {
    422: {"model": ErrorResponse, "description": "Invalid input (`detail` is a string from the service, or a "
                                                 "list of field errors from request validation)"},
    500: {"model": ErrorResponse, "description": "The prediction failed"},
    503: {"model": ErrorResponse, "description": "The salary model is not available"},
}


@router.get("/health", response_model=SalaryHealth)
def salary_health():
    """Report whether the salary model can be used. Always answers 200; read the `available` flag."""
    try:
        status = salary_service.model_status()
    except Exception:  # never let a health check crash
        logger.exception("Salary model status check failed")
        status = {"model": salary_service.MODEL_NAME, "file_exists": False, "loadable": False}
    available = bool(status.get("file_exists") and status.get("loadable"))
    return SalaryHealth(
        status="ok" if available else "unavailable",
        available=available,
        model=str(status.get("model", salary_service.MODEL_NAME)),
        file_exists=bool(status.get("file_exists")),
        loadable=bool(status.get("loadable")),
        message="Salary model is ready" if available else "Salary model is not available",
    )


@router.get("/model-info", response_model=SalaryModelInfo, responses={503: _ERRORS[503], 500: _ERRORS[500]})
def salary_model_info():
    """Describe the selected model: name, target unit, evaluation figures and accepted input values."""
    try:
        spec = salary_service.get_input_spec()
    except salary_service.SalaryModelUnavailable:
        raise HTTPException(status_code=503, detail="Salary model is not available")
    except Exception:
        logger.exception("Could not read the salary model information")
        raise HTTPException(status_code=500, detail="Could not read the salary model information")
    return SalaryModelInfo(
        model=salary_service.MODEL_NAME,
        algorithm="Ridge regression (tuned, alpha=10) with a log-transformed target",
        target="Advertised annual salary",
        target_unit="PKR per year",
        evaluation={
            "metric": "MAE",
            "test_mae": salary_service.TEST_MAE_PKR_PER_YEAR,
            "test_rmse": TEST_RMSE_PKR_PER_YEAR,
            "test_rows": TEST_ROWS,
            "cv_mae": CV_MAE_PKR_PER_YEAR,
            "training_rows": TRAINING_ROWS,
            "unit": "PKR per year",
        },
        training_data="110 sales and business-development postings scraped from Rozee.pk "
                      f"({TRAINING_ROWS} training rows, {TEST_ROWS} held-out test rows)",
        input={
            "required": spec["required"],
            "optional": spec["optional"],
            "values": spec["values"],
            "experience_years": spec["experience_years"],
        },
        limitations=LIMITATIONS,
    )


@router.post("/predict", response_model=SalaryPredictResponse, responses=_ERRORS)
def predict_salary(request: SalaryPredictRequest):
    """Predict the advertised ANNUAL salary in PKR for one job."""
    try:
        result = salary_service.predict_salary(request.model_dump())
    except salary_service.InvalidSalaryInput as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except salary_service.SalaryModelUnavailable:
        raise HTTPException(status_code=503, detail="Salary model is not available")
    except salary_service.SalaryPredictionError:
        raise HTTPException(status_code=500, detail="Salary prediction failed")
    except Exception:  # a bug: log it, do not leak internals to the client
        logger.exception("Unexpected error in salary prediction")
        raise HTTPException(status_code=500, detail="Salary prediction failed")
    return result
