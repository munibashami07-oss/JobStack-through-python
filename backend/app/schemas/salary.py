"""Pydantic models for the salary prediction routes.

    POST /api/salary/predict      SalaryPredictRequest  -> SalaryPredictResponse
    GET  /api/salary/health       -> SalaryHealth
    GET  /api/salary/model-info   -> SalaryModelInfo

The request fields are the contract with the frontend: they are exactly the keys that
`salary_service.predict_salary()` (Project 2, Person 1) accepts. Unknown keys are rejected with a
422 instead of being silently ignored, so a misspelled field (for example `experience` instead of
`experience_years`) is caught immediately.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt

MAX_TEXT_LENGTH = 200  # same limits as the salary service
MAX_SKILLS = 50
MAX_EXPERIENCE_YEARS = 50

# A JSON number (int or float) but not a string such as "3" and not true/false.
Number = StrictInt | StrictFloat


class SalaryPredictRequest(BaseModel):
    """Job description sent by the frontend. Only `role` is required."""

    model_config = ConfigDict(
        extra="forbid",  # unknown keys -> 422
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "role": "Sales Executive",
                "category": "Business Development",
                "city": "Lahore",
                "employment_type": "Full Time/Permanent",
                "experience_years": 2,
                "skills": ["Communication", "CRM"],
            }
        },
    )

    role: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH,
                      description="Job title. Required. The current model does not use it (see model-info).")
    category: str | None = Field(None, max_length=MAX_TEXT_LENGTH,
                                 description="Industry, e.g. 'Business Development'.")
    city: str | None = Field(None, max_length=MAX_TEXT_LENGTH, description="e.g. 'Lahore'.")
    employment_type: str | None = Field(
        None, max_length=MAX_TEXT_LENGTH,
        description="e.g. 'Full Time/Permanent', 'First Shift (Day)' or 'Internship'. Send it: a missing "
                    "value is treated like 'Internship' and lowers the estimate.")
    experience_years: Number | None = Field(
        None, ge=0, le=MAX_EXPERIENCE_YEARS,
        description="Years of experience (0-50). The model was trained on 0-8 years.")
    skills: list[str] | None = Field(None, max_length=MAX_SKILLS,
                                     description="Skill names, e.g. ['Communication', 'CRM'].")


class SalaryPredictResponse(BaseModel):
    estimate: float = Field(..., description="Predicted ANNUAL salary in PKR, rounded to the nearest 10,000.")
    currency: Literal["PKR"] = "PKR"
    period: Literal["year"] = "year"
    model: str = Field(..., description="Name of the model that produced the estimate.")
    typical_error: int = Field(..., description="Mean absolute error on held-out data, PKR per year.")
    note: str = Field(..., description="Plain-language scope statement to show next to the number.")
    warnings: list[str] = Field(default_factory=list,
                                description="Things the model did not recognise. Show them to the user.")


class SalaryHealth(BaseModel):
    status: Literal["ok", "unavailable"]
    available: bool = Field(..., description="True when the model file exists and loads.")
    model: str
    file_exists: bool
    loadable: bool
    message: str


class SalaryEvaluation(BaseModel):
    metric: str  # primary metric
    test_mae: int  # PKR per year
    test_rmse: int  # PKR per year
    test_rows: int
    cv_mae: int  # PKR per year, inner cross-validation on the training rows
    training_rows: int
    unit: str


class SalaryInputSpec(BaseModel):
    required: list[str]
    optional: list[str]
    values: dict[str, list[str]]  # accepted spellings for category, city, employment_type, skills
    experience_years: dict[str, int]


class SalaryModelInfo(BaseModel):
    model: str
    algorithm: str
    target: str
    target_unit: str
    currency: Literal["PKR"] = "PKR"
    period: Literal["year"] = "year"
    evaluation: SalaryEvaluation
    training_data: str
    input: SalaryInputSpec
    limitations: list[str]


class ErrorResponse(BaseModel):
    """Shape of errors returned by the salary routes (422 from the service, 503, 500).

    Note: automatic request validation errors (wrong type, missing field) are produced by FastAPI
    and have `detail` as a LIST of {loc, msg, type} objects instead of a string.
    """

    detail: str
