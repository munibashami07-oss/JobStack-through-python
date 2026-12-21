"""Tests for Field() constraints added in Task 2.

These are distinct from the existing test_rejection.py tests which test the
validator logic. These tests verify that Field(min_length=1) and Field(ge=0)
work at the pydantic schema level — before any @field_validator runs.
"""
import pytest
from pydantic import ValidationError

from src.validation.models import JobPosting

GOOD = dict(
    posting_id="1",
    source="remotive",
    title="Data Analyst",
    description="Work with data",
)


def test_posting_id_min_length_rejects_empty():
    with pytest.raises(ValidationError):
        JobPosting(**{**GOOD, "posting_id": ""})


def test_title_min_length_rejects_empty_string():
    with pytest.raises(ValidationError):
        JobPosting(**{**GOOD, "title": ""})


def test_description_min_length_rejects_empty_string():
    with pytest.raises(ValidationError):
        JobPosting(**{**GOOD, "description": ""})


def test_salary_min_ge_0_rejects_negative():
    with pytest.raises(ValidationError):
        JobPosting(**{**GOOD, "salary_min": -0.01})


def test_salary_max_ge_0_rejects_negative():
    with pytest.raises(ValidationError):
        JobPosting(**{**GOOD, "salary_max": -1})


def test_salary_zero_is_accepted():
    """salary=0 is a valid value (e.g. unpaid internship)."""
    j = JobPosting(**{**GOOD, "salary_min": 0.0, "salary_max": 0.0})
    assert j.salary_min == 0.0


def test_salary_missing_stays_none():
    j = JobPosting(**GOOD)
    assert j.salary_min is None
    assert j.salary_max is None


def test_validators_still_catch_whitespace_title():
    """The not_blank @field_validator must still run after Field(min_length=1)."""
    with pytest.raises(ValidationError):
        JobPosting(**{**GOOD, "title": "   "})


def test_all_field_constraints_reported_at_once():
    """All broken constraints must appear in one ValidationError."""
    errors = []
    try:
        JobPosting(
            posting_id="",
            source="remotive",
            title="",
            description="x",
            salary_min=-5,
        )
    except ValidationError as exc:
        errors = exc.errors()
    # At minimum: posting_id empty, title empty, salary_min < 0
    assert len(errors) >= 3
