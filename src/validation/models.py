from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class JobPosting(BaseModel):
    # Required identifiers
    posting_id: str = Field(min_length=1)
    source: Literal["remotive", "arbeitnow", "kaggle_pk"]
    source_url: Optional[str] = None

    # Required text fields — min_length=1 rejects empty strings at the Field level
    # before the whitespace validator runs (belt-and-braces).
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)

    # Optional descriptive fields
    company_name: Optional[str] = None
    category: Optional[str] = None
    tags: list[str] = []
    city: Optional[str] = None
    country: Optional[str] = None
    candidate_location: Optional[str] = None
    work_mode: Literal["remote", "onsite", "hybrid", "unknown"] = "unknown"
    employment_type: Optional[str] = None
    experience: Optional[str] = None

    # Salary — ge=0 means "greater than or equal to 0"; missing stays None
    salary_min: Optional[float] = Field(default=None, ge=0)
    salary_max: Optional[float] = Field(default=None, ge=0)
    currency: Optional[str] = None
    salary_text: Optional[str] = None

    posted_at: Optional[datetime] = None
    language: Optional[Literal["en", "de"]] = None

    # ------------------------------------------------------------------
    # Validators kept as-is because Field() alone can't express them:
    # 1. not_blank — strips and checks for whitespace-only strings
    # 2. not_in_future — posted_at must be in the past
    # 3. salary_order — salary_min <= salary_max (cross-field rule)
    # ------------------------------------------------------------------

    @field_validator("title", "description")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must not be empty")
        return v

    @field_validator("posted_at")
    @classmethod
    def not_in_future(cls, v):
        if v is None:
            return v
        now = datetime.now(v.tzinfo) if v.tzinfo else datetime.now()
        if v > now:
            raise ValueError("posted_at is in the future")
        return v

    @model_validator(mode="after")
    def salary_order(self):
        if self.salary_min is not None and self.salary_max is not None:
            if self.salary_min > self.salary_max:
                raise ValueError("salary_min is greater than salary_max")
        return self
