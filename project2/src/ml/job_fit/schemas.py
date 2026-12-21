"""Candidate, job and result structures for the job-fit module (Person 4).

Required vs optional fields
---------------------------
CandidateProfile : `skills` is REQUIRED (it may be an empty list, which is reported as an
                   incomplete profile). `experience_years`, `target_roles`, `name` are OPTIONAL.
JobRequirements  : `job_id` is REQUIRED. `required_skills`, `preferred_skills`,
                   `min_experience_years`, `title` are OPTIONAL (a job may state none of them).

Pydantic is used (like Project 1 validation) so bad input fails early with a clear error.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

DISCLAIMER = (
    "Interpretable fit indicator computed from the skills and experience written in the job "
    "posting. It is NOT a hiring decision and NOT a probability of being hired."
)


def _clean_skill_list(values: list[str]) -> list[str]:
    """Strip whitespace and drop empty entries; keep the order."""
    cleaned = []
    for v in values:
        if not isinstance(v, str):
            raise ValueError("every skill must be a string")
        v = " ".join(v.split())
        if v:
            cleaned.append(v)
    return cleaned


class CandidateProfile(BaseModel):
    """Structured candidate input. Only skills and experience influence the score."""

    skills: list[str]
    experience_years: Optional[float] = Field(default=None, ge=0, le=60)
    target_roles: list[str] = Field(default_factory=list)  # informational only, never scored
    name: Optional[str] = None

    @field_validator("skills", "target_roles")
    @classmethod
    def _clean(cls, v):
        return _clean_skill_list(v)


class JobRequirements(BaseModel):
    """What a posting asks for. Project 1 does not separate required from preferred skills."""

    job_id: str
    title: Optional[str] = None
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    min_experience_years: Optional[float] = Field(default=None, ge=0)

    @field_validator("required_skills", "preferred_skills")
    @classmethod
    def _clean(cls, v):
        return _clean_skill_list(v)


class GapItem(BaseModel):
    """One missing skill with its priority (1 = learn first) and a traceable reason."""

    skill: str
    tier: Literal["required", "preferred"]
    priority: int
    reason: str
    demand_in_dataset: Optional[int] = None  # postings in the dataset that mention the skill


class ScoreComponent(BaseModel):
    """One part of the score, so the number can be audited."""

    name: Literal["required_skills", "preferred_skills", "experience"]
    value: float  # 0..1
    weight_used: float  # weight after re-normalising over the available components
    detail: str


class FitResult(BaseModel):
    job_id: str
    job_title: Optional[str] = None
    score: Optional[float] = None  # 0..100, None = not enough information to score
    score_label: str = "insufficient data"
    required_coverage: Optional[float] = None
    preferred_coverage: Optional[float] = None
    experience_fit: Optional[float] = None
    experience_status: Literal["meets", "below", "unknown"] = "unknown"
    matched_skills: list[str] = Field(default_factory=list)
    missing_required: list[str] = Field(default_factory=list)
    missing_preferred: list[str] = Field(default_factory=list)
    gap_priorities: list[GapItem] = Field(default_factory=list)
    unknown_candidate_skills: list[str] = Field(default_factory=list)
    components: list[ScoreComponent] = Field(default_factory=list)
    confidence: Literal["insufficient", "low", "medium", "high"] = "insufficient"
    notes: list[str] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER
