"""Pydantic request/response schemas for Project 3 match results (Person 4).

Style and strictness follow backend/app/schemas/salary.py:

* strict number type (int/float, never "3" and never true/false),
* extra fields forbidden so frontend typos surface as 422 later,
* json_schema_extra examples for /docs,
* an explicit ErrorResponse shape.

The response carries the full agreed structure: identifiers, a bounded
compatibility score with declared semantics, matched/missing skills,
contributing features with explanations, experience detail, warnings, an
honest model-availability block, provenance, limitations and the synthetic
flag. Compatibility score is a feature-based proxy — never a hiring
probability — and `score_semantics` says so on every response.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, ValidationError

from .errors import InvalidMatchInput

MAX_TEXT_LENGTH = 200
MAX_SKILLS = 50
MAX_EXPERIENCE_YEARS = 50

# A JSON number (int or float) but not a string such as "3" and not true/false.
Number = StrictInt | StrictFloat

Direction = Literal["positive", "negative", "neutral", "context"]

SCORE_SEMANTICS = (
    "Feature-based compatibility proxy derived from required-skill overlap and "
    "experience fit. It is NOT a probability of hiring or of any employment "
    "outcome, and it is not produced by the trained neural model while that "
    "model is unavailable."
)

LIMITATIONS = [
    "No real candidate profiles or verified match labels exist; every score shown through this interface is a demonstration value.",
    "The job side covers 300 postings, of which 62% list no extracted skills; that bounds what any explanation can state.",
    "Only the frozen 15-skill vocabulary is encoded; rare skills (Docker, Linux, Pandas, Django, Problem Solving) are reported as warnings instead of being scored.",
    "compatibility_score is not a hiring probability and must not be presented as one.",
]


class MatchPredictRequest(BaseModel):
    """One candidate-job pair to score. Only the two identifiers are required."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "candidate_id": "SYNTHETIC_strong_01",
                "job_id": "demo_job_strong_01",
                "candidate_skills": ["Python", "SQL", "Git", "JavaScript", "React"],
                "candidate_experience_years": 4,
                "role": "Python Data Engineer",
            }
        },
    )

    candidate_id: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH,
                              description="Candidate identifier. Demo ids carry the SYNTHETIC_ prefix.")
    job_id: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH,
                        description="Job identifier: a demo_job_* id or a real posting_id from jobs_featurised.csv.")
    candidate_skills: list[str] | None = Field(
        None, max_length=MAX_SKILLS,
        description="Candidate skill names; encoded with the frozen project3 vocabulary only.")
    candidate_experience_years: Number | None = Field(
        None, ge=0, le=MAX_EXPERIENCE_YEARS,
        description="Candidate total experience in years (0-50). Omit when unknown; unknown stays unknown.")
    role: str | None = Field(None, max_length=MAX_TEXT_LENGTH,
                             description="Optional display-only job title echo. Not a model feature.")


class ContributingFeature(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature: str = Field(..., description="Feature key, e.g. f_overlap_required.")
    value: float | None = Field(..., description="Exact feature value used (None when unknown/NaN).")
    direction: Direction = Field(..., description="Effect of this feature on the interim compatibility score.")
    explanation: str = Field(..., description="Plain-language sentence that references this value; never a hiring claim.")


class ExperienceDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_years: float | None = Field(None, description="Candidate experience in years, or null when unknown.")
    job_minimum_years: float | None = Field(None, description="Job minimum experience in years, or null when unknown.")
    band: str | None = Field(None, description="Person 1 experience band of the candidate (entry/junior/mid/senior/unknown).")
    compat_years: float | None = Field(None, description="candidate_years minus job_minimum_years, clamped to ±10; null when either side is unknown.")


class ModelBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(None, description="Trained model name once available; null while pending.")
    available: bool = Field(..., description="True only when a trained artifact plus its contract loads.")
    artifact_status: str = Field(..., description="Human-readable artifact state, e.g. 'pending Person 2 model contract'.")


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_source: str = Field(..., description="Dataset file the job side was read from.")
    vocabulary: str = Field(..., description="Frozen skill vocabulary file used for encoding.")
    labels: str = Field(..., description="Label provenance, e.g. 'synthetic_demo_only'.")


class MatchPredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    job_id: str
    pair_id: str = Field(..., description="Demo pair_id when the pair matches a demo record, else candidate_id__job_id.")
    compatibility_score: float = Field(..., ge=0.0, le=1.0,
                                       description="Bounded [0,1] interim compatibility proxy; see score_semantics.")
    score_semantics: str = Field(default=SCORE_SEMANTICS)
    score_source: Literal["interim_feature_formula", "trained_model"] = Field(
        "interim_feature_formula",
        description="'interim_feature_formula' until the Person 2 artifact is available.")
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    job_excluded_skills: list[str] = Field(default_factory=list)
    candidate_excluded_skills: list[str] = Field(default_factory=list)
    job_unmapped_skills: list[str] = Field(default_factory=list)
    candidate_unmapped_skills: list[str] = Field(default_factory=list)
    contributing_features: list[ContributingFeature] = Field(default_factory=list)
    experience: ExperienceDetail
    warnings: list[str] = Field(default_factory=list)
    model: ModelBlock
    data_provenance: Provenance
    limitations: list[str] = Field(default_factory=lambda: list(LIMITATIONS))
    is_synthetic: bool = Field(..., description="True whenever the candidate is a synthetic demo profile.")


class MatchHealth(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "unavailable"]
    available: bool
    model: str
    file_exists: bool
    loadable: bool
    vocabulary_loadable: bool
    message: str


class MatchEvaluation(BaseModel):
    """Person 3 evaluation numbers. Every field stays explicitly pending."""

    model_config = ConfigDict(extra="forbid")

    metric: str = Field("pending", description="Primary metric name; pending until Person 3 reports it.")
    value: float | None = Field(None, description="Pending Person 3 results. Never fabricated.")
    rows: int | None = Field(None, description="Held-out rows; pending Person 3.")
    unit: str = Field("pending")
    status: Literal["pending"] = "pending"


class MatchModelInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    algorithm: str = Field("pending Person 2 contract")
    target: str = Field("candidate-job compatibility (proxy labels only)")
    feature_contract: dict[str, object] = Field(
        default_factory=lambda: {
            "numeric_features": [
                "f_overlap_required", "f_n_missing_required", "f_n_job_skills",
                "f_n_candidate_skills", "f_exp_compat", "f_candidate_exp_years", "f_job_exp_years",
            ],
            "vectors": {"job_vec": 15, "cand_vec": 15, "index": "project3/data/processed/skill_vocabulary.json"},
            "missing_value_convention": "NaN in feature dicts; None in API responses",
        })
    interim_score: dict[str, object]
    evaluation: MatchEvaluation = Field(default_factory=MatchEvaluation)
    training_data: str = Field("job side: project3/data/processed/jobs_featurised.csv (300 rows); "
                               "labels: project3/data/demo/demo_pairs_SYNTHETIC.json (9 synthetic pairs)")
    limitations: list[str] = Field(default_factory=lambda: list(LIMITATIONS))


class ErrorResponse(BaseModel):
    """Shape of later HTTP errors (422/503/500) for the match routes."""

    detail: str


def parse_request(data: object) -> MatchPredictRequest:
    """Validate raw request data, converting pydantic failures to InvalidMatchInput."""
    try:
        return MatchPredictRequest.model_validate(data)
    except ValidationError as exc:
        raise InvalidMatchInput(f"invalid match request: {exc.error_count()} problem(s): "
                                 f"{'; '.join(e['msg'] for e in exc.errors())}") from exc
