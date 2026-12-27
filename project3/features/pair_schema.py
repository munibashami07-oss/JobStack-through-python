"""Candidate–job pair schema for Project 3 (Person 1).

One record = one candidate compared against one job.

Label availability
------------------
No real candidate profiles and no verified hiring outcomes exist in this
repository. The `label` and `label_source` fields are therefore:
  - `None` / absent for the real job-side records (no candidate side yet).
  - Populated only in the clearly-marked SYNTHETIC demonstration set
    (see project3/data/demo/).

This is documented in reports/project3/label_strategy.md.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, field_validator, model_validator


class CandidatePairRecord(BaseModel):
    """One candidate–job pair with features and optional label.

    Fields
    ------
    pair_id : str
        Unique identifier for this pair, e.g. "cand_001__job_042".
    job_id : str
        The source job identifier. Set this to the value from the ``posting_id``
        column of ``jobs_featurised.csv`` (i.e. the same value as ``COL_JOB_ID``
        in ``project3/features/config.py``).  For synthetic demo records this is
        set to ``"demo_job_<pair_id>"``.
    candidate_id : str
        Identifier for the candidate. "SYNTHETIC_*" prefix marks demo records.
    job_title : str
        Standardised job title from the source dataset.
    job_skills : list[str]
        Canonical skill names required by the job.
    job_exp_years : Optional[float]
        Minimum experience required in years; None if unknown.
    job_work_mode : str
        One of "remote" | "onsite" | "hybrid" | "unknown".
    job_category : Optional[str]
        Job category / industry label from the source dataset.
    candidate_skills : list[str]
        Canonical skill names the candidate has.
    candidate_exp_years : Optional[float]
        Candidate's total experience in years; None if unknown.
    overlap_required : float
        MODEL-FACING fraction of vocabulary-encodable required skills the
        candidate holds [0.0, 1.0].  Agrees exactly with job_vec/cand_vec
        (matched_encodable / required_encodable).  Rare required skills are
        excluded from this ratio and remain visible in missing_skills and in
        the *_full counters below.
    n_missing_required : int
        MODEL-FACING count of encodable required skills the candidate is missing.
    n_matched : int
        MODEL-FACING matched count (vocabulary-encoded matches only).
    matched_skills : list[str]
        FULL canonical matched names (may include rare matches).
    missing_skills : list[str]
        FULL canonical required skills not held by the candidate, including
        rare/unmapped ones such as Pandas, Django or Docker.
    overlap_required_full : Optional[float]
        FULL overlap ratio including rare required skills (explainability only).
    n_matched_full / n_missing_full / n_required_vocab / n_required_full
        Explicit dual counters for the two rules above.
    exp_compat : Optional[float]
        candidate_exp_years − job_exp_years (can be negative).
        None when either side is unknown.
    label : Optional[int]
        0 = not a match, 1 = match.  None when no label is available.
    label_source : str
        "none"            — no label available (default for real data)
        "synthetic_demo"  — explicitly synthetic for demonstration
        (future) "proxy_<method>" — proxy constructed from real signals
    split : str
        "train" | "val" | "test" | "unassigned"
    is_synthetic : bool
        True when the candidate profile is synthetic/constructed, not real.
        Always True until real candidate data is available.
    """

    pair_id:              str
    job_id:               str
    candidate_id:         str
    job_title:            str
    job_skills:           list[str]
    job_exp_years:        Optional[float] = None
    job_work_mode:        str = "unknown"
    job_category:         Optional[str] = None
    candidate_skills:     list[str] = []
    candidate_exp_years:  Optional[float] = None
    overlap_required:     float = 0.0
    n_missing_required:  int = 0
    n_matched:           int = 0
    matched_skills:      list[str] = []
    missing_skills:       list[str] = []
    # Explicit dual bookkeeping (model-facing vs full) so stored demo data is
    # self-documenting.  The three fields above are MODEL-FACING (vocabulary-
    # restricted, consistent with job_vec/cand_vec); matched/missing lists are
    # FULL canonical lists including rare required skills.
    overlap_required_full: Optional[float] = None
    n_matched_full:        Optional[int] = None
    n_missing_full:       Optional[int] = None
    n_required_vocab:     Optional[int] = None
    n_required_full:      Optional[int] = None
    exp_compat:           Optional[float] = None
    label:                Optional[int] = None
    label_source:         str = "none"
    split:                str = "unassigned"
    is_synthetic:         bool = True

    # ------------------------------------------------------------------
    @field_validator("overlap_required")
    @classmethod
    def overlap_in_range(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"overlap_required must be in [0, 1]; got {v}")
        return round(v, 6)

    @field_validator("label")
    @classmethod
    def label_binary(cls, v):
        if v is not None and v not in (0, 1):
            raise ValueError(f"label must be 0, 1, or None; got {v}")
        return v

    @field_validator("split")
    @classmethod
    def valid_split(cls, v: str) -> str:
        allowed = {"train", "val", "test", "unassigned"}
        if v not in allowed:
            raise ValueError(f"split must be one of {allowed}; got {v!r}")
        return v

    @field_validator("label_source")
    @classmethod
    def valid_label_source(cls, v: str) -> str:
        # Allow "none", "synthetic_demo", or anything starting with "proxy_"
        if v == "none" or v == "synthetic_demo" or v.startswith("proxy_"):
            return v
        raise ValueError(
            f"label_source must be 'none', 'synthetic_demo', or start with 'proxy_'; got {v!r}"
        )

    @model_validator(mode="after")
    def synthetic_flag_consistency(self) -> "CandidatePairRecord":
        """Synthetic label_source must have is_synthetic=True."""
        if self.label_source == "synthetic_demo" and not self.is_synthetic:
            raise ValueError(
                "label_source='synthetic_demo' requires is_synthetic=True"
            )
        return self

    @model_validator(mode="after")
    def label_consistency(self) -> "CandidatePairRecord":
        """Labels require a non-'none' label_source."""
        if self.label is not None and self.label_source == "none":
            raise ValueError(
                "A label value is set but label_source is 'none'. "
                "Set label_source to 'synthetic_demo' or a 'proxy_*' value."
            )
        return self
