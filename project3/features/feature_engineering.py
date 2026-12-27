"""Feature engineering for candidate–job pairs (Person 1, Project 3).

Design rules
------------
- All computations are pure functions of their inputs; no random state.
- Learned components (vocabulary, imputers) are passed in as arguments so the
  caller can ensure they were fitted on training data only.
- Functions return plain Python / NumPy / pandas types so they can feed any
  downstream model (PyTorch, sklearn, etc.).
- Unknown or missing values are represented as NaN, never as invented values.
"""
from __future__ import annotations

import ast
from typing import Optional

import numpy as np
import pandas as pd

from project3.features.config import EXPERIENCE_BANDS, COL_EXP_COMPAT
from project3.features.skill_vocab import SkillVocabulary, normalise_skill_list

# Re-export so callers can import from one place.
from project2.src.ml.data_preparation.features import parse_experience_years


# ---------------------------------------------------------------------------
# Experience compatibility
# ---------------------------------------------------------------------------

def exp_compat(
    candidate_years: Optional[float],
    job_min_years: Optional[float],
) -> Optional[float]:
    """Candidate experience minus job minimum requirement (years).

    Returns None when either value is unknown.  Negative = under-qualified;
    positive = over-qualified; 0 = exact match.

    The value is clamped to [-10, +10] to bound the feature range.
    """
    if candidate_years is None or np.isnan(candidate_years):
        return None
    if job_min_years is None or np.isnan(job_min_years):
        return None
    raw = float(candidate_years) - float(job_min_years)
    return float(np.clip(raw, -10.0, 10.0))


def experience_band(years: Optional[float]) -> str:
    """Map a years-of-experience value to a named band.

    Returns "unknown" when years is None or NaN.
    """
    if years is None or (isinstance(years, float) and np.isnan(years)):
        return "unknown"
    for band, (lo, hi) in EXPERIENCE_BANDS.items():
        if lo <= years <= hi:
            return band
    return "senior"   # > 6 years falls into senior


# ---------------------------------------------------------------------------
# Skill-overlap features
# ---------------------------------------------------------------------------

def skill_overlap_features(
    job_skills: list[str],
    candidate_skills: list[str],
    vocab: SkillVocabulary,
) -> dict:
    """Compute skill-overlap features using a fitted SkillVocabulary.

    Returns
    -------
    dict with keys:
        overlap_required  float  fraction of required skills candidate has
        n_missing_required int   required skills the candidate is missing
        n_matched          int   matched required skills
        matched_skills     list  canonical matched names
        missing_skills     list  canonical missing names
        job_vec            list[int]  multi-hot of job skills (vocab-indexed)
        cand_vec           list[int]  multi-hot of candidate skills
    """
    overlap = vocab.skill_overlap(job_skills, candidate_skills)
    job_vec, job_unmapped = vocab.encode(job_skills)
    cand_vec, candidate_unmapped = vocab.encode(candidate_skills)
    return {
        "overlap_required":  overlap["overlap_ratio"],
        "n_missing_required": len(overlap["missing"]),
        "n_matched":          overlap["n_matched"],
        "matched_skills":     overlap["matched"],
        "missing_skills":     overlap["missing"],
        "job_vec":            job_vec,
        "cand_vec":           cand_vec,
        "n_job_skills":       overlap["n_required"],
        "n_candidate_skills": overlap["n_candidate"],
        "job_excluded_skills": overlap["job_excluded"],
        "candidate_excluded_skills": overlap["candidate_excluded"],
        "job_unmapped_skills": overlap["job_unmapped"],
        "candidate_unmapped_skills": overlap["candidate_unmapped"],
    }


# ---------------------------------------------------------------------------
# Pair feature vector assembly
# ---------------------------------------------------------------------------

def build_numeric_feature_vector(
    overlap_required: float,
    n_missing_required: int,
    n_job_skills: int,
    n_candidate_skills: int,
    exp_compat_val: Optional[float],
    candidate_exp_years: Optional[float],
    job_exp_years: Optional[float],
) -> dict[str, float]:
    """Assemble the fixed-size numeric feature dict for one pair.

    NaN is used for unknown values.  The downstream model is responsible for
    imputation.

    Feature names are stable and documented in
    reports/project3/feature_specification.md.
    """
    return {
        "f_overlap_required":    float(overlap_required),
        "f_n_missing_required":  float(n_missing_required),
        "f_n_job_skills":        float(n_job_skills),
        "f_n_candidate_skills":  float(n_candidate_skills),
        "f_exp_compat":          float(exp_compat_val) if exp_compat_val is not None else float("nan"),
        "f_candidate_exp_years": float(candidate_exp_years) if candidate_exp_years is not None else float("nan"),
        "f_job_exp_years":       float(job_exp_years) if job_exp_years is not None else float("nan"),
    }


# ---------------------------------------------------------------------------
# Job record parsing helpers
# ---------------------------------------------------------------------------

def parse_job_skills_column(value) -> list[str]:
    """Parse the extracted_skills column from jobs_final.csv.

    The column is stored as a Python-list string in the CSV, e.g.
    "['Python', 'SQL', 'React']".
    Returns a list of raw skill strings (not yet normalised).
    """
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    s = str(value).strip()
    if not s or s in ("nan", "None", "[]"):
        return []
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, (list, tuple)):
            return [str(v) for v in parsed]
    except (ValueError, SyntaxError):
        pass
    # Fallback: treat as pipe-separated (project2 format)
    if "|" in s:
        return [t.strip() for t in s.split("|") if t.strip()]
    return [s]


def parse_pipe_skills_column(value) -> list[str]:
    """Parse a pipe-separated skills column (project2 format: 'Python|SQL')."""
    if isinstance(value, list):
        return [str(v) for v in value]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    s = str(value).strip()
    if not s or s in ("nan", "None"):
        return []
    return [t.strip() for t in s.split("|") if t.strip()]


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def featurise_job_dataframe(
    df: pd.DataFrame,
    vocab: SkillVocabulary,
    skills_col: str = "extracted_skills",
    exp_col: str = "experience",
) -> pd.DataFrame:
    """Add feature columns to a job DataFrame (in-place copy).

    Parameters
    ----------
    df : pd.DataFrame     — job records from jobs_final.csv
    vocab : SkillVocabulary — fitted vocabulary (training jobs only)
    skills_col : str      — column containing raw/list skills
    exp_col : str         — column containing raw experience strings

    Returns
    -------
    DataFrame with additional columns:
        job_skills_norm   list of canonical skill names
        job_skills_unmapped list of unresolved raw skills
        job_exp_years     float or NaN
        job_exp_band      str
        job_vec           list[int] multi-hot
    """
    out = df.copy()

    raw_skills = out[skills_col].map(parse_job_skills_column)
    resolved   = raw_skills.map(lambda s: normalise_skill_list(s)[0])
    unmapped   = raw_skills.map(lambda s: normalise_skill_list(s)[1])

    out["job_skills_norm"]    = resolved
    out["job_skills_unmapped"] = unmapped
    out["job_exp_years"]      = out[exp_col].map(parse_experience_years)
    out["job_exp_band"]       = out["job_exp_years"].map(experience_band)
    out["job_vec"]            = resolved.map(lambda s: vocab.encode(s)[0])

    return out
