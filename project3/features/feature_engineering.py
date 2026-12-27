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

    Consistency rule (single, documented):

    * MODEL-FACING numbers come from ``vocab.skill_overlap_model`` — they are
      restricted to the frozen vocabulary and therefore agree exactly with the
      ``job_vec``/``cand_vec`` multi-hots (``n_required == sum(job_vec)``,
      ``n_candidate == sum(cand_vec)``).  These feed the numeric features
      ``f_overlap_required`` and ``f_n_missing_required``.
    * FULL canonical lists come from ``vocab.skill_overlap`` — they include
      rare/unmapped required skills (e.g. Pandas, Django, Docker) so that
      explainability surfaces them instead of silently dropping them.

    Returns
    -------
    dict with keys:
        overlap_required  float  MODEL-FACING fraction of encodable required skills matched
        n_missing_required int    MODEL-FACING count of encodable required skills not held
        n_matched          int    MODEL-FACING matched count (== vocabulary-encoded matches)
        matched_skills     list   FULL canonical matched names (may include rare matches)
        missing_skills     list   FULL canonical missing names (includes rare required skills)
        job_vec            list[int]  multi-hot of job skills (vocab-indexed)
        cand_vec           list[int]  multi-hot of candidate skills (vocab-indexed)
        overlap_required_full float FULL overlap ratio incl. rare required skills
        n_matched_full      int
        n_missing_full      int
        required_outside_vocab list  canonical required skills the vocabulary cannot encode
    """
    overlap_model = vocab.skill_overlap_model(job_skills, candidate_skills)
    overlap_full  = vocab.skill_overlap(job_skills, candidate_skills)
    job_vec, _   = vocab.encode(job_skills)
    cand_vec, _  = vocab.encode(candidate_skills)
    return {
        "overlap_required":       overlap_model["overlap_ratio"],
        "n_missing_required":     len(overlap_model["missing"]),
        "n_matched":              overlap_model["n_matched"],
        "n_required":             overlap_model["n_required"],
        "n_candidate":            overlap_model["n_candidate"],
        "matched_skills":         overlap_full["matched"],
        "missing_skills":         overlap_full["missing"],
        "job_vec":                job_vec,
        "cand_vec":               cand_vec,
        "overlap_required_full":  overlap_full["overlap_ratio"],
        "n_matched_full":         overlap_full["n_matched"],
        "n_missing_full":         len(overlap_full["missing"]),
        "required_outside_vocab": overlap_model["required_outside_vocab"],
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
