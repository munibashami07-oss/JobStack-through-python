"""Configurable paths and constants for Project 3 (Person 1).

All source data paths point back to existing Project 1 / Project 2 outputs.
No raw data is duplicated inside project3/.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Repository root — resolved from this file's location regardless of CWD
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Source data (read-only references to existing outputs)
# ---------------------------------------------------------------------------
JOBS_FINAL_CSV       = REPO_ROOT / "data" / "transformed" / "jobs_final.csv"
P2_SALARY_CSV        = REPO_ROOT / "project2" / "data" / "prepared" / "salary_training_data.csv"

# ---------------------------------------------------------------------------
# Project 3 output directories (created on demand by build_dataset.py)
# ---------------------------------------------------------------------------
P3_DATA_DIR          = REPO_ROOT / "project3" / "data"
P3_PROCESSED_DIR     = P3_DATA_DIR / "processed"
P3_SPLITS_DIR        = P3_DATA_DIR / "splits"
P3_DEMO_DIR          = P3_DATA_DIR / "demo"

P3_REPORTS_DIR       = REPO_ROOT / "reports" / "project3"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED          = 42

# Split fractions applied to job records (no genuine candidates, so this is
# the job-side split only; it determines which job descriptions each model
# split may "see").
TRAIN_FRAC           = 0.70
VAL_FRAC             = 0.15
TEST_FRAC            = 0.15   # must sum to 1.0

assert abs(TRAIN_FRAC + VAL_FRAC + TEST_FRAC - 1.0) < 1e-9, "Split fractions must sum to 1"

# ---------------------------------------------------------------------------
# Feature constants
# ---------------------------------------------------------------------------
# Experience band boundaries in years (inclusive lower bound of each band)
EXPERIENCE_BANDS = {
    "entry":   (0.0, 1.9),
    "junior":  (2.0, 3.9),
    "mid":     (4.0, 5.9),
    "senior":  (6.0, float("inf")),
}

# Minimum times a skill must appear in the job corpus to be in the vocabulary.
# Rare skills are reported, not silently dropped.
SKILL_MIN_COUNT = 3

# Column names used throughout the pipeline
COL_JOB_ID            = "posting_id"    # matches the actual column in jobs_featurised.csv
COL_CANDIDATE_ID      = "candidate_id"
COL_PAIR_ID           = "pair_id"
COL_JOB_SKILLS        = "job_skills"           # list of canonical skill strings
COL_CANDIDATE_SKILLS  = "candidate_skills"
COL_JOB_EXP_YEARS     = "job_exp_years"        # parsed float or NaN
COL_CAND_EXP_YEARS    = "candidate_exp_years"
COL_OVERLAP_REQUIRED  = "overlap_required"     # fraction 0–1
COL_MISSING_REQUIRED  = "n_missing_required"   # integer count
COL_EXP_COMPAT        = "exp_compat"           # float: candidate − job (clamped)
COL_LABEL             = "label"                # int 0/1 or float score
COL_LABEL_SOURCE      = "label_source"         # "synthetic_demo" | "proxy_..." | future real
COL_SPLIT             = "split"                # "train" | "val" | "test"
