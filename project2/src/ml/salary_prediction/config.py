"""Shared settings for the salary models (Person 2)."""
from pathlib import Path

from project2.src.ml.data_preparation.features import (
    CATEGORICAL_FEATURES, GROUP_COLUMN, ID_COLUMN, SKILLS_FEATURE, TARGET,
)

ROOT = Path(__file__).resolve().parents[3]  # .../project2
DATA_FILE = ROOT / "data" / "prepared" / "salary_training_data.csv"
SPLIT_FILE = ROOT / "data" / "splits" / "salary_split.csv"
MODEL_DIR = ROOT / "models" / "salary"

SEED = 42
CURRENCY, PERIOD = "PKR", "year"

# work_mode is 100% missing and country is constant for the Rozee data (handoff note),
# so neither is used. Everything else comes from Person 1's feature contract.
CAT_COLS = [c for c in CATEGORICAL_FEATURES if c not in ("work_mode", "country")]
NUM_COLS = ["experience_years", "n_skills"]
SKILLS_COL = SKILLS_FEATURE
FEATURES = CAT_COLS + NUM_COLS + [SKILLS_COL]

__all__ = ["GROUP_COLUMN", "ID_COLUMN", "TARGET"]
