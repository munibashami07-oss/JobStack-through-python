"""This file is a helper/utility module for Exploratory Data Analysis (EDA) inthe project.
Its job is to provide reusable functions for:
1. Defining file paths.
2. Loading the transformed jobs dataset.
3. Converting skills from strings into Python lists.
4. Filtering Pakistani tech jobs.
5. Saving visualizations."""
from __future__ import annotations

import ast #safely converts Python-like text into Python objects.
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "transformed" / "jobs_final.csv"   # DATA_PATH points to  transformed CSV file.
FIG_DIR = ROOT / "reports" / "findings" / "figures" #points to the folder where EDA graphs will be saved.

# Kaggle covers all industries, so Pakistan skill analysis should use tech categories only.
TECH_CATEGORIES = ["IT", "Computer Software", "Web & E-commerce", "Engineering", "Telecom" ]


def parse_list(x) -> list:
    """extracted_skills is stored as text like "['Python', 'SQL']" in the CSV."""
    if isinstance(x, list):
        return x
    if x is None or (isinstance(x, float) and pd.isna(x)) or x == "":
        return []
    try:
        value = ast.literal_eval(x) #eval() can execute arbitrary Python expressions, whereas ast.literal_eval() only evaluates Python literals.
    except (ValueError, SyntaxError):
        return []
    return value if isinstance(value, list) else []


def load_jobs(path: Path | str | None = None) -> pd.DataFrame:
    """Load the transformed jobs file and add parsed helper columns.

    Adds: skills (list), n_skills (int). posted_at is parsed to UTC datetimes
    (mixed formats across sources are handled).
    """
    path = Path(path) if path else DATA_PATH
    df = pd.read_csv(path)
    df["skills"] = df["extracted_skills"].apply(parse_list)
    df["n_skills"] = df["skills"].str.len()
    df["posted_at"] = pd.to_datetime(df["posted_at"], errors="coerce", utc=True, format="mixed")
    return df


def tech_pakistan(df: pd.DataFrame) -> pd.DataFrame:
    """Kaggle (Pakistan) postings in tech categories."""
    return df[(df["source"] == "kaggle_pk") & (df["category"].isin(TECH_CATEGORIES))]


def save_fig(name: str, fig_dir: Path | None = None) -> Path:
    import matplotlib.pyplot as plt

    out_dir = Path(fig_dir) if fig_dir else FIG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    out = out_dir / f"{name}.png"
    plt.savefig(out, bbox_inches="tight")
    return out
    #This is a helper file. Instead of writing the same path definitions, parsing logic, filtering logic, and figure-saving code in every EDA notebook or script ,  we define them once and reuse them.
