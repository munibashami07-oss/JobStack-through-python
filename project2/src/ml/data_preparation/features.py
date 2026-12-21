"""Feature definitions and helpers (Person 1).

Only *target-free* transformations live here. Anything that learns from data
(vocabularies, imputation values) is a scikit-learn transformer meant to be
fitted INSIDE Person 2's Pipeline on training folds only.
"""

from __future__ import annotations

import ast
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CATEGORICAL_FEATURES = ["role", "category", "city", "country", "work_mode", "employment_type"]
NUMERIC_FEATURES = ["experience_years", "n_skills"]
SKILLS_FEATURE = "skills"  # pipe-separated canonical skills, e.g. "Python|SQL"
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES + [SKILLS_FEATURE]
TARGET = "salary_target"
GROUP_COLUMN = "group_id"
ID_COLUMN = "posting_id"

# Columns that must never reach a model (target leakage or proxies).
LEAKY_COLUMNS = [
    "salary_min", "salary_max", "currency", "salary_text", "salary_min_n",
    "salary_max_n", "salary_currency", "salary_period", "description",
    "cleaned_description",  # can contain the salary figure in prose
    "tags", "source_url",
]
PROXY_COLUMNS = ["source"]  # source determines which fields exist; metadata only


def parse_experience_years(value):
    """Lower bound of required experience in years, or NaN.

    '< 1 Year' -> 0 ; 'Job for Fresh Graduates/Students' -> 0 ;
    'N Years Job Exp.' -> N ; anything else (including missing) -> NaN.
    Missing is never guessed.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    s = str(value).strip().lower()
    if not s:
        return np.nan
    if s.startswith("<") or "fresh" in s or "student" in s or "intern" in s:
        return 0.0
    m = re.search(r"(\d+)\s*(?:\+|-\s*\d+)?\s*year", s)
    return float(m.group(1)) if m else np.nan


def parse_skill_list(value) -> list:
    """extracted_skills is stored as a Python-list string in the CSV."""
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    try:
        parsed = ast.literal_eval(str(value))
        return [str(v) for v in parsed] if isinstance(parsed, (list, tuple)) else []
    except (ValueError, SyntaxError):
        return []


class SkillsMultiHot(BaseEstimator, TransformerMixin):
    """Multi-hot encode a pipe-separated skills column.

    Learns its vocabulary in ``fit`` (so use it inside a Pipeline). Unknown
    skills at predict time are ignored. Accepts a DataFrame with one column
    or a Series.
    """

    def __init__(self, min_count: int = 1):
        self.min_count = min_count

    @staticmethod
    def _tokens(x):
        s = x.iloc[:, 0] if isinstance(x, pd.DataFrame) else pd.Series(x)
        return [[t for t in str(v).split("|") if t and t != "nan"] for v in s.fillna("")]

    def fit(self, X, y=None):
        counts: dict = {}
        for toks in self._tokens(X):
            for t in set(toks):
                counts[t] = counts.get(t, 0) + 1
        self.vocabulary_ = sorted(t for t, c in counts.items() if c >= self.min_count)
        self._index = {t: i for i, t in enumerate(self.vocabulary_)}
        return self

    def transform(self, X):
        rows = self._tokens(X)
        out = np.zeros((len(rows), len(self.vocabulary_)), dtype=np.int8)
        for r, toks in enumerate(rows):
            for t in toks:
                j = self._index.get(t)
                if j is not None:
                    out[r, j] = 1
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array([f"skill__{t}" for t in self.vocabulary_])
