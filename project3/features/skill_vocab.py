"""Canonical skill vocabulary for Project 3 (Person 1).

Extends the Project 1 SKILL_DICTIONARY with an alias map so that variant
spellings used in candidate profiles resolve to the same canonical name.

Design rules
------------
- The canonical names are exactly the keys of Project 1's SKILL_DICTIONARY.
  We do not rename them so we stay consistent with existing extracted_skills
  columns in jobs_final.csv.
- Aliases are lower-case strings.  Matching is always lower-cased.
- Unknown skills are REPORTED (returned in an `unmapped` set), never silently
  dropped.  The caller decides what to do with them.
- The vocabulary object can be built from the job corpus (fit on training jobs
  only) or used in pass-through mode with a fixed list.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

# Project 1 canonical skill dictionary (read-only reference, never modified).
from src.transformation.extract_skills import SKILL_DICTIONARY


# ---------------------------------------------------------------------------
# Alias map — lower-case variant -> canonical name
# ---------------------------------------------------------------------------
# This covers common CV / job-posting shorthand not in the original dictionary.
SKILL_ALIASES: dict[str, str] = {
    # Python variants
    "python3":          "Python",
    "py":               "Python",
    # JavaScript variants
    "js":               "JavaScript",
    "javascript es6":   "JavaScript",
    "es6":              "JavaScript",
    "vanilla js":       "JavaScript",
    # TypeScript
    "ts":               "TypeScript",
    # C variants
    "c plus plus":      "C++",
    "cplusplus":        "C++",
    "c sharp":          "C#",
    "csharp":           "C#",
    # .NET family — Project 1's SKILL_DICTIONARY defines ".NET" as its own
    # canonical skill with aliases ".net", "dotnet", "asp.net".  All spellings
    # therefore resolve to ".NET" (NOT to "C#"), matching the Project 1
    # extraction dictionary.  ".net" additionally hits the canonical_lower
    # path first, which is consistent with these alias entries.
    ".net":             ".NET",
    "dotnet":           ".NET",
    "asp.net":          ".NET",
    # React
    "reactjs":          "React",
    "react.js":         "React",
    "react js":         "React",
    # Node
    "nodejs":           "Node.js",
    "node":             "Node.js",
    # Databases / SQL
    "mysql":            "SQL",
    "postgresql":       "SQL",
    "postgres":         "SQL",
    "sqlite":           "SQL",
    "mssql":            "SQL",
    "t-sql":            "SQL",
    "pl/sql":           "SQL",
    # Git
    "github":           "Git",
    "gitlab":           "Git",
    "version control":  "Git",
    # Docker / container
    "containers":       "Docker",
    "kubernetes":       "Docker",   # grouped under Docker for MVP; refine later
    "k8s":              "Docker",
    # AWS / cloud
    "amazon web services": "AWS",
    "aws cloud":        "AWS",
    "azure":            "AWS",      # grouped under cloud for MVP
    "gcp":              "AWS",
    "google cloud":     "AWS",
    # Excel / spreadsheets
    "ms excel":         "Excel",
    "microsoft excel":  "Excel",
    "spreadsheets":     "Excel",
    "google sheets":    "Excel",
    # Pandas / data
    "numpy":            "Pandas",   # grouped under data stack for MVP
    "data analysis":    "Pandas",
    # Communication soft skill
    "verbal communication":    "Communication",
    "written communication":   "Communication",
    "communicating":           "Communication",
    # Teamwork
    "team player":      "Teamwork",
    "collaboration":    "Teamwork",
    "collaborative":    "Teamwork",
    # Problem solving
    "analytical skills":    "Problem Solving",
    "critical thinking":    "Problem Solving",
    # FastAPI / Django
    "flask":            "Django",   # grouped under Python web for MVP
    "rest api":         "FastAPI",
    # Linux
    "unix":             "Linux",
    "bash":             "Linux",
    "shell scripting":  "Linux",
}

# Build the reverse lookup: canonical_lower -> canonical (from SKILL_DICTIONARY keys)
_CANONICAL_SET: frozenset[str] = frozenset(SKILL_DICTIONARY.keys())
_CANONICAL_LOWER: dict[str, str] = {k.lower(): k for k in _CANONICAL_SET}


def normalise_skill(raw: str) -> tuple[str | None, str]:
    """Return (canonical_name, resolution_path) for a raw skill string.

    Parameters
    ----------
    raw : str
        A single skill name as it appears in a CV or job posting.

    Returns
    -------
    canonical : str or None
        Canonical name if resolved; None if unmapped.
    path : str
        One of "exact", "alias", "canonical_lower", "unmapped".
    """
    if not raw or not isinstance(raw, str):
        return None, "unmapped"
    s = raw.strip()
    if not s:
        return None, "unmapped"

    # 1. Exact match against canonical set
    if s in _CANONICAL_SET:
        return s, "exact"

    lower = s.lower()

    # 2. Lower-case match against canonical names
    if lower in _CANONICAL_LOWER:
        return _CANONICAL_LOWER[lower], "canonical_lower"

    # 3. Alias table
    if lower in SKILL_ALIASES:
        return SKILL_ALIASES[lower], "alias"

    # 4. Partial alias: check if any alias key is a substring of the input
    for alias, canonical in SKILL_ALIASES.items():
        if alias in lower:
            return canonical, "alias"

    return None, "unmapped"


def normalise_skill_list(raw_skills: Iterable[str]) -> tuple[list[str], list[str]]:
    """Normalise a list of raw skill strings.

    Returns
    -------
    resolved : list[str]
        Unique canonical names, sorted.
    unmapped : list[str]
        Original strings that could not be mapped.
    """
    resolved_set: set[str] = set()
    unmapped: list[str] = []
    for raw in raw_skills:
        canonical, _ = normalise_skill(raw)
        if canonical is not None:
            resolved_set.add(canonical)
        else:
            unmapped.append(raw)
    return sorted(resolved_set), unmapped


class SkillVocabulary:
    """Skill vocabulary fitted from a corpus of job skill lists.

    Vocabulary is built by counting skill occurrences across all job records
    and keeping skills that appear at least ``min_count`` times.

    Usage
    -----
    >>> vocab = SkillVocabulary(min_count=3)
    >>> vocab.fit([["Python", "SQL"], ["Python", "React"]])
    >>> vocab.encode(["Python", "React", "Haskell"])
    # returns multi-hot array; "Haskell" appears in unmapped report
    """

    def __init__(self, min_count: int = 3):
        self.min_count = min_count
        self.vocabulary_: list[str] = []
        self._index: dict[str, int] = {}
        self._counts: Counter = Counter()
        self._rare_skills: list[str] = []
        self._is_fitted = False

    # ------------------------------------------------------------------
    def fit(self, skill_lists: Iterable[Iterable[str]]) -> "SkillVocabulary":
        """Fit from an iterable of skill lists (training jobs only)."""
        counts: Counter = Counter()
        for skills in skill_lists:
            normalised, _ = normalise_skill_list(skills)
            counts.update(normalised)
        self._counts = counts
        self._rare_skills = sorted(s for s, c in counts.items() if c < self.min_count)
        self.vocabulary_ = sorted(s for s, c in counts.items() if c >= self.min_count)
        self._index = {s: i for i, s in enumerate(self.vocabulary_)}
        self._is_fitted = True
        return self

    # ------------------------------------------------------------------
    def encode(self, skills: Iterable[str]) -> tuple[list[int], list[str]]:
        """Multi-hot encode a skill list against the fitted vocabulary.

        Returns
        -------
        vector : list[int]  — length = len(vocabulary_), 0/1 values
        unmapped : list[str] — skills that were not in the vocabulary
        """
        self._check_fitted()
        import numpy as np
        vec = [0] * len(self.vocabulary_)
        normalised, raw_unmapped = normalise_skill_list(skills)
        unmapped = list(raw_unmapped)
        for s in normalised:
            idx = self._index.get(s)
            if idx is not None:
                vec[idx] = 1
            else:
                unmapped.append(s)   # rare (below min_count) or unseen
        return vec, unmapped

    # ------------------------------------------------------------------
    def restrict_to_vocab(self, skills: Iterable[str]) -> tuple[list[str], list[str]]:
        """Split a normalised skill list into (in_vocabulary, outside_vocabulary).

        ``outside`` keeps canonical names that exist but are rare/unseen in the
        frozen vocabulary (e.g. Django, Docker, Pandas, .NET).  Original raw
        spellings are never lost: callers keep them via ``encode`` unmapped.
        """
        self._check_fitted()
        normalised, _ = normalise_skill_list(skills)
        in_vocab  = sorted(s for s in set(normalised) if s in self._index)
        out_vocab = sorted(s for s in set(normalised) if s not in self._index)
        return in_vocab, out_vocab

    # ------------------------------------------------------------------
    def skill_overlap_model(
        self, job_skills: Iterable[str], candidate_skills: Iterable[str]
    ) -> dict:
        """MODEL-FACING overlap, restricted to the frozen vocabulary.

        Consistent rule (documented in reports/project3/feature_specification.md):

        * ``n_required`` counts only required skills the vocabulary can encode
          (== sum(job_vec)), ``n_candidate`` only encodable candidate skills
          (== sum(cand_vec)), and ``matched`` only vocabulary-encoded matches.
        * ``overlap_ratio = matched / n_required`` (0.0 when nothing encodable).

        Rare/unmapped required skills are therefore NOT counted here — they stay
        visible through :meth:`skill_overlap` (full) and through ``encode``
        unmapped reporting, so explainability never silently drops them.
        """
        self._check_fitted()
        job_in_vocab, job_out = self.restrict_to_vocab(job_skills)
        cand_in_vocab, _ = self.restrict_to_vocab(candidate_skills)
        required_set = set(job_in_vocab)
        candidate_set = set(cand_in_vocab)
        matched = sorted(required_set & candidate_set)
        missing = sorted(required_set - candidate_set)
        n_req = len(required_set)
        return {
            "overlap_ratio": len(matched) / n_req if n_req > 0 else 0.0,
            "n_matched":     len(matched),
            "n_required":    n_req,
            "n_candidate":   len(candidate_set),
            "matched":       matched,
            "missing":       missing,
            "required_outside_vocab": job_out,
        }

    # ------------------------------------------------------------------
    def skill_overlap(
        self, job_skills: Iterable[str], candidate_skills: Iterable[str]
    ) -> dict:
        """Compute overlap metrics between job requirements and candidate skills.

        Returns
        -------
        dict with keys:
            overlap_ratio     float 0–1  (matched / required; 0 if required is empty)
            n_matched         int
            n_required        int
            n_candidate       int
            matched           sorted list of canonical matched skills
            missing           sorted list of canonical required skills not matched
        """
        job_norm, _   = normalise_skill_list(job_skills)
        cand_norm, _  = normalise_skill_list(candidate_skills)
        required_set  = set(job_norm)
        candidate_set = set(cand_norm)
        matched       = sorted(required_set & candidate_set)
        missing       = sorted(required_set - candidate_set)
        n_req         = len(required_set)
        return {
            "overlap_ratio": len(matched) / n_req if n_req > 0 else 0.0,
            "n_matched":     len(matched),
            "n_required":    n_req,
            "n_candidate":   len(candidate_set),
            "matched":       matched,
            "missing":       missing,
        }

    # ------------------------------------------------------------------
    @property
    def rare_skills(self) -> list[str]:
        return list(self._rare_skills)

    @property
    def size(self) -> int:
        return len(self.vocabulary_)

    def _check_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("SkillVocabulary has not been fitted yet. Call .fit() first.")
