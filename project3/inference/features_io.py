"""Feature reconstruction and I/O for match inference (Person 4).

Reuses Person 1's published functions and frozen artefacts only:

* `project3.features.feature_engineering.build_numeric_feature_vector`
* `project3.features.feature_engineering.experience_band`
* `project3.features.skill_vocab.SkillVocabulary` (loaded via vocab_loader)
* `jobs_featurised.csv` for the job side, `demo_pairs_SYNTHETIC.json` for pairs.

No feature-generation logic is duplicated here; this module only wires those
pieces together for one candidate-job pair and reconstructs the nine demo
pairs so regressions against Person 1's committed numbers are provable.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from project3.features.feature_engineering import (
    build_numeric_feature_vector,
    experience_band,
)

from .vocab_loader import load_vocabulary

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "project3" / "data" / "processed"
JOBS_CSV = PROCESSED_DIR / "jobs_featurised.csv"

_jobs_cache: pd.DataFrame | None = None


def reset_jobs_cache() -> None:
    """Forget the cached job table (used by tests)."""
    global _jobs_cache
    _jobs_cache = None


def _parse_json_list(value) -> list:
    """Parse a JSON-encoded list column written by build_dataset.py."""
    if isinstance(value, list):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    try:
        parsed = json.loads(str(value))
        return parsed if isinstance(parsed, list) else []
    except (TypeError, json.JSONDecodeError):
        return []


def _maybe_float(value) -> float | None:
    """float or None; NaN/NaT/'nan' become None so API surfaces never carry NaN."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number):
        return None
    return number


def load_jobs_featurised(path: Path | str | None = None) -> pd.DataFrame:
    """Load (and cache) the 300-row featurised job table."""
    global _jobs_cache
    target = Path(path) if path is not None else JOBS_CSV
    if path is None and _jobs_cache is not None:
        return _jobs_cache
    df = pd.read_csv(target)
    if path is None:
        _jobs_cache = df
    return df


def get_job(job_id: str, path: Path | str | None = None) -> dict | None:
    """Look up one job by posting_id. Returns None when the id is unknown."""
    df = load_jobs_featurised(path)
    rows = df[df["posting_id"].astype(str) == str(job_id)]
    if rows.empty:
        return None
    row = rows.iloc[0]
    return {
        "job_id": str(row["posting_id"]),
        "job_skills": _parse_json_list(row.get("job_skills_norm")),
        "job_exp_years": _maybe_float(row.get("job_exp_years")),
        "job_vec": _parse_json_list(row.get("job_vec")),
        "job_title": row.get("standardized_title") if isinstance(row.get("standardized_title"), str) else None,
        "split": row.get("split") if isinstance(row.get("split"), str) else None,
    }


def build_pair_features(
    job_skills: list[str],
    candidate_skills: list[str],
    candidate_exp_years: float | None,
    job_exp_years: float | None,
    vocab,
) -> dict:
    """Assemble every Person-1 feature artefact for one pair.

    Returns a dict with:
      features           – the seven f_* numeric features (NaN for unknowns)
      job_vec/cand_vec   – frozen-vocabulary multi-hot lists
      matched/missing    – canonical required-skill lists (missing includes rare skills)
      overlap_ratio, n_matched, n_required, n_candidate
      exp_compat         – years delta or None when either side is unknown
      candidate_band     – Person 1 experience band of the candidate
      unmapped_candidate/unmapped_job – skills the frozen vocabulary cannot encode
    """
    overlap = vocab.skill_overlap(job_skills, candidate_skills)
    job_vec, unmapped_job = vocab.encode(job_skills)
    cand_vec, unmapped_candidate = vocab.encode(candidate_skills)

    exp_compat_value = None
    if candidate_exp_years is not None and job_exp_years is not None:
        from project3.features.feature_engineering import exp_compat
        exp_compat_value = exp_compat(float(candidate_exp_years), float(job_exp_years))

    features = build_numeric_feature_vector(
        overlap["overlap_ratio"],
        len(overlap["missing"]),
        overlap["n_required"],
        overlap["n_candidate"],
        exp_compat_value,
        float(candidate_exp_years) if candidate_exp_years is not None else None,
        float(job_exp_years) if job_exp_years is not None else None,
    )

    return {
        "features": features,
        "job_vec": job_vec,
        "cand_vec": cand_vec,
        "matched": overlap["matched"],
        "missing": overlap["missing"],
        "overlap_ratio": overlap["overlap_ratio"],
        "n_matched": overlap["n_matched"],
        "n_required": overlap["n_required"],
        "n_candidate": overlap["n_candidate"],
        "exp_compat": exp_compat_value,
        "candidate_band": experience_band(float(candidate_exp_years)) if candidate_exp_years is not None else "unknown",
        "unmapped_candidate": list(unmapped_candidate),
        "unmapped_job": list(unmapped_job),
    }


def reconstruct_demo_pair(record: dict, vocab=None) -> dict:
    """Rebuild one demo pair's feature artefacts from its stored fields.

    Uses only the fields Person 1 committed to
    project3/data/demo/demo_pairs_SYNTHETIC.json, so the reconstruction is an
    independent check of their consistency (vectors, lists, ratios, exp delta).
    """
    if vocab is None:
        vocab = load_vocabulary()
    job_exp = _maybe_float(record.get("job_exp_years"))
    cand_exp = _maybe_float(record.get("candidate_exp_years"))
    built = build_pair_features(
        list(record.get("job_skills") or []),
        list(record.get("candidate_skills") or []),
        cand_exp,
        job_exp,
        vocab,
    )
    return {
        "job_skills": list(record.get("job_skills") or []),
        "candidate_skills": list(record.get("candidate_skills") or []),
        "job_vec": built["job_vec"],
        "cand_vec": built["cand_vec"],
        "matched": built["matched"],
        "missing": built["missing"],
        "overlap_ratio": built["overlap_ratio"],
        "n_matched": built["n_matched"],
        "n_missing_required": len(built["missing"]),
        "exp_compat": built["exp_compat"],
        "candidate_band": built["candidate_band"],
        "unmapped": built["unmapped_candidate"] + built["unmapped_job"],
        # Vocabulary skill list at same indices as job_vec/cand_vec — used by compare_demo_pair
        "vocab_skills": list(vocab.vocabulary_),
    }


def compare_demo_pair(stored: dict, rebuilt: dict, tol: float = 1e-9) -> list[str]:
    """Return human-readable mismatch lines between stored and rebuilt values.

    Compares every stored numeric feature against the rebuilt value and checks
    vector element-wise equality. An empty list means full agreement.
    Mismatches are reported, never patched.

    Fields compared
    ---------------
    Scalar: overlap_required, n_matched, n_missing_required, exp_compat
    Lists:  matched_skills, missing_skills, job_skills, candidate_skills
    Vectors: job_vec and cand_vec (element-wise, derived — not stored in JSON)
    Length:  job_vec and cand_vec must have equal length (vocabulary size)
    """
    problems: list[str] = []
    pair_id = stored.get("pair_id", "unknown")

    def close(a, b) -> bool:
        if a is None or b is None:
            return a is None and b is None
        return abs(float(a) - float(b)) <= tol

    # Scalar numeric fields: map stored key -> rebuilt key
    scalar_map = {
        "overlap_required": "overlap_ratio",
        "n_matched":        "n_matched",
        "n_missing_required": "n_missing_required",
        "exp_compat":       "exp_compat",
    }
    for stored_key, rebuilt_key in scalar_map.items():
        if not close(stored.get(stored_key), rebuilt.get(rebuilt_key)):
            problems.append(
                f"{pair_id}: {stored_key} "
                f"stored={stored.get(stored_key)!r} rebuilt={rebuilt.get(rebuilt_key)!r}"
            )

    # List fields
    for name, stored_list, rebuilt_list in (
        ("matched_skills",   stored.get("matched_skills"),   rebuilt["matched"]),
        ("missing_skills",   stored.get("missing_skills"),   rebuilt["missing"]),
        ("job_skills",       stored.get("job_skills"),       rebuilt["job_skills"]),
        ("candidate_skills", stored.get("candidate_skills"), rebuilt["candidate_skills"]),
    ):
        if list(stored_list or []) != list(rebuilt_list or []):
            problems.append(
                f"{pair_id}: {name} "
                f"stored={stored_list!r} rebuilt={rebuilt_list!r}"
            )

    # Vector length equality (both are derived from the same frozen vocabulary)
    if len(rebuilt["job_vec"]) != len(rebuilt["cand_vec"]):
        problems.append(
            f"{pair_id}: vector length mismatch "
            f"job_vec={len(rebuilt['job_vec'])} cand_vec={len(rebuilt['cand_vec'])}"
        )

    # Element-wise vector check: job_vec and cand_vec are computed, not stored in
    # the JSON.  We validate internal consistency: for each vocabulary position i,
    #   job_vec[i]  == 1 iff vocab.vocabulary_[i] in job_skills (normalised)
    #   cand_vec[i] == 1 iff vocab.vocabulary_[i] in candidate_skills (normalised)
    # These properties are verified in test_reconstructed_vectors_use_frozen_vocabulary_indices.
    # Here we cross-check the two vectors against each other: every position where
    # job_vec[i]==1 and cand_vec[i]==1 should correspond to a matched skill, and
    # every position where job_vec[i]==1 and cand_vec[i]==0 should correspond to
    # a missing skill (excluding rare skills excluded from the vocabulary).
    matched_set = set(rebuilt["matched"])
    missing_set = set(rebuilt["missing"])
    for i, skill in enumerate(rebuilt.get("vocab_skills", [])):
        j = rebuilt["job_vec"][i]
        c = rebuilt["cand_vec"][i]
        if j == 1 and c == 1 and skill not in matched_set:
            problems.append(
                f"{pair_id}: vector position {i} ({skill}) is 1/1 but skill not in matched list"
            )
        if j == 1 and c == 0 and skill not in missing_set:
            # skill is required but not in candidate; it should appear in missing UNLESS
            # it is a rare skill (not in the vocabulary but resolved by normalise_skill_list)
            problems.append(
                f"{pair_id}: vector position {i} ({skill}) is 1/0 but skill not in missing list"
            )

    return problems
