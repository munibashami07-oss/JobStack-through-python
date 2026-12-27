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

    Single documented consistency rule (see reports/project3/feature_specification.md):

    MODEL-FACING numbers are vocabulary-restricted and therefore agree exactly
    with the multi-hot vectors — ``n_required == sum(job_vec)``,
    ``n_candidate == sum(cand_vec)``, ``matched`` counts only encoded matches,
    and ``overlap_ratio == n_matched / n_required``.  These drive the numeric
    features ``f_overlap_required`` and ``f_n_missing_required``.

    FULL canonical lists keep rare/unmapped required skills visible for
    explainability; they are returned as ``matched``/``missing`` and as the
    ``*_full`` counters.  Nothing original is silently dropped: unmapped
    spellings are reported through ``unmapped_candidate``/``unmapped_job`` and
    ``required_outside_vocab``.

    Returns a dict with:
      features           – the seven f_* numeric features (NaN for unknowns)
      job_vec/cand_vec   – frozen-vocabulary multi-hot lists
      matched/missing    – FULL canonical lists (missing includes rare skills)
      matched_vocab/missing_vocab – MODEL-FACING lists
      overlap_ratio, n_matched, n_required, n_candidate – MODEL-FACING numbers
      overlap_ratio_full, n_matched_full, n_missing_full, n_required_full
      required_outside_vocab – canonical required skills the vocabulary cannot encode
      exp_compat         – years delta or None when either side is unknown
      candidate_band     – Person 1 experience band of the candidate
      unmapped_candidate/unmapped_job – skills the frozen vocabulary cannot encode
    """
    overlap_model = vocab.skill_overlap_model(job_skills, candidate_skills)
    overlap_full  = vocab.skill_overlap(job_skills, candidate_skills)
    job_vec, unmapped_job = vocab.encode(job_skills)
    cand_vec, unmapped_candidate = vocab.encode(candidate_skills)

    # Vector/count agreement guard: the model-facing counts must equal the
    # vector popcounts by construction.  Kept as an assertion so any future
    # drift fails loudly here instead of producing inconsistent features.
    assert overlap_model["n_required"]  == sum(job_vec),  "n_required must equal sum(job_vec)"
    assert overlap_model["n_candidate"] == sum(cand_vec), "n_candidate must equal sum(cand_vec)"
    encoded_matches = sum(1 for a, b in zip(job_vec, cand_vec) if a == 1 and b == 1)
    assert overlap_model["n_matched"] == encoded_matches, "n_matched must equal vector matches"

    exp_compat_value = None
    if candidate_exp_years is not None and job_exp_years is not None:
        from project3.features.feature_engineering import exp_compat
        exp_compat_value = exp_compat(float(candidate_exp_years), float(job_exp_years))

    features = build_numeric_feature_vector(
        overlap_model["overlap_ratio"],
        len(overlap_model["missing"]),
        overlap_model["n_required"],
        overlap_model["n_candidate"],
        exp_compat_value,
        float(candidate_exp_years) if candidate_exp_years is not None else None,
        float(job_exp_years) if job_exp_years is not None else None,
    )

    return {
        "features": features,
        "job_vec": job_vec,
        "cand_vec": cand_vec,
        "matched": overlap_full["matched"],
        "missing": overlap_full["missing"],
        "matched_vocab": overlap_model["matched"],
        "missing_vocab": overlap_model["missing"],
        "overlap_ratio": overlap_model["overlap_ratio"],
        "n_matched": overlap_model["n_matched"],
        "n_required": overlap_model["n_required"],
        "n_candidate": overlap_model["n_candidate"],
        "overlap_ratio_full": overlap_full["overlap_ratio"],
        "n_matched_full": overlap_full["n_matched"],
        "n_missing_full": len(overlap_full["missing"]),
        "n_required_full": overlap_full["n_required"],
        "required_outside_vocab": overlap_model["required_outside_vocab"],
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
        "matched_vocab": built["matched_vocab"],
        "missing_vocab": built["missing_vocab"],
        "overlap_ratio": built["overlap_ratio"],
        "n_matched": built["n_matched"],
        "n_required": built["n_required"],
        "n_missing_required": len(built["missing_vocab"]),
        "n_candidate": built["n_candidate"],
        "overlap_ratio_full": built["overlap_ratio_full"],
        "n_matched_full": built["n_matched_full"],
        "n_missing_full": built["n_missing_full"],
        "n_required_full": built["n_required_full"],
        "required_outside_vocab": built["required_outside_vocab"],
        "exp_compat": built["exp_compat"],
        "candidate_band": built["candidate_band"],
        "unmapped": built["unmapped_candidate"] + built["unmapped_job"],
        # Vocabulary skill list at same indices as job_vec/cand_vec — used by compare_demo_pair
        "vocab_skills": list(vocab.vocabulary_),
    }


def compare_demo_pair(stored: dict, rebuilt: dict, tol: float = 1e-9) -> list[str]:
    """Return human-readable mismatch lines between stored and rebuilt values.

    Applies the single documented consistency rule end-to-end:

    * MODEL-FACING trio (overlap_required, n_matched, n_missing_required) must
      equal the rebuilt vocabulary-restricted numbers, which by construction
      satisfy ``n_required == sum(job_vec)`` and vector-match equality.
    * Explicit dual counters stored on the record (overlap_required_full,
      n_matched_full, n_missing_full, n_required_vocab, n_required_full) are
      compared when present.
    * FULL lists (matched_skills, missing_skills, job_skills,
      candidate_skills) must equal the rebuilt FULL lists — rare required skills
      stay visible here and are never silently dropped.
    * Vectors are checked position-by-position against the frozen vocabulary:
      position i is 1 in job_vec/cand_vec iff that vocabulary skill appears in
      the corresponding normalised skill list; (1,1) implies membership of
      matched_vocab and (1,0) implies membership of missing_vocab.

    An empty list means the committed demo record and the reconstruction agree
    on every comparable field.  Mismatches are reported, never patched.
    """
    problems: list[str] = []
    pair_id = stored.get("pair_id", "unknown")

    def close(a, b) -> bool:
        if a is None or b is None:
            return a is None and b is None
        return abs(float(a) - float(b)) <= tol

    # MODEL-FACING scalar trio (rebuilt keys carry the same semantics)
    scalar_map = {
        "overlap_required":   "overlap_ratio",
        "n_matched":          "n_matched",
        "n_missing_required": "n_missing_required",
        "exp_compat":         "exp_compat",
    }
    for stored_key, rebuilt_key in scalar_map.items():
        rebuilt_val = rebuilt.get(rebuilt_key)
        # project3/features/pair_schema.py rounds overlap_required to 6 decimals
        # during serialisation (return round(v, 6)); match that exact precision
        # while keeping tol=1e-9 for all unrounded fields.
        if stored_key == "overlap_required" and rebuilt_val is not None:
            rebuilt_val = round(float(rebuilt_val), 6)
        if not close(stored.get(stored_key), rebuilt_val):
            problems.append(
                f"{pair_id}: {stored_key} "
                f"stored={stored.get(stored_key)!r} rebuilt={rebuilt.get(rebuilt_key)!r}"
            )

    # Explicit dual counters, compared only when the record carries them
    dual_map = {
        "overlap_required_full": "overlap_ratio_full",
        "n_matched_full":        "n_matched_full",
        "n_missing_full":        "n_missing_full",
        "n_required_vocab":      "n_required",
        "n_required_full":       "n_required_full",
    }
    for stored_key, rebuilt_key in dual_map.items():
        if stored.get(stored_key) is None:
            continue
        if not close(stored.get(stored_key), rebuilt.get(rebuilt_key)):
            problems.append(
                f"{pair_id}: {stored_key} "
                f"stored={stored.get(stored_key)!r} rebuilt={rebuilt.get(rebuilt_key)!r}"
            )

    # FULL list equality (rare required skills must remain visible)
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

    # Vector length equality and strict positional semantics
    job_vec, cand_vec = rebuilt["job_vec"], rebuilt["cand_vec"]
    vocab_skills = rebuilt.get("vocab_skills") or []
    if len(job_vec) != len(cand_vec) or len(job_vec) != len(vocab_skills):
        problems.append(
            f"{pair_id}: vector length mismatch "
            f"job_vec={len(job_vec)} cand_vec={len(cand_vec)} vocab={len(vocab_skills)}"
        )
    else:
        job_set, cand_set = set(rebuilt["job_skills"]), set(rebuilt["candidate_skills"])
        matched_vocab = set(rebuilt["matched_vocab"])
        missing_vocab = set(rebuilt["missing_vocab"])
        for i, skill in enumerate(vocab_skills):
            j, c = job_vec[i], cand_vec[i]
            if j not in (0, 1) or c not in (0, 1):
                problems.append(f"{pair_id}: vector position {i} ({skill}) non-binary ({j},{c})")
                continue
            if j != (1 if skill in job_set else 0):
                problems.append(f"{pair_id}: job_vec[{i}] ({skill}) expected {1 if skill in job_set else 0}, got {j}")
            if c != (1 if skill in cand_set else 0):
                problems.append(f"{pair_id}: cand_vec[{i}] ({skill}) expected {1 if skill in cand_set else 0}, got {c}")
            if j == 1 and c == 1 and skill not in matched_vocab:
                problems.append(f"{pair_id}: vector position {i} ({skill}) is 1/1 but not in matched_vocab")
            if j == 1 and c == 0 and skill not in missing_vocab:
                problems.append(f"{pair_id}: vector position {i} ({skill}) is 1/0 but not in missing_vocab")

    return problems
