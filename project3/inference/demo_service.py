"""Synthetic demo corpus access for match results (Person 4).

Serves only clearly-labelled SYNTHETIC material:

* the nine demo pairs from project3/data/demo/demo_pairs_SYNTHETIC.json
  (candidate ids prefixed SYNTHETIC_, job ids prefixed demo_job_),
* a demo-job picker drawn from jobs_featurised.csv, restricted to the TRAIN
  split by default so the demo narrative never leans on held-out jobs.

Real candidate profiles do not exist; nothing here invents any.
"""
from __future__ import annotations

import json
from pathlib import Path

from .errors import InvalidMatchInput
from .features_io import load_jobs_featurised, _maybe_float, _parse_json_list

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_PATH = REPO_ROOT / "project3" / "data" / "demo" / "demo_pairs_SYNTHETIC.json"

JOBS_SOURCE = "project3/data/processed/jobs_featurised.csv"
VOCAB_SOURCE = "project3/data/processed/skill_vocabulary.json"
LABELS_SOURCE = "synthetic_demo_only"

_demo_cache: list[dict] | None = None


def reset_demo_cache() -> None:
    """Forget the cached demo pairs (used by tests)."""
    global _demo_cache
    _demo_cache = None


def load_demo_pairs(path: Path | str | None = None) -> list[dict]:
    """Return the committed synthetic demo records (never raises for content)."""
    global _demo_cache
    target = Path(path) if path is not None else DEMO_PATH
    if path is None and _demo_cache is not None:
        return _demo_cache
    records = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise InvalidMatchInput("demo pairs file must contain a JSON array")
    if path is None:
        _demo_cache = records
    return records


def get_demo_pair(job_id: str, candidate_id: str | None = None,
                  path: Path | str | None = None) -> dict | None:
    """Find a demo record by demo job_id, optionally also matching candidate_id."""
    for record in load_demo_pairs(path):
        if record.get("job_id") == job_id and (
            candidate_id is None or record.get("candidate_id") == candidate_id
        ):
            return record
    return None


def get_demo_pair_by_pair_id(pair_id: str, path: Path | str | None = None) -> dict | None:
    for record in load_demo_pairs(path):
        if record.get("pair_id") == pair_id:
            return record
    return None


def demo_catalog(path: Path | str | None = None) -> list[dict]:
    """Compact, presentation-safe listing of the nine demo pairs."""
    catalog = []
    for record in load_demo_pairs(path):
        catalog.append({
            "pair_id": record.get("pair_id"),
            "candidate_id": record.get("candidate_id"),
            "job_id": record.get("job_id"),
            "job_title": record.get("job_title"),
            "label": record.get("label"),
            "label_source": record.get("label_source"),
            "is_synthetic": record.get("is_synthetic"),
            "overlap_required": record.get("overlap_required"),
            "candidate_experience_years": record.get("candidate_exp_years"),
            "job_experience_years": record.get("job_exp_years"),
        })
    return catalog


def demo_job_candidates(limit: int = 20, split: str = "train",
                         path: Path | str | None = None) -> list[dict]:
    """Demo job picker: TRAIN-split featurised jobs with skills present.

    Only jobs that actually carry extracted skills are offered, so every demo
    pair has something to explain.
    """
    df = load_jobs_featurised(path)
    rows = df[df["split"] == split] if "split" in df.columns else df
    picked: list[dict] = []
    for _, row in rows.iterrows():
        skills = _parse_json_list(row.get("job_skills_norm"))
        if not skills:
            continue
        picked.append({
            "job_id": str(row["posting_id"]),
            "job_title": row.get("standardized_title") if isinstance(row.get("standardized_title"), str) else None,
            "job_skills": skills,
            "job_experience_years": _maybe_float(row.get("job_exp_years")),
            "split": split,
        })
        if len(picked) >= limit:
            break
    return picked


def demo_candidate_profiles(path: Path | str | None = None) -> list[dict]:
    """Unique synthetic candidate profiles from the demo corpus."""
    profiles: dict[str, dict] = {}
    for record in load_demo_pairs(path):
        cid = record.get("candidate_id")
        if cid in profiles:
            continue
        profiles[cid] = {
            "candidate_id": cid,
            "candidate_skills": record.get("candidate_skills"),
            "candidate_experience_years": record.get("candidate_exp_years"),
            "is_synthetic": True,
            "note": "SYNTHETIC demo profile; no real candidate data exists.",
        }
    return list(profiles.values())
