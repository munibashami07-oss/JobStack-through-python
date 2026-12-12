"""Interpretable candidate-job matching (Person 4).

This is a hand-designed, feature-based score, NOT a trained model: Project 1 has no verified
hiring outcomes, so there are no labels to learn from.

Score (0..100) = weighted average of the components that have data:
    required_skills : matched required skills / required skills
    preferred_skills: matched preferred skills / preferred skills
    experience      : min(1, candidate years / job minimum years)
Default weights 0.70 / 0.15 / 0.15. A component without data (no preferred skills listed,
experience missing on either side) is left out and the remaining weights are re-normalised,
so missing information is never counted as 0 or as a perfect match.
If the job states no skills at all the score is None (nothing to compare).
"""

from __future__ import annotations

import json
import math
import pathlib
import re
from collections import Counter
from dataclasses import dataclass
from typing import Optional, Union

from .explanations import prioritize_gaps
from .normalize_skills import normalize_skills
from .schemas import CandidateProfile, FitResult, JobRequirements, ScoreComponent

ROOT = pathlib.Path(__file__).resolve().parents[4]
DEFAULT_JOBS_PATH = ROOT / "data" / "transformed" / "jobs_final.json"

STRONG_AT, PARTIAL_AT = 75.0, 40.0  # score labels
LOW_SKILLS_MAX, HIGH_SKILLS_MIN = 2, 5  # confidence thresholds (number of skills the job states)


class JobNotFoundError(KeyError):
    """Raised when a job_id is not in the job collection."""


@dataclass(frozen=True)
class FitWeights:
    required: float = 0.70
    preferred: float = 0.15
    experience: float = 0.15

    def __post_init__(self):
        if min(self.required, self.preferred, self.experience) < 0:
            raise ValueError("weights must not be negative")
        if self.required + self.preferred + self.experience <= 0:
            raise ValueError("at least one weight must be positive")


DEFAULT_WEIGHTS = FitWeights()


def parse_experience_years(value) -> Optional[float]:
    """Lower bound of the required years, or None when unknown (never guessed).

    '< 1 Year', 'Job for Fresh Graduates', 'Job for Students' -> 0 ; '2 Years Job Exp.' -> 2 ;
    '3-5 years' -> 3 ; missing / unreadable -> None.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    s = str(value).strip().lower()
    if not s:
        return None
    if s.startswith("<") or "fresh" in s or "student" in s or "intern" in s:
        return 0.0
    m = re.search(r"(\d+)\s*(?:\+|-\s*\d+)?\s*year", s)
    return float(m.group(1)) if m else None


def _label(score: float) -> str:
    if score >= STRONG_AT:
        return "strong match"
    return "partial match" if score >= PARTIAL_AT else "weak match"


def match(
    candidate: CandidateProfile,
    job: JobRequirements,
    weights: FitWeights = DEFAULT_WEIGHTS,
    demand: Optional[dict[str, int]] = None,
) -> FitResult:
    """Compare one candidate with one job and return an explained FitResult."""
    cand_skills, cand_unknown = normalize_skills(candidate.skills)
    required, _ = normalize_skills(job.required_skills)
    preferred, _ = normalize_skills(job.preferred_skills)
    required_keys = {s.casefold() for s in required}
    preferred = [s for s in preferred if s.casefold() not in required_keys]  # required wins
    have = {s.casefold() for s in cand_skills}

    matched_req = [s for s in required if s.casefold() in have]
    matched_pref = [s for s in preferred if s.casefold() in have]
    missing_req = [s for s in required if s.casefold() not in have]
    missing_pref = [s for s in preferred if s.casefold() not in have]

    notes: list[str] = []
    raw = []  # (name, value 0..1, weight, detail)
    if required:
        v = len(matched_req) / len(required)
        raw.append(("required_skills", v, weights.required, f"{len(matched_req)}/{len(required)} required skills matched"))
    if preferred:
        v = len(matched_pref) / len(preferred)
        raw.append(("preferred_skills", v, weights.preferred, f"{len(matched_pref)}/{len(preferred)} preferred skills matched"))

    exp_fit, exp_status = None, "unknown"
    need, cand_years = job.min_experience_years, candidate.experience_years
    if need is not None and cand_years is not None:
        exp_fit = 1.0 if need == 0 else min(1.0, cand_years / need)
        exp_status = "meets" if cand_years >= need else "below"
        raw.append(("experience", exp_fit, weights.experience, f"{cand_years:g} candidate years vs {need:g} required"))
    elif need is not None:
        notes.append("Candidate experience is missing, so experience is not used in the score.")
    elif cand_years is not None:
        notes.append("The job does not state required experience, so experience is not used in the score.")

    has_skill_component = bool(required or preferred)
    score, components = None, []
    if has_skill_component:
        total_w = sum(w for _, _, w, _ in raw)
        if total_w > 0:
            score = round(100 * sum(v * w for _, v, w, _ in raw) / total_w, 1)
            components = [ScoreComponent(name=n, value=round(v, 4), weight_used=round(w / total_w, 4), detail=d) for n, v, w, d in raw if w > 0]
    else:
        notes.append("The job states no skills, so no score is given (an empty requirement list would be misleading).")

    n_job_skills = len(required) + len(preferred)
    if n_job_skills and n_job_skills <= LOW_SKILLS_MAX:
        notes.append(f"The job lists only {n_job_skills} skill(s); the score rests on very little information.")
    if not cand_skills:
        notes.append("The candidate profile lists no skills, so the score is not informative.")
    if cand_unknown:
        notes.append(f"Not in the skill vocabulary, matched by exact text only: {', '.join(cand_unknown)}.")

    if score is None:
        confidence = "insufficient"
    elif n_job_skills <= LOW_SKILLS_MAX or not cand_skills:
        confidence = "low"
    elif n_job_skills < HIGH_SKILLS_MIN or exp_fit is None:
        confidence = "medium"
    else:
        confidence = "high"

    return FitResult(
        job_id=job.job_id,
        job_title=job.title,
        score=score,
        score_label=_label(score) if score is not None else "insufficient data",
        required_coverage=round(len(matched_req) / len(required), 4) if required else None,
        preferred_coverage=round(len(matched_pref) / len(preferred), 4) if preferred else None,
        experience_fit=round(exp_fit, 4) if exp_fit is not None else None,
        experience_status=exp_status,
        matched_skills=matched_req + matched_pref,
        missing_required=missing_req,
        missing_preferred=missing_pref,
        gap_priorities=prioritize_gaps(missing_req, missing_pref, demand),
        unknown_candidate_skills=cand_unknown,
        components=components,
        confidence=confidence,
        notes=notes,
    )


# ----------------------------------------------------------------------- real data helpers
def job_from_record(record: dict) -> JobRequirements:
    """Build JobRequirements from one `jobs_final.json` record.

    Project 1 stores ONE list of extracted skills with no required/preferred split, so every
    extracted skill is used as a required skill ("skills the posting mentions").
    job_id = "<source>:<posting_id>" because posting_id alone is not unique across sources.
    """
    skills = record.get("extracted_skills") or []
    return JobRequirements(
        job_id=f"{record['source']}:{record['posting_id']}",
        title=record.get("standardized_title") or record.get("title"),
        required_skills=[str(s) for s in skills],
        min_experience_years=parse_experience_years(record.get("experience")),
    )


def load_jobs(path: Union[str, pathlib.Path] = DEFAULT_JOBS_PATH) -> list[JobRequirements]:
    records = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    return [job_from_record(r) for r in records]


def build_demand_index(jobs: list[JobRequirements]) -> dict[str, int]:
    """How many postings mention each canonical skill (used only to order skill gaps)."""
    counts: Counter = Counter()
    for job in jobs:
        names, _ = normalize_skills(job.required_skills + job.preferred_skills)
        counts.update(names)
    return dict(counts)


def rank_jobs(
    candidate: CandidateProfile,
    jobs: list[JobRequirements],
    top_n: int = 10,
    min_job_skills: int = 1,
    weights: FitWeights = DEFAULT_WEIGHTS,
) -> list[FitResult]:
    """Best-fitting jobs first. Jobs with fewer than `min_job_skills` skills are skipped."""
    demand = build_demand_index(jobs)
    results = [
        match(candidate, j, weights, demand)
        for j in jobs
        if len(j.required_skills) + len(j.preferred_skills) >= min_job_skills
    ]
    results = [r for r in results if r.score is not None]
    results.sort(key=lambda r: (-r.score, -len(r.matched_skills), r.job_id))
    return results[:top_n]


def fit_for_job_id(
    candidate: Union[CandidateProfile, dict],
    job_id: str,
    jobs: Optional[list[JobRequirements]] = None,
) -> dict:
    """Stable application contract: candidate profile + job identifier -> JSON-ready dict.

    Raises pydantic.ValidationError for a malformed profile and JobNotFoundError for an unknown id.
    """
    if not isinstance(candidate, CandidateProfile):
        candidate = CandidateProfile(**candidate)
    jobs = load_jobs() if jobs is None else jobs
    index = {j.job_id: j for j in jobs}
    if job_id not in index:
        raise JobNotFoundError(job_id)
    return match(candidate, index[job_id], demand=build_demand_index(jobs)).model_dump()
