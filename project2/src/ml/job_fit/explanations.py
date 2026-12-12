"""Skill-gap priorities and human-readable explanations (Person 4)."""

from __future__ import annotations

from typing import Optional

from .schemas import FitResult, GapItem

TIER_REASON = {
    "required": "stated by the job posting",
    "preferred": "listed as preferred by the job posting",
}


def prioritize_gaps(
    missing_required: list[str],
    missing_preferred: list[str],
    demand: Optional[dict[str, int]] = None,
) -> list[GapItem]:
    """Order missing skills with transparent rules (no invented employer priorities).

    Rule 1: required skills come before preferred skills.
    Rule 2: inside a tier, skills mentioned by MORE postings in the dataset come first
            (market demand in this dataset, not the employer's own ranking). Without demand data
            the order is alphabetical.
    Rule 3: ties are broken alphabetically, so the result is always the same.
    """
    demand = demand or {}
    gaps, priority = [], 1
    for tier, skills in (("required", missing_required), ("preferred", missing_preferred)):
        for skill in sorted(skills, key=lambda s: (-demand.get(s, 0), s.casefold())):
            n = demand.get(skill)
            reason = TIER_REASON[tier]
            if n is not None:
                reason += f"; mentioned in {n} postings of the dataset"
            gaps.append(GapItem(skill=skill, tier=tier, priority=priority, reason=reason, demand_in_dataset=n))
            priority += 1
    return gaps


def explain(result: FitResult) -> str:
    """Plain-text explanation of one result: what the score measures and how it was built."""
    title = f" ({result.job_title})" if result.job_title else ""
    lines = [f"Job {result.job_id}{title}"]
    if result.score is None:
        lines.append("Score: not available - the job states no skills, so there is nothing to compare.")
    else:
        lines.append(f"Fit score: {result.score:.1f} / 100 ({result.score_label}). Confidence: {result.confidence}.")
        lines.append("How it was built (weighted average of the components that have data; weights re-normalised):")
        for c in result.components:
            lines.append(f"  - {c.name}: {c.value * 100:.1f}% x weight {c.weight_used:.2f} -> {c.detail}")
    lines.append(f"Matched skills: {', '.join(result.matched_skills) or 'none'}")
    lines.append(f"Missing required: {', '.join(result.missing_required) or 'none'}")
    lines.append(f"Missing preferred: {', '.join(result.missing_preferred) or 'none'}")
    if result.gap_priorities:
        order = "; ".join(f"{g.priority}. {g.skill} ({g.tier})" for g in result.gap_priorities)
        lines.append(f"Learn next, in this order: {order}")
    for note in result.notes:
        lines.append(f"Note: {note}")
    lines.append(result.disclaimer)
    return "\n".join(lines)
