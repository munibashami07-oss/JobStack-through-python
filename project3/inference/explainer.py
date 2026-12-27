"""Deterministic explainability for match results (Person 4).

Rules enforced by this module and by its tests:

* every explanation is generated from an explicit wording table keyed by
  feature and contribution direction, and always embeds the actual feature
  value (or the honest "unknown" statement when the value is NaN/None),
* missing and unmapped skills are surfaced as named warnings — never dropped,
* unknown experience is stated as unknown; nothing is imputed for display,
* hiring-outcome language is banned outright (see BANNED_PHRASES); the score
  is described only as a feature-based compatibility proxy.

The interim score formula (documented, deterministic, frozen until the
trained model lands):

    fit = 1.0                      if exp_compat >= 0
        = 0.5                      if exp_compat is unknown
        = max(0, 1 + exp_compat/5) if exp_compat < 0   (compat is clamped to >= -10)
    score = clip(0.7 * overlap_ratio + 0.3 * fit, 0, 1)   # rounded to 4 decimals

`score_source` stays "interim_feature_formula"; it becomes "trained_model"
only when Person 2's artifact is actually loaded.
"""
from __future__ import annotations

import math

from project3.features.feature_engineering import experience_band

BANNED_PHRASES = [
    "likely to be hired",
    "probability of hiring",
    "probability of being hired",
    "chance of being hired",
    "will be hired",
    "hiring probability",
    "likelihood of hiring",
]

FEATURE_ORDER = [
    "f_overlap_required",
    "f_n_missing_required",
    "f_n_job_skills",
    "f_n_candidate_skills",
    "f_exp_compat",
    "f_candidate_exp_years",
    "f_job_exp_years",
]

INTERIM_WEIGHTS = {"overlap": 0.7, "experience_fit": 0.3}
UNKNOWN_EXPERIENCE_FIT = 0.5


def _num(value: float | None, digits: int = 2) -> float | None:
    """Round for display; keep None as None."""
    return None if value is None else round(float(value), digits)


def _wording(key: str, built: dict) -> tuple[str | None, str]:
    """Return (value_for_response, explanation) for one f_* feature."""
    features = built["features"]
    raw = features.get(key)

    if key == "f_overlap_required":
        n_matched, n_required = built["n_matched"], built["n_required"]
        ratio = _num(raw)
        outside = built.get("required_outside_vocab") or []
        if n_required == 0 and not outside:
            return 0.0, "The job lists no required skills, so required-skill overlap contributes nothing to the score."
        text = (f"Candidate holds {n_matched} of {n_required} vocabulary-encodable required skills "
                f"(overlap {float(raw):.2f}).")
        if outside:
            text += (f" {len(outside)} further required skill(s) sit outside the encodable "
                     f"vocabulary and are listed as missing but not scored: "
                     + ", ".join(sorted(outside)) + ".")
        return ratio, text

    if key == "f_n_missing_required":
        count = int(raw or 0)
        full_missing = built.get("n_missing_full")
        if count == 0:
            text = "No vocabulary-encodable required skills are missing (0 missing)."
            if full_missing:
                text += (f" {full_missing} further missing required skill(s) are outside the "
                         f"encodable vocabulary and are reported in the missing-skills list.")
            return 0.0, text
        text = f"The candidate is missing {count} vocabulary-encodable required skill(s)."
        if full_missing and full_missing > count:
            text += (f" A further {full_missing - count} missing required skill(s) are outside "
                     f"the encodable vocabulary and appear only in the missing-skills list.")
        return float(raw), text

    if key == "f_n_job_skills":
        return float(raw or 0), (f"The job requires {int(raw or 0)} vocabulary-encodable skill(s) "
                                 f"in total; {built.get('n_required_full', int(raw or 0))} including skills "
                                 f"outside the encodable vocabulary.")

    if key == "f_n_candidate_skills":
        required = built["n_required"]
        extra = max(0, int(raw or 0) - required)
        return (float(raw or 0),
                f"The candidate holds {int(raw or 0)} vocabulary-encodable skill(s); {extra} beyond this job's encodable requirements.")

    if key == "f_exp_compat":
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            return None, ("Experience comparison is unavailable because one side is unknown; "
                          f"a neutral {UNKNOWN_EXPERIENCE_FIT:.1f} experience-fit term is used.")
        value = float(raw)
        if value >= 0:
            return round(value, 2), f"Candidate experience meets or exceeds the job minimum by {value:.1f} year(s)."
        return round(value, 2), f"Candidate experience is {abs(value):.1f} year(s) below the job minimum."

    if key == "f_candidate_exp_years":
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            return None, "Candidate experience is unknown; it stays unknown (NaN preserved, never guessed)."
        value = float(raw)
        band = built.get("candidate_band", "unknown")
        return round(value, 2), f"Candidate experience recorded as {value:.1f} year(s) (band '{band}')."

    if key == "f_job_exp_years":
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            return None, "Job experience requirement is unknown."
        return round(float(raw), 2), f"The job requires at least {float(raw):.1f} year(s) of experience."

    raise KeyError(f"unknown feature key: {key}")


def _direction(key: str, built: dict) -> str:
    features = built["features"]
    raw = features.get(key)
    if key == "f_overlap_required":
        return "positive" if float(raw or 0.0) > 0 else "neutral"
    if key == "f_n_missing_required":
        return "negative" if int(raw or 0) > 0 else "neutral"
    if key == "f_exp_compat":
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            return "context"
        return "positive" if float(raw) >= 0 else "negative"
    return "context"


def explain_pair(built: dict) -> list[dict]:
    """Contributing-feature entries for every f_* feature, in fixed order."""
    entries = []
    for key in FEATURE_ORDER:
        value, text = _wording(key, built)
        entries.append({
            "feature": key,
            "value": value,
            "direction": _direction(key, built),
            "explanation": text,
        })
    return entries


def experience_detail(built: dict) -> dict:
    """None-safe experience block for the response (no NaN leaves the API)."""
    features = built["features"]

    def clean(value) -> float | None:
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return None if math.isnan(number) else round(number, 2)

    return {
        "candidate_years": clean(features.get("f_candidate_exp_years")),
        "job_minimum_years": clean(features.get("f_job_exp_years")),
        "band": built["candidate_band"],
        "compat_years": clean(features.get("f_exp_compat")),
    }


def interim_score(built: dict) -> tuple[float, list[str]]:
    """Deterministic interim compatibility score plus honesty notes."""
    features = built["features"]
    overlap = float(features.get("f_overlap_required") or 0.0)
    compat_raw = features.get("f_exp_compat")
    unknown_experience = compat_raw is None or (isinstance(compat_raw, float) and math.isnan(compat_raw))

    if unknown_experience:
        fit = UNKNOWN_EXPERIENCE_FIT
        notes = ["experience_years is unknown; the experience-fit term uses a neutral "
                 f"{UNKNOWN_EXPERIENCE_FIT:.1f} instead of guessing a value"]
    else:
        compat = float(compat_raw)
        fit = 1.0 if compat >= 0 else max(0.0, 1.0 + compat / 5.0)
        notes = []

    score = INTERIM_WEIGHTS["overlap"] * overlap + INTERIM_WEIGHTS["experience_fit"] * fit
    score = round(min(1.0, max(0.0, score)), 4)
    return score, notes


def skill_warnings(built: dict) -> list[str]:
    """Named, honest warnings for skills the frozen vocabulary cannot encode."""
    warnings: list[str] = []
    unmapped_candidate = built.get("unmapped_candidate") or []
    unmapped_job = built.get("unmapped_job") or []
    if unmapped_candidate:
        warnings.append("candidate skills not encodable by the frozen vocabulary (excluded from the score, reported as-is): "
                        + ", ".join(sorted(set(unmapped_candidate))))
    if unmapped_job:
        warnings.append("job-required skills outside the frozen vocabulary (reported as missing, not scored): "
                        + ", ".join(sorted(set(unmapped_job))))
    return warnings


def assert_no_banned_language(text: str) -> list[str]:
    """Return any banned hiring-outcome phrases present in `text` (empty = clean)."""
    lowered = text.lower()
    return [phrase for phrase in BANNED_PHRASES if phrase in lowered]
