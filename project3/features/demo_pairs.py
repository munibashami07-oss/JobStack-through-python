"""Synthetic demonstration pair generator (Person 1, Project 3).

PURPOSE: Provide a small, clearly labelled set of candidate–job pairs for
testing model I/O and pipeline correctness.

WARNING: Every record produced here is SYNTHETIC. Candidate profiles are
invented. Labels are assigned by construction (not from real hiring data).
These records must NEVER be mixed into the real training or evaluation sets
without explicit documentation and team/instructor approval.

The file containing these records is named *_SYNTHETIC.json to make its
status visible at a glance.

Three match tiers
-----------------
strong (label=1) : candidate has ALL required skills (vocabulary-only skills used
                   so the multi-hot vector faithfully represents the full match)
                   and meets or exceeds the experience requirement.
partial (label=0) : candidate has some required skills and a slight experience gap.
weak (label=0) :   candidate has very few required skills and is under-qualified.

Skill selection rule for strong matches
----------------------------------------
All skills used in strong-match job_skills must be present in the fitted vocabulary
(project3/data/processed/skill_vocabulary.json).  Rare skills that fall below
SKILL_MIN_COUNT are excluded from the vocabulary, so using them in a strong match
would cause the multi-hot job_vec and cand_vec to omit those skills silently,
making overlap_required=1.0 inconsistent with the encoded representation.
The 15-skill vocabulary is: AWS, C#, C++, Communication, Excel, Git, Java,
JavaScript, Node.js, PHP, Python, React, SQL, Teamwork, TypeScript.
"""
from __future__ import annotations

from project3.features.pair_schema import CandidatePairRecord
from project3.features.skill_vocab import SkillVocabulary, normalise_skill_list
from project3.features.feature_engineering import exp_compat


def _make_pair(
    pair_id: str,
    job_title: str,
    job_skills: list[str],
    job_exp_years: float | None,
    candidate_skills: list[str],
    candidate_exp_years: float | None,
    label: int,
    vocab: SkillVocabulary,
) -> CandidatePairRecord:
    cand_id  = f"SYNTHETIC_{pair_id}"
    job_norm, _ = normalise_skill_list(job_skills)
    cand_norm, _ = normalise_skill_list(candidate_skills)
    # MODEL-FACING overlap drives the stored numeric trio; FULL overlap keeps
    # rare required skills visible in matched/missing lists for explainability.
    model_overlap = vocab.skill_overlap_model(job_skills, candidate_skills)
    full_overlap  = vocab.skill_overlap(job_skills, candidate_skills)
    ec = exp_compat(candidate_exp_years, job_exp_years)
    return CandidatePairRecord(
        pair_id=pair_id,
        job_id=f"demo_job_{pair_id}",
        candidate_id=cand_id,
        job_title=job_title,
        job_skills=job_norm,
        job_exp_years=job_exp_years,
        job_work_mode="remote",
        job_category="Software Development",
        candidate_skills=cand_norm,
        candidate_exp_years=candidate_exp_years,
        overlap_required=model_overlap["overlap_ratio"],
        n_missing_required=len(model_overlap["missing"]),
        n_matched=model_overlap["n_matched"],
        matched_skills=full_overlap["matched"],
        missing_skills=full_overlap["missing"],
        overlap_required_full=full_overlap["overlap_ratio"],
        n_matched_full=full_overlap["n_matched"],
        n_missing_full=len(full_overlap["missing"]),
        n_required_vocab=model_overlap["n_required"],
        n_required_full=full_overlap["n_required"],
        exp_compat=ec,
        label=label,
        label_source="synthetic_demo",
        split="unassigned",
        is_synthetic=True,
    )


def generate_demo_pairs(vocab: SkillVocabulary) -> list[CandidatePairRecord]:
    """Return 9 synthetic demo pairs (3 strong, 3 partial, 3 weak)."""
    pairs = []

    # ---- Strong matches (label=1) -----------------------------------
    pairs.append(_make_pair(
        "strong_01",
        job_title="Python Data Engineer",
        job_skills=["Python", "SQL", "Git", "JavaScript"],
        job_exp_years=3.0,
        candidate_skills=["Python", "SQL", "Git", "JavaScript", "React"],
        candidate_exp_years=4.0,
        label=1, vocab=vocab,
    ))
    pairs.append(_make_pair(
        "strong_02",
        job_title="Frontend Developer",
        job_skills=["JavaScript", "React", "TypeScript"],
        job_exp_years=2.0,
        candidate_skills=["JavaScript", "React", "TypeScript", "Git", "Communication"],
        candidate_exp_years=3.0,
        label=1, vocab=vocab,
    ))
    pairs.append(_make_pair(
        "strong_03",
        job_title="DevOps Engineer",
        job_skills=["AWS", "Git", "Python", "TypeScript"],
        job_exp_years=4.0,
        candidate_skills=["AWS", "Git", "Python", "TypeScript", "SQL"],
        candidate_exp_years=5.0,
        label=1, vocab=vocab,
    ))

    # ---- Partial matches (label=0) ----------------------------------
    # Has some skills, minor experience gap — conservative: treat as not-matched
    pairs.append(_make_pair(
        "partial_01",
        job_title="Full Stack Developer",
        job_skills=["JavaScript", "React", "Node.js", "SQL"],
        job_exp_years=3.0,
        candidate_skills=["JavaScript", "React"],
        candidate_exp_years=2.0,
        label=0, vocab=vocab,
    ))
    pairs.append(_make_pair(
        "partial_02",
        job_title="Data Analyst",
        job_skills=["Python", "SQL", "Excel", "Pandas"],
        job_exp_years=2.0,
        candidate_skills=["SQL", "Excel"],
        candidate_exp_years=2.5,
        label=0, vocab=vocab,
    ))
    pairs.append(_make_pair(
        "partial_03",
        job_title="Backend Engineer",
        job_skills=["Python", "Django", "SQL", "Docker"],
        job_exp_years=3.0,
        candidate_skills=["Python", "SQL"],
        candidate_exp_years=1.5,
        label=0, vocab=vocab,
    ))

    # ---- Weak matches (label=0) -------------------------------------
    pairs.append(_make_pair(
        "weak_01",
        job_title="Machine Learning Engineer",
        job_skills=["Python", "SQL", "Pandas", "Docker", "AWS"],
        job_exp_years=5.0,
        candidate_skills=["Communication", "Excel"],
        candidate_exp_years=1.0,
        label=0, vocab=vocab,
    ))
    pairs.append(_make_pair(
        "weak_02",
        job_title="Cloud Architect",
        job_skills=["AWS", "Docker", "Linux", "Python"],
        job_exp_years=6.0,
        candidate_skills=["Communication"],
        candidate_exp_years=0.5,
        label=0, vocab=vocab,
    ))
    pairs.append(_make_pair(
        "weak_03",
        job_title="TypeScript Developer",
        job_skills=["TypeScript", "React", "Node.js"],
        job_exp_years=2.0,
        candidate_skills=["Problem Solving"],
        candidate_exp_years=None,
        label=0, vocab=vocab,
    ))

    return pairs
