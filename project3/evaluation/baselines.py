"""Non-neural scorers, each returning one score in [0, 1] per pair."""
import numpy as np

from project2.src.ml.job_fit.matcher import match
from project2.src.ml.job_fit.schemas import CandidateProfile, JobRequirements
from project3.model.dataset import pair_numeric_features


def required_overlap(pairs, vocab):
    """Rule: share of the job's skills that the candidate has."""
    values = [pair_numeric_features(p.job_skills, p.candidate_skills, p.job_exp_years,
                                    p.candidate_exp_years, vocab)["f_overlap_required"] for p in pairs]
    return np.nan_to_num(np.array(values, dtype=float))


def project2_job_fit(pairs):
    """The Project 2 interpretable matcher, used unchanged."""
    scores = []
    for p in pairs:
        result = match(CandidateProfile(skills=p.candidate_skills, experience_years=p.candidate_exp_years),
                       JobRequirements(job_id=p.job_id, required_skills=p.job_skills,
                                       min_experience_years=p.job_exp_years))
        scores.append(0.0 if result.score is None else result.score / 100)
    return np.array(scores)
