"""Small helpers for the Person 2 model tests: a tiny vocabulary and quickly generated pairs."""
from __future__ import annotations

import random

from project3.model.dataset import PairExample, vocabulary_from_list

SKILLS = ["AWS", "Git", "Java", "Python", "SQL", "Teamwork"]


def tiny_vocab():
    return vocabulary_from_list(SKILLS)


def make_pairs(n: int = 60, seed: int = 0, positive_rate: float = 0.5, split: str = "train") -> list[PairExample]:
    """Positive: candidate keeps most of the job skills. Negative: candidate has other skills."""
    rng = random.Random(seed)
    pairs = []
    for i in range(n):
        job = rng.sample(SKILLS, 3)
        if rng.random() < positive_rate:
            cand, label = list(job[:2]) + rng.sample([s for s in SKILLS if s not in job], 1), 1
        else:
            cand, label = rng.sample([s for s in SKILLS if s not in job], 2), 0
        pairs.append(PairExample(pair_id=f"t{seed}_{i}", job_id=f"job{i}", job_skills=job, candidate_skills=cand,
                                 job_exp_years=float(rng.randint(0, 5)), candidate_exp_years=float(rng.randint(0, 6)),
                                 label=label, split=split, label_source="proxy_test", is_synthetic=True,
                                 group_id=f"g{i}"))
    return pairs
