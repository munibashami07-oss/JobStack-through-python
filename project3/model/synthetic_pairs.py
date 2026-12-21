"""PROXY / SYNTHETIC training pairs for pipeline development (Person 2).

*** These pairs are NOT real hiring outcomes. ***
No real candidate profiles and no verified match labels exist in this repository
(reports/project3/label_strategy.md). To be able to train, test and compare the model at all, this
module builds candidate profiles *synthetically* from the real job postings Person 1 prepared:

  positive (label 1): a candidate whose skills are a noisy copy of THIS job's required skills
                      (each skill kept with probability p ~ U(0.5, 1), 0-2 random extra skills),
                      experience near the job's requirement.
  negative (label 0): the same noisy-copy process applied to a DIFFERENT job from the SAME split
                      (preferably another category, never a near-duplicate of this job's skills).

The label therefore means "this profile was derived from this job", a weak "same origin" signal.
Because skill overlap is how the profiles are made, overlap strongly predicts the label: a model
trained on these pairs is measured on how well it recovers that construction, not on predicting
hiring. Every pair carries is_synthetic=True and label_source="proxy_same_origin_sampling", and any
result reported from them must say so. Jobs never cross the train/val/test split of Person 1.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from project3.model.config import JOBS_PATH
from project3.model.dataset import PairExample

LABEL_SOURCE = "proxy_same_origin_sampling"


@dataclass
class JobSide:
    job_id: str
    skills: list
    exp: float | None
    category: str | None
    group_id: str
    split: str


def load_job_side(path: str | Path = JOBS_PATH, min_skills: int = 2) -> tuple[list[JobSide], dict]:
    """Real job postings (Person 1's jobs_featurised.csv) with at least `min_skills` canonical skills."""
    df = pd.read_csv(path)
    jobs, skipped = [], 0
    for _, row in df.iterrows():
        skills = json.loads(row["job_skills_norm"]) if isinstance(row["job_skills_norm"], str) else []
        if len(skills) < min_skills:
            skipped += 1
            continue
        exp = row.get("job_exp_years")
        jobs.append(JobSide(str(row["posting_id"]), list(skills),
                            None if pd.isna(exp) else float(exp),
                            None if pd.isna(row.get("category")) else str(row["category"]),
                            str(row.get("job_group_id", row["posting_id"])), str(row["split"])))
    return jobs, {"jobs_total": len(df), "jobs_used": len(jobs), "jobs_skipped_few_skills": skipped}


def _noisy_copy(rng: np.random.Generator, skills: Sequence[str], exp: float | None, pool: Sequence[str]):
    keep_p = rng.uniform(0.5, 1.0)
    kept = [s for s in skills if rng.random() < keep_p] or [skills[int(rng.integers(len(skills)))]]
    spare = [s for s in pool if s not in skills]
    n_extra = int(rng.integers(0, 3))
    extras = list(rng.choice(spare, size=min(n_extra, len(spare)), replace=False)) if spare and n_extra else []
    cand_exp = round(max(0.0, exp + float(rng.normal(0.5, 1.0))), 1) if exp is not None else round(float(rng.uniform(0, 6)), 1)
    return sorted(set(kept) | set(extras)), cand_exp


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def generate_pairs(jobs: Sequence[JobSide], vocabulary: Sequence[str], seed: int = 42,
                   pos_per_job: int = 4, neg_per_job: int = 4, max_jaccard: float = 0.6) -> tuple[list[PairExample], dict]:
    """Build synthetic candidate-job pairs. Deterministic for a given seed and job list."""
    rng = np.random.default_rng(seed)
    pairs: list[PairExample] = []
    by_split: dict[str, list[JobSide]] = {}
    for j in jobs:
        by_split.setdefault(j.split, []).append(j)
    no_negative = 0
    for split in sorted(by_split):
        members = by_split[split]
        for job in members:
            for k in range(pos_per_job):
                skills, exp = _noisy_copy(rng, job.skills, job.exp, vocabulary)
                pairs.append(_pair(job, f"{job.job_id}__pos{k}", skills, exp, 1, split))
            others = [o for o in members if o.job_id != job.job_id and _jaccard(o.skills, job.skills) < max_jaccard]
            diff_cat = [o for o in others if o.category != job.category] or others
            if not diff_cat:
                no_negative += 1
                continue
            for k in range(neg_per_job):
                src = diff_cat[int(rng.integers(len(diff_cat)))]
                skills, exp = _noisy_copy(rng, src.skills, src.exp, vocabulary)
                pairs.append(_pair(job, f"{job.job_id}__neg{k}", skills, exp, 0, split))
    stats = {"label_source": LABEL_SOURCE, "seed": seed, "pos_per_job": pos_per_job, "neg_per_job": neg_per_job,
             "max_jaccard_negative": max_jaccard, "jobs_without_negatives": no_negative}
    for split in sorted(by_split):
        sub = [p for p in pairs if p.split == split]
        stats[split] = {"jobs": len(by_split[split]), "pairs": len(sub), "positives": sum(p.label == 1 for p in sub)}
    return pairs, stats


def _pair(job: JobSide, pair_id: str, cand_skills, cand_exp, label: int, split: str) -> PairExample:
    return PairExample(pair_id=pair_id, job_id=job.job_id, job_skills=list(job.skills), candidate_skills=list(cand_skills),
                       job_exp_years=job.exp, candidate_exp_years=cand_exp, label=label, split=split,
                       label_source=LABEL_SOURCE, is_synthetic=True, group_id=job.group_id)


def split_pairs(pairs: Sequence[PairExample]) -> dict[str, list[PairExample]]:
    out: dict[str, list[PairExample]] = {"train": [], "val": [], "test": []}
    for p in pairs:
        out.setdefault(p.split, []).append(p)
    return out
