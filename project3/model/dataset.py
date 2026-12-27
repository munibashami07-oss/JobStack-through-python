"""Pair examples, numeric preprocessing and the PyTorch Dataset/DataLoader (Person 2).

Feature definitions come from Person 1 (project3/features/feature_engineering.py). The only thing
added here is turning them into tensors: indexed skill sequences with masks, plus the numeric block
standardised with statistics learned on the TRAINING split only.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from project3.features.feature_engineering import (
    build_numeric_feature_vector, exp_compat, skill_overlap_features,
)
from project3.features.skill_vocab import SkillVocabulary
from project3.model.config import (
    DEMO_PAIRS_PATH, NAN_ABLE_FEATURES, NUMERIC_DIM, NUMERIC_FEATURES, VOCAB_PATH,
)
from project3.model.masking import canonical_skills, pad_sequences, skills_to_indices

MAX_EXPERIENCE_YEARS = 60.0


@dataclass
class PairExample:
    """One candidate-job pair. `label` is None for pairs to be scored (no outcome known)."""

    pair_id: str
    job_id: str
    job_skills: list
    candidate_skills: list
    job_exp_years: float | None = None
    candidate_exp_years: float | None = None
    label: int | None = None
    split: str = "unassigned"
    label_source: str = "none"
    is_synthetic: bool = True
    group_id: str = ""  # job group; related jobs stay in one split (leakage control)

    @classmethod
    def from_record(cls, rec: Any) -> "PairExample":
        """Build from Person 1's CandidatePairRecord or from a dict with the same field names."""
        get = (lambda k, d=None: rec.get(k, d)) if isinstance(rec, Mapping) else (lambda k, d=None: getattr(rec, k, d))
        return cls(
            pair_id=str(get("pair_id")), job_id=str(get("job_id")),
            job_skills=list(get("job_skills") or []), candidate_skills=list(get("candidate_skills") or []),
            job_exp_years=get("job_exp_years"), candidate_exp_years=get("candidate_exp_years"),
            label=get("label"), split=get("split", "unassigned"),
            label_source=get("label_source", "none"), is_synthetic=bool(get("is_synthetic", True)),
            group_id=str(get("group_id", "") or ""),
        )


def load_vocabulary(path: str | Path = VOCAB_PATH) -> SkillVocabulary:
    """Load the fitted skill vocabulary saved by Person 1. Never refit it."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    vocab = SkillVocabulary(min_count=data["min_count"])
    vocab.vocabulary_ = list(data["vocabulary"])
    vocab._index = {s: i for i, s in enumerate(vocab.vocabulary_)}
    vocab._is_fitted = True
    return vocab


def vocabulary_from_list(skills: Sequence[str], min_count: int = 3) -> SkillVocabulary:
    """Rebuild a vocabulary from a saved skill list (used when loading a checkpoint)."""
    vocab = SkillVocabulary(min_count=min_count)
    vocab.vocabulary_ = list(skills)
    vocab._index = {s: i for i, s in enumerate(vocab.vocabulary_)}
    vocab._is_fitted = True
    return vocab


def load_demo_pairs(path: str | Path = DEMO_PAIRS_PATH) -> list[PairExample]:
    """Person 1's clearly synthetic demo pairs (strong / partial / weak). Smoke tests only."""
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    return [PairExample.from_record(r) for r in records]


# --------------------------------------------------------------------------- numeric features
def pair_numeric_features(job_skills, candidate_skills, job_exp, candidate_exp, vocab: SkillVocabulary) -> dict[str, float]:
    """Person 1's numeric feature block for one pair (NaN = unknown), skills resolved strictly first."""
    job_c, _ = canonical_skills(job_skills)
    cand_c, _ = canonical_skills(candidate_skills)
    overlap = skill_overlap_features(job_c, cand_c, vocab)
    return build_numeric_feature_vector(
        overlap["overlap_required"], overlap["n_missing_required"],
        overlap["n_job_skills"], overlap["n_candidate_skills"],
        exp_compat(_clean_years(candidate_exp), _clean_years(job_exp)),
        _clean_years(candidate_exp), _clean_years(job_exp),
    )


def checkpoint_compatibility_numeric_features(
    job_skills, candidate_skills, job_exp, candidate_exp, vocab: SkillVocabulary
) -> dict[str, float]:
    """Reproduce the tuned checkpoint's pre-fix training-time numeric feature semantics.

    Overlap features remain restricted to the saved vocabulary. Skill counts include every
    unique resolved canonical skill, including rare/out-of-vocabulary skills, as in the
    checkpoint's training snapshot. Unresolved strings are not counted.
    """
    job_c, _ = canonical_skills(job_skills)
    cand_c, _ = canonical_skills(candidate_skills)
    overlap = skill_overlap_features(job_c, cand_c, vocab)
    candidate_years = _clean_years(candidate_exp)
    job_years = _clean_years(job_exp)
    return build_numeric_feature_vector(
        overlap["overlap_required"], overlap["n_missing_required"],
        len(job_c), len(cand_c),
        exp_compat(candidate_years, job_years),
        candidate_years, job_years,
    )


def _clean_years(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError("experience must be a number or None")
    value = float(value)
    if math.isnan(value):
        return None
    if value < 0 or value > MAX_EXPERIENCE_YEARS:
        raise ValueError(f"experience must be between 0 and {MAX_EXPERIENCE_YEARS:g} years")
    return value


class NumericPreprocessor:
    """Median-impute, standardise and flag missing values. Fit on the training split only.

    Output columns: the 7 numeric features (standardised) followed by one 0/1 "was missing"
    indicator for each feature in NAN_ABLE_FEATURES (10 columns, NUMERIC_DIM).
    """

    def __init__(self):
        self.median_: list[float] | None = None
        self.mean_: list[float] | None = None
        self.std_: list[float] | None = None

    @property
    def fitted(self) -> bool:
        return self.median_ is not None

    def fit(self, raw: np.ndarray) -> "NumericPreprocessor":
        raw = np.asarray(raw, dtype=float)
        if raw.ndim != 2 or raw.shape[1] != len(NUMERIC_FEATURES):
            raise ValueError(f"expected shape (N, {len(NUMERIC_FEATURES)}), got {raw.shape}")
        median = np.array([np.nanmedian(c) if np.isfinite(c).any() else 0.0 for c in raw.T])
        filled = np.where(np.isnan(raw), median, raw)
        mean = filled.mean(axis=0) if len(filled) else np.zeros(raw.shape[1])
        std = filled.std(axis=0) if len(filled) else np.ones(raw.shape[1])
        std = np.where(std < 1e-8, 1.0, std)
        self.median_, self.mean_, self.std_ = median.tolist(), mean.tolist(), std.tolist()
        return self

    def transform(self, raw: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("NumericPreprocessor must be fitted on the training split first")
        raw = np.asarray(raw, dtype=float)
        if raw.ndim != 2 or raw.shape[1] != len(NUMERIC_FEATURES):
            raise ValueError(f"expected shape (N, {len(NUMERIC_FEATURES)}), got {raw.shape}")
        nan = np.isnan(raw)
        filled = np.where(nan, np.array(self.median_), raw)
        scaled = (filled - np.array(self.mean_)) / np.array(self.std_)
        flags = np.stack([nan[:, NUMERIC_FEATURES.index(f)] for f in NAN_ABLE_FEATURES], axis=1).astype(float)
        out = np.concatenate([scaled, flags], axis=1).astype(np.float32)
        assert out.shape[1] == NUMERIC_DIM
        return out

    def to_dict(self) -> dict:
        return {"features": list(NUMERIC_FEATURES), "median": self.median_, "mean": self.mean_, "std": self.std_}

    @classmethod
    def from_dict(cls, data: dict) -> "NumericPreprocessor":
        if list(data["features"]) != list(NUMERIC_FEATURES):
            raise ValueError("preprocessor was fitted on a different feature list")
        pre = cls()
        pre.median_, pre.mean_, pre.std_ = list(data["median"]), list(data["mean"]), list(data["std"])
        return pre


# --------------------------------------------------------------------------- encoding
@dataclass
class EncodedPairs:
    """Pairs turned into index sequences and raw (un-preprocessed) numeric features."""

    pair_ids: list[str]
    job_idx: list[list[int]]
    cand_idx: list[list[int]]
    numeric_raw: np.ndarray            # (N, 7), NaN = unknown
    labels: np.ndarray                 # (N,), NaN = unlabeled
    unmapped_job: list[list[str]] = field(default_factory=list)
    unmapped_cand: list[list[str]] = field(default_factory=list)
    truncated: list[bool] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.pair_ids)


def encode_pairs(
    examples: Iterable[PairExample],
    vocab: SkillVocabulary,
    max_skills: int = 32,
    *,
    numeric_feature_fn: Callable[..., dict[str, float]] = pair_numeric_features,
) -> EncodedPairs:
    """Encode skill sequences and numeric features using the selected feature contract."""
    index = {s: i for i, s in enumerate(vocab.vocabulary_)}
    ids, jobs, cands, nums, labels, uj, uc, trunc = [], [], [], [], [], [], [], []
    for ex in examples:
        j, ujx, tj = skills_to_indices(ex.job_skills, index, max_skills)
        c, ucx, tc = skills_to_indices(ex.candidate_skills, index, max_skills)
        feats = numeric_feature_fn(
            ex.job_skills, ex.candidate_skills, ex.job_exp_years, ex.candidate_exp_years, vocab
        )
        ids.append(ex.pair_id); jobs.append(j); cands.append(c)
        nums.append([feats[name] for name in NUMERIC_FEATURES])
        labels.append(float("nan") if ex.label is None else float(ex.label))
        uj.append(ujx); uc.append(ucx); trunc.append(tj or tc)
    return EncodedPairs(ids, jobs, cands, np.array(nums, dtype=float).reshape(-1, len(NUMERIC_FEATURES)),
                        np.array(labels, dtype=float), uj, uc, trunc)


class PairDataset(Dataset):
    """Torch Dataset over encoded pairs, with the numeric block already preprocessed."""

    def __init__(self, encoded: EncodedPairs, preprocessor: NumericPreprocessor):
        self.encoded = encoded
        self.numeric = preprocessor.transform(encoded.numeric_raw)

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, i: int) -> dict:
        e = self.encoded
        return {"job_idx": e.job_idx[i], "cand_idx": e.cand_idx[i],
                "numeric": self.numeric[i], "label": e.labels[i]}


def collate(items: Sequence[dict]) -> dict[str, torch.Tensor]:
    """Pad a list of examples to the longest skill list in the batch and build the masks."""
    job_idx, job_mask = pad_sequences([it["job_idx"] for it in items])
    cand_idx, cand_mask = pad_sequences([it["cand_idx"] for it in items])
    return {
        "job_idx": job_idx, "job_mask": job_mask, "cand_idx": cand_idx, "cand_mask": cand_mask,
        "numeric": torch.tensor(np.stack([it["numeric"] for it in items]), dtype=torch.float32),
        "label": torch.tensor([it["label"] for it in items], dtype=torch.float32),
    }


def make_loader(dataset: PairDataset, batch_size: int, shuffle: bool = False, seed: int = 42) -> DataLoader:
    """DataLoader with a seeded shuffle so the batch order is reproducible."""
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=gen, collate_fn=collate)


def fit_preprocessor(train_encoded: EncodedPairs) -> NumericPreprocessor:
    """Fit the numeric preprocessor on TRAINING pairs only."""
    return NumericPreprocessor().fit(train_encoded.numeric_raw)
