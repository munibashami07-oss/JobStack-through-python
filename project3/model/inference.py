"""Checkpoints and the scoring interface (Person 2).

    scorer = MatchScorer.from_checkpoint("models/project3/matching_model_v1.pt")
    scorer.score({"job_skills": ["Python", "SQL"], "candidate_skills": ["Python"],
                  "job_exp_years": 2, "candidate_exp_years": 1})

The checkpoint holds the weights, the architecture/training configuration, the skill vocabulary and
the fitted numeric preprocessor, so loading it in a fresh process reproduces the exact encodings.
Checkpoints are read with torch.load(weights_only=True): only tensors and plain data, no code.

sigmoid(raw score) is a compatibility score between 0 and 1. It is NOT calibrated and NOT a
probability of being hired.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from project3.model.config import SCHEMA_VERSION, ModelConfig, TrainConfig
from project3.model.dataset import (
    NumericPreprocessor, PairDataset, PairExample, checkpoint_compatibility_numeric_features,
    collate, encode_pairs, vocabulary_from_list,
)
from project3.model.masking import canonical_skills
from project3.model.network import MatchingNetwork

MAX_SKILLS_INPUT = 200


class InvalidPairInput(ValueError):
    """The pair sent for scoring is malformed (wrong type, empty job skills, bad experience)."""


class ModelLoadError(RuntimeError):
    """The checkpoint is missing, unreadable, or from an incompatible version."""


# --------------------------------------------------------------------------- checkpoints
def save_checkpoint(path: str | Path, model: MatchingNetwork, train_config: TrainConfig,
                    preprocessor: NumericPreprocessor, vocabulary: Sequence[str], vocab_min_count: int,
                    label_info: Mapping[str, Any] | None = None, metrics: Mapping[str, Any] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "model_config": model.config.to_dict(),
        "train_config": train_config.to_dict(),
        "preprocessor": preprocessor.to_dict(),
        "vocabulary": list(vocabulary),
        "vocab_min_count": int(vocab_min_count),
        "label_info": dict(label_info or {}),
        "metrics": dict(metrics or {}),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "torch_version": str(torch.__version__),
    }
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({**meta, "model_state": state}, path)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=_json_default), encoding="utf-8")
    return path


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def load_checkpoint(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ModelLoadError(f"checkpoint not found: {path}")
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ModelLoadError(f"could not read checkpoint {path.name}: {exc}") from exc
    if ckpt.get("schema_version") != SCHEMA_VERSION:
        raise ModelLoadError(f"checkpoint schema {ckpt.get('schema_version')!r} != {SCHEMA_VERSION!r}")
    return ckpt


# --------------------------------------------------------------------------- scoring
def _validate_pair(pair: Any) -> PairExample:
    """Check the raw input BEFORE converting it, so a wrong type is rejected instead of coerced."""
    if isinstance(pair, PairExample):
        raw = {"job_skills": pair.job_skills, "candidate_skills": pair.candidate_skills,
               "job_exp_years": pair.job_exp_years, "candidate_exp_years": pair.candidate_exp_years}
    elif isinstance(pair, Mapping):
        raw = {"job_skills": pair.get("job_skills"), "candidate_skills": pair.get("candidate_skills", []),
               "job_exp_years": pair.get("job_exp_years"), "candidate_exp_years": pair.get("candidate_exp_years")}
    else:
        raise InvalidPairInput("pair must be a dict")
    if raw["candidate_skills"] is None:
        raw["candidate_skills"] = []
    for name in ("job_skills", "candidate_skills"):
        value = raw[name]
        if not isinstance(value, (list, tuple)):
            raise InvalidPairInput(f"{name} must be a list of skill names")
        if len(value) > MAX_SKILLS_INPUT:
            raise InvalidPairInput(f"{name} has more than {MAX_SKILLS_INPUT} items")
        if any(not isinstance(s, str) for s in value):
            raise InvalidPairInput(f"every entry of {name} must be a string")
    if not [s for s in raw["job_skills"] if s.strip()]:
        raise InvalidPairInput("job_skills must contain at least one skill")
    for name in ("job_exp_years", "candidate_exp_years"):
        value = raw[name]
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not np.isfinite(value) or value < 0 or value > 60):
            raise InvalidPairInput(f"{name} must be a number between 0 and 60, or null")
    if isinstance(pair, PairExample):
        return pair
    return PairExample(pair_id=str(pair.get("pair_id", "request")), job_id=str(pair.get("job_id", "request")),
                       job_skills=list(raw["job_skills"]), candidate_skills=list(raw["candidate_skills"]),
                       job_exp_years=raw["job_exp_years"], candidate_exp_years=raw["candidate_exp_years"])


class MatchScorer:
    """Loads a trained matching model once and scores candidate-job pairs. Deterministic."""

    def __init__(self, model: MatchingNetwork, preprocessor: NumericPreprocessor, vocabulary: Sequence[str],
                 vocab_min_count: int = 3, meta: Mapping[str, Any] | None = None):
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.preprocessor = preprocessor
        self.vocab = vocabulary_from_list(vocabulary, vocab_min_count)
        self.meta = dict(meta or {})

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "MatchScorer":
        ckpt = load_checkpoint(path)
        try:
            cfg = ModelConfig.from_dict(ckpt["model_config"])
            model = MatchingNetwork(cfg)
            model.load_state_dict(ckpt["model_state"])
            pre = NumericPreprocessor.from_dict(ckpt["preprocessor"])
        except Exception as exc:
            raise ModelLoadError(f"checkpoint {Path(path).name} does not match the model code: {exc}") from exc
        if len(ckpt["vocabulary"]) != cfg.vocab_size:
            raise ModelLoadError("vocabulary size and model vocab_size disagree")
        meta = {k: ckpt.get(k) for k in ("schema_version", "label_info", "metrics", "created_utc", "torch_version")}
        meta["checkpoint"] = str(path)
        return cls(model, pre, ckpt["vocabulary"], ckpt.get("vocab_min_count", 3), meta)

    # ------------------------------------------------------------------ core
    @torch.no_grad()
    def _logits(self, examples: Sequence[PairExample], batch_size: int = 256) -> tuple[np.ndarray, Any]:
        encoded = encode_pairs(
            examples,
            self.vocab,
            self.model.config.max_skills,
            numeric_feature_fn=checkpoint_compatibility_numeric_features,
        )
        ds = PairDataset(encoded, self.preprocessor)
        out = []
        for start in range(0, len(ds), batch_size):
            b = collate([ds[i] for i in range(start, min(start + batch_size, len(ds)))])
            out.append(self.model(b["job_idx"], b["job_mask"], b["cand_idx"], b["cand_mask"], b["numeric"]).numpy())
        return (np.concatenate(out) if out else np.zeros(0)), encoded

    def score_pairs(self, pairs: Sequence[Any], batch_size: int = 256) -> list[dict]:
        """Score many pairs. Each result: score, logit, matched/missing skills, unmapped skills, warnings."""
        examples = [_validate_pair(p) for p in pairs]
        logits, enc = self._logits(examples, batch_size)
        results = []
        for i, ex in enumerate(examples):
            job_c, _ = canonical_skills(ex.job_skills)
            cand_c, _ = canonical_skills(ex.candidate_skills)
            warnings = []
            if enc.unmapped_job[i] or enc.unmapped_cand[i]:
                warnings.append("some skills are not in the model vocabulary and were treated as unknown")
            if enc.truncated[i]:
                warnings.append("a skill list was longer than the model limit and was truncated")
            if not cand_c:
                warnings.append("the candidate has no recognised skills")
            results.append({
                "pair_id": ex.pair_id,
                "score": round(float(1.0 / (1.0 + np.exp(-logits[i]))), 4),
                "logit": round(float(logits[i]), 4),
                "matched_skills": sorted(set(job_c) & set(cand_c)),
                "missing_skills": sorted(set(job_c) - set(cand_c)),
                "unmapped_job_skills": enc.unmapped_job[i],
                "unmapped_candidate_skills": enc.unmapped_cand[i],
                "warnings": warnings,
            })
        return results

    def score(self, pair: Any) -> dict:
        """Score one pair (dict with job_skills, candidate_skills, optional experience years)."""
        return self.score_pairs([pair])[0]

    # ------------------------------------------------------------------ explanation hooks
    def score_with_skill_masked(self, pair: Any, skill: str, side: str = "candidate") -> float:
        """Score with one skill removed from the candidate (default) or from the job requirements.

        The skill is removed from the input, so the numeric overlap features are recomputed too.
        """
        if side not in ("candidate", "job"):
            raise ValueError("side must be 'candidate' or 'job'")
        ex = _validate_pair(pair)
        target = canonical_skills([skill])[0]
        key = "candidate_skills" if side == "candidate" else "job_skills"
        kept = [s for s in getattr(ex, key) if canonical_skills([s])[0] != target]
        changed = PairExample(**{**ex.__dict__, key: kept})
        if side == "job" and not kept:
            raise InvalidPairInput("cannot remove the only job skill")
        return self.score_pairs([changed])[0]["score"]

    def skill_contributions(self, pair: Any) -> dict:
        """Leave-one-out evidence for the score of one pair.

        matched: for each skill the candidate has AND the job requires, how much the score drops when
                 that skill is removed from the candidate (positive = the skill raised the score).
        missing: for each required skill the candidate lacks, how much the score would rise if the
                 candidate had it (a what-if).
        These describe how this model reacts to its inputs. They are not causal claims.
        """
        ex = _validate_pair(pair)
        base = self.score_pairs([ex])[0]
        job_c, _ = canonical_skills(ex.job_skills)
        cand_c, _ = canonical_skills(ex.candidate_skills)
        matched, missing = [], []
        for skill in sorted(set(job_c) & set(cand_c)):
            matched.append({"skill": skill, "delta": round(base["score"] - self.score_with_skill_masked(ex, skill), 4)})
        for skill in sorted(set(job_c) - set(cand_c)):
            added = PairExample(**{**ex.__dict__, "candidate_skills": list(ex.candidate_skills) + [skill]})
            missing.append({"skill": skill, "delta": round(self.score_pairs([added])[0]["score"] - base["score"], 4)})
        key = lambda d: -abs(d["delta"])
        return {"score": base["score"], "matched": sorted(matched, key=key), "missing": sorted(missing, key=key)}
