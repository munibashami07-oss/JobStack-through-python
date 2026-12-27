"""Configuration for the Project 3 matching model (Person 2).

Everything that defines the architecture or the training run lives here, as plain dataclasses that
convert to and from JSON-friendly dicts. The model-design report, the checkpoint and the Optuna
objective (Person 3) all use these, so a search over layer sizes, dropout, embedding size and so on
needs no code changes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from project3.features.config import REPO_ROOT

SCHEMA_VERSION = "p3-model-1"

# Index convention for skill sequences (see masking.py)
PAD_INDEX = 0   # padding: never influences the score
UNK_INDEX = 1   # a skill that is not in the vocabulary
SKILL_OFFSET = 2  # vocabulary skill i is stored as index i + SKILL_OFFSET

# Person 1's numeric feature block (reports/project3/feature_specification.md), in this order.
NUMERIC_FEATURES = [
    "f_overlap_required", "f_n_missing_required", "f_n_job_skills", "f_n_candidate_skills",
    "f_exp_compat", "f_candidate_exp_years", "f_job_exp_years",
]
# These three can be unknown (NaN); each gets a "was missing" indicator column.
NAN_ABLE_FEATURES = ["f_exp_compat", "f_candidate_exp_years", "f_job_exp_years"]
NUMERIC_DIM = len(NUMERIC_FEATURES) + len(NAN_ABLE_FEATURES)

MODEL_DIR = REPO_ROOT / "models" / "project3"
REPORT_DIR = REPO_ROOT / "reports" / "project3" / "model"
VOCAB_PATH = REPO_ROOT / "project3" / "data" / "processed" / "skill_vocabulary.json"
JOBS_PATH = REPO_ROOT / "project3" / "data" / "processed" / "jobs_featurised.csv"
DEMO_PAIRS_PATH = REPO_ROOT / "project3" / "data" / "demo" / "demo_pairs_SYNTHETIC.json"

ACTIVATIONS = ("relu", "gelu", "tanh")
NORMS = ("none", "layer", "batch")
POOLINGS = ("mean", "max")
SCHEDULERS = ("none", "plateau", "cosine")
CLASS_WEIGHTS = ("none", "balanced")


class _DictMixin:
    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for key, value in out.items():
            if isinstance(value, tuple):
                out[key] = list(value)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]):
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
        kwargs = dict(data)
        if "hidden_sizes" in kwargs:
            kwargs["hidden_sizes"] = tuple(kwargs["hidden_sizes"])
        return cls(**kwargs)


@dataclass
class ModelConfig(_DictMixin):
    """Architecture settings. `vocab_size` is the number of real skills (without PAD/UNK)."""

    vocab_size: int
    embedding_dim: int = 16
    pooling: str = "mean"            # how a skill set becomes one vector: mean | max
    hidden_sizes: tuple = (32, 16)   # scoring-head layer sizes
    activation: str = "relu"         # relu | gelu | tanh
    dropout: float = 0.2
    norm: str = "none"               # none | layer | batch  (inside the scoring head)
    use_skill_embeddings: bool = True   # ablation switch: skill embeddings on/off
    use_numeric: bool = True            # ablation switch: numeric feature block on/off
    numeric_dim: int = NUMERIC_DIM
    shared_encoder: bool = True      # one embedding table for job and candidate skills
    max_skills: int = 32             # longer skill lists are truncated (reported, never silent)

    def __post_init__(self):
        if self.vocab_size < 0:
            raise ValueError("vocab_size must be >= 0")
        if self.embedding_dim < 1:
            raise ValueError("embedding_dim must be >= 1")
        if self.pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}")
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}")
        if self.norm not in NORMS:
            raise ValueError(f"norm must be one of {NORMS}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if any(int(h) < 1 for h in self.hidden_sizes):
            raise ValueError("hidden_sizes must be positive integers")
        if not (self.use_skill_embeddings or self.use_numeric):
            raise ValueError("at least one of use_skill_embeddings / use_numeric must be True")
        if self.max_skills < 1:
            raise ValueError("max_skills must be >= 1")
        self.hidden_sizes = tuple(int(h) for h in self.hidden_sizes)


@dataclass
class TrainConfig(_DictMixin):
    """Training-run settings; everything needed to repeat a run is stored with the checkpoint."""

    seed: int = 42
    epochs: int = 200
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    scheduler: str = "plateau"       # none | plateau | cosine
    scheduler_patience: int = 5      # plateau only: epochs without improvement before lowering lr
    scheduler_factor: float = 0.5
    grad_clip: float = 1.0           # max gradient norm; 0 disables clipping
    early_stopping_patience: int = 15
    min_delta: float = 1e-4          # smallest validation-loss drop that counts as an improvement
    class_weight: str = "none"       # none | balanced (positive-class weight from the train labels)
    device: str = "cpu"

    def __post_init__(self):
        if self.scheduler not in SCHEDULERS:
            raise ValueError(f"scheduler must be one of {SCHEDULERS}")
        if self.class_weight not in CLASS_WEIGHTS:
            raise ValueError(f"class_weight must be one of {CLASS_WEIGHTS}")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be >= 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be >= 1")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
