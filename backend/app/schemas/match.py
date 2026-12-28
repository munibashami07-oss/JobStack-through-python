"""Pydantic schemas for match prediction routes.

Re-exports Person 4's inference schemas to maintain single source of truth.
All validation logic, field constraints and documentation live in
project3.inference.schemas. The backend routes use these schemas directly.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure project3 is importable
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Re-export all schemas from Person 4's inference package
from project3.inference.schemas import (
    ContributingFeature,
    Direction,
    ErrorResponse,
    ExperienceDetail,
    LIMITATIONS,
    MatchEvaluation,
    MatchHealth,
    MatchModelInfo,
    MatchPredictRequest,
    MatchPredictResponse,
    ModelBlock,
    Provenance,
    SCORE_SEMANTICS,
)

__all__ = [
    "MatchPredictRequest",
    "MatchPredictResponse",
    "MatchHealth",
    "MatchModelInfo",
    "MatchEvaluation",
    "ContributingFeature",
    "ExperienceDetail",
    "ModelBlock",
    "Provenance",
    "ErrorResponse",
    "Direction",
    "SCORE_SEMANTICS",
    "LIMITATIONS",
]
