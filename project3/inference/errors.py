"""Typed errors for Project 3 Person 4 (inference side).

Mirrors backend/app/services/salary_service.py error design so the later HTTP
integration can reuse the same translation table:

    InvalidMatchInput      -> 422
    MatchArtifactUnavailable -> 503
    MatchPredictionError   -> 500
"""
from __future__ import annotations


class MatchServiceError(Exception):
    """Base class for every error raised by the Person 4 inference package."""


class InvalidMatchInput(MatchServiceError, ValueError):
    """The request is missing a required field or has a wrong type/value."""


class MatchArtifactUnavailable(MatchServiceError):
    """The trained matching artifact or its contract is not usable yet.

    This is the honest, expected state until Person 2 ships the model contract
    and artifact, and until Person 3 ships the selected artifact. It must map
    to HTTP 503 later, never to a fabricated score.
    """


class MatchPredictionError(MatchServiceError):
    """A future trained model failed or returned an unusable number."""
