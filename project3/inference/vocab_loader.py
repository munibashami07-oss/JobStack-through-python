"""Load the frozen Project 3 skill vocabulary exactly as documented (Person 4).

This follows verbatim the procedure published in project3/README.md and
reports/project3/feature_specification.md: read the saved JSON, rebuild the
Person 1 SkillVocabulary object in-place (vocabulary_, _index, fitted flag),
never refit on candidate or val/test data.

Failure modes are typed: a missing or unreadable vocabulary file raises
MatchArtifactUnavailable so the later HTTP layer maps it to 503 instead of
silently degrading encoding quality.
"""
from __future__ import annotations

import json
from pathlib import Path

from project3.features.skill_vocab import SkillVocabulary

from .errors import MatchArtifactUnavailable

REPO_ROOT = Path(__file__).resolve().parents[2]
VOCAB_PATH = REPO_ROOT / "project3" / "data" / "processed" / "skill_vocabulary.json"

_cache: SkillVocabulary | None = None


def reset_cache() -> None:
    """Forget the cached vocabulary (used by tests)."""
    global _cache
    _cache = None


def load_vocabulary(path: Path | str | None = None) -> SkillVocabulary:
    """Return the frozen vocabulary as a fitted SkillVocabulary.

    Parameters
    ----------
    path : optional override (tests point this at temp copies).
    """
    global _cache
    target = Path(path) if path is not None else VOCAB_PATH
    if path is None and _cache is not None:
        return _cache

    if not target.is_file():
        raise MatchArtifactUnavailable(f"Skill vocabulary file not found: {target}")
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MatchArtifactUnavailable(f"Skill vocabulary unreadable at {target}: {exc}") from exc

    try:
        vocabulary = list(data["vocabulary"])
        min_count = int(data.get("min_count", 3))
    except (KeyError, TypeError, ValueError) as exc:
        raise MatchArtifactUnavailable(f"Skill vocabulary malformed at {target}: {exc}") from exc

    # Exact documented recipe — the same object Person 1/2 use for job_vec/cand_vec.
    vocab = SkillVocabulary(min_count=min_count)
    vocab.vocabulary_ = vocabulary
    vocab._index = {s: i for i, s in enumerate(vocab.vocabulary_)}
    vocab._is_fitted = True
    # Also populate rare_skills from the saved JSON so callers can inspect them.
    if "rare_skills" in data and isinstance(data["rare_skills"], list):
        vocab._rare_skills = list(data["rare_skills"])

    if path is None:
        _cache = vocab
    return vocab


def vocabulary_status(path: Path | str | None = None) -> dict:
    """Cheap health info for the vocabulary file (never raises)."""
    target = Path(path) if path is not None else VOCAB_PATH
    status = {"path": str(target), "file_exists": target.is_file(), "loadable": False, "size": None}
    try:
        vocab = load_vocabulary(path)
        status.update(loadable=True, size=vocab.size)
    except MatchArtifactUnavailable:
        pass
    return status
