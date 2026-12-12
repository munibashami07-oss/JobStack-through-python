"""Map free-text skill names to the Project 1 canonical vocabulary (Person 4).

The vocabulary is reused from `src.transformation.extract_skills.SKILL_DICTIONARY`
(canonical name -> aliases), so candidate and job skills use exactly the same names as the
database. Lookup order for one skill text:
  1. exact match (case-insensitive, spaces collapsed) on a canonical name or alias
  2. punctuation-insensitive match ("Node JS", "scikit learn", "ui ux")
  3. otherwise it is UNKNOWN: kept as the user's text (never invented or guessed) and reported.
"""

from __future__ import annotations

import re
from typing import Optional

from src.transformation.extract_skills import SKILL_DICTIONARY


def _key(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _compact(text: str) -> str:
    """'Node.js', 'node js', 'NodeJS' -> 'nodejs' (keeps + and # so C++ / C# stay distinct)."""
    return re.sub(r"[^a-z0-9+#]", "", text.lower())


def build_indexes(skill_dictionary: dict[str, list[str]] = SKILL_DICTIONARY):
    """Return (exact_index, compact_index). Canonical names win over aliases on conflict."""
    exact, compact = {}, {}
    for canonical in skill_dictionary:
        exact[_key(canonical)] = canonical
        compact.setdefault(_compact(canonical), canonical)
    for canonical, aliases in skill_dictionary.items():
        for alias in aliases:
            exact.setdefault(_key(alias), canonical)
            compact.setdefault(_compact(alias), canonical)
    return exact, compact


_EXACT, _COMPACT = build_indexes()
CANONICAL_SKILLS = frozenset(SKILL_DICTIONARY)


def normalize_skill(raw: str) -> Optional[str]:
    """Canonical name for one skill text, or None if it is not in the vocabulary."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    return _EXACT.get(_key(raw)) or _COMPACT.get(_compact(raw)) or None


def normalize_skills(raw_skills: list[str]) -> tuple[list[str], list[str]]:
    """Return (normalized, unknown).

    normalized : canonical names for known skills, the user's own text for unknown ones,
                 de-duplicated (case-insensitive), original order kept.
    unknown    : the subset of `normalized` that is not in the canonical vocabulary.
    """
    normalized, unknown, seen = [], [], set()
    for raw in raw_skills:
        canonical = normalize_skill(raw)
        value = canonical if canonical else " ".join(str(raw).split())
        if not value or value.casefold() in seen:
            continue
        seen.add(value.casefold())
        normalized.append(value)
        if canonical is None:
            unknown.append(value)
    return normalized, unknown
