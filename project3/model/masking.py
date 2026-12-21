"""Skill-sequence utilities: resolving names, indexing, padding and masked pooling (Person 2).

Index convention (config.py): 0 = PAD, 1 = UNK, vocabulary skill i -> i + 2.
A mask is True where a real skill sits and False on padding. Every pooling function here ignores
masked positions completely, so padding can never change a score.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import torch

from project3.features.skill_vocab import SKILL_ALIASES, normalise_skill
from project3.model.config import PAD_INDEX, SKILL_OFFSET, UNK_INDEX


def resolve_skill(raw) -> str | None:
    """Canonical skill name for `raw`, or None if it cannot be resolved with confidence.

    Uses Person 1's normaliser but ignores its last "substring of an alias" rule: that rule maps
    ordinary words to skills (for example "Documents" -> TypeScript because it contains "ts",
    "happy" -> Python because it contains "py"). Exact, case-insensitive and exact-alias matches only.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None
    canonical, path = normalise_skill(raw)
    if canonical is None:
        return None
    if path == "alias" and raw.strip().lower() not in SKILL_ALIASES:
        return None
    return canonical


def canonical_skills(raw_skills: Iterable) -> tuple[list[str], list[str]]:
    """(sorted unique canonical names, raw strings that could not be resolved)."""
    resolved: set[str] = set()
    unmapped: list[str] = []
    for raw in raw_skills:
        name = resolve_skill(raw)
        if name is None:
            unmapped.append(raw if isinstance(raw, str) else repr(raw))
        else:
            resolved.add(name)
    return sorted(resolved), unmapped


def skills_to_indices(skills: Iterable, vocab_index: dict[str, int], max_len: int) -> tuple[list[int], list[str], bool]:
    """Turn a skill list into model indices.

    Returns (indices, unmapped, truncated). A skill that resolves but is not in the vocabulary, and a
    string that cannot be resolved at all, each become one UNK index and are listed in `unmapped`
    (never dropped silently). Indices are sorted, so the same skills always give the same sequence,
    and the list is cut to `max_len` (truncated=True when that happens).
    """
    canonical, unresolved = canonical_skills(skills)
    indices: list[int] = []
    unmapped: list[str] = list(unresolved)
    for name in canonical:
        if name in vocab_index:
            indices.append(vocab_index[name] + SKILL_OFFSET)
        else:
            indices.append(UNK_INDEX)
            unmapped.append(name)
    indices.extend([UNK_INDEX] * len(unresolved))
    indices.sort()
    truncated = len(indices) > max_len
    return indices[:max_len], unmapped, truncated


def pad_sequences(sequences: Sequence[Sequence[int]], max_len: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad to a common length. Returns (indices LongTensor [B, L], mask BoolTensor [B, L])."""
    longest = max((len(s) for s in sequences), default=0)
    length = max(1, longest if max_len is None else max(max_len, 1))
    idx = torch.full((len(sequences), length), PAD_INDEX, dtype=torch.long)
    mask = torch.zeros((len(sequences), length), dtype=torch.bool)
    for row, seq in enumerate(sequences):
        n = min(len(seq), length)
        if n:
            idx[row, :n] = torch.tensor(list(seq[:n]), dtype=torch.long)
            mask[row, :n] = True
    return idx, mask


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over the real positions of [B, L, D]; an empty set gives zeros."""
    m = mask.unsqueeze(-1).to(values.dtype)
    total = (values * m).sum(dim=1)
    count = m.sum(dim=1).clamp(min=1.0)
    return total / count


def masked_max(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Max over the real positions of [B, L, D]; an empty set gives zeros."""
    neg = torch.finfo(values.dtype).min
    filled = values.masked_fill(~mask.unsqueeze(-1), neg)
    out = filled.max(dim=1).values
    has_any = mask.any(dim=1, keepdim=True)
    return torch.where(has_any, out, torch.zeros_like(out))
