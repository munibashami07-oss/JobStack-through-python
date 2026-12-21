"""Skill resolution, indexing, padding and masked pooling."""
import pytest
import torch

from project3.model.config import PAD_INDEX, UNK_INDEX
from project3.model.masking import (
    canonical_skills, masked_max, masked_mean, pad_sequences, resolve_skill, skills_to_indices,
)

VOCAB = {"Python": 0, "SQL": 1, "Git": 2}


@pytest.mark.parametrize("raw,expected", [
    ("python", "Python"), ("Python", "Python"), ("ReactJS", "React"), ("nodejs", "Node.js"), (" SQL ", "SQL"),
])
def test_resolves_exact_lowercase_and_alias(raw, expected):
    assert resolve_skill(raw) == expected


@pytest.mark.parametrize("raw", ["Documents", "happy customers", "Spy", "JSON", "", "   ", None, 5, []])
def test_ordinary_words_and_bad_values_do_not_resolve(raw):
    # Person 1's normaliser maps "Documents" to TypeScript and "happy" to Python by substring; we do not.
    assert resolve_skill(raw) is None


def test_canonical_skills_reports_unresolved():
    resolved, unmapped = canonical_skills(["python", "SQL", "Documents", "python"])
    assert resolved == ["Python", "SQL"] and unmapped == ["Documents"]


def test_indices_offset_unknown_and_unresolved():
    idx, unmapped, truncated = skills_to_indices(["SQL", "Python", "Docker", "Documents"], VOCAB, 10)
    # SQL -> 1+2, Python -> 0+2, Docker resolves but is out of vocabulary -> UNK, "Documents" -> UNK
    assert idx == sorted([3, 2, UNK_INDEX, UNK_INDEX])
    assert sorted(unmapped) == ["Docker", "Documents"] and truncated is False


def test_indices_are_deterministic_and_truncate():
    a = skills_to_indices(["Git", "Python", "SQL"], VOCAB, 10)[0]
    b = skills_to_indices(["SQL", "Git", "Python"], VOCAB, 10)[0]
    assert a == b
    idx, _, truncated = skills_to_indices(["Git", "Python", "SQL"], VOCAB, 2)
    assert len(idx) == 2 and truncated is True


def test_pad_sequences_shapes_and_mask():
    idx, mask = pad_sequences([[2, 3, 4], [5]])
    assert idx.shape == mask.shape == (2, 3)
    assert idx[1].tolist() == [5, PAD_INDEX, PAD_INDEX] and mask[1].tolist() == [True, False, False]


def test_pad_sequences_all_empty_still_has_one_column():
    idx, mask = pad_sequences([[], []])
    assert idx.shape == (2, 1) and not mask.any()


def test_masked_mean_ignores_padding_values():
    values = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [999.0, 999.0]]])
    mask = torch.tensor([[True, True, False]])
    assert torch.allclose(masked_mean(values, mask), torch.tensor([[2.0, 2.0]]))


def test_masked_max_ignores_padding_values():
    values = torch.tensor([[[1.0], [3.0], [999.0]]])
    mask = torch.tensor([[True, True, False]])
    assert masked_max(values, mask).item() == 3.0


def test_empty_sets_give_zeros_not_nan():
    values = torch.randn(2, 3, 4)
    mask = torch.zeros(2, 3, dtype=torch.bool)
    assert torch.equal(masked_mean(values, mask), torch.zeros(2, 4))
    assert torch.equal(masked_max(values, mask), torch.zeros(2, 4))
