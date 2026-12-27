"""Tests for project3/features/skill_vocab.py"""
import pytest
from project3.features.skill_vocab import (
    normalise_skill, normalise_skill_list, SkillVocabulary,
)


# ---------------------------------------------------------------------------
# normalise_skill
# ---------------------------------------------------------------------------

def test_exact_canonical_match():
    canon, path = normalise_skill("Python")
    assert canon == "Python"
    assert path == "exact"


def test_canonical_lower():
    canon, path = normalise_skill("python")
    assert canon == "Python"
    assert path == "canonical_lower"


def test_alias_match():
    canon, path = normalise_skill("nodejs")
    assert canon == "Node.js"
    assert path == "alias"


def test_alias_match_dotnet_family_resolves_to_dotnet_canonical():
    """Project 1's SKILL_DICTIONARY defines '.NET' as its own canonical skill
    with aliases '.net', 'dotnet', 'asp.net'; every spelling must resolve to
    '.NET' and never to 'C#'."""
    for raw, expected_path in [(".net", None), (".NET", "exact"), ("dotnet", "alias"),
                                ("asp.net", "alias")]:
        canon, path = normalise_skill(raw)
        assert canon == ".NET", f"{raw!r} -> {canon!r}, expected '.NET'"
        if expected_path:
            assert path == expected_path, f"{raw!r} path {path!r} != {expected_path!r}"


def test_csharp_aliases_still_resolve_to_csharp():
    for raw in ("c sharp", "csharp", "c#", "C#"):
        canon, _ = normalise_skill(raw)
        assert canon == "C#", f"{raw!r} -> {canon!r}, expected 'C#'"


def test_dotnet_no_longer_maps_to_csharp():
    canon, _ = normalise_skill("dotnet")
    assert canon != "C#"


def test_unmapped_skill():
    canon, path = normalise_skill("Haskell")
    assert canon is None
    assert path == "unmapped"


@pytest.mark.parametrize("raw", ["Accounts", "Sports", "Happy", "Documents"])
def test_alias_is_not_matched_inside_a_word(raw):
    assert normalise_skill(raw) == (None, "unmapped")


@pytest.mark.parametrize("raw, expected", [
    ("AWS cloud services", "AWS"), ("React.js developer", "React"), (".NET Core", ".NET"),
    ("unix/linux", "Linux"), ("MS Excel (advanced)", "Excel"),
])
def test_alias_is_matched_as_a_whole_word_in_a_phrase(raw, expected):
    assert normalise_skill(raw) == (expected, "alias")


def test_empty_string_is_unmapped():
    canon, path = normalise_skill("")
    assert canon is None


def test_none_is_unmapped():
    canon, path = normalise_skill(None)
    assert canon is None


# ---------------------------------------------------------------------------
# normalise_skill_list
# ---------------------------------------------------------------------------

def test_list_resolves_and_reports_unmapped():
    resolved, unmapped = normalise_skill_list(["Python", "SQL", "Haskell", "nodejs"])
    assert "Python" in resolved
    assert "SQL" in resolved
    assert "Node.js" in resolved
    assert "Haskell" in unmapped
    assert "Haskell" not in resolved


def test_list_deduplicates():
    resolved, _ = normalise_skill_list(["Python", "python", "py"])
    assert resolved.count("Python") == 1


def test_empty_list():
    resolved, unmapped = normalise_skill_list([])
    assert resolved == []
    assert unmapped == []


# ---------------------------------------------------------------------------
# SkillVocabulary
# ---------------------------------------------------------------------------

@pytest.fixture
def fitted_vocab():
    v = SkillVocabulary(min_count=2)
    v.fit([["Python", "SQL"], ["Python", "React"], ["SQL", "Docker"], ["React", "Docker"]])
    return v


def test_vocab_fit_size(fitted_vocab):
    # Python=2, SQL=2, React=2, Docker=2 → all 4 in vocabulary
    assert fitted_vocab.size == 4


def test_vocab_min_count_excludes_rare():
    v = SkillVocabulary(min_count=3)
    v.fit([["Python", "SQL"], ["Python"], ["SQL"]])
    # Python=2, SQL=2 — both below 3, so vocabulary should be empty
    assert v.size == 0
    assert "Python" in v.rare_skills
    assert "SQL" in v.rare_skills


def test_vocab_encode_known_skill(fitted_vocab):
    vec, unmapped = fitted_vocab.encode(["Python"])
    assert sum(vec) == 1
    assert unmapped == []


def test_vocab_encode_unknown_skill_reported(fitted_vocab):
    vec, unmapped = fitted_vocab.encode(["Haskell"])
    assert sum(vec) == 0
    assert "Haskell" in unmapped


def test_vocab_encode_vector_length(fitted_vocab):
    vec, _ = fitted_vocab.encode(["Python", "SQL"])
    assert len(vec) == fitted_vocab.size


def test_vocab_not_fitted_raises():
    v = SkillVocabulary()
    with pytest.raises(RuntimeError, match="not been fitted"):
        v.encode(["Python"])


def test_vocab_skill_overlap_full(fitted_vocab):
    result = fitted_vocab.skill_overlap(["Python", "SQL"], ["Python", "SQL", "Docker"])
    assert result["overlap_ratio"] == pytest.approx(1.0)
    assert result["missing"] == []
    assert result["n_matched"] == 2


def test_vocab_skill_overlap_partial(fitted_vocab):
    result = fitted_vocab.skill_overlap(["Python", "SQL", "React"], ["Python"])
    assert result["overlap_ratio"] == pytest.approx(1 / 3)
    assert "SQL" in result["missing"]
    assert "React" in result["missing"]


def test_vocab_skill_overlap_zero(fitted_vocab):
    result = fitted_vocab.skill_overlap(["Python", "SQL"], ["Docker", "React"])
    assert result["overlap_ratio"] == pytest.approx(0.0)
    assert result["n_matched"] == 0


def test_vocab_skill_overlap_empty_job_skills(fitted_vocab):
    result = fitted_vocab.skill_overlap([], ["Python"])
    assert result["overlap_ratio"] == 0.0  # 0 required → 0 by convention
