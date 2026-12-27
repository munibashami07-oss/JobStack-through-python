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


# ---------------------------------------------------------------------------
# MODEL-FACING (vocabulary-restricted) overlap — the single documented rule
# ---------------------------------------------------------------------------

def test_restrict_to_vocab_splits_rare_and_encodable(fitted_vocab):
    # Engineer a vocabulary that excludes the rare skills Django/Pandas/SQL.
    # NOTE: fit() de-duplicates each input list before counting, so repeated
    # skills must be spread across separate lists to reach min_count.
    fitted_vocab.min_count = 2
    fitted_vocab.fit([["Python"], ["Python"], ["React"], ["React"],
                      ["Django"], ["Pandas"], ["SQL"]])
    in_vocab, outside = fitted_vocab.restrict_to_vocab(["Python", "Django", "React"])
    assert in_vocab == ["Python", "React"]
    assert outside == ["Django"]


def test_skill_overlap_model_excludes_rare_required_skills(fitted_vocab):
    """Rare required skills must NOT inflate the model-facing denominator."""
    # Same per-list de-duplication rule as above: duplicates across lists.
    fitted_vocab.min_count = 2
    fitted_vocab.fit([["Python"], ["Python"], ["React"], ["React"],
                      ["Django"], ["Pandas"], ["SQL"]])
    # Counts: Python=2, React=2, SQL/Django/Pandas=1 -> vocabulary {Python, React}
    job   = ["Python", "SQL", "Django"]      # encodable required: Python only
    cand  = ["Python", "React"]
    model = fitted_vocab.skill_overlap_model(job, cand)
    assert model["n_required"] == 1                      # only Python is encodable
    assert model["n_matched"] == 1
    assert model["n_candidate"] == 2                      # Python + React
    assert model["overlap_ratio"] == pytest.approx(1.0)    # 1/1 encodable matched
    assert model["missing"] == []
    assert sorted(model["required_outside_vocab"]) == ["Django", "SQL"]
    # FULL overlap still counts every canonical required skill (3 required):
    full = fitted_vocab.skill_overlap(job, cand)
    assert full["n_required"] == 3
    assert full["overlap_ratio"] == pytest.approx(1 / 3)
    assert sorted(full["missing"]) == ["Django", "SQL"]


def test_skill_overlap_model_empty_or_unknown_inputs(fitted_vocab):
    assert fitted_vocab.skill_overlap_model([], ["Python"])["overlap_ratio"] == 0.0
    assert fitted_vocab.skill_overlap_model(["Python"], [])["overlap_ratio"] == 0.0
    assert fitted_vocab.skill_overlap_model(["Haskell"], ["Haskell"])["overlap_ratio"] == 0.0
    assert fitted_vocab.skill_overlap_model([], [])["n_required"] == 0
