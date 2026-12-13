"""Tests for skill normalisation (Person 4)."""
import pytest

from project2.src.ml.job_fit.normalize_skills import CANONICAL_SKILLS, normalize_skill, normalize_skills


@pytest.mark.parametrize("raw, canonical", [
    ("python", "Python"), ("  PYTHON  ", "Python"), ("js", "JavaScript"), ("ReactJS", "React"),
    ("NodeJS", "Node.js"), ("node js", "Node.js"), ("Node.js", "Node.js"), ("scikit learn", "Scikit-learn"),
    ("sklearn", "Scikit-learn"), ("C++", "C++"), ("c#", "C#"), ("ui ux", "UI/UX"), ("Machine  Learning", "Machine Learning"),
])
def test_known_skills_and_aliases(raw, canonical):
    assert normalize_skill(raw) == canonical
    assert canonical in CANONICAL_SKILLS


def test_c_family_stays_distinct():
    assert len({normalize_skill("C++"), normalize_skill("C#"), normalize_skill("Java")}) == 3


@pytest.mark.parametrize("raw", ["Klingon", "", "   ", None, 5])
def test_unknown_or_invalid_is_none(raw):
    assert normalize_skill(raw) is None


def test_normalize_skills_dedupes_and_reports_unknown():
    normalized, unknown = normalize_skills(["python", "PYTHON", "js", "JavaScript", "Klingon", "klingon", "sql"])
    assert normalized == ["Python", "JavaScript", "Klingon", "SQL"]
    assert unknown == ["Klingon"]


def test_normalize_skills_empty():
    assert normalize_skills([]) == ([], [])
