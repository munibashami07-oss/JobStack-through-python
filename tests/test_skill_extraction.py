"""Tests for Step 2: Skill Extraction (Person 2).

These tests verify simple string-matching skill extraction using ordinary pytest assertions.
"""

import pandas as pd
import pytest

from src.transformation.extract_skills import (
    SKILL_DICTIONARY,
    add_extracted_skills_column,
    extract_skills_from_text,
)


def test_extract_multiple_skills():
    """Verify that multiple skills can be extracted from a single description."""
    text = (
        "We are looking for a Software Engineer proficient in Python, SQL, and Pandas. "
        "The candidate must have strong communication skills and be a good team player."
    )
    result = extract_skills_from_text(text)
    assert result == ["Communication", "Pandas", "Python", "SQL", "Teamwork"]


def test_extract_no_recognized_skills():
    """Verify that a description with no matching skills returns an empty list []."""
    text = "We are seeking a commercial delivery driver with a clean driving record."
    result = extract_skills_from_text(text)
    assert result == []


def test_extract_skills_empty_or_none():
    """Verify that None, empty string, or whitespace returns an empty list without crashing."""
    assert extract_skills_from_text(None) == []
    assert extract_skills_from_text("") == []
    assert extract_skills_from_text("     ") == []


def test_word_boundary_prevents_false_positives():
    """Verify that 'Java' is NOT falsely matched when the text only mentions 'JavaScript'."""
    text = "Must have deep knowledge of JavaScript and React."
    result = extract_skills_from_text(text)

    # 'JavaScript' and 'React' should be detected, but 'Java' must NOT be detected
    assert "JavaScript" in result
    assert "React" in result
    assert "Java" not in result


def test_case_insensitivity():
    """Verify that skill matching works regardless of letter casing."""
    text = "Required experience: pYtHoN, SqL, ExCeL, and TeAmWoRk."
    result = extract_skills_from_text(text)
    assert result == ["Excel", "Python", "SQL", "Teamwork"]


def test_core_required_skills_in_dictionary():
    """Verify that all core required skills exist in SKILL_DICTIONARY."""
    required = [
        "Python",
        "SQL",
        "Java",
        "JavaScript",
        "React",
        "Excel",
        "Pandas",
        "Communication",
        "Teamwork",
    ]
    for skill in required:
        assert skill in SKILL_DICTIONARY
        # Verify that extracting text containing that skill works
        matched = extract_skills_from_text(f"Must have experience with {skill}.")
        assert skill in matched


def test_add_extracted_skills_column():
    """Verify adding the extracted_skills column to a pandas DataFrame."""
    df = pd.DataFrame([
        {
            "posting_id": "1",
            "title": "Backend Engineer",
            "cleaned_description": "We build scalable APIs using Python and Docker.",
        },
        {
            "posting_id": "2",
            "title": "Office Clerical Assistant",
            "cleaned_description": "General office duties and filing documents.",
        },
    ])

    df_out = add_extracted_skills_column(df)

    assert "extracted_skills" in df_out.columns
    assert df_out["extracted_skills"].iloc[0] == ["Docker", "Python"]
    assert df_out["extracted_skills"].iloc[1] == []


# ---------------------------------------------------------------------------
# Tests for the extended dictionary, title/tags search and evidence
# ---------------------------------------------------------------------------

from src.transformation.extract_skills import extract_skills_with_evidence


def test_node_and_react_js_do_not_trigger_javascript():
    """'js' alias must not match inside Node.js / React.js."""
    result = extract_skills_from_text("Node.js and React.js developer")
    assert "Node.js" in result and "React" in result
    assert "JavaScript" not in result
    assert "JavaScript" in extract_skills_from_text("Strong JS skills")


def test_excel_verb_is_not_the_skill():
    """'excel in this role' is a verb, 'Excel' the tool."""
    assert "Excel" not in extract_skills_from_text("We want people who excel in this role.")
    assert "Excel" in extract_skills_from_text("Advanced Excel required.")


def test_business_and_frontend_skills_found():
    assert extract_skills_from_text("HTML, CSS and Angular") == ["Angular", "CSS", "HTML"]
    assert "Customer Service" in extract_skills_from_text("Customer service representative")
    assert "SEO" in extract_skills_from_text("SEO expert wanted")


def test_generic_words_are_not_skills():
    assert extract_skills_from_text("Office Clerical Assistant, general office duties") == []


def test_title_and_tags_are_searched_when_description_is_short():
    df = pd.DataFrame([{
        "posting_id": "1",
        "title": "Frontend Developer (React)",
        "tags": "['html', 'css']",
        "cleaned_description": "Join our team.",
    }])
    out = add_extracted_skills_column(df)
    assert out["extracted_skills"].iloc[0] == ["CSS", "HTML", "React"]


def test_evidence_records_field_matched_keyword_and_confidence():
    ev = extract_skills_with_evidence({
        "title": "Python Developer",
        "description": "We use Python and Docker daily.",
    })
    by_skill = {e["skill"]: e for e in ev}
    assert by_skill["Python"]["field"] == "title"
    assert by_skill["Python"]["confidence"] == "high"
    assert by_skill["Docker"]["field"] == "description"
    assert by_skill["Docker"]["confidence"] == "medium"
    assert by_skill["Docker"]["matched"] == "docker"


def test_evidence_column_is_optional():
    df = pd.DataFrame([{"title": "x", "cleaned_description": "Python"}])
    assert "skill_evidence" not in add_extracted_skills_column(df).columns
    assert "skill_evidence" in add_extracted_skills_column(df, include_evidence=True).columns
