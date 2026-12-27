"""Vocabulary loading, feature I/O and nine-demo-pair regression tests (Person 4).

The regression test reconstructs every synthetic demo pair from its stored
fields using the frozen vocabulary and Person 1's functions, then compares
against project3/data/demo/demo_pairs_SYNTHETIC.json. Mismatches are collected
into a readable report and asserted empty — Person 1's committed data is
never edited to make a test pass.
"""
import json
from pathlib import Path

import pytest

from project3.inference.errors import MatchArtifactUnavailable
from project3.inference.features_io import (
    compare_demo_pair,
    get_job,
    load_jobs_featurised,
    reconstruct_demo_pair,
)
from project3.inference.vocab_loader import (
    VOCAB_PATH,
    load_vocabulary,
    reset_cache,
    vocabulary_status,
)

DEMO_PATH = Path(__file__).resolve().parents[2] / "data" / "demo" / "demo_pairs_SYNTHETIC.json"
EXPECTED_VOCAB = ["AWS", "C#", "C++", "Communication", "Excel", "Git", "Java", "JavaScript",
                  "Node.js", "PHP", "Python", "React", "SQL", "Teamwork", "TypeScript"]


@pytest.fixture(autouse=True)
def _fresh_caches():
    reset_cache()
    yield
    reset_cache()


# ------------------------------------------------------------------ vocabulary
def test_vocabulary_loads_frozen_fifteen_skills():
    vocab = load_vocabulary()
    assert vocab.vocabulary_ == EXPECTED_VOCAB
    assert vocab.size == 15
    assert vocab._index["Python"] == EXPECTED_VOCAB.index("Python")


def test_vocabulary_status_reports_loadable():
    status = vocabulary_status()
    assert status["file_exists"] and status["loadable"] and status["size"] == 15
    assert str(VOCAB_PATH).endswith("skill_vocabulary.json")


def test_missing_vocabulary_file_raises_typed_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr("project3.inference.vocab_loader.VOCAB_PATH", tmp_path / "nope.json")
    reset_cache()
    with pytest.raises(MatchArtifactUnavailable, match="not found"):
        load_vocabulary()


def test_corrupt_vocabulary_file_raises_typed_unavailable(tmp_path, monkeypatch):
    bad = tmp_path / "vocab.json"
    bad.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr("project3.inference.vocab_loader.VOCAB_PATH", bad)
    reset_cache()
    with pytest.raises(MatchArtifactUnavailable, match="unreadable"):
        load_vocabulary()


def test_malformed_vocabulary_payload_raises_typed_unavailable(tmp_path, monkeypatch):
    bad = tmp_path / "vocab.json"
    bad.write_text(json.dumps({"min_count": 3}), encoding="utf-8")  # vocabulary key missing
    monkeypatch.setattr("project3.inference.vocab_loader.VOCAB_PATH", bad)
    reset_cache()
    with pytest.raises(MatchArtifactUnavailable, match="malformed"):
        load_vocabulary()


# ------------------------------------------------------------------ job table
def test_job_table_loads_three_hundred_rows():
    df = load_jobs_featurised()
    assert len(df) == 300


def test_get_job_returns_train_split_fields_for_known_posting():
    job = get_job("2091130")
    assert job is not None
    assert job["split"] == "train"
    assert isinstance(job["job_skills"], list) and job["job_skills"]
    assert len(job["job_vec"]) == 15
    assert job["job_exp_years"] is None or isinstance(job["job_exp_years"], float)


def test_get_job_returns_none_for_unknown_posting():
    assert get_job("does_not_exist") is None


# ------------------------------------------------------------------ nine demo pairs
def _demo_records():
    return json.loads(DEMO_PATH.read_text(encoding="utf-8"))


def test_demo_file_exists_with_nine_synthetic_pairs():
    records = _demo_records()
    assert len(records) == 9
    assert all(r["is_synthetic"] for r in records)
    assert all(r["candidate_id"].startswith("SYNTHETIC_") for r in records)
    assert all(r["job_id"].startswith("demo_job_") for r in records)
    assert all(r["label_source"] == "synthetic_demo" for r in records)


def test_reconstructed_demo_pairs_match_stored_values():
    """Full regression: every stored numeric field and list must match the rebuild.

    compare_demo_pair now checks: overlap_required, n_matched, n_missing_required,
    exp_compat (scalars); matched_skills, missing_skills, job_skills,
    candidate_skills (lists); and cross-validates job_vec/cand_vec against the
    matched/missing lists. An empty problems list means perfect agreement.
    Person 1's committed data is never modified to satisfy this test.
    """
    vocab = load_vocabulary()
    problems: list[str] = []
    per_pair: list[str] = []
    for record in _demo_records():
        rebuilt = reconstruct_demo_pair(record, vocab)
        diffs = compare_demo_pair(record, rebuilt)
        problems.extend(diffs)
        per_pair.append(f"{record['pair_id']}: "
                        + ("PASS" if not diffs else "MISMATCH " + "; ".join(diffs)))
    report = "\n".join(per_pair)
    assert problems == [], f"demo-pair reconstruction mismatches:\n{report}"


@pytest.mark.parametrize("pair_id,expected_overlap,expected_compat", [
    ("strong_01", 1.0, 1.0),    # 4/4 skills, 4y vs 3y requirement
    ("strong_02", 1.0, 1.0),    # 3/3 skills, 3y vs 2y
    ("strong_03", 1.0, 1.0),    # 4/4 skills, 5y vs 4y
    ("partial_01", 0.5, -1.0),  # 2/4 skills, 2y vs 3y
    ("partial_02", 0.5, 0.5),   # 2/4 skills, 2.5y vs 2y
    ("partial_03", 0.5, -1.5),  # 2/4 skills, 1.5y vs 3y
    ("weak_01", 0.0, -4.0),     # 0/5 skills, 1y vs 5y
    ("weak_02", 0.0, -5.5),     # 0/4 skills, 0.5y vs 6y
    ("weak_03", 0.0, None),     # 0/3 skills, unknown experience
])
def test_each_demo_pair_reconstruction_values(pair_id, expected_overlap, expected_compat):
    vocab = load_vocabulary()
    record = next(r for r in _demo_records() if r["pair_id"] == pair_id)
    rebuilt = reconstruct_demo_pair(record, vocab)
    assert rebuilt["overlap_ratio"] == pytest.approx(expected_overlap, abs=1e-9)
    if expected_compat is None:
        assert rebuilt["exp_compat"] is None
    else:
        assert rebuilt["exp_compat"] == pytest.approx(expected_compat, abs=1e-9)
    assert rebuilt["n_matched"] == record["n_matched"]
    assert rebuilt["n_missing_required"] == record["n_missing_required"]


def test_reconstructed_vectors_use_frozen_vocabulary_indices():
    vocab = load_vocabulary()
    in_vocab = set(vocab.vocabulary_)
    for record in _demo_records():
        rebuilt = reconstruct_demo_pair(record, vocab)
        assert len(rebuilt["job_vec"]) == len(rebuilt["cand_vec"]) == 15, (
            f"{record['pair_id']}: expected 15-element vectors")
        # vocab_skills must be present and match the frozen vocabulary
        assert rebuilt["vocab_skills"] == list(vocab.vocabulary_), (
            f"{record['pair_id']}: vocab_skills mismatch")
        # Bit-count invariant: sum equals number of job/candidate skills in vocabulary
        assert sum(rebuilt["job_vec"]) == sum(1 for s in rebuilt["job_skills"] if s in in_vocab), (
            f"{record['pair_id']}: job_vec sum mismatch")
        assert sum(rebuilt["cand_vec"]) == sum(1 for s in rebuilt["candidate_skills"] if s in in_vocab), (
            f"{record['pair_id']}: cand_vec sum mismatch")
        # Positional cross-check: position i is 1 iff vocab.vocabulary_[i] is in the
        # respective normalised skill set
        for i, skill in enumerate(vocab.vocabulary_):
            expected_job  = 1 if skill in set(rebuilt["job_skills"]) else 0
            expected_cand = 1 if skill in set(rebuilt["candidate_skills"]) else 0
            assert rebuilt["job_vec"][i] == expected_job, (
                f"{record['pair_id']}: job_vec[{i}] ({skill}): "
                f"expected {expected_job}, got {rebuilt['job_vec'][i]}")
            assert rebuilt["cand_vec"][i] == expected_cand, (
                f"{record['pair_id']}: cand_vec[{i}] ({skill}): "
                f"expected {expected_cand}, got {rebuilt['cand_vec'][i]}")
        # matched set equals vocabulary-normalised intersection of the two skill lists
        assert set(rebuilt["matched"]) == {s for s in rebuilt["job_skills"] if s in set(rebuilt["candidate_skills"])}, (
            f"{record['pair_id']}: matched set mismatch")


def test_missing_lists_include_rare_required_skills_honestly():
    vocab = load_vocabulary()
    record = next(r for r in _demo_records() if r["pair_id"] == "partial_02")
    rebuilt = reconstruct_demo_pair(record, vocab)
    # partial_02 job requires Python, SQL, Excel, Pandas.
    # candidate provides SQL, Excel only.
    # Missing required skills: Python (in vocabulary, not supplied) + Pandas (rare, excluded from encoding)
    assert "Pandas" in rebuilt["missing"]
    assert "Python" in rebuilt["missing"]
    assert "SQL" in rebuilt["matched"]
    assert "Excel" in rebuilt["matched"]
    assert "Pandas" in vocab.rare_skills
