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
    ("strong_01", 1.0, 1.0),    # 4/4 encodable skills, 4y vs 3y requirement
    ("strong_02", 1.0, 1.0),    # 3/3 encodable skills, 3y vs 2y
    ("strong_03", 1.0, 1.0),    # 4/4 encodable skills, 5y vs 4y
    ("partial_01", 0.5, -1.0),  # 2/4 encodable skills, 2y vs 3y
    ("partial_02", 2/3, 0.5),   # 2/3 encodable (Pandas rare, excluded), 2.5y vs 2y
    ("partial_03", 1.0, -1.5),  # 2/2 encodable (Django+Docker rare), 1.5y vs 3y
    ("weak_01", 0.0, -4.0),     # 0 encodable matches, 1y vs 5y
    ("weak_02", 0.0, -5.5),     # 0 encodable matches, 0.5y vs 6y
    ("weak_03", 0.0, None),     # 0 encodable matches, unknown experience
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
        assert rebuilt["vocab_skills"] == list(vocab.vocabulary_), (
            f"{record['pair_id']}: vocab_skills mismatch (ordering must be frozen)")
        assert sum(rebuilt["job_vec"]) == rebuilt["n_required"], (
            f"{record['pair_id']}: sum(job_vec) must equal model-facing n_required")
        assert sum(rebuilt["cand_vec"]) == rebuilt["n_candidate"]
        encoded_matches = sum(1 for a, b in zip(rebuilt["job_vec"], rebuilt["cand_vec"]) if a == 1 and b == 1)
        assert encoded_matches == rebuilt["n_matched"], (
            f"{record['pair_id']}: vector matches must equal model-facing n_matched")
        # Positional semantics: bit set iff that vocabulary skill appears in the list
        for i, skill in enumerate(vocab.vocabulary_):
            expected_job  = 1 if skill in set(rebuilt["job_skills"]) else 0
            expected_cand = 1 if skill in set(rebuilt["candidate_skills"]) else 0
            assert rebuilt["job_vec"][i] == expected_job, (
                f"{record['pair_id']}: job_vec[{i}] ({skill}): "
                f"expected {expected_job}, got {rebuilt['job_vec'][i]}")
            assert rebuilt["cand_vec"][i] == expected_cand, (
                f"{record['pair_id']}: cand_vec[{i}] ({skill}): "
                f"expected {expected_cand}, got {rebuilt['cand_vec'][i]}")
        # FULL matched set equals canonical intersection incl. rare skills
        assert set(rebuilt["matched"]) == {s for s in rebuilt["job_skills"] if s in set(rebuilt["candidate_skills"])}, (
            f"{record['pair_id']}: matched set mismatch")


def test_strong_01_vectors_verified_index_by_index():
    """Explicit strong_01 ground truth: React is a CANDIDATE-only skill.

    The audit claimed the job vector contained React; the reconstruction proves
    the opposite and this test pins it: job_vec[React]=0, cand_vec[React]=1.
    """
    vocab = load_vocabulary()
    record = next(r for r in _demo_records() if r["pair_id"] == "strong_01")
    rebuilt = reconstruct_demo_pair(record, vocab)
    react_index = vocab.vocabulary_.index("React")
    assert rebuilt["job_vec"][react_index] == 0, "React must NOT be set in strong_01 job_vec"
    assert rebuilt["cand_vec"][react_index] == 1, "React MUST be set in strong_01 cand_vec"
    expected_job_hot  = sorted({"Git", "JavaScript", "Python", "SQL"})
    expected_cand_hot = sorted({"Git", "JavaScript", "Python", "React", "SQL"})
    job_hot  = sorted(vocab.vocabulary_[i] for i, v in enumerate(rebuilt["job_vec"]) if v == 1)
    cand_hot = sorted(vocab.vocabulary_[i] for i, v in enumerate(rebuilt["cand_vec"]) if v == 1)
    assert job_hot == expected_job_hot
    assert cand_hot == expected_cand_hot
    assert rebuilt["overlap_ratio"] == pytest.approx(1.0, abs=1e-9)
    assert rebuilt["n_required"] == 4 and rebuilt["n_matched"] == 4


def test_missing_lists_and_dual_counters_are_consistent_across_all_pairs():
    """Single-rule regression across all nine pairs.

    For each stored record:
      * stored model-facing trio equals the rebuilt vocabulary-restricted trio;
      * stored FULL lists equal rebuilt FULL lists (rare requireds preserved);
      * stored explicit dual counters, when present, equal rebuilt dual values;
      * stored overlap equals the vocabulary-derived overlap (no rare inflation).
    """
    vocab = load_vocabulary()
    for record in _demo_records():
        rebuilt = reconstruct_demo_pair(record, vocab)
        # Model-facing trio: pair_schema.py rounds overlap_required to 6 decimals on write
        assert record["overlap_required"] == pytest.approx(round(rebuilt["overlap_ratio"], 6), abs=1e-9)
        assert record["n_matched"] == rebuilt["n_matched"]
        assert record["n_missing_required"] == rebuilt["n_missing_required"]
        # FULL lists preserved
        assert sorted(record["matched_skills"]) == sorted(rebuilt["matched"])
        assert sorted(record["missing_skills"]) == sorted(rebuilt["missing"])
        # Dual counters when stored
        if record.get("overlap_required_full") is not None:
            assert record["overlap_required_full"] == pytest.approx(rebuilt["overlap_ratio_full"], abs=1e-9)
        if record.get("n_matched_full") is not None:
            assert record["n_matched_full"] == rebuilt["n_matched_full"]
        if record.get("n_missing_full") is not None:
            assert record["n_missing_full"] == rebuilt["n_missing_full"]
        if record.get("n_required_vocab") is not None:
            assert record["n_required_vocab"] == rebuilt["n_required"]
        if record.get("n_required_full") is not None:
            assert record["n_required_full"] == rebuilt["n_required_full"]
        # Vocabulary-derived overlap equals stored model-facing overlap rounded to 6 decimals (pair_schema.py:121)
        jv, _ = vocab.encode(record["job_skills"])
        cv, _ = vocab.encode(record["candidate_skills"])
        encoded_matches = sum(1 for a, b in zip(jv, cv) if a == 1 and b == 1)
        derived = encoded_matches / sum(jv) if sum(jv) else 0.0
        assert record["overlap_required"] == pytest.approx(round(derived, 6), abs=1e-9), (
            f"{record['pair_id']}: stored overlap {record['overlap_required']} "
            f"!= round(vector-derived, 6) {round(derived, 6)}"
        )


def test_rare_required_skills_stay_visible_but_never_inflate_model_counts():
    vocab = load_vocabulary()
    record = next(r for r in _demo_records() if r["pair_id"] == "partial_02")
    rebuilt = reconstruct_demo_pair(record, vocab)
    # Model-facing rule: Pandas (rare) excluded from the denominator.
    assert rebuilt["n_required"] == 3                       # Excel, Python, SQL encodable
    assert rebuilt["n_matched"] == 2                          # Excel, SQL
    assert rebuilt["n_missing_required"] == 1                 # Python encodable-missing
    assert rebuilt["overlap_ratio"] == pytest.approx(2 / 3)
    assert rebuilt["required_outside_vocab"] == ["Pandas"]
    # FULL rule: Pandas and Python both remain visible in missing_skills.
    assert "Pandas" in rebuilt["missing"] and "Python" in rebuilt["missing"]
    assert rebuilt["n_missing_full"] == 2
    assert rebuilt["n_required_full"] == 4
    assert rebuilt["overlap_ratio_full"] == pytest.approx(0.5)
    assert rebuilt["missing_vocab"] == ["Python"]
    assert rebuilt["matched_vocab"] == ["Excel", "SQL"]
    assert "Pandas" in vocab.rare_skills
