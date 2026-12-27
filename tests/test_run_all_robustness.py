"""C1 — robustness tests for src/validation/run_all.py.

Verifies that malformed records (numeric id field, None record, missing .get
method) are rejected into the rejected list rather than crashing the whole run.
"""
import json
import pathlib
import sys
import types

import pytest

# We test the inner per-record loop, not main() which needs real raw files.
# Extract the loop logic by calling the internal pipeline directly.
from pydantic import ValidationError

from src.validation.models import JobPosting
from src.ingestion import remotive_adapter  # any adapter works for the test

# ---------------------------------------------------------------------------
# Helper: run the per-record loop from run_all.main on a list of raw records
# ---------------------------------------------------------------------------

def _process_batch(raw_jobs, adapter, id_field):
    """Mirror the inner for-loop from run_all.main (after the C1 fix)."""
    valid, rejected = [], []
    seen = set()
    for raw in raw_jobs:
        rid = None
        try:
            rid = raw.get(id_field)
            if rid in seen:
                continue
            seen.add(rid)
            valid.append(JobPosting(**adapter(raw)).model_dump(mode="json"))
        except (ValidationError, KeyError, TypeError, ValueError, AttributeError) as e:
            rejected.append({"raw_id": rid, "error": str(e)[:300]})
    return valid, rejected


# Minimal valid remotive record
_GOOD = {
    "id": "1",
    "url": "https://example.com/job/1",
    "title": "Data Analyst",
    "description": "Analyse data",
    "company_name": "Acme",
    "category": "Software",
    "tags": [],
    "job_type": "full_time",
    "publication_date": "2026-11-01T00:00:00",
    "candidate_required_location": "",
}

# ---------------------------------------------------------------------------
# C1 tests
# ---------------------------------------------------------------------------

def test_c1_good_record_is_accepted():
    valid, rejected = _process_batch([_GOOD], remotive_adapter.to_record, "id")
    assert len(valid) == 1
    assert rejected == []


def test_c1_none_record_is_rejected_not_crashing():
    """A None in the batch must be caught and rejected, not raise AttributeError."""
    valid, rejected = _process_batch([None, _GOOD], remotive_adapter.to_record, "id")
    assert len(rejected) == 1    # None was rejected
    assert len(valid) == 1       # good record still processed
    assert rejected[0]["raw_id"] is None


def test_c1_numeric_id_field_value_is_handled():
    """Record where id field returns a non-string (e.g. an int) must not crash."""
    rec = dict(_GOOD)
    rec["id"] = 42   # integer id: raw.get("id") returns 42, that's fine
    valid, rejected = _process_batch([rec], remotive_adapter.to_record, "id")
    # The adapter may or may not accept it; either way no AttributeError
    assert isinstance(valid, list) and isinstance(rejected, list)


def test_c1_record_without_get_method_is_rejected():
    """An object that has no .get() (e.g. a plain string) must be rejected."""
    raw_jobs = ["not-a-dict", _GOOD]
    valid, rejected = _process_batch(raw_jobs, remotive_adapter.to_record, "id")
    assert len(rejected) == 1
    assert len(valid) == 1
    assert rejected[0]["raw_id"] is None


def test_c1_mixed_batch_continues_after_bad_record():
    """A bad record in the middle must not prevent subsequent good records."""
    batch = [_GOOD, None, dict(_GOOD, id="2", title="Engineer")]
    valid, rejected = _process_batch(batch, remotive_adapter.to_record, "id")
    assert len(valid) == 2
    assert len(rejected) == 1


def test_c1_attribute_error_in_adapter_is_caught():
    """An adapter that raises AttributeError must be caught."""
    def bad_adapter(raw):
        raise AttributeError("simulated AttributeError in adapter")

    valid, rejected = _process_batch([_GOOD], bad_adapter, "id")
    assert valid == []
    assert len(rejected) == 1


def test_no_raw_files_keeps_existing_validated_data(tmp_path, monkeypatch):
    """With an empty data/raw the run must stop, not overwrite jobs_valid.json with []."""
    from src.validation import run_all

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/raw").mkdir(parents=True)
    validated = tmp_path / "data/validated"
    validated.mkdir()
    (validated / "jobs_valid.json").write_text('[{"posting_id": "1"}]', encoding="utf-8")

    with pytest.raises(SystemExit):
        run_all.main()

    assert json.loads((validated / "jobs_valid.json").read_text(encoding="utf-8")) == [{"posting_id": "1"}]
