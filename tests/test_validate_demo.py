"""Tests for src/validation/validate_demo.py (Task 3)."""
import json
import pathlib

import pytest

from src.validation.validate_demo import run, FIXTURE_PATH


def test_fixture_file_exists():
    """The bad_records fixture must exist and be valid JSON."""
    assert FIXTURE_PATH.exists(), f"Fixture missing: {FIXTURE_PATH}"
    records = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert isinstance(records, list)
    assert len(records) > 0


def test_all_fixture_records_have_required_keys():
    records = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    for rec in records:
        assert "id" in rec, f"Missing 'id' in {rec}"
        assert "record" in rec, f"Missing 'record' in {rec}"
        assert "_fixture_note" in rec, f"Missing '_fixture_note' in {rec}"


def test_fixture_records_are_labelled_test_data():
    records = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    for rec in records:
        note = rec.get("_fixture_note", "")
        assert "TEST DATA" in note.upper() or "FIXTURE" in note.upper(), (
            f"Record {rec['id']} fixture_note does not say TEST DATA: {note!r}"
        )


def test_run_produces_report(tmp_path, monkeypatch):
    """run() must write rejected_demo.json and return a dict with the right keys."""
    import src.validation.validate_demo as vd
    monkeypatch.setattr(vd, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(vd, "REPORT_PATH", tmp_path / "rejected_demo.json")

    result = run()

    assert (tmp_path / "rejected_demo.json").exists()
    assert "rejected" in result
    assert "total_records" in result
    assert "note" in result


def test_every_bad_record_is_rejected(tmp_path, monkeypatch):
    """All 6 deliberately bad records must end up in the rejected list."""
    import src.validation.validate_demo as vd
    monkeypatch.setattr(vd, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(vd, "REPORT_PATH", tmp_path / "rejected_demo.json")

    result = run()

    assert result["accepted_count"] == 0, (
        f"Some bad records passed unexpectedly: {result['accepted_ids']}"
    )
    # Each record produces at least one rejection entry
    rejected_ids = {r["record_id"] for r in result["rejected"]}
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    fixture_ids = {e["id"] for e in fixture}
    assert rejected_ids == fixture_ids


def test_rejection_entries_have_required_fields(tmp_path, monkeypatch):
    import src.validation.validate_demo as vd
    monkeypatch.setattr(vd, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(vd, "REPORT_PATH", tmp_path / "rejected_demo.json")

    result = run()

    for entry in result["rejected"]:
        assert "record_id" in entry
        assert "field" in entry
        assert "broken_constraint" in entry


def test_one_bad_record_does_not_stop_the_run(tmp_path, monkeypatch):
    """Even if one record errors unexpectedly, the others are still processed."""
    import src.validation.validate_demo as vd
    monkeypatch.setattr(vd, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(vd, "REPORT_PATH", tmp_path / "rejected_demo.json")

    # Inject an extra record that is a valid posting (not expected to fail)
    original_read = vd.FIXTURE_PATH.read_text

    extra = {
        "_fixture_note": "TEST DATA ONLY",
        "id": "good_01",
        "record": {
            "posting_id": "good_01",
            "source": "remotive",
            "title": "Valid Job",
            "description": "Real description",
        },
    }
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8")) + [extra]
    monkeypatch.setattr(vd, "FIXTURE_PATH", tmp_path / "patched.json")
    (tmp_path / "patched.json").write_text(
        json.dumps(fixture), encoding="utf-8"
    )

    result = run()
    # The good record should pass, the bad ones should still all be rejected
    assert result["accepted_count"] == 1
    assert result["rejected_count"] == len(fixture) - 1
