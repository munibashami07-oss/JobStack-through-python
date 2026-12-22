"""Validate the test fixture of deliberately bad records (Task 3).

Reads tests/fixtures/bad_records.json, runs each record through JobPosting,
and writes results to reports/validation/rejected_demo.json.

One bad record never stops the run — errors are caught and recorded.
Good records (if any appear in the fixture) are reported separately.

Usage (from repo root):
    python -m src.validation.validate_demo
"""
from __future__ import annotations

import json
import pathlib
import sys

from pydantic import ValidationError

from src.validation.models import JobPosting

FIXTURE_PATH = pathlib.Path("tests/fixtures/bad_records.json")
REPORT_DIR   = pathlib.Path("reports/validation")
REPORT_PATH  = REPORT_DIR / "rejected_demo.json"


def run() -> dict:
    if not FIXTURE_PATH.exists():
        print(f"Fixture not found: {FIXTURE_PATH}", file=sys.stderr)
        sys.exit(1)

    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    rejected: list[dict] = []
    accepted: list[str] = []

    for entry in fixture:
        record_id  = entry.get("id", "unknown")
        raw_record = entry.get("record", {})

        try:
            JobPosting(**raw_record)
            # This fixture is designed so every record fails; log if one passes
            accepted.append(record_id)
            print(f"  PASSED (unexpected): {record_id}")
        except ValidationError as exc:
            errors = exc.errors()
            for err in errors:
                field = ".".join(str(p) for p in err["loc"]) if err["loc"] else "record"
                rejected.append({
                    "record_id":          record_id,
                    "field":              field,
                    "broken_constraint":  err["msg"],
                    "fixture_note":       entry.get("_fixture_note", ""),
                })
            print(f"  REJECTED: {record_id} — {len(errors)} error(s): "
                  f"{', '.join(e['msg'] for e in errors)}")
        except Exception as exc:  # unexpected errors still recorded, not propagated
            rejected.append({
                "record_id":         record_id,
                "field":             "unknown",
                "broken_constraint": f"Unexpected error: {exc}",
                "fixture_note":      entry.get("_fixture_note", ""),
            })
            print(f"  ERROR: {record_id} — {exc}")

    result = {
        "note": (
            "TEST DATA ONLY. These records are from tests/fixtures/bad_records.json "
            "and are intentionally malformed. They are never part of real ingestion."
        ),
        "total_records": len(fixture),
        "rejected_count": len(rejected),
        "accepted_count": len(accepted),
        "rejected": rejected,
        "accepted_ids": accepted,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nReport written to {REPORT_PATH}")
    print(f"Total: {len(fixture)} records — {len(rejected)} rejections, {len(accepted)} accepted")
    return result


if __name__ == "__main__":
    run()
