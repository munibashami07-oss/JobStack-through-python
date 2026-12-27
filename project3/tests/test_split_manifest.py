"""Split-manifest integrity tests (Project 3, Person 1 audit fix).

Guards against:
* a stale source hash (dataset changed after the manifest was written),
* machine-specific absolute paths in the committed manifest,
* split-count drift vs the committed job_split.csv,
* silent named-company leakage across splits.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "project3" / "data" / "splits" / "split_manifest.json"
SPLIT_CSV = REPO_ROOT / "project3" / "data" / "splits" / "job_split.csv"


def _manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_manifest_source_hash_matches_current_dataset():
    """Fail loudly when jobs_final.csv changes without regenerating the manifest."""
    manifest = _manifest()
    source = REPO_ROOT / manifest["source_file"]
    assert source.is_file(), f"manifest source_file must resolve inside the repo: {source}"
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    assert manifest["source_sha256"] == actual, (
        f"stale manifest hash: stored {manifest['source_sha256']} "
        f"!= actual {actual}; regenerate project3/data/splits/split_manifest.json"
    )


def test_manifest_source_path_is_portable_relative():
    source_file = _manifest()["source_file"]
    assert "\\" not in source_file and ":" not in source_file, (
        f"source_file must be a portable relative POSIX path, got {source_file!r}"
    )
    assert not Path(source_file).is_absolute()
    assert source_file.startswith("data/")


def test_manifest_split_counts_match_committed_split_csv():
    manifest = _manifest()
    df = pd.read_csv(SPLIT_CSV)
    csv_counts = df["split"].value_counts().to_dict()
    assert manifest["split_counts"] == {k: int(v) for k, v in csv_counts.items()}
    assert sum(manifest["split_counts"].values()) == len(df) == 300


def test_manifest_documents_seed_and_fractions():
    manifest = _manifest()
    assert manifest["seed"] == 42
    assert abs(manifest["train_frac"] + manifest["val_frac"] + manifest["test_frac"] - 1.0) < 1e-9
    assert manifest["train_frac"] == 0.70 and manifest["val_frac"] == 0.15


def test_manifest_records_no_named_company_leakage():
    checks = _manifest()["group_leakage_check"]
    for key, overlap in checks.items():
        assert overlap == [], f"leakage reported in {key}: {overlap}"
