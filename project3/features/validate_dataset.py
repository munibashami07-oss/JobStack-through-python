"""Dataset validation for Project 3 (Person 1).

Checks run on the featurised jobs DataFrame and pair records.
Returns a list of ValidationIssue objects so callers can decide how to handle
warnings vs. errors.

Usage (from repository root):
    python -m project3.features.validate_dataset
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Literal

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from project3.features.config import (
    P3_PROCESSED_DIR, P3_SPLITS_DIR, P3_DEMO_DIR, COL_SPLIT, COL_JOB_ID,
    JOBS_FINAL_CSV,
)


# ---------------------------------------------------------------------------
# Issue data class
# ---------------------------------------------------------------------------

Severity = Literal["error", "warning", "info"]


@dataclass
class ValidationIssue:
    severity: Severity
    check: str
    message: str
    details: dict = field(default_factory=dict)

    def __str__(self):
        return f"[{self.severity.upper()}] {self.check}: {self.message}"


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def check_required_columns(df: pd.DataFrame, required: list[str]) -> list[ValidationIssue]:
    issues = []
    missing = [c for c in required if c not in df.columns]
    if missing:
        issues.append(ValidationIssue(
            "error", "required_columns",
            f"{len(missing)} required column(s) missing: {missing}",
            {"missing": missing},
        ))
    return issues


def check_no_null_job_ids(df: pd.DataFrame, id_col: str = "posting_id") -> list[ValidationIssue]:
    if id_col not in df.columns:
        return []
    nulls = df[id_col].isna().sum()
    if nulls:
        return [ValidationIssue("error", "null_job_ids",
                                f"{nulls} null values in {id_col}")]
    return []


def check_no_duplicate_job_ids(df: pd.DataFrame, id_col: str = "posting_id") -> list[ValidationIssue]:
    if id_col not in df.columns:
        return []
    dupes = df[id_col].duplicated().sum()
    if dupes:
        return [ValidationIssue("warning", "duplicate_job_ids",
                                f"{dupes} duplicate {id_col} values")]
    return []


def check_split_values(df: pd.DataFrame) -> list[ValidationIssue]:
    if COL_SPLIT not in df.columns:
        return [ValidationIssue("error", "split_column", "split column missing")]
    allowed = {"train", "val", "test", "unassigned"}
    bad = set(df[COL_SPLIT].unique()) - allowed
    if bad:
        return [ValidationIssue("error", "split_values",
                                f"Invalid split values: {bad}")]
    unassigned = (df[COL_SPLIT] == "unassigned").sum()
    if unassigned:
        return [ValidationIssue("warning", "unassigned_rows",
                                f"{unassigned} rows have split='unassigned'")]
    return []


def check_split_fractions(df: pd.DataFrame,
                           expected_train: float = 0.70,
                           tolerance: float = 0.08) -> list[ValidationIssue]:
    if COL_SPLIT not in df.columns:
        return []
    counts = df[COL_SPLIT].value_counts()
    total  = len(df)
    issues = []
    for split, expected in [("train", expected_train)]:
        actual = counts.get(split, 0) / total
        if abs(actual - expected) > tolerance:
            issues.append(ValidationIssue(
                "warning", "split_fraction",
                f"'{split}' fraction is {actual:.2f}, expected ~{expected:.2f} ±{tolerance}",
            ))
    return issues


def check_no_group_leakage(df: pd.DataFrame, group_col: str = "job_group_id") -> list[ValidationIssue]:
    if group_col not in df.columns or COL_SPLIT not in df.columns:
        return []
    issues = []
    splits = ["train", "val", "test"]
    groups = {s: set(df[df[COL_SPLIT] == s][group_col].dropna()) - {""} for s in splits}
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1:]:
            overlap = groups[s1] & groups[s2]
            if overlap:
                issues.append(ValidationIssue(
                    "error", "group_leakage",
                    f"Named company groups appear in both '{s1}' and '{s2}': {sorted(overlap)[:5]}",
                    {"overlap_count": len(overlap)},
                ))
    return issues


def check_skill_columns(df: pd.DataFrame) -> list[ValidationIssue]:
    issues = []
    if "job_skills_norm" not in df.columns:
        issues.append(ValidationIssue("error", "skills_column",
                                      "job_skills_norm column missing"))
        return issues
    empty_skills = df["job_skills_norm"].map(
        lambda s: len(json.loads(s)) if isinstance(s, str) else len(s)
    ).eq(0).sum()
    if empty_skills > 0.5 * len(df):
        issues.append(ValidationIssue(
            "warning", "empty_skills",
            f"{empty_skills}/{len(df)} rows have empty skill lists (>{50:.0f}%)",
        ))
    return issues


def check_feature_vector_dimensions(df: pd.DataFrame) -> list[ValidationIssue]:
    if "job_vec" not in df.columns:
        return []
    issues = []
    lengths = df["job_vec"].map(
        lambda v: len(json.loads(v)) if isinstance(v, str) else len(v)
    )
    unique_lengths = lengths.unique()
    if len(unique_lengths) > 1:
        issues.append(ValidationIssue(
            "error", "feature_dimensions",
            f"job_vec has inconsistent lengths: {sorted(unique_lengths)}",
        ))
    return issues


def check_label_distribution(demo_records: list[dict]) -> list[ValidationIssue]:
    if not demo_records:
        return [ValidationIssue("warning", "demo_empty", "No demo pairs found")]
    labels = [r.get("label") for r in demo_records if r.get("label") is not None]
    if not labels:
        return [ValidationIssue("info", "no_labels", "No labels in demo pairs")]
    from collections import Counter
    counts = Counter(labels)
    total = len(labels)
    issues = []
    for cls, cnt in counts.items():
        ratio = cnt / total
        if ratio < 0.1 or ratio > 0.9:
            issues.append(ValidationIssue(
                "warning", "label_imbalance",
                f"Label {cls} has ratio {ratio:.2f} (extreme imbalance in demo set)",
            ))
    # Confirm all are marked synthetic
    non_synthetic = [r for r in demo_records if not r.get("is_synthetic", False)]
    if non_synthetic:
        issues.append(ValidationIssue(
            "error", "synthetic_flag",
            f"{len(non_synthetic)} demo records are missing is_synthetic=True",
        ))
    return issues


def check_no_duplicate_pairs(records: list[dict]) -> list[ValidationIssue]:
    pair_ids = [r.get("pair_id") for r in records]
    seen, dupes = set(), set()
    for pid in pair_ids:
        if pid in seen:
            dupes.add(pid)
        seen.add(pid)
    if dupes:
        return [ValidationIssue("error", "duplicate_pairs",
                                f"{len(dupes)} duplicate pair_ids: {sorted(dupes)}")]
    return []


def check_source_hash(manifest_path: Path, source_path: Path) -> list[ValidationIssue]:
    """Detect a stale split-manifest SHA-256 or a machine-specific source path."""
    if not manifest_path.exists():
        return [ValidationIssue("warning", "manifest_missing",
                                f"Manifest not found: {manifest_path}")]
    if not source_path.exists():
        return [ValidationIssue("error", "source_missing",
                                f"Source dataset not found: {source_path}")]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual = hashlib.sha256(source_path.read_bytes()).hexdigest()
    recorded = manifest.get("source_sha256")
    issues = []
    if recorded != actual:
        issues.append(ValidationIssue(
            "error", "source_hash_stale",
            "Manifest source SHA-256 does not match the current source dataset",
            {"recorded": recorded, "actual": actual},
        ))

    source_file = manifest.get("source_file")
    if (
        not isinstance(source_file, str)
        or Path(source_file).is_absolute()
        or PureWindowsPath(source_file).is_absolute()
    ):
        issues.append(ValidationIssue(
            "error", "source_path_not_portable",
            "source_file must be a portable repository-relative path",
            {"source_file": source_file},
        ))
    return issues


# ---------------------------------------------------------------------------
# Main validation runner
# ---------------------------------------------------------------------------

def run_validation() -> list[ValidationIssue]:
    all_issues: list[ValidationIssue] = []

    # --- Featurised jobs CSV -------------------------------------------
    jobs_path = P3_PROCESSED_DIR / "jobs_featurised.csv"
    if not jobs_path.exists():
        all_issues.append(ValidationIssue(
            "error", "file_missing",
            f"jobs_featurised.csv not found at {jobs_path}. Run build_dataset.py first.",
        ))
    else:
        df = pd.read_csv(jobs_path)
        required_cols = [
            COL_JOB_ID, "job_skills_norm", "job_exp_years", "job_exp_band",
            "job_vec", COL_SPLIT, "job_group_id",
        ]
        all_issues += check_required_columns(df, required_cols)
        all_issues += check_no_null_job_ids(df, id_col=COL_JOB_ID)
        all_issues += check_no_duplicate_job_ids(df, id_col=COL_JOB_ID)
        all_issues += check_split_values(df)
        all_issues += check_split_fractions(df)
        all_issues += check_no_group_leakage(df)
        all_issues += check_skill_columns(df)
        all_issues += check_feature_vector_dimensions(df)

    # --- Demo pairs JSON -----------------------------------------------
    demo_path = P3_DEMO_DIR / "demo_pairs_SYNTHETIC.json"
    if not demo_path.exists():
        all_issues.append(ValidationIssue(
            "warning", "file_missing",
            f"demo_pairs_SYNTHETIC.json not found at {demo_path}. Run build_dataset.py first.",
        ))
    else:
        demo_records = json.loads(demo_path.read_text(encoding="utf-8"))
        all_issues += check_label_distribution(demo_records)
        all_issues += check_no_duplicate_pairs(demo_records)

    # --- Split manifest -----------------------------------------------
    manifest_path = P3_SPLITS_DIR / "split_manifest.json"
    if not manifest_path.exists():
        all_issues.append(ValidationIssue(
            "warning", "file_missing",
            f"split_manifest.json not found at {manifest_path}.",
        ))
    else:
        all_issues += check_source_hash(manifest_path, JOBS_FINAL_CSV)

    return all_issues


def main():
    print("=" * 60)
    print("Project 3 -- Validate Dataset (Person 1)")
    print("=" * 60)
    issues = run_validation()
    errors   = [i for i in issues if i.severity == "error"]
    warnings = [i for i in issues if i.severity == "warning"]
    infos    = [i for i in issues if i.severity == "info"]

    for issue in issues:
        print(issue)

    print(f"\nSummary: {len(errors)} errors, {len(warnings)} warnings, {len(infos)} info")
    if errors:
        print("VALIDATION FAILED — fix errors before proceeding.")
        sys.exit(1)
    else:
        print("VALIDATION PASSED.")


if __name__ == "__main__":
    main()
