"""Build the Project 3 matching dataset from existing Project 1 job data.

Usage (from repository root):
    python -m project3.features.build_dataset

What this script does
---------------------
1. Loads jobs_final.csv (read-only, never copied).
2. Normalises skill lists and experience fields.
3. Fits a SkillVocabulary on the training-split jobs only.
4. Writes derived feature outputs to project3/data/processed/.
5. Creates a reproducible three-way split (train/val/test) of job records
   with no company-group leakage between splits.
6. Saves split manifests and file hashes to project3/data/splits/.
7. Generates the synthetic demonstration pair set in project3/data/demo/
   with explicit "is_synthetic=True" and "label_source=synthetic_demo" labels.

What this script does NOT do
----------------------------
- It does NOT create real candidate profiles (none exist).
- It does NOT generate match labels for real data.
- It does NOT copy any Project 1 or Project 2 source files.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Make project root importable when run as __main__
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from project3.features.config import (
    JOBS_FINAL_CSV, P3_PROCESSED_DIR, P3_SPLITS_DIR, P3_DEMO_DIR,
    RANDOM_SEED, TRAIN_FRAC, VAL_FRAC, TEST_FRAC, SKILL_MIN_COUNT,
    COL_JOB_ID, COL_SPLIT,
)
from project3.features.skill_vocab import SkillVocabulary, normalise_skill_list
from project3.features.feature_engineering import (
    parse_job_skills_column, parse_experience_years, experience_band, exp_compat,
)
from project3.features.demo_pairs import generate_demo_pairs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _make_group_id(company_name) -> str:
    if company_name is None or (isinstance(company_name, float) and np.isnan(company_name)):
        return ""
    s = str(company_name).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s if s else ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Project 3 -- Build Dataset (Person 1)")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load source data (read-only)
    # ------------------------------------------------------------------
    if not JOBS_FINAL_CSV.exists():
        print(f"ERROR: Source file not found: {JOBS_FINAL_CSV}")
        print("Run the Project 1 pipeline first to generate jobs_final.csv")
        sys.exit(1)

    print(f"\nLoading: {JOBS_FINAL_CSV}")
    df = pd.read_csv(JOBS_FINAL_CSV)
    print(f"  {len(df)} job records, {len(df.columns)} columns")

    # ------------------------------------------------------------------
    # 2. Parse and normalise skill lists
    # ------------------------------------------------------------------
    raw_skills_col = df["extracted_skills"].map(parse_job_skills_column)
    df["job_skills_raw"]   = raw_skills_col
    df["job_skills_norm"]  = raw_skills_col.map(lambda s: normalise_skill_list(s)[0])
    df["job_skills_unmapped"] = raw_skills_col.map(lambda s: normalise_skill_list(s)[1])
    df["job_exp_years"]    = df["experience"].map(parse_experience_years)
    df["job_exp_band"]     = df["job_exp_years"].map(experience_band)
    df["job_group_id"]     = df["company_name"].map(_make_group_id).fillna("")

    # ------------------------------------------------------------------
    # 3. Reproducible three-way split (by company group, no leakage)
    # ------------------------------------------------------------------
    # First: 70% train vs 30% (val+test)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC + TEST_FRAC,
                              random_state=RANDOM_SEED)
    groups = df["job_group_id"].values
    train_idx, rest_idx = next(gss1.split(df, groups=groups))

    # Second: split the 30% into 15% val + 15% test
    rest_df     = df.iloc[rest_idx].reset_index(drop=True)
    rest_groups = rest_df["job_group_id"].values
    val_frac_of_rest = VAL_FRAC / (VAL_FRAC + TEST_FRAC)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=1 - val_frac_of_rest,
                              random_state=RANDOM_SEED + 1)
    val_local, test_local = next(gss2.split(rest_df, groups=rest_groups))

    # Assign split labels back to the original index
    df[COL_SPLIT] = "unassigned"
    df.iloc[train_idx, df.columns.get_loc(COL_SPLIT)] = "train"
    rest_positions = np.array(rest_idx)
    df.iloc[rest_positions[val_local],  df.columns.get_loc(COL_SPLIT)] = "val"
    df.iloc[rest_positions[test_local], df.columns.get_loc(COL_SPLIT)] = "test"

    split_counts = df[COL_SPLIT].value_counts().to_dict()
    print(f"\nSplit counts: {split_counts}")

    # Verify no company-group leakage
    train_groups = set(df[df[COL_SPLIT] == "train"]["job_group_id"])
    val_groups   = set(df[df[COL_SPLIT] == "val"]["job_group_id"])
    test_groups  = set(df[df[COL_SPLIT] == "test"]["job_group_id"])
    tv_overlap = train_groups & val_groups
    tt_overlap = train_groups & test_groups
    vt_overlap = val_groups & test_groups
    # Note: empty-string group_id (no company) can appear in multiple splits —
    # these are unique postings grouped together only by missing company.
    non_empty_tv = {g for g in tv_overlap if g}
    non_empty_tt = {g for g in tt_overlap if g}
    non_empty_vt = {g for g in vt_overlap if g}
    if non_empty_tv or non_empty_tt or non_empty_vt:
        print(f"  WARNING: Company group overlap detected: "
              f"train∩val={non_empty_tv}, train∩test={non_empty_tt}, val∩test={non_empty_vt}")
    else:
        print("  No named-company group leakage between splits. OK")

    # ------------------------------------------------------------------
    # 4. Fit SkillVocabulary on TRAINING jobs only
    # ------------------------------------------------------------------
    train_df = df[df[COL_SPLIT] == "train"]
    vocab = SkillVocabulary(min_count=SKILL_MIN_COUNT)
    vocab.fit(train_df["job_skills_norm"].tolist())
    print(f"\nSkill vocabulary: {vocab.size} skills "
          f"(min_count={SKILL_MIN_COUNT}), "
          f"{len(vocab.rare_skills)} rare (excluded)")

    # ------------------------------------------------------------------
    # 5. Add multi-hot job vectors using the fitted vocabulary
    # ------------------------------------------------------------------
    df["job_vec"] = df["job_skills_norm"].map(lambda s: vocab.encode(s)[0])

    # ------------------------------------------------------------------
    # 6. Report unmapped skills
    # ------------------------------------------------------------------
    all_unmapped = [u for sub in df["job_skills_unmapped"] for u in sub]
    if all_unmapped:
        from collections import Counter
        top_unmapped = Counter(all_unmapped).most_common(20)
        print(f"\nTop unmapped job skills (not in canonical vocabulary):")
        for skill, count in top_unmapped:
            print(f"  {skill!r:35s} → {count} postings")

    # ------------------------------------------------------------------
    # 7. Save processed jobs
    # ------------------------------------------------------------------
    P3_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Serialise list columns as JSON strings for CSV compatibility
    out_df = df.copy()
    for col in ["job_skills_raw", "job_skills_norm", "job_skills_unmapped", "job_vec"]:
        out_df[col] = out_df[col].map(json.dumps)

    out_path = P3_PROCESSED_DIR / "jobs_featurised.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}  ({len(out_df)} rows)")

    # Save vocabulary
    vocab_path = P3_PROCESSED_DIR / "skill_vocabulary.json"
    vocab_data = {
        "vocabulary": vocab.vocabulary_,
        "rare_skills": vocab.rare_skills,
        "min_count": vocab.min_count,
        "fitted_on": "train split of jobs_final.csv",
        "seed": RANDOM_SEED,
    }
    vocab_path.write_text(json.dumps(vocab_data, indent=2), encoding="utf-8")
    print(f"Saved: {vocab_path}  ({vocab.size} skills)")

    # ------------------------------------------------------------------
    # 8. Save split manifest with file hash
    # ------------------------------------------------------------------
    P3_SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = {
        "seed": RANDOM_SEED,
        "train_frac": TRAIN_FRAC,
        "val_frac": VAL_FRAC,
        "test_frac": TEST_FRAC,
        # Portable, machine-independent reference to the source dataset.
        "source_file": str(JOBS_FINAL_CSV.relative_to(Path(__file__).resolve().parents[2]).as_posix()),
        "source_sha256": _file_sha256(JOBS_FINAL_CSV),
        "split_counts": {k: int(v) for k, v in split_counts.items()},
        "group_leakage_check": {
            "train_val_named_overlap": sorted(non_empty_tv),
            "train_test_named_overlap": sorted(non_empty_tt),
            "val_test_named_overlap": sorted(non_empty_vt),
        },
    }
    manifest_path = P3_SPLITS_DIR / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved: {manifest_path}")

    split_df = df[[COL_JOB_ID, "job_group_id", COL_SPLIT]].copy()
    split_csv = P3_SPLITS_DIR / "job_split.csv"
    split_df.to_csv(split_csv, index=False)
    print(f"Saved: {split_csv}")

    # ------------------------------------------------------------------
    # 9. Generate and save synthetic demo pairs
    # ------------------------------------------------------------------
    P3_DEMO_DIR.mkdir(parents=True, exist_ok=True)
    demo_pairs = generate_demo_pairs(vocab)
    demo_records = [p.model_dump() for p in demo_pairs]

    demo_path = P3_DEMO_DIR / "demo_pairs_SYNTHETIC.json"
    demo_path.write_text(json.dumps(demo_records, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved: {demo_path}  ({len(demo_records)} synthetic pairs)")
    print("  *** These pairs are SYNTHETIC and must not be mixed with real training data ***")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Build complete.")
    print(f"  Jobs featurised : {len(df)}")
    print(f"  Vocabulary size : {vocab.size} skills")
    print(f"  Demo pairs      : {len(demo_records)} (synthetic only)")
    print("=" * 60)
    return df, vocab, demo_pairs


if __name__ == "__main__":
    main()
