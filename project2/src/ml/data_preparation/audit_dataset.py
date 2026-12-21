"""Dataset audit for Project 2 (Person 1). Read-only.

    python -m project2.src.ml.data_preparation.audit_dataset --input data/transformed/jobs_final.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from project2.src.ml.data_preparation.features import parse_experience_years, parse_skill_list
from project2.src.ml.data_preparation.prepare_salary_data import extract_salary

DESC_SALARY = re.compile(
    r"(\$|€|£|USD|EUR|GBP|PKR|Rs\.?)\s?\d[\d,\.]*\s?[kK]?\s?(-|–|to|bis)\s?(\$|€|£)?\s?\d", re.I)


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_none_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def audit(df: pd.DataFrame, source_name: str) -> str:
    n = len(df)
    L = [f"# Data audit — {source_name}\n", f"Rows: **{n}**, columns: **{df.shape[1]}**\n"]

    if "source" in df.columns:
        L += ["## Rows per source\n", _md_table(df["source"].value_counts().rename_axis("source").reset_index(name="rows"))]

    L.append("## Duplicates\n")
    dup = {"posting_id": int(df["posting_id"].duplicated().sum()) if "posting_id" in df else "n/a"}
    if {"title", "company_name"} <= set(df.columns):
        dup["title+company"] = int(df.duplicated(["title", "company_name"]).sum())
    if "description" in df.columns:
        dup["description"] = int(df["description"].duplicated().sum())
    L.append(_md_table(pd.DataFrame([dup])))

    miss = pd.DataFrame({"column": df.columns, "missing": df.isna().sum().values,
                         "missing_%": (df.isna().mean() * 100).round(1).values,
                         "distinct": [df[c].nunique(dropna=True) if df[c].map(lambda v: not isinstance(v, (list, dict))).all() else "n/a" for c in df.columns]})
    L += ["## Missingness and distinct values\n", _md_table(miss)]

    sal = extract_salary(df)
    reasons = sal["exclusion_reason"].fillna("USABLE").value_counts().rename_axis("status").reset_index(name="rows")
    reasons["%"] = (reasons["rows"] / n * 100).round(1)
    L += ["## Salary coverage and exclusion reasons\n", _md_table(reasons)]
    L.append(f"Structured salary_min/max present: **{int(df.get('salary_min', pd.Series(dtype=float)).notna().sum())}**; "
             f"salary_text present: **{int(df.get('salary_text', pd.Series(dtype=object)).notna().sum())}**.\n")
    if "salary_text" in df:
        L.append("Non-empty salary_text values (raw):\n\n" + "\n".join(f"- `{t}`" for t in df["salary_text"].dropna()) + "\n")
    if "cleaned_description" in df:
        m = df["cleaned_description"].fillna("").map(lambda t: bool(DESC_SALARY.search(t)))
        L.append(f"\nPostings whose *description* contains a salary-like range: **{int(m.sum())}**. "
                 "These are NOT used as targets (prose is ambiguous: stipends, regional ranges, multiple levels). "
                 "They are only a pointer to possible recovery by manual review.\n")
        if "source" in df:
            L.append(_md_table(m.groupby(df["source"]).sum().rename_axis("source").reset_index(name="desc_salary_mentions")))

    L.append("## Feature availability\n")
    feats = {}
    if "experience" in df:
        ey = df["experience"].map(parse_experience_years)
        feats["experience parseable"] = int(ey.notna().sum())
    if "extracted_skills" in df:
        k = df["extracted_skills"].map(parse_skill_list).map(len)
        feats["rows with >=1 skill"] = int((k > 0).sum())
        feats["rows with 0 skills"] = int((k == 0).sum())
    if "standardized_work_mode" in df:
        feats["work_mode != 'unknown'"] = int((df["standardized_work_mode"] != "unknown").sum())
    for c in ["standardized_title", "standardized_city", "category", "country", "standardized_employment_type"]:
        if c in df:
            feats[f"{c} non-null"] = int(df[c].notna().sum())
    L.append(_md_table(pd.DataFrame(list(feats.items()), columns=["feature", "rows"])))

    usable = int(sal["exclusion_reason"].isna().sum())
    L.append("## Verdict\n")
    if usable < 100:
        L.append(f"**Only {usable} of {n} rows have a reliable salary.** Supervised salary training, "
                 "cross-validation and a held-out test set are not meaningful at this size. "
                 "Do not train on this data; expand the dataset with sources that publish structured "
                 "salary, currency and period, then re-run this audit.\n")
    else:
        L.append(f"{usable} of {n} rows are usable. Check currency mix and per-source balance before training.\n")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/transformed/jobs_final.csv")
    ap.add_argument("--report", default="project2/reports/data_preparation/data_audit.md")
    a = ap.parse_args(argv)
    df = pd.read_csv(a.input)
    md = audit(df, a.input)
    p = Path(a.report); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
