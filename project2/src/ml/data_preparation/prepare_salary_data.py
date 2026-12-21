"""Build the ML-ready salary dataset (Person 1).

Usage (from repo root):
    python -m project2.src.ml.data_preparation.prepare_salary_data \
        --input data/transformed/jobs_final.csv

Rules (see project2/reports/data_preparation/data_audit.md):
* Source data is read-only; outputs go to project2/data/prepared and project2/data/splits.
* A row is usable for salary training only if min/max are numeric, ordered,
  sane, the currency is known, the period is explicit and the pay is base pay.
* Currencies are never converted. One target currency is kept; rows in other
  currencies are excluded and counted.
* Period conversion only month->year (x12) and year->year. Hourly is excluded
  because annualising needs an hours assumption the source does not support.
* Missing salary is never converted to zero.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from project2.src.ml.data_preparation.features import (
    GROUP_COLUMN, ID_COLUMN, TARGET, parse_experience_years, parse_skill_list,
)
from project2.src.ml.data_preparation.salary_parsing import parse_salary_text

SEED = 42
TEST_SIZE = 0.2
MIN_ROWS_FOR_SPLIT = 30
MAX_MAX_OVER_MIN = 3.0   # a range wider than 3x is treated as unreliable
ANNUAL_FACTOR = {"year": 1.0, "month": 12.0}

PREPARED_COLUMNS = [
    ID_COLUMN, "source", GROUP_COLUMN, "role", "category", "city", "country",
    "work_mode", "employment_type", "experience_years", "n_skills", "skills",
    "salary_min_n", "salary_max_n", "salary_currency", "salary_period",
    "salary_basis", TARGET, "split",
]


CURRENCY_ALIASES = {"PKR": "PKR", "RS": "PKR", "RS.": "PKR", "RUPEES": "PKR", "RUPEE": "PKR", "\u20a8": "PKR"}
PERIOD_ALIASES = {
    "month": "month", "monthly": "month", "/month": "month", "per month": "month",
    "year": "year", "yearly": "year", "annual": "year", "annually": "year", "per year": "year",
    "hour": "hour", "hourly": "hour", "week": "week", "day": "day",
}


def norm_currency(value):
    """'Rs.', 'rs', 'PKR' -> 'PKR'. Other codes are upper-cased, never converted."""
    if value is None or pd.isna(value) or not str(value).strip():
        return None
    v = str(value).strip().upper()
    return CURRENCY_ALIASES.get(v, v)


def norm_period(value):
    """'Month', 'Monthly' -> 'month'. Unknown words are kept (and excluded later)."""
    if value is None or pd.isna(value) or not str(value).strip():
        return None
    v = str(value).strip().lower()
    return PERIOD_ALIASES.get(v, v)


def _col(df: pd.DataFrame, name: str):
    return df[name] if name in df.columns else pd.Series([np.nan] * len(df), index=df.index, dtype="object")


def extract_salary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-row salary observation with an explicit exclusion reason."""
    recs = []
    smin, smax, cur = _col(df, "salary_min"), _col(df, "salary_max"), _col(df, "currency")
    per = _col(df, "salary_period")
    txt = _col(df, "salary_text")
    for i in df.index:
        if pd.notna(smin[i]) and pd.notna(smax[i]):
            rec = dict(min=float(smin[i]), max=float(smax[i]),
                       currency=norm_currency(cur[i]),
                       period=norm_period(per[i]),
                       basis="structured", reason=None)
        else:
            p = parse_salary_text(txt[i])
            rec = dict(min=p.salary_min, max=p.salary_max, currency=p.currency,
                       period=p.period, basis="text", reason=p.reason)
        recs.append(rec)
    out = pd.DataFrame(recs, index=df.index)

    def reason(r):
        if isinstance(r["reason"], str) and r["reason"]:
            return r["reason"]
        if r["min"] is None or r["max"] is None or pd.isna(r["min"]) or pd.isna(r["max"]):
            return "no_salary"
        if r["min"] <= 0 or r["max"] <= 0:
            return "non_positive_salary"
        if r["min"] > r["max"]:
            return "min_greater_than_max"
        if r["max"] / r["min"] > MAX_MAX_OVER_MIN:
            return "range_too_wide"
        if pd.isna(r["currency"]) or not r["currency"]:
            return "currency_unknown"
        if pd.isna(r["period"]) or not r["period"]:
            return "period_unknown"
        if r["period"] not in ANNUAL_FACTOR:
            return f"unsupported_period_{r['period']}"
        return None

    out["exclusion_reason"] = out.apply(reason, axis=1)
    return out


def build_prepared(df: pd.DataFrame, target_currency: str | None = None,
                   seed: int = SEED, test_size: float = TEST_SIZE):
    """Return (prepared_df, exclusion_counts, summary dict)."""
    sal = extract_salary(df)
    if ID_COLUMN in df.columns:
        dup = df[ID_COLUMN].duplicated(keep="first") & sal["exclusion_reason"].isna()
        sal.loc[dup, "exclusion_reason"] = "duplicate_posting_id"
    ok = sal["exclusion_reason"].isna()
    currencies = sal.loc[ok, "currency"].value_counts()
    if target_currency is None and len(currencies):
        target_currency = currencies.index[0]  # most frequent among reliable rows
    other = ok & (sal["currency"] != target_currency)
    sal.loc[other, "exclusion_reason"] = "minority_currency_not_converted"
    ok = sal["exclusion_reason"].isna()

    feat = pd.DataFrame(index=df.index)
    feat[ID_COLUMN] = _col(df, ID_COLUMN)
    feat["source"] = _col(df, "source")
    feat["role"] = _col(df, "standardized_title").fillna(_col(df, "title"))
    feat["category"] = _col(df, "category")
    feat["city"] = _col(df, "standardized_city")
    feat["country"] = _col(df, "country")
    feat["work_mode"] = _col(df, "standardized_work_mode").fillna(_col(df, "work_mode"))
    feat["employment_type"] = _col(df, "standardized_employment_type")
    feat["experience_years"] = _col(df, "experience").map(parse_experience_years)
    skills = _col(df, "extracted_skills").map(parse_skill_list)
    feat["n_skills"] = skills.map(len)
    feat["skills"] = skills.map(lambda s: "|".join(sorted(set(s))))

    # Group = normalised company (reduces same-employer leakage across splits);
    # postings without a company get their own group.
    comp = _col(df, "company_name").astype("string").str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    feat[GROUP_COLUMN] = comp.where(comp.notna() & (comp != ""), "posting_" + feat[ID_COLUMN].astype(str))

    feat["salary_min_n"] = sal["min"]
    feat["salary_max_n"] = sal["max"]
    feat["salary_currency"] = sal["currency"]
    feat["salary_period"] = sal["period"]
    feat["salary_basis"] = sal["basis"]
    factor = sal["period"].map(ANNUAL_FACTOR)
    feat[TARGET] = ((sal["min"] + sal["max"]) / 2 * factor).where(ok)  # annual midpoint

    prepared = feat[ok].copy()
    prepared["salary_period"] = "year"      # target is annualised
    prepared["split"] = "unassigned"
    if len(prepared) >= MIN_ROWS_FOR_SPLIT:
        from sklearn.model_selection import GroupShuffleSplit
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr, te = next(gss.split(prepared, groups=prepared[GROUP_COLUMN]))
        prepared.iloc[tr, prepared.columns.get_loc("split")] = "train"
        prepared.iloc[te, prepared.columns.get_loc("split")] = "test"
    prepared = prepared[PREPARED_COLUMNS].reset_index(drop=True)

    excl = sal.loc[~ok, "exclusion_reason"].value_counts()
    summary = dict(
        rows_in=int(len(df)), rows_usable=int(len(prepared)),
        rows_excluded=int((~ok).sum()), target_currency=target_currency,
        target_definition="annual midpoint of (min,max) in target_currency",
        split_status=("assigned" if len(prepared) >= MIN_ROWS_FOR_SPLIT
                      else f"NOT assigned: only {len(prepared)} usable rows (< {MIN_ROWS_FOR_SPLIT})"),
        seed=seed, test_size=test_size,
    )
    return prepared, excl, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/transformed/jobs_final.csv")
    ap.add_argument("--out-dir", default="project2/data/prepared")
    ap.add_argument("--split-dir", default="project2/data/splits")
    ap.add_argument("--currency", default=None, help="target currency; default = most frequent reliable one")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)

    df = pd.read_csv(a.input)
    prepared, excl, summary = build_prepared(df, a.currency, a.seed)

    out, spl = Path(a.out_dir), Path(a.split_dir)
    out.mkdir(parents=True, exist_ok=True); spl.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(out / "salary_training_data.csv", index=False)
    prepared.head(100).to_csv(out / "salary_training_sample.csv", index=False)
    prepared[[ID_COLUMN, GROUP_COLUMN, "split"]].to_csv(spl / "salary_split.csv", index=False)
    (out / "preparation_summary.json").write_text(json.dumps(
        {**summary, "exclusions": {k: int(v) for k, v in excl.items()}}, indent=2))

    print(json.dumps(summary, indent=2))
    print("Exclusions:\n" + (excl.to_string() if len(excl) else "none"))
    if summary["rows_usable"] == 0:
        print("\nWARNING: no reliable salary rows. Do not train. Report to the team/instructor.")


if __name__ == "__main__":
    main()
