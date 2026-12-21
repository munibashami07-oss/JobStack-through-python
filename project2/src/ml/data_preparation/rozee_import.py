"""Convert a Rozee.pk scraper export into the JobStack (Project 1) column schema.

Usage (from repo root):
    python -m project2.src.ml.data_preparation.rozee_import \
        --input path/to/rozee_export.csv \
        --output project2/data/raw_new/rozee_jobs.csv
    python -m project2.src.ml.data_preparation.prepare_salary_data \
        --input project2/data/raw_new/rozee_jobs.csv

Rules:
* Only salaries the employer PUBLISHED are used. Hidden amounts (hiddenMin /
  hiddenMax, or rows flagged isHidden) are never read.
* Missing salary stays missing (NaN), never 0. No currency conversion here.
* Scraper column names differ between actors, so each field is looked up under
  several aliases (flat 'salary_min', 'salary.min', 'salary/min', or a nested
  'salary' object/JSON cell).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ALIASES = {
    "job_id": ["job_id", "jobId", "id"],
    "title": ["title", "job_title", "jobTitle", "name"],
    "company_name": ["company", "company_name", "companyName", "employer"],
    "country": ["location.country", "location/country"],
    "city": ["location.city", "location/city", "city", "location"],
    "category": ["category", "industry", "functional_area", "functionalArea", "department"],
    "experience": ["experience", "experience_required", "experienceRequired", "career_level"],
    "employment_type": ["employmentType", "contract_type", "job_type", "jobType", "employment_type", "type"],
    "description": ["description_text", "descriptionText", "description"],
    "skills": ["skills", "required_skills", "requiredSkills"],
    "posted_at": ["date_posted", "postedDate", "posted_at"],
    "source_url": ["url", "sourceUrl", "source_url"],
    "salary_min": ["salary_min", "salary.min", "salary/min", "salary.from", "salary/from"],
    "salary_max": ["salary_max", "salary.max", "salary/max", "salary.to", "salary/to"],
    "currency": ["salary_currency", "salary.currency", "salary/currency", "currency"],
    "period": ["salary_period", "salary.period", "salary/period", "period"],
    "salary_text": ["salary.text", "salary/text", "salary_text", "salary.formatted", "salary"],
    "is_hidden": ["salary.isHidden", "salary/isHidden", "salary.hidden", "salary/hidden", "isHidden"],
}


def _expand_salary_object(df: pd.DataFrame) -> pd.DataFrame:
    """If 'salary' holds dicts/JSON strings, expand them into salary.<key> columns."""
    if "salary" not in df.columns:
        return df
    def to_dict(v):
        if isinstance(v, dict):
            return v
        if isinstance(v, str) and v.strip().startswith("{"):
            try:
                return json.loads(v)
            except ValueError:
                return None
        return None
    parsed = df["salary"].map(to_dict)
    if not parsed.notna().any():
        return df
    out = df.copy()
    keys = {k for d in parsed.dropna() for k in d}
    for k in keys:
        # hiddenMin/hiddenMax are deliberately never copied
        if k in ("hiddenMin", "hiddenMax"):
            continue
        out[f"salary.{k}"] = parsed.map(lambda d, k=k: d.get(k) if isinstance(d, dict) else np.nan)
    out["salary"] = parsed.map(lambda d: d.get("text") or d.get("formatted") if isinstance(d, dict) else np.nan)
    return out


def _coalesce(df: pd.DataFrame, names: list) -> pd.Series:
    """First non-empty value per row across all alias columns that exist."""
    out = pd.Series([np.nan] * len(df), index=df.index, dtype="object")
    for name in names:
        if name in df.columns:
            out = out.where(out.notna(), df[name])
    return out


def _pick(df: pd.DataFrame, field: str) -> pd.Series:
    return _coalesce(df, ALIASES[field])


def _from_location(v, key):
    """'location' may be a dict {city, country, ...} (nested export) or a plain string."""
    if isinstance(v, str) and v.strip().startswith("{"):
        try:
            v = json.loads(v)
        except ValueError:
            return np.nan
    if isinstance(v, dict):
        v = v.get(key)
    if key == "city" and isinstance(v, str) and v.strip().lower() in ("all cities", "all", ""):
        return np.nan  # 'All Cities' means the posting gave no specific city
    return v if v is not None else np.nan


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False), errors="coerce")


def _skills_to_list(v) -> list:
    if isinstance(v, (list, tuple)):
        return [str(x).strip() for x in v if str(x).strip()]
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    s = str(v).strip()
    if s.startswith("["):
        try:
            return [str(x).strip() for x in json.loads(s) if str(x).strip()]
        except ValueError:
            pass
    return [p.strip() for p in s.replace("|", ",").replace(";", ",").split(",") if p.strip()]


def convert_rozee(df: pd.DataFrame, use_extractor: bool = True) -> pd.DataFrame:
    """Return a DataFrame in the Project 1 schema used by prepare_salary_data."""
    df = _expand_salary_object(df)
    out = pd.DataFrame(index=df.index)
    job_id = _pick(df, "job_id").astype("string")
    out["posting_id"] = "rozee_" + job_id.fillna(pd.Series(df.index.astype(str), index=df.index))
    out["source"] = "rozee"
    out["source_url"] = _pick(df, "source_url")
    out["title"] = _pick(df, "title")
    out["company_name"] = _pick(df, "company_name")
    out["category"] = _pick(df, "category")
    out["city"] = _pick(df, "city").map(lambda v: _from_location(v, "city"))
    out["standardized_city"] = out["city"]
    out["country"] = _pick(df, "country").map(lambda v: _from_location(v, "country")).fillna("Pakistan")
    out["experience"] = _pick(df, "experience")
    out["employment_type"] = _pick(df, "employment_type")
    out["standardized_employment_type"] = out["employment_type"]
    out["posted_at"] = _pick(df, "posted_at")

    # Salary: published values only.
    smin, smax = _num(_pick(df, "salary_min")), _num(_pick(df, "salary_max"))
    hidden = _pick(df, "is_hidden").astype(str).str.lower().isin(["true", "1", "yes"])
    smin, smax = smin.mask(hidden), smax.mask(hidden)
    out["salary_min"], out["salary_max"] = smin, smax
    out["currency"] = _pick(df, "currency").mask(hidden)
    out["salary_period"] = _pick(df, "period").mask(hidden)
    out["salary_text"] = _pick(df, "salary_text").mask(hidden)

    # Skills: scraper's own list, plus the shared extractor when available.
    listed = _pick(df, "skills").map(_skills_to_list)
    desc = _pick(df, "description")
    extracted = listed
    if use_extractor:
        try:
            from src.transformation.extract_skills import extract_skills_with_evidence
            def run(i):
                fields = {"title": out["title"][i], "tags": " , ".join(listed[i]),
                          "description": desc[i]}
                return [e["skill"] for e in extract_skills_with_evidence(fields)]
            extracted = pd.Series([run(i) for i in df.index], index=df.index)
        except ImportError:
            pass  # fall back to the scraper's raw skill list
    out["extracted_skills"] = extracted.map(lambda l: str(list(l)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Rozee export (.csv or .json)")
    ap.add_argument("--output", default="project2/data/raw_new/rozee_jobs.csv")
    a = ap.parse_args(argv)
    p = Path(a.input)
    df = pd.read_json(p) if p.suffix.lower() == ".json" else pd.read_csv(p)
    out = convert_rozee(df)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.output, index=False)
    has = out["salary_min"].notna() & out["salary_max"].notna()
    print(f"rows: {len(out)}; with published numeric salary: {int(has.sum())}")
    print(f"written: {a.output}")


if __name__ == "__main__":
    main()
