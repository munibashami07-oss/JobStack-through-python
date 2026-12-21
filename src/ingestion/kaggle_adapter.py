import hashlib  # converts input data to fixed length string  , w use it here to generate a consistent ID , for a job posting even if the api doesnt provide a reliable unique id  ,
import re #python's regular and expression library (helps u seach , extract  ,  match  ,  replace pattern in text ) 
from datetime import datetime #Converts posted dates into a standard format.

import pandas as pd #Reads and processes CSV files as DataFrames.

from src.ingestion.arbeitnow_adapter import detect_language  

PREFIXES = ("Full Time", "Part Time", "Contract", "Internship", "Freelance", "Temporary", "Work From Home")

#cleans job titles by removing unnecessary words
def clean_title(t: str) -> str:
    #removes endings like "jobs in pakistan " 
    t = re.sub(r"\s+Jobs?\s+in\s+Pakistan\s*$", "", t.strip(), flags=re.I)
    for p in PREFIXES:
        #startswith() -> checks whether a title starts with a prefix.
        if t.lower().startswith(p.lower() + " "):
            t = t[len(p):].strip() #helps remove that prefix using slicing.
            break
    return t


def _strip_jobs(value: str) -> str:
    """Drop a trailing 'Job' or 'Jobs' label that the source adds to categories and job types."""
    return re.sub(r"\s+Jobs?\s*$", "", (value or "").strip(), flags=re.I) #removing ending like jobs and re.I makes pattern matching case-insensitive.


def _strip(value: str, suffix: str) -> str:
    value = (value or "").strip()
    if value.lower().endswith(suffix.lower()): #checks whether lowered case text ends with a given suffix.
        value = value[: -len(suffix)].strip() #slicing remove that suffix ( words like less , ful , ing (words at end) )
    return value


def load_rows(path) -> list[dict]:
    """Read the CSV as text and attach a stable hash-based id to each row."""
    df = None
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc, dtype=str) # dtype=str reads every column as a string.
            break
        except UnicodeDecodeError:
            continue
    df = df.fillna("") #replaces missing values  
    rows = df.to_dict("records")#converts rows into dictionaries.
    for r in rows:
        key = "|".join([r["Job Name"], r["Company Name"], r["City"], r["Date Posted"], r["JD"][:200]]) #
        r["_id"] = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16] #encode the key made into binary , generate a hash ,  take the first 16 hexadecimal digits as the ID 
    return rows

# this function returns a standardized job dictionary matching JobPosting schema.
def to_record(raw: dict) -> dict:
    """Map one Kaggle Pakistan row into the JobPosting schema."""
    desc = raw.get("JD", "") #retrieve the dict values
    #clean the cmpany name
    company = _strip(raw.get("Company Name", ""), ", Pakistan") or None
    date = raw.get("Date Posted", "").strip()
    posted = datetime.strptime(date, "%d-%b-%y").isoformat() if date else None # parse dates and converts dates into standard ISO format.
    return { # this returns the standarized format for job disctionary 
        "posting_id": raw["_id"],
        "source": "kaggle_pk",
        "title": clean_title(raw.get("Job Name", "")),# clean job titles
        "description": desc,
        "company_name": company,
        "category": _strip_jobs(raw.get("Department", "")) or None,
        "city": raw.get("City", "").strip() or None,
        "country": "Pakistan",
        "work_mode": "unknown",
        "employment_type": _strip_jobs(raw.get("Job Type", "")) or None,
        "experience": raw.get("Experience Required", "").strip() or None,
        "posted_at": posted,
        "language": detect_language(desc[:1500]), # identify the description language 
    }
