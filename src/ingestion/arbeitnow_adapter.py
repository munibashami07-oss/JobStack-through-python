from datetime import datetime, timezone
#program uses these markers to identify the german language  (text )
GERMAN_MARKERS = [" und ", " der ", " die ", " das ", " mit ", " für ", " wir ", " du ", " deine "]
#expects a string and returns a string  , (type hint ) 
def detect_language(text: str) -> str:
    t = f" {text.lower()} " #convert the text into lower
    hits = sum(t.count(m) for m in GERMAN_MARKERS) #count number of german markers appeared in the text 
    return "de" if hits >= 3 else "en" #if greater than 3 then "german" otherwise english
#converts raw job listing( from arbeitnow api ) to standerized job record ( jobPosting Schema ) 
def to_record(raw: dict) -> dict:
    #function documentation or Docstring
    """Map one Arbeitnow job into the JobPosting schema."""
    title = raw.get("title") or "" #get the job title or return empty string
    desc = raw.get("description") or ""
    loc = (raw.get("location") or "").strip() #get the location and clean the uncessary spaces 
    loc_is_remote = loc.lower() == "remote" 
    if raw.get("remote") or loc_is_remote:
        mode = "remote"
    elif "hybrid" in title.lower():
        mode = "hybrid"
    else:
        mode = "unknown"
    ts = raw.get("created_at")
    #datetime.fromtimestamp() converts Unix( 00:00:00) timestamp into a datetime , ts	Original timestamp , timezone.utc->Uses UTC timezone , .isoformat()	Converts datetime into ISO 8601 string(text representation of a date, time, or duration)
    #e.g 2026-12-09T10:30:00+00:00
    if ts else None	If timestamp is missing or zero, return None
    posted = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat() if ts else None
    return {
        "posting_id": raw["slug"], #Unique job identifier , raw["slug"] , here .get() is not used bcz raises a KeyError if "slug" is missing.
        "source": "arbeitnow", #hardcode the source
        "source_url": raw.get("url"),
        "title": title,
        "description": desc,
        "company_name": raw.get("company_name"),
        "category": (raw.get("tags") or [None])[0],
        "tags": raw.get("tags") or [],
        "city": None if (not loc or loc_is_remote) else loc,
        "work_mode": mode,
        "employment_type": ", ".join(raw.get("job_types") or []) or None,
        "posted_at": posted,
        "language": detect_language(desc[:1500]),#extracts 1500 char , returns de or en after detection of markers
    }
