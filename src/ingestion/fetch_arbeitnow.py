#datetime and time is imported for making specific filenames
import datetime
import json
#pathlib is used to create and work with files and foldres( crud) operations
import pathlib
import time
#requests is imported , cuz it allows http requests to websites and apu (here its used to fetch data from api ) 
import requests

from src.config import settings
from src.ingestion.retry_after import retry_after_seconds

URL = str(settings.arbeitnow_url)
MAX_PAGES = settings.max_pages

_MAX_RETRIES = 4
_BACKOFF_BASE = 2.0   # seconds; doubled each retry


def _get_with_retry(url, params=None, timeout=30, headers=None):
    """GET with exponential back-off that honours Retry-After on 429/503."""
    delay = _BACKOFF_BASE
    for attempt in range(_MAX_RETRIES):
        try:
            r = requests.get(url, params=params, timeout=timeout, headers=headers)
        except requests.RequestException as exc:
            if attempt == _MAX_RETRIES - 1:
                raise
            print(f"Request error ({exc}); retrying in {delay:.0f}s …")
            time.sleep(delay)
            delay *= 2
            continue

        if r.status_code == 200:
            return r

        if r.status_code in (429, 503):
            retry_after = retry_after_seconds(r.headers.get("Retry-After"), delay)
            wait = max(retry_after, delay)
            print(f"HTTP {r.status_code}; waiting {wait:.0f}s before retry …")
            time.sleep(wait)
            delay *= 2
            continue

        if r.status_code >= 500:
            if attempt == _MAX_RETRIES - 1:
                r.raise_for_status()
            print(f"HTTP {r.status_code}; retrying in {delay:.0f}s …")
            time.sleep(delay)
            delay *= 2
            continue

        r.raise_for_status()
    raise RuntimeError(f"Exhausted {_MAX_RETRIES} retries for {url}")


def main():
    jobs = []
    out = pathlib.Path("data/raw")
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    path = out / f"arbeitnow_{stamp}.json"

    for page in range(1, MAX_PAGES + 1):
        r = _get_with_retry(URL, params={"page": page}, timeout=settings.request_timeout,
                             headers={"User-Agent": "JobStack-student-project"})
        batch = r.json().get("data", [])
        if not batch:
            break
        jobs.extend(batch)
        print(f"page {page}: {len(batch)} jobs")
        # Save partial results after every page so a later failure loses nothing
        path.write_text(json.dumps({"data": jobs}), encoding="utf-8")
        time.sleep(1.5)

    print(f"Saved {len(jobs)} jobs to {path}")
    if jobs:
        print(json.dumps(jobs[0], indent=2)[:1200])
if __name__ == "__main__":
    main()
