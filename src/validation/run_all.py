import json
import pathlib # for foile and folders path 
import sys # controls terminal output encoding 

from pydantic import ValidationError 

from src.ingestion import arbeitnow_adapter, kaggle_adapter, remotive_adapter
from src.validation.models import JobPosting

#loading it here bcz Different APIs store job records under different JSON keys.
def load_json(key):
    def _load(path):#_load() is an inner function that reads a JSON file.
        return json.loads(path.read_text(encoding="utf-8")).get(key, []) #retrieves the specified key or returns an empty list.
    return _load


# name, file pattern, loader, adapter, id field
SOURCES = [
    #the source name  , raw filename pattern  , loading and converting into the frmat  , ID field duplicate detection 
    ("remotive", "remotive_*.json", load_json("jobs"), remotive_adapter.to_record, "id"),
    ("arbeitnow", "arbeitnow_*.json", load_json("data"), arbeitnow_adapter.to_record, "slug"),
    ("kaggle_pk", "pakistan_jobs.csv", kaggle_adapter.load_rows, kaggle_adapter.to_record, "_id"),
]

def latest(pattern):
    files = sorted(pathlib.Path("data/raw").glob(pattern)) #sorting the filepaths came out of the pattern , in aphabetically order  
    return files[-1] if files else None #select the last file , if not found then return none 
# select raw file for each source

def main(): #actual pipeline runs here 
    # Without this check an empty data/raw would overwrite jobs_valid.json with an empty list.
    if not any(latest(pattern) for _, pattern, *_ in SOURCES):
        sys.exit("No raw files in data/raw. Run `python -m src.ingestion.fetch_arbeitnow` first. "
                 "Existing files in data/validated were not changed.")

    valid, rejected = [], [] #valid and rejected variables stores the list of the valid and rejected 
    for name, pattern, loader, adapter, id_field in SOURCES: #
        path = latest(pattern)  #loads its records.
        if path is None:
            print(f"{name}: no raw file, skipped")
            continue
        raw_jobs = loader(path)
        seen, dupes, ok, bad = set(), 0, 0, 0 #seen stores IDs already encountered , bad : bad counts rejected jobs  , dupes counts duplicates , ok counts valid jobs 
        for raw in raw_jobs:
            rid = None
            try:
                rid = raw.get(id_field)
                if rid in seen:
                    dupes += 1
                    continue
                seen.add(rid)
                valid.append(JobPosting(**adapter(raw)).model_dump(mode="json"))
                ok += 1
            except (ValidationError, KeyError, TypeError, ValueError, AttributeError) as e:
                rejected.append({"source": name, "raw_id": rid, "error": str(e)[:300]})
                bad += 1
        print(f"{name}: file={path.name} total={len(raw_jobs)} duplicates={dupes} valid={ok} rejected={bad}")

    out = pathlib.Path("data/validated")
    out.mkdir(parents=True, exist_ok=True)
    (out / "jobs_valid.json").write_text(json.dumps(valid, ensure_ascii=False), encoding="utf-8") #creates job_valid.json inside validated folder to store validated jobs 
    (out / "jobs_rejected.json").write_text(json.dumps(rejected, ensure_ascii=False, indent=2), encoding="utf-8") #same for rejected 
    print(f"TOTAL valid={len(valid)} rejected={len(rejected)}") 


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8") #Configures terminal output to UTF-8.
    main()
