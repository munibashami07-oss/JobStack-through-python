import json #read and convert python obj into json 
import pathlib #handles files and folders path
import sqlite3  #creates and interacts with SQLite database 
#we are using SQLite database bcz python supports , also its easy searching and has no server needed ,  also it is a relational database

import pandas as pd  # oragnizes them the data into a dataframe and then inserts it into a DATABASE 

SRC = pathlib.Path("data/validated/jobs_valid.json") # path to the validated data 
DB = pathlib.Path("data/jobstack.db") #path to the SQLite database
#defines the exact column and their order 
COLUMNS = [
    "posting_id", "source", "source_url", "title", "description", "company_name",
    "category", "tags", "city", "country", "candidate_location", "work_mode",
    "employment_type", "experience", "salary_min", "salary_max", "currency",
    "salary_text", "posted_at", "language",
]
#SQL COMMAND that defines the DATABASE structure
SCHEMA = """
CREATE TABLE jobs (
    posting_id TEXT NOT NULL,
    source TEXT NOT NULL,
    source_url TEXT,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    company_name TEXT,
    category TEXT,
    tags TEXT,
    city TEXT,
    country TEXT,
    candidate_location TEXT,
    work_mode TEXT,
    employment_type TEXT,
    experience TEXT,
    salary_min REAL,
    salary_max REAL,
    currency TEXT,
    salary_text TEXT,
    posted_at TEXT,
    language TEXT,
    PRIMARY KEY (source, posting_id)
)
"""


def main(): #converts json -> python object -> dataframe
    jobs = json.loads(SRC.read_text(encoding="utf-8"))
    df = pd.DataFrame(jobs).reindex(columns=COLUMNS) #reindex ensures that its according to ht e required order
    df["tags"] = df["tags"].apply(lambda t: json.dumps(t, ensure_ascii=False) if isinstance(t, list) else "[]") # apply the function to every value in the column , , check if t is a list , convert it into json , or else return [] , also preserve the non english characters

    with sqlite3.connect(DB) as con:#"with" manages the connection's transaction
        con.execute("DROP TABLE IF EXISTS jobs") #create a table,  delete if it already exits 
        con.execute(SCHEMA) #make the table according to our schema 
        df.to_sql("jobs", con, if_exists="append", index=False) # in the "jobs" table ,  make a database connection ,and insert rows into it , but dont add panadas by deafult index (row numberS) 
        total = con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] # retreive all rows and retrieve one resulted row and obtain the count from that row 
        print(f"Loaded {total} rows into {DB}")
        for row in con.execute("SELECT source, language, COUNT(*) FROM jobs GROUP BY source, language"): #count how many jobs belong to each source and language combination 
            print(row)


if __name__ == "__main__":
    main() #runs only when the python file is called directly as main()
