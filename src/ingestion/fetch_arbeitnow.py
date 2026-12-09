#datetime and time is imported for making specific filenames
import datetime
import json
#pathlib is used to create and work with files and foldres( crud) operations
import pathlib
import time
#requests is imported , cuz it allows http requests to websites and apu (here its used to fetch data from api ) 
import requests

URL = "https://www.arbeitnow.com/api/job-board-api"
MAX_PAGES = 10 #pagination , tells max amount to prevent program to fetch unlimited pages

def main():
    jobs = []  #empty list
    for page in range(1, MAX_PAGES + 1): #storing data page  by page 
 #sends an API request  , params tells which page number e.g ?page=2, timeout is the wait limit , headers identifies ur app to the server
        r = requests.get(URL, params={"page": page}, timeout=30,
                         headers={"User-Agent": "JobStack-student-project"})
        r.raise_for_status()  #raises the response generated from the http checks if it was successfull( 200 , 404 ...etc) 
        batch = r.json().get("data", [])  #converts the json format to python data (dict) , .get("data",[]) retrieves the value associated with data key
        if not batch: #if batch is empty , return empty list 
            break
        jobs.extend(batch)  #adds all jobs from current page to existing jobs list 
        print(f"page {page}: {len(batch)} jobs") # f allows var , len(batch) counts how many times jobs listing was fetched 
        time.sleep(1.5) #for the next API request wait for 1.5 sec
#out creates and stors , the path object , inside data/raw 
    out = pathlib.Path("data/raw")
    #creates a directory , (parents=True ) a parent one if not created yet ,  exist_ok=True : if already exists dont raise errors 
    out.mkdir(parents=True, exist_ok=True)
    #create a format in this order %Y%m%d_%H%M storing date and time
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    path = out / f"arbeitnow_{stamp}.json" #the path object created (out) , (/) joins files and folders usingpathlib , to the  arbeitnow_{stamp}.json file name
    path.write_text(json.dumps({"data": jobs}), encoding="utf-8")  # convert from python dict to json format  , and text encoding should be utf-8 so that characters from different languages are handled correctly
    print(f"Saved {len(jobs)} jobs to {path}") 
#if jobs are present in the list   , then print the jobs[0]that accesses the first job , indent = 2 readable format , [:1200] first 1200 characters f
    if jobs:
        print(json.dumps(jobs[0], indent=2)[:1200])
if __name__ == "__main__":   #if the file name == main then print main() func
    main()
