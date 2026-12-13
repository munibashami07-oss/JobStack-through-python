"""Try your own candidate profile against the real jobs (handy for a live demo).

Run from the repository root:
    python -m project2.src.ml.job_fit.try_profile --skills "Python, SQL, Git" --experience 2 --top 3
    python -m project2.src.ml.job_fit.try_profile --skills "Python, SQL" --job-id "kaggle_pk:e15126eed2d2d0a7"
Exit codes: 0 ok, 1 job id not found / no comparable job, 2 invalid profile.
"""

import argparse
import sys

from pydantic import ValidationError

from .explanations import explain
from .matcher import build_demand_index, load_jobs, match, rank_jobs
from .schemas import CandidateProfile


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):  # job titles may contain characters a Windows console cannot print
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Compare one candidate profile with the real Project 1 jobs.")
    p.add_argument("--skills", required=True, help='comma separated, e.g. "Python, SQL, Git"')
    p.add_argument("--experience", type=float, default=None, help="years of experience (optional)")
    p.add_argument("--top", type=int, default=3, help="how many best jobs to show")
    p.add_argument("--min-job-skills", type=int, default=3, help="ignore jobs that state fewer skills")
    p.add_argument("--job-id", default=None, help='compare with ONE job, e.g. "kaggle_pk:abc123"')
    args = p.parse_args(argv)

    try:
        candidate = CandidateProfile(skills=[s for s in args.skills.split(",")], experience_years=args.experience)
    except ValidationError as e:
        print(f"Invalid profile: {e.errors()[0]['msg']}")
        return 2

    jobs = load_jobs()
    if args.job_id:
        index = {j.job_id: j for j in jobs}
        if args.job_id not in index:
            print(f"Job id not found: {args.job_id}")
            return 1
        print(explain(match(candidate, index[args.job_id], demand=build_demand_index(jobs))))
        return 0

    ranked = rank_jobs(candidate, jobs, top_n=args.top, min_job_skills=args.min_job_skills)
    if not ranked:
        print(f"No job states at least {args.min_job_skills} skills that can be compared. Try --min-job-skills 1.")
        return 1
    for r in ranked:
        print(explain(r))
        print("-" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
