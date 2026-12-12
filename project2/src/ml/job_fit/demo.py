"""Run example candidates against the real Project 1 jobs and write the example output file.

Run from the repository root:
    python -m project2.src.ml.job_fit.demo
"""

import pathlib
import sys

from .explanations import explain
from .matcher import load_jobs, rank_jobs
from .schemas import CandidateProfile

OUT = pathlib.Path(__file__).resolve().parents[3] / "reports" / "job_fit" / "example_outputs.md"

EXAMPLES = {
    "Backend / cloud candidate (2 years)": CandidateProfile(
        skills=["Python", "SQL", "Git", "Docker", "AWS"], experience_years=2),
    "Web developer (fresh graduate)": CandidateProfile(
        skills=["JavaScript", "React", "HTML", "CSS", "Node.js"], experience_years=0),
    "Business / office candidate (3 years)": CandidateProfile(
        skills=["Excel", "Communication", "Teamwork"], experience_years=3),
}


def main(top_n: int = 3, min_job_skills: int = 3) -> None:
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles may not print every character in a job title
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    jobs = load_jobs()
    lines = ["# Job-fit example outputs", "",
             f"Real data: {len(jobs)} postings from `data/transformed/jobs_final.json`. "
             f"Only postings that state at least {min_job_skills} skills are ranked, because a score based on fewer skills is not informative.", ""]
    for name, candidate in EXAMPLES.items():
        lines += [f"## {name}", f"Profile: skills {candidate.skills}, experience {candidate.experience_years} years", ""]
        ranked = rank_jobs(candidate, jobs, top_n=top_n, min_job_skills=min_job_skills)
        for r in ranked:
            lines += ["```text", explain(r), "```", ""]
        if not ranked:
            lines += ["No posting states enough skills to compare.", ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
