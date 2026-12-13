"""Tests for the live-demo helper try_profile.py (Person 4)."""
import pytest

from project2.src.ml.job_fit.matcher import DEFAULT_JOBS_PATH, load_jobs
from project2.src.ml.job_fit.try_profile import main

pytestmark = pytest.mark.skipif(not DEFAULT_JOBS_PATH.exists(), reason="Project 1 data not available")


def test_top_jobs_are_printed(capsys):
    assert main(["--skills", "Python, SQL, AWS", "--experience", "2", "--top", "2"]) == 0
    out = capsys.readouterr().out
    assert "Fit score" in out and "NOT a hiring decision" in out


def test_single_job_by_id(capsys):
    job_id = next(j.job_id for j in load_jobs() if j.required_skills)
    assert main(["--skills", "Python", "--job-id", job_id]) == 0
    assert job_id in capsys.readouterr().out


def test_unknown_job_id_and_invalid_profile(capsys):
    assert main(["--skills", "Python", "--job-id", "nope:1"]) == 1
    assert main(["--skills", "Python", "--experience", "-3"]) == 2
    assert "Invalid profile" in capsys.readouterr().out


def test_no_comparable_job_message(capsys):
    assert main(["--skills", "Python", "--min-job-skills", "99"]) == 1
    assert "No job states" in capsys.readouterr().out
