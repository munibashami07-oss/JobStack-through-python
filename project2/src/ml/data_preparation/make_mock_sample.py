"""Create a clearly-labelled SYNTHETIC sample so Persons 2 and 3 can build and
test pipelines while real salary data is missing.

The features are real (from the Project 1 rows); the salary target is RANDOM
noise with a fake role effect. Any metric computed on it is meaningless.
Output goes to project2/data/mock/, never to project2/data/prepared/.

    python -m project2.src.ml.data_preparation.make_mock_sample
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from project2.src.ml.data_preparation.prepare_salary_data import build_prepared


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/transformed/jobs_final.csv")
    ap.add_argument("--out-dir", default="project2/data/mock")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    df = pd.read_csv(a.input)
    rng = np.random.default_rng(a.seed)
    # stable fake effect from characters (Python's hash() is randomised per run)
    role_effect = df["standardized_title"].map(lambda t: (sum(map(ord, str(t))) % 7) * 5000)
    base = 60000 + role_effect + rng.normal(0, 8000, len(df))
    df["salary_min"] = (base * 0.9 / 12).round(-2)
    df["salary_max"] = (base * 1.1 / 12).round(-2)
    df["currency"] = "PKR"
    df["salary_period"] = "month"
    prepared, _, summary = build_prepared(df, "PKR", a.seed)
    prepared.insert(0, "IS_SYNTHETIC", True)

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    f = out / "salary_mock_SYNTHETIC.csv"
    prepared.to_csv(f, index=False)
    (out / "README_MOCK.txt").write_text(
        "SYNTHETIC DATA. Salary values are random. Use ONLY to develop and test pipeline code.\n"
        "Never report metrics from this file. Real data: project2/data/prepared/.\n")
    print(f"wrote {f} rows={len(prepared)} split={summary['split_status']}")


if __name__ == "__main__":
    main()
