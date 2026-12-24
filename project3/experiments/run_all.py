"""One command for Person 3: study, final evaluation, fresh-process model load.

    python -m project3.experiments.run_all
"""
import subprocess
import sys

for module in ("project3.experiments.run_study", "project3.evaluation.final_evaluation",
               "project3.experiments.load_model"):
    print(f"\n=== {module} ===", flush=True)
    subprocess.run([sys.executable, "-m", module], check=True)
