"""Generate test-set figures from the saved test_residuals.csv (Person 3 — B4).

Reads the already-saved CSV; does NOT re-evaluate the test set.
Produces:
  - figures/test_predicted_vs_actual.png
  - figures/test_residuals_by_role.png

Usage (from repo root):
    python -m project2.src.ml.evaluation.generate_test_figures
"""
from __future__ import annotations

from pathlib import Path

from project2.src.ml.evaluation.error_analysis import generate_test_figures, FIGURES_DIR

RESID_CSV = (
    Path(__file__).resolve().parents[4]
    / "project2" / "reports" / "evaluation" / "test_residuals.csv"
)


def main() -> None:
    if not RESID_CSV.exists():
        raise FileNotFoundError(
            f"test_residuals.csv not found at {RESID_CSV}.\n"
            "Run evaluate_best_model.py once first (see README)."
        )
    p1, p2 = generate_test_figures(RESID_CSV)
    print(f"Saved: {p1}")
    print(f"Saved: {p2}")


if __name__ == "__main__":
    main()
