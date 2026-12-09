"""Prediction interface (Person 2).

    from project2.src.ml.salary_prediction.predict import predict_salary
    predict_salary({"role": "Sales Executive", "city": "Lahore", "experience_years": 2,
                    "skills": ["Communication", "CRM"]})
"""
import joblib
import pandas as pd

from .config import CURRENCY, FEATURES, MODEL_DIR, PERIOD

REQUIRED = ["role"]
_cache = {}


def load_model(name="random_forest"):
    path = MODEL_DIR / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No saved model {path}. Run train_models first.")
    if name not in _cache:
        _cache[name] = joblib.load(path)
    return _cache[name]


def _to_frame(job: dict) -> pd.DataFrame:
    if not isinstance(job, dict):
        raise TypeError("job must be a dict")
    missing = [k for k in REQUIRED if not job.get(k)]
    if missing:
        raise ValueError(f"Missing required field(s): {missing}")
    skills = job.get("skills") or []
    if isinstance(skills, str):
        skills = [s for s in skills.split("|") if s]
    if not isinstance(skills, (list, tuple)):
        raise TypeError("skills must be a list or a 'A|B' string")
    row = {c: job.get(c) for c in FEATURES}
    row["skills"] = "|".join(skills)
    row["n_skills"] = job.get("n_skills", len(skills))
    exp = job.get("experience_years")
    if exp is not None and (not isinstance(exp, (int, float)) or exp < 0):
        raise ValueError("experience_years must be a non-negative number")
    return pd.DataFrame([row], columns=FEATURES)


def predict_salary(job: dict, model_name="random_forest") -> dict:
    estimate = float(load_model(model_name).predict(_to_frame(job))[0])
    return {
        "estimate": round(estimate, -4),  # nearest 10,000: no false precision
        "currency": CURRENCY, "period": PERIOD, "model": model_name,
        "note": "Advertised-salary estimate for sales-type roles on Rozee.pk; "
                "small training set, typical error is large.",
    }
