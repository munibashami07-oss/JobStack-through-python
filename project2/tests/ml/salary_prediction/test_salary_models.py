import joblib
import numpy as np
import pandas as pd
import pytest

from project2.src.ml.salary_prediction import predict as predict_mod
from project2.src.ml.salary_prediction.baseline import MedianBaseline
from project2.src.ml.salary_prediction.config import FEATURES, TARGET
from project2.src.ml.salary_prediction.pipeline import candidate_models


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame({
        "role": rng.choice(["Sales Executive", "Sales Manager", "Telesales Agent"], n),
        "category": rng.choice(["BPO", "FMCG", None], n),
        "city": rng.choice(["Lahore", "Karachi", None], n),
        "employment_type": rng.choice(["Full Time/Permanent", "Internship"], n),
        "experience_years": rng.choice([0.0, 1.0, 3.0, np.nan], n),
        "n_skills": rng.integers(1, 9, n),
        "skills": rng.choice(["Sales|CRM", "Sales|Communication", "Sales"], n),
    })
    y = pd.Series(rng.integers(400_000, 2_000_000, n).astype(float), name=TARGET)
    return df[FEATURES], y


def test_baseline_global_and_fallback(data):
    X, y = data
    b = MedianBaseline(segment_col="category", min_count=5).fit(X, y)
    assert b.predict(X).shape == (len(X),)
    unseen = X.iloc[:1].copy(); unseen["category"] = "Never seen"
    assert b.predict(unseen)[0] == b.global_median_


@pytest.mark.parametrize("name", ["ridge", "random_forest", "gradient_boosting"])
def test_pipeline_fits_predicts_and_handles_unseen(data, name):
    X, y = data
    model = candidate_models()[name].fit(X, y)
    assert model.predict(X).shape == (len(X),)
    new = X.iloc[:2].copy()
    new["role"], new["city"], new["skills"] = "Totally New Role", "Atlantis", "Underwater Basket Weaving"
    pred = model.predict(new)
    assert np.isfinite(pred).all() and (pred > 0).all()


def test_saved_pipeline_round_trip(data, tmp_path):
    X, y = data
    model = candidate_models()["ridge"].fit(X, y)
    joblib.dump(model, tmp_path / "m.joblib")
    np.testing.assert_allclose(joblib.load(tmp_path / "m.joblib").predict(X), model.predict(X))


def test_predict_salary_output_and_invalid_input(data, tmp_path, monkeypatch):
    X, y = data
    joblib.dump(candidate_models()["ridge"].fit(X, y), tmp_path / "ridge.joblib")
    monkeypatch.setattr(predict_mod, "MODEL_DIR", tmp_path)
    predict_mod._cache.clear()
    out = predict_mod.predict_salary({"role": "Sales Executive", "skills": ["CRM"]}, "ridge")
    assert out["currency"] == "PKR" and out["period"] == "year" and out["estimate"] > 0
    with pytest.raises(ValueError):
        predict_mod.predict_salary({"city": "Lahore"}, "ridge")
    with pytest.raises(ValueError):
        predict_mod.predict_salary({"role": "X", "experience_years": -1}, "ridge")
    with pytest.raises(TypeError):
        predict_mod.predict_salary("not a dict", "ridge")
    with pytest.raises(FileNotFoundError):
        predict_mod.predict_salary({"role": "X"}, "nope")


# B1: default model name is "ridge_final" and works without an explicit model_name arg
def test_predict_salary_default_model_is_ridge_final(data, tmp_path, monkeypatch):
    """predict_salary({...}) with no model_name must use ridge_final, not random_forest."""
    X, y = data
    # Save a model under the new default name
    joblib.dump(candidate_models()["ridge"].fit(X, y), tmp_path / "ridge_final.joblib")
    monkeypatch.setattr(predict_mod, "MODEL_DIR", tmp_path)
    predict_mod._cache.clear()
    # Call without model_name — must not raise FileNotFoundError
    out = predict_mod.predict_salary({"role": "Sales Executive", "skills": ["CRM"]})
    assert out["model"] == "ridge_final"
    assert out["estimate"] > 0
    assert out["currency"] == "PKR"
