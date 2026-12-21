"""Tests for backend/app/services/salary_service.py.

They use the real trained model (project2/models/salary/ridge_final.joblib), because the service
must never answer with a dummy model. Failure paths use temporary files or small stand-ins.
"""
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.services import salary_service as svc  # noqa: E402

JOB = {"role": "Sales Executive", "category": "Business Development", "city": "Lahore",
       "employment_type": "Full Time/Permanent", "experience_years": 2,
       "skills": ["Communication", "CRM"]}


@pytest.fixture(autouse=True)
def fresh_model(monkeypatch):
    monkeypatch.delenv(svc.MODEL_PATH_ENV, raising=False)
    svc.reset_model_cache()
    yield
    svc.reset_model_cache()


def _estimate(**changes):
    return svc.predict_salary({**JOB, **changes})["estimate"]


# ------------------------------------------------------------------ uses the real model
def test_valid_job_returns_annual_pkr_estimate():
    out = svc.predict_salary(JOB)
    assert out["currency"] == "PKR" and out["period"] == "year" and out["model"] == "ridge_final"
    assert out["estimate"] > 0 and out["estimate"] % 10_000 == 0
    assert out["typical_error"] == svc.TEST_MAE_PKR_PER_YEAR
    assert out["warnings"] == []


def test_estimate_equals_the_trained_model_output():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = joblib.load(svc.DEFAULT_MODEL_PATH)
    frame = pd.DataFrame([{"role": "Sales Executive", "category": "Business Development",
                           "city": "Lahore", "employment_type": "Full Time/Permanent",
                           "experience_years": 2.0, "n_skills": 2, "skills": "Communication|CRM"}])
    assert svc.predict_salary(JOB)["estimate"] == round(float(model.predict(frame)[0]), -4)


def test_model_features_match_project2_config():
    model = svc.load_model()
    assert list(model.feature_names_in_) == svc._feature_names()


def test_works_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert svc.DEFAULT_MODEL_PATH.is_absolute() and svc.DEFAULT_MODEL_PATH.is_file()
    assert svc.predict_salary(JOB)["estimate"] > 0


def test_model_path_can_be_overridden_by_environment(tmp_path, monkeypatch):
    copy = tmp_path / "copy.joblib"
    copy.write_bytes(svc.DEFAULT_MODEL_PATH.read_bytes())
    monkeypatch.setenv(svc.MODEL_PATH_ENV, str(copy))
    assert svc.predict_salary(JOB)["estimate"] == _estimate()


def test_prediction_is_deterministic_and_input_is_not_modified():
    job = dict(JOB, skills=["Communication", "CRM"])
    snapshot = {k: (list(v) if isinstance(v, list) else v) for k, v in job.items()}
    first, second = svc.predict_salary(job), svc.predict_salary(job)
    assert first == second and job == snapshot


# ------------------------------------------------------------------ input handling
@pytest.mark.parametrize("role", [None, "", "   ", 5, ["Sales"]])
def test_role_is_required_text(role):
    with pytest.raises(svc.InvalidSalaryInput):
        svc.predict_salary({"role": role})


def test_role_missing_entirely():
    with pytest.raises(svc.InvalidSalaryInput):
        svc.predict_salary({"city": "Lahore"})


@pytest.mark.parametrize("job", [None, "Sales", ["role"], 5])
def test_job_must_be_a_mapping(job):
    with pytest.raises(svc.InvalidSalaryInput):
        svc.predict_salary(job)


@pytest.mark.parametrize("value", [-1, "2", True, float("nan"), float("inf"), 51, [2]])
def test_invalid_experience_is_rejected(value):
    with pytest.raises(svc.InvalidSalaryInput):
        svc.predict_salary({**JOB, "experience_years": value})


@pytest.mark.parametrize("value", [5, {"a": 1}, [1], ["A|B"], ["x" * 201], ["s%d" % i for i in range(51)]])
def test_invalid_skills_are_rejected(value):
    with pytest.raises(svc.InvalidSalaryInput):
        svc.predict_salary({**JOB, "skills": value})


@pytest.mark.parametrize("field", ["category", "city", "employment_type"])
def test_text_fields_must_be_strings(field):
    with pytest.raises(svc.InvalidSalaryInput):
        svc.predict_salary({**JOB, field: 123})


def test_only_the_role_is_enough():
    out = svc.predict_salary({"role": "Sales Executive"})
    assert out["estimate"] > 0


def test_skills_string_equals_list():
    assert _estimate(skills="Communication|CRM") == _estimate(skills=["Communication", "CRM"])


def test_names_match_case_insensitively_without_warnings():
    out = svc.predict_salary({**JOB, "city": "  lahore ", "skills": ["communication", "crm"]})
    assert out["estimate"] == _estimate() and out["warnings"] == []


def test_unknown_values_work_and_are_reported():
    out = svc.predict_salary({"role": "Chief Wizard", "city": "Atlantis",
                              "skills": ["Communication", "Underwater Basket Weaving"]})
    assert out["estimate"] > 0
    text = " ".join(out["warnings"])
    assert "Atlantis" in text and "Underwater Basket Weaving" in text


def test_experience_above_training_range_is_flagged():
    out = svc.predict_salary({**JOB, "experience_years": svc.TRAIN_EXPERIENCE_MAX + 1})
    assert any("experience_years" in w for w in out["warnings"])


def test_n_skills_sent_by_client_is_ignored():
    assert svc.predict_salary({**JOB, "n_skills": 99})["estimate"] == _estimate()


def test_input_spec_lists_accepted_values():
    spec = svc.get_input_spec()
    assert spec["required"] == ["role"]
    assert "Lahore" in spec["values"]["city"] and "Communication" in spec["values"]["skills"]
    assert "missing" not in spec["values"]["category"]


# ------------------------------------------------------------------ failures
def test_missing_model_file_raises_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv(svc.MODEL_PATH_ENV, str(tmp_path / "nope.joblib"))
    with pytest.raises(svc.SalaryModelUnavailable):
        svc.predict_salary(JOB)
    status = svc.model_status()
    assert status["file_exists"] is False and status["loadable"] is False


def test_corrupt_model_file_raises_unavailable(tmp_path, monkeypatch):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"this is not a model")
    monkeypatch.setenv(svc.MODEL_PATH_ENV, str(bad))
    with pytest.raises(svc.SalaryModelUnavailable):
        svc.predict_salary(JOB)


def test_feature_mismatch_between_model_and_config_is_detected(monkeypatch):
    monkeypatch.setattr(svc, "_feature_names", lambda: ["role", "something_else"])
    with pytest.raises(svc.SalaryModelUnavailable):
        svc.load_model()


class _BrokenModel:
    feature_names_in_ = None

    def predict(self, X):
        raise RuntimeError("boom")


class _BadNumberModel:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return [self.value]


def test_model_failure_becomes_prediction_error(monkeypatch):
    monkeypatch.setattr(svc, "_model", _BrokenModel())
    with pytest.raises(svc.SalaryPredictionError):
        svc.predict_salary(JOB)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -5.0, 0.0])
def test_unusable_model_output_becomes_prediction_error(monkeypatch, value):
    monkeypatch.setattr(svc, "_model", _BadNumberModel(value))
    with pytest.raises(svc.SalaryPredictionError):
        svc.predict_salary(JOB)


def test_invalid_input_is_reported_before_the_model_is_touched(monkeypatch):
    monkeypatch.setattr(svc, "_model", _BrokenModel())
    with pytest.raises(svc.InvalidSalaryInput):
        svc.predict_salary({"role": ""})


# ------------------------------------------------------------------ missing values behave as in training
def _direct(**row):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = joblib.load(svc.DEFAULT_MODEL_PATH)
    base = {"role": "Sales Executive", "category": np.nan, "city": np.nan,
            "employment_type": "Full Time/Permanent", "experience_years": np.nan,
            "n_skills": 0, "skills": ""}
    return round(float(model.predict(pd.DataFrame([{**base, **row}]))[0]), -4)


def test_omitted_optional_fields_are_sent_as_nan_like_training():
    """None would skip the imputer and give a different estimate than NaN (the training value)."""
    out = svc.predict_salary({"role": "Sales Executive", "employment_type": "Full Time/Permanent"})
    assert out["estimate"] == _direct()
    assert out["warnings"] == []


def test_omitted_city_and_category_use_the_models_missing_group():
    with_none = svc.predict_salary({**JOB, "city": None, "category": None})["estimate"]
    assert with_none == _direct(experience_years=2.0, n_skills=2, skills="Communication|CRM")


def test_missing_employment_type_is_flagged_because_it_lowers_the_estimate():
    out = svc.predict_salary({k: v for k, v in JOB.items() if k != "employment_type"})
    assert any("employment_type" in w for w in out["warnings"])
    assert out["estimate"] < _estimate()


def test_unseen_employment_type_is_flagged():
    out = svc.predict_salary({**JOB, "employment_type": "Part Time"})
    assert sum("employment_type" in w for w in out["warnings"]) == 2
