"""API tests for the salary endpoints (/api/salary/*).

Most tests use the real trained model (project2/models/salary/ridge_final.joblib), so they prove the
whole chain works: request validation -> salary_service -> model -> response. The failure cases
(model missing, service errors) use monkeypatch so they do not depend on the model file.

Run:  python -m pytest tests/test_backend_salary_api.py -q
"""
import re
import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from backend.app.main import app  # noqa: E402
from backend.app.services import salary_service  # noqa: E402
from test_backend_jobs_locations import DATA, SCHEMA  # noqa: E402

VALID = {
    "role": "Sales Executive",
    "category": "Business Development",
    "city": "Lahore",
    "employment_type": "Full Time/Permanent",
    "experience_years": 2,
    "skills": ["Communication", "CRM"],
}
RESPONSE_KEYS = {"estimate", "currency", "period", "model", "typical_error", "note", "warnings"}


@pytest.fixture(autouse=True)
def fresh_model_cache():
    """Every test starts and ends with an empty model cache, so tests cannot affect each other."""
    salary_service.reset_model_cache()
    yield
    salary_service.reset_model_cache()


@pytest.fixture()
def client():
    return TestClient(app)


@pytest.fixture()
def model_missing(monkeypatch, tmp_path):
    """Point the service at a model file that does not exist."""
    monkeypatch.setenv(salary_service.MODEL_PATH_ENV, str(tmp_path / "no_such_model.joblib"))
    salary_service.reset_model_cache()


def post(client, body):
    return client.post("/api/salary/predict", json=body)


def error_fields(response):
    """Names of the body fields that FastAPI's validation complained about."""
    return {e["loc"][1] for e in response.json()["detail"] if len(e["loc"]) > 1}


# ================================================================ valid prediction
def test_valid_prediction_returns_200_and_correct_format(client):
    r = post(client, VALID)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == RESPONSE_KEYS
    assert isinstance(body["estimate"], float)
    assert isinstance(body["warnings"], list) and body["warnings"] == []
    assert body["model"] == "ridge_final"
    assert isinstance(body["note"], str) and body["note"]


def test_salary_units_are_annual_pkr(client):
    body = post(client, VALID).json()
    assert body["currency"] == "PKR"
    assert body["period"] == "year"
    assert body["typical_error"] == 361_052  # PKR per year (project2 final_evaluation.md)
    assert body["estimate"] % 10_000 == 0  # rounded to the nearest 10,000 PKR
    assert 100_000 <= body["estimate"] <= 10_000_000  # an annual figure, not a monthly one


def test_api_returns_exactly_what_the_service_returns(client):
    assert post(client, VALID).json() == salary_service.predict_salary(VALID)


def test_only_role_is_enough_but_warns_about_employment_type(client):
    r = post(client, {"role": "Sales Executive"})
    assert r.status_code == 200
    assert any("employment_type" in w for w in r.json()["warnings"])


def test_unknown_city_and_skill_give_200_with_warnings(client):
    r = post(client, {**VALID, "city": "Atlantis", "skills": ["Communication", "Quantum Knitting"]})
    assert r.status_code == 200
    warnings = " ".join(r.json()["warnings"])
    assert "Atlantis" in warnings and "Quantum Knitting" in warnings


def test_experience_above_training_range_warns(client):
    r = post(client, {**VALID, "experience_years": 15})
    assert r.status_code == 200
    assert any("training range" in w for w in r.json()["warnings"])


def test_text_is_trimmed_and_case_insensitive(client):
    a = post(client, VALID).json()["estimate"]
    b = post(client, {**VALID, "city": "  lahore  ", "role": "  Sales Executive "}).json()["estimate"]
    assert a == b


# ================================================================ missing required fields
@pytest.mark.parametrize("body", [{}, {"city": "Lahore"}, {"category": "Business Development", "skills": ["CRM"]}])
def test_missing_role_is_422(client, body):
    r = post(client, body)
    assert r.status_code == 422
    assert "role" in error_fields(r)


def test_empty_request_body_is_422(client):
    r = client.post("/api/salary/predict")
    assert r.status_code == 422


def test_body_that_is_not_json_is_422(client):
    r = client.post("/api/salary/predict", content="not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


# ================================================================ invalid data types
@pytest.mark.parametrize("field,value", [
    ("role", 123),
    ("role", ["Sales"]),
    ("category", 5),
    ("city", True),
    ("employment_type", {"a": 1}),
    ("experience_years", "abc"),
    ("experience_years", "3"),  # a number sent as text is rejected, not guessed
    ("experience_years", True),
    ("experience_years", [2]),
    ("skills", "Communication|CRM"),  # the API wants a list
    ("skills", [1, 2]),
    ("skills", [["CRM"]]),
])
def test_wrong_data_types_are_422(client, field, value):
    r = post(client, {**VALID, field: value})
    assert r.status_code == 422, r.text
    assert field in error_fields(r)


# ================================================================ invalid input values
@pytest.mark.parametrize("field,value", [
    ("role", ""),
    ("role", "   "),
    ("role", "x" * 201),
    ("city", "x" * 201),
    ("experience_years", -1),
    ("experience_years", 51),
    ("experience_years", -0.5),
    ("skills", ["CRM"] * 51),
])
def test_invalid_values_are_422(client, field, value):
    r = post(client, {**VALID, field: value})
    assert r.status_code == 422, r.text
    assert field in error_fields(r)


def test_boundary_experience_values_are_accepted(client):
    for years in (0, 8, 50, 2.5):
        assert post(client, {**VALID, "experience_years": years}).status_code == 200


def test_unknown_field_is_rejected_so_frontend_typos_are_caught(client):
    r = post(client, {**VALID, "experience": 3})
    assert r.status_code == 422
    assert "experience" in error_fields(r)


def test_null_optional_fields_are_allowed(client):
    r = post(client, {"role": "Sales Executive", "category": None, "city": None, "employment_type": None,
                      "experience_years": None, "skills": None})
    assert r.status_code == 200


def test_service_invalid_input_error_becomes_422(client, monkeypatch):
    def boom(job):
        raise salary_service.InvalidSalaryInput("'skills' must be a list of strings")
    monkeypatch.setattr(salary_service, "predict_salary", boom)
    r = post(client, VALID)
    assert r.status_code == 422
    assert r.json() == {"detail": "'skills' must be a list of strings"}


# ================================================================ model unavailable
def test_predict_returns_503_when_model_is_missing(client, model_missing):
    r = post(client, VALID)
    assert r.status_code == 503
    assert r.json() == {"detail": "Salary model is not available"}
    assert "no_such_model" not in r.text  # no server paths leak to the client


def test_health_reports_unavailable_model_with_200(client, model_missing):
    r = client.get("/api/salary/health")
    assert r.status_code == 200
    body = r.json()
    assert body["available"] is False and body["status"] == "unavailable"
    assert body["file_exists"] is False and body["loadable"] is False
    assert "no_such_model" not in r.text


def test_model_info_returns_503_when_model_is_missing(client, model_missing):
    r = client.get("/api/salary/model-info")
    assert r.status_code == 503
    assert r.json() == {"detail": "Salary model is not available"}


def test_corrupt_model_file_is_503_not_a_crash(client, monkeypatch, tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"this is not a model")
    monkeypatch.setenv(salary_service.MODEL_PATH_ENV, str(bad))
    salary_service.reset_model_cache()
    assert post(client, VALID).status_code == 503
    health = client.get("/api/salary/health").json()
    assert health["file_exists"] is True and health["loadable"] is False and health["available"] is False


# ================================================================ prediction service failure
def test_service_prediction_error_becomes_500(client, monkeypatch):
    def boom(job):
        raise salary_service.SalaryPredictionError("secret internal detail: matrix is singular")
    monkeypatch.setattr(salary_service, "predict_salary", boom)
    r = post(client, VALID)
    assert r.status_code == 500
    assert r.json() == {"detail": "Salary prediction failed"}
    assert "secret" not in r.text


def test_unexpected_exception_becomes_clean_500(client, monkeypatch):
    def boom(job):
        raise RuntimeError("secret bug at /srv/app/x.py")
    monkeypatch.setattr(salary_service, "predict_salary", boom)
    r = post(client, VALID)
    assert r.status_code == 500
    assert r.json() == {"detail": "Salary prediction failed"}
    assert "secret" not in r.text


def test_service_model_unavailable_error_becomes_503(client, monkeypatch):
    def boom(job):
        raise salary_service.SalaryModelUnavailable("Salary model file not found: /srv/secret/path")
    monkeypatch.setattr(salary_service, "predict_salary", boom)
    r = post(client, VALID)
    assert r.status_code == 503
    assert "secret" not in r.text


def test_request_is_passed_to_the_service_unchanged(client, monkeypatch):
    seen = {}

    def spy(job):
        seen.update(job)
        return {"estimate": 500000.0, "currency": "PKR", "period": "year", "model": "ridge_final",
                "typical_error": 361052, "note": "n", "warnings": []}
    monkeypatch.setattr(salary_service, "predict_salary", spy)
    assert post(client, VALID).status_code == 200
    assert seen == {**VALID, "experience_years": 2}


# ================================================================ health and model-info
def test_health_ok_when_model_is_available(client):
    r = client.get("/api/salary/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "available": True, "model": "ridge_final", "file_exists": True,
                        "loadable": True, "message": "Salary model is ready"}


def test_health_does_not_crash_if_status_check_raises(client, monkeypatch):
    def boom():
        raise RuntimeError("disk exploded")
    monkeypatch.setattr(salary_service, "model_status", boom)
    r = client.get("/api/salary/health")
    assert r.status_code == 200 and r.json()["available"] is False
    assert "exploded" not in r.text


def test_model_info_content(client):
    r = client.get("/api/salary/model-info")
    assert r.status_code == 200
    info = r.json()
    assert info["model"] == "ridge_final"
    assert "Ridge" in info["algorithm"]
    assert info["target_unit"] == "PKR per year"
    assert info["currency"] == "PKR" and info["period"] == "year"
    ev = info["evaluation"]
    assert ev["metric"] == "MAE" and ev["unit"] == "PKR per year"
    assert ev["test_mae"] == 361_052 and ev["test_rows"] == 21 and ev["training_rows"] == 89
    assert info["input"]["required"] == ["role"]
    assert "Lahore" in info["input"]["values"]["city"]
    assert "CRM" in info["input"]["values"]["skills"]
    assert info["input"]["experience_years"]["max"] == 50
    assert info["limitations"]


def test_model_info_values_match_the_project2_evaluation_report():
    """The figures in model-info must match project2/reports/evaluation/final_evaluation.md."""
    from backend.app.api.routes import salary as routes
    report = (ROOT / "project2" / "reports" / "evaluation" / "final_evaluation.md").read_text(encoding="utf-8")

    def number_after(label):
        return int(re.search(label + r"[^0-9]*([\d,]+)", report).group(1).replace(",", ""))

    assert salary_service.TEST_MAE_PKR_PER_YEAR == number_after(r"\| MAE")
    assert routes.TEST_RMSE_PKR_PER_YEAR == number_after(r"\| RMSE")
    cv = re.search(r"Best inner-CV MAE.*?\*\*([\d,]+) PKR/year\*\*", report).group(1)
    assert routes.CV_MAE_PKR_PER_YEAR == int(cv.replace(",", ""))


# ================================================================ docs, CORS and the existing API
def test_openapi_lists_the_three_salary_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "get" in paths["/api/salary/health"]
    assert "get" in paths["/api/salary/model-info"]
    assert "post" in paths["/api/salary/predict"]


def test_cors_allows_post_from_the_frontend_origin(client):
    r = client.options("/api/salary/predict", headers={
        "Origin": "http://localhost:5173",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    })
    assert r.status_code == 200
    assert "POST" in r.headers["access-control-allow-methods"]
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"


@pytest.fixture()
def project1_client(tmp_path, monkeypatch):
    db = tmp_path / "test.db"
    con = sqlite3.connect(db)
    con.executescript(SCHEMA + DATA)
    con.commit()
    con.close()
    monkeypatch.setenv("JOBSTACK_DB", str(db))
    return TestClient(app)


def test_existing_project1_endpoints_still_work(project1_client):
    c = project1_client
    assert c.get("/health").json() == {"status": "ok"}
    for path in ("/jobs", "/locations", "/skills", "/skills/pairs", "/analytics/summary"):
        assert c.get(path).status_code == 200, path
    # Project 1 routes are still read-only
    assert c.post("/jobs").status_code == 405


def test_project1_and_salary_routes_work_in_the_same_app(project1_client):
    assert project1_client.get("/skills").status_code == 200
    assert post(project1_client, VALID).status_code == 200
    assert project1_client.get("/skills").status_code == 200
