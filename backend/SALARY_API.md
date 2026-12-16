# Salary prediction API (Project 2)

The salary model is exposed through the **existing** JobStack FastAPI app (`backend/app/main.py`). No second app was created and all Project 1 routes are unchanged.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/salary/health` | Is the salary model available? |
| GET | `/api/salary/model-info` | Model name, target unit, evaluation figures, accepted input values |
| POST | `/api/salary/predict` | Predicted **annual** salary in **PKR** for one job |

Interactive docs: `http://127.0.0.1:8000/docs` (section "salary"). Run from the repository root:

```bash
uvicorn backend.app.main:app --reload
```

Files: `backend/app/schemas/salary.py` (schemas), `backend/app/api/routes/salary.py` (routes), `backend/app/services/salary_service.py` (Person 1's prediction service), `tests/test_backend_salary_api.py` (tests).

## The contract with the frontend (`POST /api/salary/predict`)

Send JSON with exactly these field names. **Unknown fields are rejected with 422**, so a typo such as `experience` instead of `experience_years` is caught.

| Field | Required | JSON type | Rules |
| --- | --- | --- | --- |
| `role` | **yes** | string | 1-200 characters after trimming. The current model does not use it. |
| `category` | no | string or null | up to 200 characters, e.g. `"Business Development"` |
| `city` | no | string or null | e.g. `"Lahore"`, `"Karachi"`, `"Islamabad"` |
| `employment_type` | no, **send it** | string or null | `"Full Time/Permanent"`, `"First Shift (Day)"` or `"Internship"`. A missing value is treated like `"Internship"` and lowers the estimate. |
| `experience_years` | no | number or null | 0 to 50 (a JSON number, not text). The model was trained on 0-8. |
| `skills` | no | list of strings or null | at most 50 items. Skills the model does not know are ignored with a warning. |

Text is matched case-insensitively and trimmed. Use `GET /api/salary/model-info` (`input.values`) to fill dropdowns with the exact accepted spellings of `category`, `city`, `employment_type` and `skills`.

Response (`200`):

| Field | Meaning |
| --- | --- |
| `estimate` | Predicted **annual** salary in **PKR**, rounded to the nearest 10,000 |
| `currency` | always `"PKR"` |
| `period` | always `"year"` (divide by 12 for a monthly figure) |
| `model` | `"ridge_final"` |
| `typical_error` | mean absolute error on held-out data, PKR per year (361,052) |
| `note` | scope statement to show next to the number |
| `warnings` | list of strings; show them to the user |

## Examples

### Valid request

```bash
curl -X POST http://127.0.0.1:8000/api/salary/predict \
  -H "Content-Type: application/json" \
  -d '{"role":"Sales Executive","category":"Business Development","city":"Lahore",
       "employment_type":"Full Time/Permanent","experience_years":2,
       "skills":["Communication","CRM"]}'
```

```json
{
  "estimate": 600000.0,
  "currency": "PKR",
  "period": "year",
  "model": "ridge_final",
  "typical_error": 361052,
  "note": "Advertised-salary estimate for sales-type roles on Rozee.pk, in PKR per year. Small training set; the typical error is large.",
  "warnings": []
}
```

### Only the required field (200, with a warning)

Request: `{"role": "Sales Executive"}`

```json
{
  "estimate": 640000.0,
  "currency": "PKR",
  "period": "year",
  "model": "ridge_final",
  "typical_error": 361052,
  "note": "Advertised-salary estimate for sales-type roles on Rozee.pk, in PKR per year. Small training set; the typical error is large.",
  "warnings": [
    "employment_type was not given. The model has no value for a missing/unknown employment_type and treats it like the rare 'Internship' group, which lowers the estimate. Send employment_type, e.g. 'Full Time/Permanent'."
  ]
}
```

### Missing required field (422)

Request: `{"city": "Lahore"}`

```json
{
  "detail": [
    {"type": "missing", "loc": ["body", "role"], "msg": "Field required", "input": {"city": "Lahore"}}
  ]
}
```

### Wrong data type (422)

Request: `{"role": "Sales Executive", "experience_years": "two"}`. A number field reports one entry for integers and one for decimals, both with `loc` ending in `experience_years`.

```json
{
  "detail": [
    {"type": "int_type", "loc": ["body", "experience_years", "int"], "msg": "Input should be a valid integer", "input": "two"},
    {"type": "float_type", "loc": ["body", "experience_years", "float"], "msg": "Input should be a valid number", "input": "two"}
  ]
}
```

### Invalid value (422)

Request: `{"role": "Sales Executive", "experience_years": -3}`

```json
{
  "detail": [
    {"type": "greater_than_equal", "loc": ["body", "experience_years"], "msg": "Input should be greater than or equal to 0", "input": -3, "ctx": {"ge": 0}}
  ]
}
```

### Model unavailable (503)

```json
{"detail": "Salary model is not available"}
```

### Prediction failure (500)

```json
{"detail": "Salary prediction failed"}
```

Server details are logged on the server and are never sent to the client.

### Health

`GET /api/salary/health` always answers `200`; read the `available` flag.

```json
{"status": "ok", "available": true, "model": "ridge_final", "file_exists": true, "loadable": true, "message": "Salary model is ready"}
```

When the model file is missing or cannot be loaded: `{"status": "unavailable", "available": false, "file_exists": false, "loadable": false, "message": "Salary model is not available", ...}`.

### Model info

`GET /api/salary/model-info` (lists shortened here; `503` if the model is unavailable):

```json
{
  "model": "ridge_final",
  "algorithm": "Ridge regression (tuned, alpha=10) with a log-transformed target",
  "target": "Advertised annual salary",
  "target_unit": "PKR per year",
  "currency": "PKR",
  "period": "year",
  "evaluation": {"metric": "MAE", "test_mae": 361052, "test_rmse": 572801, "test_rows": 21,
                 "cv_mae": 634125, "training_rows": 89, "unit": "PKR per year"},
  "training_data": "110 sales and business-development postings scraped from Rozee.pk (89 training rows, 21 held-out test rows)",
  "input": {
    "required": ["role"],
    "optional": ["category", "city", "employment_type", "experience_years", "skills"],
    "values": {"city": ["Chicha watni", "Faisalabad", "Gujranwala", "..."], "skills": ["Business Development", "CRM", "Communication", "..."]},
    "experience_years": {"min": 0, "max": 50, "trained_up_to": 8}
  },
  "limitations": ["Trained on 110 sales-type postings from Rozee.pk ...", "..."]
}
```

## Error summary

| Status | When | `detail` |
| --- | --- | --- |
| 422 | Missing field, wrong type, value out of range, unknown field (checked by FastAPI) | list of `{loc, msg, type}` |
| 422 | The service rejects the job after validation | a string |
| 503 | Model file missing, corrupt, or incompatible | `"Salary model is not available"` |
| 500 | The model failed or returned an unusable number | `"Salary prediction failed"` |

## How the pieces fit (agreed interface with Person 1)

The route calls `salary_service.predict_salary(job: dict) -> dict` from `backend/app/services/salary_service.py` (see `backend/SALARY_SERVICE.md`). The dict has the six request fields above; the result has the seven response fields. Service exceptions map to HTTP statuses: `InvalidSalaryInput` to 422, `SalaryModelUnavailable` to 503, `SalaryPredictionError` to 500.

## Tests

```bash
python -m pytest tests/test_backend_salary_api.py -q       # 52 salary API tests
python -m pytest tests -q                                   # everything
```

The salary API tests cover: a valid request, missing fields, wrong types, invalid values, unknown fields, model missing or corrupt, service and unexpected failures (no internals leak), response format and PKR/year units, health and model-info content, consistency of the evaluation figures with `project2/reports/evaluation/final_evaluation.md`, CORS for POST, and that the Project 1 endpoints still work in the same app.

## Deployment notes

- `backend/app/main.py` now allows `POST` in CORS (it was `GET` only).
- The deployed app must include the whole repository (the saved model imports `project2/`). The Render blueprint starts `uvicorn backend.app.main:app` from the repo root, so this holds. If `project2/` is missing, `/api/salary/health` reports `available: false` and `/api/salary/predict` returns 503.
- `scikit-learn` must be 1.8.0 (`backend/requirements.txt`). `deploy/requirements-deploy.txt` (used by `render.yaml`) pins it too, together with `joblib`, `scipy`, `numpy` and `pandas>=3`; without them the hosted API would report the model as unavailable.
