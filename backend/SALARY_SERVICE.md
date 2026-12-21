# Salary prediction service

`backend/app/services/salary_service.py` wraps the trained Project 2 model
(`project2/models/salary/ridge_final.joblib`, a tuned Ridge regression) for the existing JobStack
backend. It predicts the **advertised annual salary in PKR** for one job. It does not train, edit or
replace the model, and it does not touch the Project 1 routes, database or services.

## Use it from Python

```python
from backend.app.services import salary_service

result = salary_service.predict_salary({
    "role": "Sales Executive",
    "category": "Business Development",
    "city": "Lahore",
    "employment_type": "Full Time/Permanent",
    "experience_years": 2,
    "skills": ["Communication", "CRM"],
})
# {"estimate": 600000.0, "currency": "PKR", "period": "year", "model": "ridge_final",
#  "typical_error": 361052, "note": "...", "warnings": []}
```

Run from the repository root (`uvicorn backend.app.main:app`), like the rest of the backend.

## Input

| Field | Required | Type | Notes |
| --- | --- | --- | --- |
| `role` | yes | text | Job title. **Currently has no effect on the estimate** (see Limits). |
| `category` | no | text | Rozee industry, e.g. `Business Development`, `Information Technology`. |
| `city` | no | text | e.g. `Lahore`, `Karachi`, `Islamabad`. |
| `employment_type` | **send it** | text | `Full Time/Permanent`, `First Shift (Day)`, `Internship`. |
| `experience_years` | no | number 0-50 | The model was trained on 0-8 years. |
| `skills` | no | list of names, or `"A|B"` | 17 skills known to the model (list below). |

Other keys are ignored. `n_skills` is computed by the service from `skills`; a value sent by a
client is ignored. Text is matched case-insensitively to the training spelling. Use
`salary_service.get_input_spec()` to get the exact accepted values (handy for dropdowns).

Known skills: Business Development, CRM, Communication, Customer Service, Data Analysis, Digital
Marketing, Excel, Lead Generation, Leadership, Microsoft Office, Negotiation, Presentation,
Problem Solving, Sales, Social Media, Teamwork, Time Management.

Unknown cities, categories, roles and skills never crash the service. They are handled the way
the model was trained to handle rare values, and each one adds a message to `warnings`.

## Output

| Key | Meaning |
| --- | --- |
| `estimate` | Predicted annual salary, rounded to the nearest 10,000 (same rule as `project2/.../predict.py`). |
| `currency`, `period` | Always `PKR` and `year`. |
| `model` | `ridge_final`. |
| `typical_error` | Mean absolute error on the 21 held-out rows: 361,052 PKR per year (`final_evaluation.md`). |
| `note` | Plain-language scope statement to show next to the number. |
| `warnings` | List of strings, empty when everything was recognised. Show them to the user. |

## Errors (all subclasses of `SalaryServiceError`)

| Exception | When | Suggested HTTP status |
| --- | --- | --- |
| `InvalidSalaryInput` (also a `ValueError`) | missing role, wrong type, `experience_years` out of range, bad skills | 422 |
| `SalaryModelUnavailable` | model file missing, cannot be loaded, or its columns differ from the Project 2 config | 503 |
| `SalaryPredictionError` | the model raised, or returned NaN, infinity or a non-positive number | 500 |

`salary_service.model_status()` returns `{"file_exists", "loadable", ...}` for a health check.

### Example route for the API developer (not added to the backend)

```python
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from ..services import salary_service

router = APIRouter()

class SalaryRequest(BaseModel):
    role: str
    category: str | None = None
    city: str | None = None
    employment_type: str | None = None
    experience_years: float | None = None
    skills: list[str] | None = None

@router.post("/predict")
def predict(req: SalaryRequest):
    try:
        return salary_service.predict_salary(req.model_dump())
    except salary_service.InvalidSalaryInput as exc:
        raise HTTPException(422, str(exc))
    except salary_service.SalaryModelUnavailable:
        raise HTTPException(503, "Salary model is not available")
    except salary_service.SalaryPredictionError:
        raise HTTPException(500, "Salary prediction failed")
```

`backend/app/main.py` currently allows only `GET` in CORS (`allow_methods=["GET"]`); a POST route
needs `"POST"` added there. That file was not changed.

## Model file, path and deployment

- Default path: `<repo root>/project2/models/salary/ridge_final.joblib`, worked out from the
  location of `salary_service.py`, so it does not depend on the working directory. Override with
  the environment variable `JOBSTACK_SALARY_MODEL` (set by whoever runs the server, never from a
  request: the file is a pickle and must only come from our repository).
- The saved model refers to classes in `project2/`, so the **repository root must be deployed**
  and importable (the service adds it to `sys.path` if needed). If the host builds only the
  `backend/` folder, `project2/` is missing and the service raises `SalaryModelUnavailable`.
- **scikit-learn version:** the model was saved with scikit-learn 1.8.0, while the root
  `requirements.txt` pins 1.9.1. Predictions were identical for the cases tested, but loading with
  1.9.1 prints version warnings and is not guaranteed to be safe, so `backend/requirements.txt`
  pins `scikit-learn==1.8.0`. Tests pass under both versions.

## Tests

```
python -m pytest tests/test_salary_service.py -q
```

52 tests with the real model, covering valid input, the numbers matching a direct call of the saved
model, every invalid-input case, missing/corrupt/mismatched model files and failing predictions.

## Limits to tell users

- **`role` is ignored by the model.** Every job title appears fewer than 5 times in the 89 training
  rows, so the encoder pools all titles into one group. The estimate depends on category, city,
  employment type, experience and skills.
- **Missing `employment_type`:** all training rows had one, so a missing or unseen value is treated
  like the rare `Internship` group and lowers the estimate by about 30%. The service warns; send it.
- Trained on 110 sales-type postings from Rozee.pk (Aug-Dec 2026). Do not use it for other
  occupations. Typical error is about 361,000 PKR per year, on estimates of roughly 400,000 to
  2,000,000. Skills carry little signal ("Sales" is in every row).
- `experience_years` above 8 is outside the training range; the service warns.
