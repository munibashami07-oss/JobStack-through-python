# Match Prediction API (Project 3)

Served by the existing FastAPI app under `/api/match`.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/match/health` | Is the tuned model and vocabulary loaded? |
| GET | `/api/match/model-info` | Model description and limitations |
| POST | `/api/match/predict` | Score one candidate-job pair |
| GET | `/api/match/demo/catalog` | Synthetic demo pairs |
| GET | `/api/match/demo/jobs` | Real job postings with extracted skills |

## Run

```bash
uvicorn backend.app.main:app --reload
```

Docs: http://127.0.0.1:8000/docs

## Example

```bash
curl -X POST http://127.0.0.1:8000/api/match/predict \
  -H "Content-Type: application/json" \
  -d '{"candidate_id": "SYNTHETIC_strong_01", "job_id": "demo_job_strong_01"}'
```

Request fields: `candidate_id` and `job_id` (required), `candidate_skills`,
`candidate_experience_years` (0-50) and `role` (optional). Unknown fields give 422.

## Model

The API loads `models/project3/matching_model_tuned.pt`. If it is missing or
unusable, prediction returns 503; there is no formula fallback.

`compatibility_score` is an uncalibrated score trained on synthetic/proxy
labels. It is not a hiring probability.

## Tests

```bash
pytest backend/tests -q
```
