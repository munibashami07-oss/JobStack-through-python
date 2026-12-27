# Match Prediction API (Project 3)

The Project 3 candidate–job matching model is exposed through the **existing** JobStack FastAPI app (`backend/app/main.py`) under the `/api/match` prefix. All Project 1 and Project 2 routes remain unchanged.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/match/health` | Check whether the trained checkpoint and frozen vocabulary are loaded |
| GET | `/api/match/model-info` | Active model metadata, feature contract, baseline formula, verified proxy validation metrics, and limitations |
| POST | `/api/match/predict` | Compute a compatibility score for one candidate–job pair |
| GET | `/api/match/demo/catalog` | List the 9 clearly labelled **SYNTHETIC** demo pairs |
| GET | `/api/match/demo/jobs` | List real job postings with extracted skills (`split`: `train`, `val`, or `test`) |

Interactive OpenAPI documentation: `http://127.0.0.1:8000/docs` (section **match**).

## Running the backend locally

From the repository root:

```bash
uvicorn backend.app.main:app --reload
```

By default, the service runs on `http://127.0.0.1:8000`.

## Required artifacts

| Artifact | Purpose |
| --- | --- |
| `models/project3/matching_model_v1.pt` | Self-contained PyTorch checkpoint (weights, config, frozen vocabulary, fitted numeric preprocessor, embedded metadata) |
| `models/project3/matching_model_v1.json` | Human-readable metadata sidecar written alongside the checkpoint |
| `project3/data/processed/skill_vocabulary.json` | Frozen 15-skill vocabulary used by Person 1 features and explanations |
| `project3/data/processed/jobs_featurised.csv` | 300 featurised job postings (`job_id` lookup and `/demo/jobs`) |
| `project3/data/demo/demo_pairs_SYNTHETIC.json` | 9 synthetic demonstration candidate–job pairs |

## How the trained checkpoint is loaded

`project3/inference/model_loader.py` lazily loads `models/project3/matching_model_v1.pt` once using a thread-safe cache (`MatchScorer.from_checkpoint` in `project3/model/inference.py`):

- Uses `torch.load(path, map_location="cpu", weights_only=True)` (tensors and plain metadata only — no arbitrary code execution).
- Verifies `schema_version == "p3-model-1"` and that vocabulary length matches `model_config.vocab_size` (15).
- Runs in evaluation mode (`model.eval()`), disables gradients on all parameters (`requires_grad_(False)`), and executes inference under `@torch.no_grad()`.
- Caches the scorer instance so repeated requests do not reload the checkpoint.
- Set `JOBSTACK_MATCH_MODEL` to override the checkpoint path (used in tests for missing/corrupt checkpoint verification).

## Checkpoint availability and fallback behavior

| Checkpoint state | `GET /api/match/health` | `GET /api/match/model-info` | `POST /api/match/predict` |
| --- | --- | --- | --- |
| Valid (`matching_model_v1.pt` loads) | `200`, `status: "ok"`, `available: true` | `score_source_active: "trained_model_v1"`, `evaluation.status: "reported_proxy_val"` | `200`, `score_source: "trained_model_v1"`, numeric `logit` |
| Missing (`file_exists: false`) | `200`, `status: "unavailable"`, `available: false` | `score_source_active: "interim_feature_formula"`, `evaluation.status: "pending"` | `200` with explicit baseline fallback warning, `score_source: "interim_feature_formula"`, `logit: null` — **or `503`** when `require_trained_model: true` |
| Corrupt / incompatible (`file_exists: true`, `loadable: false`) | `200`, `status: "unavailable"`, `file_exists: true`, `loadable: false` | `score_source_active: "unavailable"`, `evaluation.status: "pending"` | **`503`** (never silently falls back to the baseline formula) |

The interim baseline formula is deterministic and explicitly labelled — it is **never** presented as an ML prediction:

```text
fit = 1.0                      if exp_compat >= 0
    = 0.5                      if exp_compat is unknown
    = max(0, 1 + exp_compat/5) if exp_compat < 0
score = round(clip(0.7 * f_overlap_required + 0.3 * fit, 0, 1), 4)
```

## Endpoints and example requests

### `GET /api/match/health`

```bash
curl http://127.0.0.1:8000/api/match/health
```

```json
{
  "status": "ok",
  "available": true,
  "model": "matching_model_v1",
  "file_exists": true,
  "loadable": true,
  "vocabulary_loadable": true,
  "message": "Trained model matching_model_v1 loaded successfully"
}
```

### `GET /api/match/model-info`

```bash
curl http://127.0.0.1:8000/api/match/model-info
```

Returns `model`, `algorithm`, `checkpoint_path`, `checkpoint_schema`, `created_utc`, `score_source_active`, `score_semantics`, `feature_contract`, `interim_score`, `evaluation`, `training_data`, and `limitations`.

When `matching_model_v1.pt` is loaded, `evaluation` exposes only the **embedded proxy validation/train metrics** (`status: "reported_proxy_val"`, `metric: "val_auc"`, `value: 0.9861`, `rows: 48`, `best_epoch: 24`, `val_accuracy: 0.9167`, `val_loss: 0.1884`). Held-out test metrics are not embedded in the checkpoint and are never fabricated.

### `POST /api/match/predict`

Request fields (unknown fields are rejected with `422`):

| Field | Required | Type | Rules |
| --- | --- | --- | --- |
| `candidate_id` | yes | string | 1–200 chars after trimming (`SYNTHETIC_` prefix for demo profiles) |
| `job_id` | yes | string | 1–200 chars: a `demo_job_*` id or a `posting_id` from `jobs_featurised.csv` |
| `candidate_skills` | no | list of strings or null | Max 50 items; empty list `[]` is allowed and emits a warning |
| `candidate_experience_years` | no | JSON number or null | 0–50 (strings and booleans rejected with `422`); unknown stays null |
| `role` | no | string or null | Display-only echo; does not affect the score |
| `require_trained_model` | no | bool | Default `false`; if `true` and checkpoint is missing, returns `503` instead of using the baseline formula |

Validation rules:
- Empty/missing `job_skills` on a resolved job posting (e.g. a real job with no extracted skills) returns **`422`**.
- Unknown `job_id` or unknown `demo_job_*` returns **`422`**.
- Missing checkpoint with `require_trained_model: true`, corrupt checkpoint, or missing vocabulary returns **`503`**.

Example request:

```bash
curl -X POST http://127.0.0.1:8000/api/match/predict \
  -H "Content-Type: application/json" \
  -d '{"candidate_id": "SYNTHETIC_strong_01", "job_id": "demo_job_strong_01"}'
```

Key response fields:

| Field | Meaning |
| --- | --- |
| `compatibility_score` | Bounded `[0, 1]` compatibility proxy — **NOT a probability of hiring** |
| `logit` | Raw neural network logit when `score_source == "trained_model_v1"`; `null` for `interim_feature_formula` |
| `score_source` | `"trained_model_v1"` or `"interim_feature_formula"` |
| `score_semantics` | Explicit non-probability disclaimer matching the active scorer |
| `matched_skills` / `missing_skills` | Full canonical skill lists (rare skills outside the 15-skill vocabulary stay visible) |
| `contributing_features` | Deterministic descriptive summaries of the 7 engineered `f_*` features — **not neural-network feature attributions** |
| `experience` | `candidate_years`, `job_minimum_years`, `band`, `compat_years` (`null` when unknown) |
| `warnings` | Unmapped/rare skills, unknown experience, role display-only note, or baseline fallback notice |
| `model` | `{ "name", "available", "artifact_status" }` |
| `data_provenance` | Source file paths and label provenance |
| `limitations` | Dataset, vocabulary, and score-interpretation disclaimers |
| `is_synthetic` | `true` whenever the candidate is a synthetic demo profile |

### `GET /api/match/demo/catalog`

```bash
curl http://127.0.0.1:8000/api/match/demo/catalog
```

Returns `{ "pairs": [...], "note": "..." }` containing the 9 synthetic demo pairs (3 strong, 3 partial, 3 weak).

### `GET /api/match/demo/jobs`

```bash
curl "http://127.0.0.1:8000/api/match/demo/jobs?limit=5&split=train"
```

Query parameters: `limit` (`1..100`, default `20`), `split` (`"train" | "val" | "test"`, default `"train"`; any other value returns `422`). Only jobs with at least one extracted skill are returned.

## Running the tests

From the repository root:

```bash
# Backend match routes + Project 1/2 API smoke regression
pytest backend/tests/test_match_routes.py -v

# Project 3 inference, schema, explainer, feature, and trained-model tests
pytest project3/tests/ -v

# Project 1 and Project 2 regression suites
pytest tests/ -v
pytest project2/tests/ -v
```

## Synthetic / proxy data and known limitations

- **No real candidate profiles or hiring outcomes exist.** `matching_model_v1.pt` was trained on synthetic/proxy pairs created via same-origin sampling (`label_source: "proxy_same_origin_sampling"`, `is_synthetic: true`), using **62 of 300** job postings (238 skipped due to few extracted skills): 352 train pairs, 48 validation pairs, and 96 test pairs.
- **Validation metrics are proxy metrics only.** `val_auc=0.9861` and `val_accuracy=0.9167` reflect how well the model separates proxy pairs on 6 validation jobs; they do **not** measure real-world hiring performance. Held-out test metrics are not embedded in `matching_model_v1.pt`.
- **Small frozen vocabulary:** Only 15 skills are encoded (`AWS`, `C#`, `C++`, `Communication`, `Excel`, `Git`, `Java`, `JavaScript`, `Node.js`, `PHP`, `Python`, `React`, `SQL`, `Teamwork`, `TypeScript`). Skills outside this vocabulary (e.g. `Docker`, `Linux`, `Pandas`, `Django`, `Problem Solving`) are kept visible in `missing_skills` and warnings rather than silently dropped.
- **Explanations are descriptive, not causal attributions:** `contributing_features` summarize the 7 engineered numeric features deterministically and are not SHAP values, gradients, or neural-network weights.
- **PyTorch version difference:** `matching_model_v1.pt` records `torch_version: "2.16.0+cpu"` and loads cleanly under PyTorch `2.13.0` with `weights_only=True`.
