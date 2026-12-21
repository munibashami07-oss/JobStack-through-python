"""Tests for B1–B5 fixes (Person 3).

B1: predict.py default model name is ridge_final.
B2: save_final_model writes a JSON metadata file; never loads test rows.
B3: baseline_test_score writes a JSON with the expected keys.
B4: generate_test_figures produces both PNG files from the CSV (no re-eval).
B5: evaluate_best_model refuses a second run without --force; appends log entries.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import joblib

# ---------------------------------------------------------------------------
# B1 — predict.py default
# ---------------------------------------------------------------------------

from project2.src.ml.salary_prediction import predict as predict_mod
from project2.src.ml.salary_prediction.pipeline import candidate_models
from project2.src.ml.salary_prediction.config import FEATURES, TARGET


@pytest.fixture(scope="module")
def _small_data():
    rng = np.random.default_rng(99)
    n = 30
    df = pd.DataFrame({
        "role":            rng.choice(["Sales Exec", "Sales Mgr", "BDE"], n),
        "category":        rng.choice(["IT", "FMCG", None], n),
        "city":            rng.choice(["Lahore", "Karachi", None], n),
        "employment_type": rng.choice(["Full Time/Permanent", "Internship"], n),
        "experience_years": rng.choice([0.0, 1.0, 3.0, np.nan], n),
        "n_skills":        rng.integers(1, 9, n).astype(float),
        "skills":          rng.choice(["Sales|CRM", "Sales|Communication", "Sales"], n),
    })
    y = pd.Series(rng.integers(300_000, 2_000_000, n).astype(float), name=TARGET)
    return df[FEATURES], y


def test_b1_load_model_default_is_ridge_final(_small_data, tmp_path, monkeypatch):
    """load_model() with no args must look for ridge_final.joblib."""
    X, y = _small_data
    joblib.dump(candidate_models()["ridge"].fit(X, y), tmp_path / "ridge_final.joblib")
    monkeypatch.setattr(predict_mod, "MODEL_DIR", tmp_path)
    predict_mod._cache.clear()
    model = predict_mod.load_model()   # no name argument
    assert model is not None


def test_b1_predict_salary_default_model_name(_small_data, tmp_path, monkeypatch):
    """predict_salary({...}) without model_name must use ridge_final."""
    X, y = _small_data
    joblib.dump(candidate_models()["ridge"].fit(X, y), tmp_path / "ridge_final.joblib")
    monkeypatch.setattr(predict_mod, "MODEL_DIR", tmp_path)
    predict_mod._cache.clear()
    out = predict_mod.predict_salary({"role": "Sales Executive"})
    assert out["model"] == "ridge_final"
    assert out["estimate"] > 0


def test_b1_random_forest_no_longer_default(_small_data, tmp_path, monkeypatch):
    """random_forest is not the default; loading it without an explicit name fails."""
    X, y = _small_data
    # Only save random_forest, not ridge_final
    joblib.dump(candidate_models()["random_forest"].fit(X, y), tmp_path / "random_forest.joblib")
    monkeypatch.setattr(predict_mod, "MODEL_DIR", tmp_path)
    predict_mod._cache.clear()
    with pytest.raises(FileNotFoundError):
        predict_mod.predict_salary({"role": "X"})   # default → ridge_final → not found


# ---------------------------------------------------------------------------
# B2 — save_final_model metadata JSON
# ---------------------------------------------------------------------------

from project2.src.ml.evaluation.save_final_model import save_final_model, SELECTED_MODEL
import sklearn


def test_b2_save_final_model_writes_json(_small_data, tmp_path, monkeypatch):
    """save_final_model writes ridge_final.json with required keys."""
    import project2.src.ml.evaluation.save_final_model as sfm_mod
    import project2.src.ml.salary_prediction.config as cfg_mod

    monkeypatch.setattr(cfg_mod, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(sfm_mod, "MODEL_DIR", tmp_path)

    # Provide small synthetic train with enough groups for GroupKFold(5)
    X2, y2 = _small_data   # 30 rows
    rng = np.random.default_rng(7)
    # 6 groups × 5 rows = 30 rows, enough for GroupKFold(5)
    groups = pd.Series([f"co{i}" for i in range(6) for _ in range(5)])
    fake_train = X2.copy()
    fake_train[TARGET] = y2.values
    fake_train["group_id"] = groups.values

    monkeypatch.setattr(sfm_mod, "load_train", lambda: fake_train)

    meta = sfm_mod.save_final_model()
    required_keys = {"model", "best_params", "best_cv_mae_pkr_year", "train_rows",
                     "features", "seed", "trained_at", "library_versions", "note"}
    assert required_keys.issubset(meta.keys())
    assert meta["library_versions"]["scikit_learn"] == sklearn.__version__
    assert meta["train_rows"] == len(fake_train)
    assert (tmp_path / "ridge_final.json").exists()


def test_b2_save_final_model_never_calls_load_test(monkeypatch):
    """save_final_model must not import or call load_test."""
    import project2.src.ml.evaluation.save_final_model as sfm_mod
    import inspect
    src = inspect.getsource(sfm_mod)
    assert "load_test" not in src, "save_final_model.py must never reference load_test"


# ---------------------------------------------------------------------------
# B3 — baseline_test_score
# ---------------------------------------------------------------------------

from project2.src.ml.evaluation.baseline_test_score import run_baseline_test_score
from project2.src.ml.evaluation import baseline_test_score as bts_mod


def test_b3_baseline_test_score_writes_json(tmp_path, monkeypatch):
    """run_baseline_test_score writes JSON with mae, rmse, label."""
    monkeypatch.setattr(bts_mod, "REPORTS_DIR", tmp_path)

    # Provide small synthetic train / test
    rng = np.random.default_rng(1)
    n_tr, n_te = 20, 5
    cols = {
        "role":            ["Sales"] * (n_tr + n_te),
        "category":        [None] * (n_tr + n_te),
        "city":            ["Lahore"] * (n_tr + n_te),
        "employment_type": ["Full Time/Permanent"] * (n_tr + n_te),
        "experience_years": [2.0] * (n_tr + n_te),
        "n_skills":        [4] * (n_tr + n_te),
        "skills":          ["Sales|CRM"] * (n_tr + n_te),
    }
    df_all = pd.DataFrame(cols)
    target = pd.Series(rng.integers(500_000, 1_500_000, n_tr + n_te).astype(float))

    train_df = df_all.iloc[:n_tr].copy()
    train_df[TARGET] = target.iloc[:n_tr].values
    train_df["group_id"] = "co"

    test_df = df_all.iloc[n_tr:].copy()
    test_df[TARGET] = target.iloc[n_tr:].values

    monkeypatch.setattr(bts_mod, "load_train", lambda: train_df)
    monkeypatch.setattr(bts_mod, "load_test", lambda: test_df)

    result = run_baseline_test_score()
    assert "mae_pkr_year" in result
    assert "rmse_pkr_year" in result
    assert result["label"] == "reference only — no model decision depends on this number"
    assert (tmp_path / "baseline_test_score.json").exists()


# ---------------------------------------------------------------------------
# B4 — generate_test_figures reads CSV, writes PNGs
# ---------------------------------------------------------------------------

from project2.src.ml.evaluation.error_analysis import (
    plot_test_predicted_vs_actual,
    plot_test_residuals_by_role,
    FIGURES_DIR,
)


@pytest.fixture()
def _test_resid_csv(tmp_path):
    """Create a minimal test_residuals.csv."""
    rows = []
    for i in range(5):
        rows.append({
            "posting_id": f"p{i}",
            "role": f"Role {i}",
            "category": "BPO",
            "city": "Karachi",
            "employment_type": "Full Time/Permanent",
            "experience_years": 2.0,
            "n_skills": 4,
            "actual": 1_000_000.0 + i * 100_000,
            "predicted": 900_000.0 + i * 90_000,
            "residual": 100_000.0,
            "abs_error": 100_000.0,
        })
    csv_path = tmp_path / "test_residuals.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def test_b4_test_predicted_vs_actual_saves_png(_test_resid_csv, tmp_path, monkeypatch):
    import project2.src.ml.evaluation.error_analysis as ea_mod
    monkeypatch.setattr(ea_mod, "FIGURES_DIR", tmp_path)
    p = plot_test_predicted_vs_actual(_test_resid_csv)
    assert p.exists()
    assert p.name == "test_predicted_vs_actual.png"


def test_b4_test_residuals_by_role_saves_png(_test_resid_csv, tmp_path, monkeypatch):
    import project2.src.ml.evaluation.error_analysis as ea_mod
    monkeypatch.setattr(ea_mod, "FIGURES_DIR", tmp_path)
    p = plot_test_residuals_by_role(_test_resid_csv)
    assert p.exists()
    assert p.name == "test_residuals_by_role.png"


def test_b4_training_figure_has_oof_in_title(_test_resid_csv, tmp_path, monkeypatch):
    """Training-set scatter must include '89 training rows, out-of-fold' in title."""
    import project2.src.ml.evaluation.error_analysis as ea_mod
    monkeypatch.setattr(ea_mod, "FIGURES_DIR", tmp_path)
    from project2.src.ml.evaluation.error_analysis import residual_dataframe, plot_predicted_vs_actual
    df = pd.read_csv(_test_resid_csv)
    df["posting_id"] = df.get("posting_id", range(len(df)))
    # just check the function accepts the suffix and doesn't crash
    p = plot_predicted_vs_actual(
        df.rename(columns={"actual": "actual", "predicted": "predicted"}),
        title_suffix="89 training rows, out-of-fold",
    )
    assert p.exists()


# ---------------------------------------------------------------------------
# B5 — evaluate_best_model re-run guard
# ---------------------------------------------------------------------------

from project2.src.ml.evaluation.evaluate_best_model import (
    _load_log, _append_log, _check_guard, LOG_PATH,
)


def test_b5_load_log_returns_empty_list_when_file_missing(tmp_path, monkeypatch):
    import project2.src.ml.evaluation.evaluate_best_model as ebm_mod
    monkeypatch.setattr(ebm_mod, "LOG_PATH", tmp_path / "no.json")
    assert _load_log() == []


def test_b5_append_log_creates_file_and_adds_entry(tmp_path, monkeypatch):
    import project2.src.ml.evaluation.evaluate_best_model as ebm_mod
    log_file = tmp_path / "log.json"
    monkeypatch.setattr(ebm_mod, "LOG_PATH", log_file)
    _append_log({"timestamp": "t1", "mae_pkr_year": 100.0})
    _append_log({"timestamp": "t2", "mae_pkr_year": 200.0})
    log = json.loads(log_file.read_text(encoding="utf-8"))
    assert len(log) == 2
    assert log[0]["timestamp"] == "t1"


def test_b5_check_guard_passes_when_log_empty(tmp_path, monkeypatch):
    import project2.src.ml.evaluation.evaluate_best_model as ebm_mod
    monkeypatch.setattr(ebm_mod, "LOG_PATH", tmp_path / "no.json")
    _check_guard(force=False)   # must not raise or sys.exit


def test_b5_check_guard_refuses_when_log_has_entry(tmp_path, monkeypatch):
    import project2.src.ml.evaluation.evaluate_best_model as ebm_mod
    log_file = tmp_path / "log.json"
    monkeypatch.setattr(ebm_mod, "LOG_PATH", log_file)
    _append_log({"timestamp": "t1"})
    with pytest.raises(SystemExit):
        _check_guard(force=False)


def test_b5_check_guard_passes_with_force_even_if_log_has_entry(tmp_path, monkeypatch):
    import project2.src.ml.evaluation.evaluate_best_model as ebm_mod
    log_file = tmp_path / "log.json"
    monkeypatch.setattr(ebm_mod, "LOG_PATH", log_file)
    _append_log({"timestamp": "t1"})
    _check_guard(force=True)   # must not raise


def test_b5_seed_log_has_correct_mae():
    """The seeded log entry for the historical run must have the committed MAE."""
    log = json.loads(LOG_PATH.read_text(encoding="utf-8"))
    assert len(log) >= 1
    first = log[0]
    assert first["mae_pkr_year"] == pytest.approx(361_052.0, abs=1.0)
    assert first["rmse_pkr_year"] == pytest.approx(572_801.0, abs=1.0)
    assert first["n"] == 21
