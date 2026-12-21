"""Reusable preprocessing + model Pipelines (Person 2).

Everything that learns from data (imputers, encoders, skill vocabulary, scaler)
sits INSIDE the Pipeline, so cross-validation fits it on training folds only.
"""
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from project2.src.ml.data_preparation.features import SkillsMultiHot

from .config import CAT_COLS, NUM_COLS, SEED, SKILLS_COL


def build_preprocessor(scale_numeric=False):
    num_steps = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
            # rare values (most roles appear once) are pooled, unseen ones are safe
            ("oh", OneHotEncoder(min_frequency=5, handle_unknown="infrequent_if_exist")),
        ]), CAT_COLS),
        ("num", Pipeline(num_steps), NUM_COLS),
        ("skills", SkillsMultiHot(min_count=5), [SKILLS_COL]),
    ])


def build_pipeline(estimator, scale_numeric=False, log_target=True):
    """Full Pipeline. Salary is right-skewed, so by default the model learns
    log(salary) and predictions are converted back to PKR automatically."""
    if log_target:
        estimator = TransformedTargetRegressor(
            regressor=estimator, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("pre", build_preprocessor(scale_numeric)), ("model", estimator)])


def candidate_models():
    return {
        "ridge": build_pipeline(Ridge(alpha=10.0), scale_numeric=True),
        "random_forest": build_pipeline(RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1)),
        "gradient_boosting": build_pipeline(GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=2, subsample=0.8,
            random_state=SEED)),
    }
