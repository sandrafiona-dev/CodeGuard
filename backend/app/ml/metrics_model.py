"""LightGBM model that uses only the historical change metrics."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from app.ml.apachejit_dataset import FEATURE_COLUMNS


MODEL_FILE = "metrics_model.txt"
DETAILS_FILE = "metrics_model.json"


def build_model() -> lgb.LGBMClassifier:
    """Untuned settings. "balanced" makes the rarer buggy commits count equally."""
    return lgb.LGBMClassifier(
        n_estimators=200,
        num_leaves=31,
        learning_rate=0.05,
        class_weight="balanced",
        random_state=0,
        n_jobs=4,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )


def _log_lines_changed(features: pd.DataFrame) -> np.ndarray:
    return np.log1p(features[["la", "ld"]].sum(axis=1).to_numpy(dtype=float)).reshape(-1, 1)


def build_size_baseline():
    """Simplest useful comparison: bigger changes are riskier."""
    return make_pipeline(
        FunctionTransformer(_log_lines_changed), LogisticRegression(class_weight="balanced")
    )


def save_model(model: lgb.LGBMClassifier, folder: str | Path, details: dict) -> None:
    """Save the model as LightGBM text, plus a readable description of it."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(folder / MODEL_FILE)
    description = {"features": list(FEATURE_COLUMNS), "lightgbm_version": lgb.__version__, **details}
    (folder / DETAILS_FILE).write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")


def load_model(folder: str | Path) -> lgb.Booster:
    """Load a saved model. Its `predict` returns the risk between 0 and 1."""
    return lgb.Booster(model_file=Path(folder) / MODEL_FILE)
