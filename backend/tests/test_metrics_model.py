import json

import numpy as np
import pandas as pd
import pytest

from app.ml.apachejit_dataset import FEATURE_COLUMNS
from app.ml.metrics_model import build_model, load_model, save_model


@pytest.fixture
def training_data():
    rng = np.random.default_rng(0)
    features = pd.DataFrame(rng.random((300, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    return features, (features["la"] > 0.5).astype(int)


def test_model_learns_a_simple_pattern(training_data):
    features, labels = training_data
    risk = build_model().fit(features, labels).predict_proba(features)[:, 1]
    assert risk[labels == 1].min() > risk[labels == 0].max()


def test_saved_model_gives_the_same_risk_after_loading(training_data, tmp_path):
    features, labels = training_data
    model = build_model().fit(features, labels)
    save_model(model, tmp_path, details={"training_commits": 300})
    loaded = load_model(tmp_path)
    np.testing.assert_allclose(loaded.predict(features), model.predict_proba(features)[:, 1])


def test_saved_details_record_features_and_training_size(training_data, tmp_path):
    features, labels = training_data
    save_model(build_model().fit(features, labels), tmp_path, details={"training_commits": 300})
    details = json.loads((tmp_path / "metrics_model.json").read_text())
    assert details["features"] == list(FEATURE_COLUMNS)
    assert details["training_commits"] == 300
