import numpy as np
import pandas as pd
import pytest

from app.ml.evaluation import (
    average_scores,
    evaluate_cross_project,
    evaluate_later_commits,
    score_predictions,
)


class RecordingModel:
    """Scores by the feature value and remembers what it was trained on."""

    trained_on: list[np.ndarray] = []

    def fit(self, features, labels):
        RecordingModel.trained_on.append(features["row"].to_numpy())
        return self

    def predict_proba(self, features):
        risk = features["signal"].to_numpy(dtype=float)
        return np.column_stack([1 - risk, risk])


@pytest.fixture
def data():
    RecordingModel.trained_on = []
    repositories = np.repeat(["a", "b", "c"], 10)
    labels = np.tile([0, 1], 15)
    return {
        "features": pd.DataFrame({"row": np.arange(30), "signal": labels * 0.8 + 0.1}),
        "labels": pd.Series(labels),
        "repositories": pd.Series(repositories),
        "dates": pd.Series(np.tile(np.arange(10), 3)),
    }


def test_known_predictions_give_known_scores():
    scores = score_predictions([0, 0, 1, 1], [0.1, 0.6, 0.7, 0.8])
    assert scores["roc_auc"] == 1.0
    assert scores["precision"] == pytest.approx(2 / 3)
    assert scores["recall"] == 1.0
    assert scores["f1"] == pytest.approx(0.8)
    assert scores["mcc"] == pytest.approx(1 / np.sqrt(3))


def test_each_repository_is_tested_by_a_model_that_never_saw_it(data):
    result = evaluate_cross_project(
        RecordingModel, data["features"], data["labels"], data["repositories"]
    )
    assert list(result["repository"]) == ["a", "b", "c"]
    for fold, trained_rows in enumerate(RecordingModel.trained_on):
        held_out = set(range(fold * 10, fold * 10 + 10))
        assert len(trained_rows) == 20
        assert not held_out & set(trained_rows)


def test_later_commit_check_trains_only_on_the_past(data):
    result = evaluate_later_commits(
        RecordingModel, data["features"], data["labels"], data["repositories"], data["dates"], cutoff=6
    )
    dates = data["dates"].to_numpy()
    for fold, trained_rows in enumerate(RecordingModel.trained_on):
        assert (dates[trained_rows] < 6).all()
        assert not set(range(fold * 10, fold * 10 + 10)) & set(trained_rows)
    assert list(result["test_commits"]) == [4, 4, 4]


def test_later_commit_check_skips_repository_without_both_labels(data):
    labels = data["labels"].copy()
    labels.iloc[6:10] = 0
    result = evaluate_later_commits(
        RecordingModel, data["features"], labels, data["repositories"], data["dates"], cutoff=6
    )
    assert list(result["repository"]) == ["b", "c"]


def test_average_counts_every_repository_equally():
    table = pd.DataFrame(
        {"repository": ["a", "b"], "test_commits": [10, 1000], "buggy_share": [0.5, 0.1],
         "roc_auc": [0.6, 0.8], "precision": [0, 1], "recall": [0, 1], "f1": [0, 1], "mcc": [0, 1]}
    )
    assert average_scores(table)["roc_auc"] == pytest.approx(0.7)
