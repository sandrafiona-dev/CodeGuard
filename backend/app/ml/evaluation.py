"""Cross-project evaluation: always test on a repository the model never saw."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


SCORE_NAMES = ("roc_auc", "precision", "recall", "f1", "mcc")
# Fixed before looking at any result, so no test data influences it.
DECISION_THRESHOLD = 0.5


def score_predictions(labels, risk) -> dict[str, float]:
    """Compute the five measures reported in the project."""
    labels = np.asarray(labels)
    risk = np.asarray(risk)
    flagged = (risk >= DECISION_THRESHOLD).astype(int)
    return {
        "roc_auc": float(roc_auc_score(labels, risk)),
        "precision": float(precision_score(labels, flagged, zero_division=0)),
        "recall": float(recall_score(labels, flagged, zero_division=0)),
        "f1": float(f1_score(labels, flagged, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, flagged)),
    }


def _test_one_repository(make_model, features, labels, train, test) -> dict[str, float]:
    model = make_model().fit(features[train], labels[train])
    risk = model.predict_proba(features[test])[:, 1]
    return {
        "test_commits": int(test.sum()),
        "buggy_share": float(labels[test].mean()),
        **score_predictions(labels[test], risk),
    }


def evaluate_cross_project(
    make_model: Callable, features: pd.DataFrame, labels: pd.Series, repositories: pd.Series
) -> pd.DataFrame:
    """Leave out one repository at a time, train on the rest, test on it."""
    rows = []
    for repository in sorted(repositories.unique()):
        test = repositories == repository
        scores = _test_one_repository(make_model, features, labels, ~test, test)
        rows.append({"repository": repository, **scores})
    return pd.DataFrame(rows)


def evaluate_later_commits(
    make_model: Callable,
    features: pd.DataFrame,
    labels: pd.Series,
    repositories: pd.Series,
    dates: pd.Series,
    cutoff: int,
) -> pd.DataFrame:
    """Harder check: train on other repositories' commits before `cutoff` only.

    Testing uses the left-out repository's commits from `cutoff` onwards, so the
    model never learns from the future. A repository whose later commits all
    have the same label is skipped, because ROC-AUC is undefined for it.
    """
    rows = []
    for repository in sorted(repositories.unique()):
        train = (repositories != repository) & (dates < cutoff)
        test = (repositories == repository) & (dates >= cutoff)
        if labels[test].nunique() < 2:
            continue
        scores = _test_one_repository(make_model, features, labels, train, test)
        rows.append({"repository": repository, **scores})
    return pd.DataFrame(rows)


def average_scores(table: pd.DataFrame) -> dict[str, float]:
    """Average over repositories, so large projects do not dominate."""
    return {name: float(table[name].mean()) for name in SCORE_NAMES}
