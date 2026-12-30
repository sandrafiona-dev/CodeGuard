"""Evaluate the metrics-only model across projects, then train and save it."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.apachejit_dataset import FEATURE_COLUMNS, DatasetError, load_apachejit
from app.ml.evaluation import (
    DECISION_THRESHOLD,
    average_scores,
    evaluate_cross_project,
    evaluate_later_commits,
)
from app.ml.metrics_model import build_model, build_size_baseline, save_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET = PROJECT_ROOT / "datasets" / "raw" / "apachejit" / "apachejit_total.csv"
CUTOFF = datetime(2016, 1, 1, tzinfo=timezone.utc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "models")
    args = parser.parse_args()

    try:
        data = load_apachejit(args.dataset)
    except (OSError, DatasetError) as exc:
        print(f"Could not load the dataset: {exc}", file=sys.stderr)
        return 2

    features = data[list(FEATURE_COLUMNS)].astype(float)
    labels, repositories, dates = data["buggy"], data["repository"], data["author_date"]
    cutoff = int(CUTOFF.timestamp())
    tables = {
        "size_baseline": evaluate_cross_project(build_size_baseline, features, labels, repositories),
        "metrics_model": evaluate_cross_project(build_model, features, labels, repositories),
        "size_baseline_later_commits": evaluate_later_commits(
            build_size_baseline, features, labels, repositories, dates, cutoff
        ),
        "metrics_model_later_commits": evaluate_later_commits(
            build_model, features, labels, repositories, dates, cutoff
        ),
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "commits": len(data),
        "repositories": int(repositories.nunique()),
        "decision_threshold": DECISION_THRESHOLD,
        "later_commits_cutoff": CUTOFF.date().isoformat(),
        "average_scores": {},
    }
    for name, table in tables.items():
        table.round(4).to_csv(args.results_dir / f"{name}.csv", index=False, lineterminator="\n")
        average = {key: round(value, 4) for key, value in average_scores(table).items()}
        summary["average_scores"][name] = {"repositories": len(table), **average}
        print(f"\n{name}\n{table.round(3).to_string(index=False)}\naverage: {average}")
    (args.results_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    save_model(
        build_model().fit(features, labels),
        args.model_dir,
        details={"training_commits": len(data), "decision_threshold": DECISION_THRESHOLD},
    )
    print(f"\nresults={args.results_dir} model={args.model_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
