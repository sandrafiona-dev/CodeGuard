"""Recreate the two local Step 9 files that Stage 1 extraction reads."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.apachejit_dataset import REPOSITORY_OF_PROJECT, select_feasibility_sample


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET = PROJECT_ROOT / "datasets" / "raw" / "apachejit" / "apachejit_total.csv"
PROCESSED = PROJECT_ROOT / "datasets" / "processed"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED)
    parser.add_argument("--overwrite", action="store_true", help="replace existing Step 9 files")
    args = parser.parse_args()
    sample_path = args.output_dir / "step9_sample_commits.csv"
    mapping_path = args.output_dir / "step9_commit_results.csv"
    if not args.dataset.is_file():
        parser.error(f"dataset not found: {args.dataset}")
    if not args.overwrite and (sample_path.exists() or mapping_path.exists()):
        parser.error("Step 9 files exist; pass --overwrite to replace them")

    with args.dataset.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        sample = select_feasibility_sample(list(reader))
        fields = reader.fieldnames
    mapping = [
        {
            "project": row["project"],
            "commit_id": row["commit_id"],
            "repository_url": "https://github.com/"
            f"{REPOSITORY_OF_PROJECT.get(row['project'], row['project'])}.git",
        }
        for row in sample
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, columns, rows in (
        (sample_path, fields, sample),
        (mapping_path, ["project", "commit_id", "repository_url"], mapping),
    ):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"sample_commits={len(sample)} sample={sample_path} mapping={mapping_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
