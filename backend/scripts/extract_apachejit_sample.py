"""Run Stage 1 extraction for the approved 150-row Step 9 sample only."""

from __future__ import annotations

import argparse
import os
from collections import Counter
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.apachejit_extraction import extract_sample


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_CSV = PROJECT_ROOT / "datasets" / "processed" / "step9_sample_commits.csv"
MAPPING_CSV = PROJECT_ROOT / "datasets" / "processed" / "step9_commit_results.csv"
DEFAULT_COMMIT_MANIFEST = PROJECT_ROOT / "datasets" / "processed" / "step10_stage1_commit_manifest.csv"
DEFAULT_FILE_MANIFEST = PROJECT_ROOT / "datasets" / "processed" / "step10_stage1_file_manifest.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repository-root",
        default=os.environ.get("CODEGUARD_REPOSITORY_ROOT"),
        help="allowlisted directory containing local repository clones",
    )
    parser.add_argument("--commit-manifest", type=Path, default=DEFAULT_COMMIT_MANIFEST)
    parser.add_argument("--file-manifest", type=Path, default=DEFAULT_FILE_MANIFEST)
    parser.add_argument("--overwrite", action="store_true", help="replace the two Stage 1 output CSVs")
    args = parser.parse_args()
    if not args.repository_root:
        parser.error("--repository-root or CODEGUARD_REPOSITORY_ROOT is required")
    existing = [path for path in (args.commit_manifest, args.file_manifest) if path.exists()]
    if existing and not args.overwrite:
        parser.error("Stage 1 output exists; pass --overwrite to replace it")

    commits, files = extract_sample(
        sample_csv=SAMPLE_CSV,
        mapping_csv=MAPPING_CSV,
        repository_root=args.repository_root,
        commit_manifest_csv=args.commit_manifest,
        file_manifest_csv=args.file_manifest,
    )
    counts = Counter(row["extraction_status"] for row in commits)
    print(f"processed_commits={len(commits)} java_file_records={len(files)} statuses={dict(counts)}")
    print(f"commit_manifest={args.commit_manifest}")
    print(f"file_manifest={args.file_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
