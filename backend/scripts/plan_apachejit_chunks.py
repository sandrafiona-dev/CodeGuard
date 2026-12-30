"""Create Stage 2 tokenizer-only plans for the existing 150-row Stage 1 sample."""

from __future__ import annotations

import argparse
import os
from collections import Counter
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.java_change_serialization import Stage2Failure
from app.services.apachejit_chunk_planning import (
    COMMIT_MANIFEST_NAME,
    FILE_MANIFEST_NAME,
    load_pinned_tokenizer,
    run_chunk_planning,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "datasets" / "processed"
COMMIT_MANIFEST = PROCESSED / COMMIT_MANIFEST_NAME
FILE_MANIFEST = PROCESSED / FILE_MANIFEST_NAME
PLAN_OUTPUT = PROCESSED / "step10_stage2_chunk_plan_v1.csv"
CHUNKS_OUTPUT = PROCESSED / "step10_stage2_chunks_v1.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repository-root",
        default=os.environ.get("CODEGUARD_REPOSITORY_ROOT"),
        help="the Step 9 repository root containing exact <apache-repo>.git directories",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace existing Stage 2 manifests")
    args = parser.parse_args()
    if not args.repository_root:
        parser.error("--repository-root or CODEGUARD_REPOSITORY_ROOT is required")
    existing = [path for path in (PLAN_OUTPUT, CHUNKS_OUTPUT) if path.exists()]
    if existing and not args.overwrite:
        parser.error("Stage 2 output exists; pass --overwrite to replace it")
    try:
        tokenizer, tokenizer_digest = load_pinned_tokenizer()
    except Stage2Failure:
        tokenizer, tokenizer_digest = None, ""
    plans, chunks = run_chunk_planning(
        commit_manifest=COMMIT_MANIFEST,
        file_manifest=FILE_MANIFEST,
        repository_root=args.repository_root,
        tokenizer=tokenizer,
        tokenizer_asset_sha256=tokenizer_digest,
        plan_output=PLAN_OUTPUT,
        chunks_output=CHUNKS_OUTPUT,
    )
    print(f"commits={len(plans)} chunks={len(chunks)} statuses={dict(Counter(row['plan_status'] for row in plans))}")
    print(f"plan_manifest={PLAN_OUTPUT}")
    print(f"chunk_manifest={CHUNKS_OUTPUT}")
    return 0 if all(row["plan_status"] == "success" for row in plans) else 2


if __name__ == "__main__":
    raise SystemExit(main())
