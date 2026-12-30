"""Run repository-independent preflight or repository-backed input validation.

There is intentionally no model-loading or inference mode in Stage 3D.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoTokenizer

from app.services.codebert_embedding_generation import (
    EmbeddingPipelineError,
    tokenizer_asset_sha256,
    validate_manifests,
    validate_repository_root,
    verify_commit_repository,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "datasets" / "processed"


def _manifest_paths(args: argparse.Namespace) -> dict[str, Path]:
    return {
        "stage1_commit": args.stage1_commit,
        "stage1_file": args.stage1_file,
        "stage2_plan": args.stage2_plan,
        "stage2_chunk": args.stage2_chunk,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-commit", type=Path, default=PROCESSED / "step10_stage1_commit_manifest.csv")
    parser.add_argument("--stage1-file", type=Path, default=PROCESSED / "step10_stage1_file_manifest.csv")
    parser.add_argument("--stage2-plan", type=Path, default=PROCESSED / "step10_stage2_chunk_plan_v1.csv")
    parser.add_argument("--stage2-chunk", type=Path, default=PROCESSED / "step10_stage2_chunks_v1.csv")
    parser.add_argument("--repository-root", type=Path, help="root containing the mapped local Apache repositories")
    parser.add_argument("--tokenizer-dir", type=Path, help="pinned local tokenizer snapshot; never downloaded")
    parser.add_argument("--synthetic-scope", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        manifests = validate_manifests(
            args.stage1_commit, args.stage1_file, args.stage2_plan, args.stage2_chunk,
            require_approved_scope=not args.synthetic_scope,
        )
        summary: dict[str, object] = {
            "status": "manifests_valid",
            "successful_commits": len(manifests.successful_plans),
            "excluded_commits": len(manifests.excluded_plans),
            "chunks": len(manifests.chunks),
            "model_revision": manifests.successful_plans[0]["model_revision"] if manifests.successful_plans else "",
        }
        if args.repository_root is not None:
            if args.tokenizer_dir is None:
                parser.error("--tokenizer-dir is required with --repository-root")
            urls = [row["repository_url"] for row in manifests.successful_plans]
            resolved = validate_repository_root(args.repository_root, urls)
            tokenizer = AutoTokenizer.from_pretrained(
                args.tokenizer_dir,
                local_files_only=True,
                trust_remote_code=False,
                use_fast=True,
            )
            digest = tokenizer_asset_sha256(args.tokenizer_dir)
            if any(row["tokenizer_asset_sha256"] != digest for row in manifests.successful_plans):
                raise EmbeddingPipelineError("tokenizer_digest_mismatch", "Local tokenizer digest differs from Stage 2")
            files_by_key: dict[tuple[str, str], list[dict[str, str]]] = {}
            for row in manifests.files:
                files_by_key.setdefault((row["project"], row["commit_id"]), []).append(row)
            plans_by_key = {(row["project"], row["commit_id"]): row for row in manifests.plans}
            chunks_by_key: dict[tuple[str, str], list[dict[str, str]]] = {}
            for row in manifests.chunks:
                chunks_by_key.setdefault((row["project"], row["commit_id"]), []).append(row)
            for plan in manifests.successful_plans:
                key = (plan["project"], plan["commit_id"])
                commit = next(row for row in manifests.commits if (row["project"], row["commit_id"]) == key)
                verify_commit_repository(
                    args.repository_root,
                    commit,
                    files_by_key.get(key, []),
                    plans_by_key[key],
                    chunks_by_key.get(key, []),
                    tokenizer,
                )
            summary.update({"status": "repository_inputs_valid", "repositories": len(resolved)})
        print(json.dumps(summary, sort_keys=True))
        return 0
    except EmbeddingPipelineError as exc:
        print(json.dumps({"status": exc.status, "reason": exc.reason}, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
