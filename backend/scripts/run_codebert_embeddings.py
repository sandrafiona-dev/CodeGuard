"""Explicit execution entry point for the pinned, frozen CPU CodeBERT pipeline."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoTokenizer

from app.core.codebert_chunk_planning import MODEL_REVISION
from app.services.codebert_embedding_generation import (
    EmbeddingPipelineError,
    execute_prepared_chunks,
    load_local_codebert,
    run_fingerprint,
    tokenizer_asset_sha256,
    validate_manifests,
    validate_repository_root,
    verify_commit_repository,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "datasets" / "processed"
MODEL_DIR = Path.home() / "AppData" / "Local" / "CodeGuard" / "codebert-model" / MODEL_REVISION
TOKENIZER_DIR = Path.home() / "AppData" / "Local" / "CodeGuard" / "codebert-tokenizer" / MODEL_REVISION


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise EmbeddingPipelineError("model_files_missing", "A required pinned local model file is unavailable") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="required explicit opt-in to CPU inference")
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--tokenizer-dir", type=Path, default=TOKENIZER_DIR)
    parser.add_argument("--output-root", type=Path, default=PROCESSED / "step10_stage3_embeddings_v1")
    parser.add_argument("--stage1-commit", type=Path, default=PROCESSED / "step10_stage1_commit_manifest.csv")
    parser.add_argument("--stage1-file", type=Path, default=PROCESSED / "step10_stage1_file_manifest.csv")
    parser.add_argument("--stage2-plan", type=Path, default=PROCESSED / "step10_stage2_chunk_plan_v1.csv")
    parser.add_argument("--stage2-chunk", type=Path, default=PROCESSED / "step10_stage2_chunks_v1.csv")
    parser.add_argument("--checkpoint-interval", type=int, default=32)
    parser.add_argument("--resume", action="store_true", help="resume only a fingerprint-matching verified work directory")
    args = parser.parse_args()
    if not args.execute:
        parser.error("--execute is required; this command performs real local CPU inference")
    try:
        paths = {
            "stage1_commit": args.stage1_commit, "stage1_file": args.stage1_file,
            "stage2_plan": args.stage2_plan, "stage2_chunk": args.stage2_chunk,
        }
        manifests = validate_manifests(*paths.values())
        resolved = validate_repository_root(args.repository_root, [row["repository_url"] for row in manifests.successful_plans])
        if args.tokenizer_dir.name != MODEL_REVISION:
            raise EmbeddingPipelineError("model_revision_mismatch", "Tokenizer path is not the approved pinned revision")
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                args.tokenizer_dir, local_files_only=True, trust_remote_code=False, use_fast=True,
            )
        except Exception as exc:
            raise EmbeddingPipelineError("tokenizer_load_failed", f"Pinned local tokenizer could not be loaded ({type(exc).__name__})") from exc
        tokenizer_digest = tokenizer_asset_sha256(args.tokenizer_dir)
        if any(row["tokenizer_asset_sha256"] != tokenizer_digest for row in manifests.successful_plans):
            raise EmbeddingPipelineError("tokenizer_digest_mismatch", "Local tokenizer digest differs from Stage 2")

        commits = {(row["project"], row["commit_id"]): row for row in manifests.commits}
        files: dict[tuple[str, str], list[dict[str, str]]] = {}
        chunks: dict[tuple[str, str], list[dict[str, str]]] = {}
        for row in manifests.files:
            files.setdefault((row["project"], row["commit_id"]), []).append(row)
        for row in manifests.chunks:
            chunks.setdefault((row["project"], row["commit_id"]), []).append(row)
        prepared = []
        for plan in manifests.successful_plans:
            key = (plan["project"], plan["commit_id"])
            prepared.extend(verify_commit_repository(
                args.repository_root, commits[key], files.get(key, []), plan,
                chunks.get(key, []), tokenizer,
            ))
        if len(prepared) != 2256 or len(manifests.successful_plans) != 144 or len(manifests.excluded_plans) != 6:
            raise EmbeddingPipelineError("approved_scope_mismatch", "Validated inputs differ from the approved Stage 3 scope")

        # Importing torch is not model loading. The model loader checks 3 GiB of
        # currently available physical RAM immediately before from_pretrained.
        try:
            import torch
        except ImportError as exc:
            raise EmbeddingPipelineError("torch_missing", "PyTorch is not installed in the selected environment") from exc
        model_hashes = {
            name: _sha256(args.model_dir / name) for name in ("config.json", "pytorch_model.bin")
        }
        runtime = {"python": platform.python_version(), "platform": platform.platform(), "torch": str(torch.__version__),
                   "model_assets_sha256": hashlib.sha256(json.dumps(model_hashes, sort_keys=True).encode()).hexdigest()}
        for package in ("transformers", "tokenizers", "huggingface-hub", "numpy", "GitPython"):
            try:
                runtime[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                runtime[package] = "not-installed"
        fingerprint = run_fingerprint(paths, tokenizer_digest=tokenizer_digest, runtime_versions=runtime)
        final_dir = args.output_root / "runs" / fingerprint
        work_dir = args.output_root / ".work" / fingerprint
        if final_dir.exists():
            raise EmbeddingPipelineError("artifact_exists", "Refusing to overwrite an existing run directory")
        if work_dir.exists() and not args.resume:
            raise EmbeddingPipelineError("artifact_exists", "Run work directory exists; pass --resume to verify it")
        if args.resume and not work_dir.is_dir():
            raise EmbeddingPipelineError("checkpoint_invalid", "No matching work directory exists to resume")
        model = load_local_codebert(args.model_dir, torch_module=torch)
        result = execute_prepared_chunks(
            prepared, manifests.plans, model=model, torch_module=torch,
            output_root=args.output_root, run_fingerprint_value=fingerprint,
            manifest_sha256={name: _sha256(path) for name, path in paths.items()},
            tokenizer_digest=tokenizer_digest, checkpoint_interval=args.checkpoint_interval,
            resume=args.resume,
        )
        print(json.dumps(result, sort_keys=True))
        return 0 if result["status"] == "complete" else 2
    except EmbeddingPipelineError as exc:
        print(json.dumps({"status": exc.status, "reason": exc.reason}, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
