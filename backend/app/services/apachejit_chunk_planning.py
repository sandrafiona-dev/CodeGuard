"""Stage 2 orchestration for the existing 150-row Stage 1 sample manifests."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.core.codebert_chunk_planning import (
    ALGORITHM_VERSION,
    MAX_SEQUENCE_LENGTH,
    MINIMUM_BODY_CAPACITY,
    MODEL_ID,
    MODEL_REVISION,
    TARGET_OVERLAP_TOKENS,
    plan_file,
)
from app.core.java_change_serialization import (
    SERIALIZATION_VERSION,
    Stage2Failure,
    git_version,
    open_verified_repository,
    reconstruct_file,
    resolve_repository_path,
)


EXPECTED_COMMIT_ROWS = 150
MAX_CHUNKS_PER_COMMIT = 128
MAX_SERIALIZED_BYTES_PER_COMMIT = 10 * 1024 * 1024
COMMIT_MANIFEST_NAME = "step10_stage1_commit_manifest.csv"
FILE_MANIFEST_NAME = "step10_stage1_file_manifest.csv"

PLAN_FIELDS = (
    "schema_version", "project", "commit_id", "repository_url", "repository_relative_path",
    "resolved_commit_sha", "parent_sha", "plan_status", "failure_reason", "model_id",
    "model_revision", "transformers_version", "tokenizers_version", "huggingface_hub_version",
    "gitpython_version", "git_version", "serialization_version", "algorithm_version",
    "max_sequence_length", "target_overlap_tokens", "minimum_body_capacity",
    "max_chunks_per_commit", "max_serialized_bytes_per_commit", "serialized_bytes", "file_count",
    "chunk_count", "body_token_count", "unique_body_tokens_covered", "changed_token_count",
    "unique_changed_tokens_covered", "body_overlap_duplicate_tokens",
    "changed_overlap_duplicate_tokens", "header_token_count_total", "special_token_count_total",
    "tokenizer_asset_sha256", "plan_sha256",
)
CHUNK_FIELDS = (
    "schema_version", "project", "commit_id", "commit_chunk_index", "file_chunk_index", "old_path",
    "new_path", "file_status", "old_source_sha256", "new_source_sha256", "diff_sha256",
    "serialized_sha256", "body_token_start", "body_token_end_exclusive", "body_token_count",
    "changed_token_appearances", "overlap_with_previous_tokens", "boundary_reason",
    "header_token_count", "special_token_count", "sequence_token_count", "input_ids_sha256", "chunk_sha256",
)
COMMIT_REQUIRED = (
    "project", "commit_id", "repository_url", "resolved_commit_sha", "parent_sha", "extraction_status",
    "java_files_count", "usable_java_files_count",
)
FILE_REQUIRED = (
    "project", "commit_id", "repository_url", "resolved_commit_sha", "parent_sha", "old_path", "new_path",
    "file_status", "old_blob_id", "new_blob_id", "old_source_sha256", "new_source_sha256", "diff_sha256",
    "old_source_bytes", "new_source_bytes", "diff_bytes", "extraction_status",
)


def _read_csv(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            if any(field not in fields for field in required):
                raise Stage2Failure("input_manifest_invalid", f"manifest {path.name} lacks required columns")
            return [
                {field: (row.get(field) or "") for field in required}
                for row in reader
            ]
    except Stage2Failure:
        raise
    except (OSError, UnicodeError, csv.Error) as exc:
        raise Stage2Failure("input_manifest_invalid", f"manifest {path.name} cannot be read") from exc


def validate_stage1_manifests(commit_csv: str | Path, file_csv: str | Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    commits = _read_csv(Path(commit_csv), COMMIT_REQUIRED)
    files = _read_csv(Path(file_csv), FILE_REQUIRED)
    if len(commits) != EXPECTED_COMMIT_ROWS:
        raise Stage2Failure("input_manifest_invalid", f"expected exactly {EXPECTED_COMMIT_ROWS} Stage 1 commits")
    keys = [(row["project"], row["commit_id"]) for row in commits]
    if len(set(keys)) != len(keys):
        raise Stage2Failure("input_manifest_invalid", "commit manifest has duplicate project/commit pairs")
    commit_by_key = {(row["project"], row["commit_id"]): row for row in commits}
    files_by_key: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in commits:
        if row["extraction_status"] != "success":
            raise Stage2Failure("input_manifest_invalid", "Stage 1 commit manifest contains a non-success row")
    for row in files:
        key = (row["project"], row["commit_id"])
        commit = commit_by_key.get(key)
        if commit is None:
            raise Stage2Failure("input_manifest_invalid", "file manifest contains a commit absent from commit manifest")
        if row["extraction_status"] != "ok":
            raise Stage2Failure("input_manifest_invalid", "Stage 1 file manifest contains a non-ok row")
        for name in ("repository_url", "resolved_commit_sha", "parent_sha"):
            if row.get(name, "") != commit.get(name, ""):
                raise Stage2Failure("input_manifest_invalid", f"file and commit manifests disagree on {name}")
        files_by_key[key].append(row)
    if set(files_by_key) != set(commit_by_key):
        raise Stage2Failure("input_manifest_invalid", "one or more successful commits have no file rows")
    for key, commit in commit_by_key.items():
        try:
            expected = int(commit["java_files_count"])
            usable = int(commit["usable_java_files_count"])
        except (KeyError, ValueError) as exc:
            raise Stage2Failure("input_manifest_invalid", "Stage 1 file counts are malformed") from exc
        if expected != len(files_by_key[key]) or usable != len(files_by_key[key]):
            raise Stage2Failure("input_manifest_invalid", "Stage 1 commit file counts do not match file manifest")
    return commits, files


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _tokenizer_asset_digest(snapshot_dir: str | Path) -> str:
    root = Path(snapshot_dir)
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        content_hash = hashlib.sha256(path.read_bytes()).digest()
        digest.update(content_hash)
    return digest.hexdigest()


def load_pinned_tokenizer() -> tuple[Any, str]:
    """Fetch only tokenizer/config assets for the pinned revision, never weights."""
    try:
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        snapshot = snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            allow_patterns=(
                "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                "added_tokens.json", "vocab.json", "merges.txt",
            ),
        )
        if Path(snapshot).name != MODEL_REVISION:
            raise Stage2Failure("tokenizer_revision_mismatch", "Hub cache did not resolve the pinned revision")
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot,
            trust_remote_code=False,
            use_fast=True,
            local_files_only=True,
        )
    except Stage2Failure:
        raise
    except Exception as exc:
        raise Stage2Failure("tokenizer_unavailable", "pinned tokenizer assets could not be loaded") from exc
    if not getattr(tokenizer, "is_fast", False):
        raise Stage2Failure("tokenizer_revision_mismatch", "pinned CodeBERT tokenizer is not a fast tokenizer")
    return tokenizer, _tokenizer_asset_digest(snapshot)


def _base_record(commit: dict[str, str], status: str, reason: str, relative_path: str = "") -> dict[str, object]:
    return {
        "schema_version": "step10-stage2-plan-v1",
        "project": commit.get("project", ""),
        "commit_id": commit.get("commit_id", ""),
        "repository_url": commit.get("repository_url", ""),
        "repository_relative_path": relative_path,
        "resolved_commit_sha": commit.get("resolved_commit_sha", ""),
        "parent_sha": commit.get("parent_sha", ""),
        "plan_status": status,
        "failure_reason": reason,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "transformers_version": _package_version("transformers"),
        "tokenizers_version": _package_version("tokenizers"),
        "huggingface_hub_version": _package_version("huggingface-hub"),
        "gitpython_version": _package_version("GitPython"),
        "git_version": "",
        "serialization_version": SERIALIZATION_VERSION,
        "algorithm_version": ALGORITHM_VERSION,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "target_overlap_tokens": TARGET_OVERLAP_TOKENS,
        "minimum_body_capacity": MINIMUM_BODY_CAPACITY,
        "max_chunks_per_commit": MAX_CHUNKS_PER_COMMIT,
        "max_serialized_bytes_per_commit": MAX_SERIALIZED_BYTES_PER_COMMIT,
        "serialized_bytes": 0,
        "file_count": 0,
        "chunk_count": 0,
        "body_token_count": 0,
        "unique_body_tokens_covered": 0,
        "changed_token_count": 0,
        "unique_changed_tokens_covered": 0,
        "body_overlap_duplicate_tokens": 0,
        "changed_overlap_duplicate_tokens": 0,
        "header_token_count_total": 0,
        "special_token_count_total": 0,
        "tokenizer_asset_sha256": "",
        "plan_sha256": "",
    }


def _write_csv(path: str | Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_chunk_planning(
    *,
    commit_manifest: str | Path,
    file_manifest: str | Path,
    repository_root: str | Path,
    tokenizer: Any | None,
    tokenizer_asset_sha256: str,
    plan_output: str | Path,
    chunks_output: str | Path,
    max_chunks_per_commit: int = MAX_CHUNKS_PER_COMMIT,
    max_serialized_bytes_per_commit: int = MAX_SERIALIZED_BYTES_PER_COMMIT,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    commits, files = validate_stage1_manifests(commit_manifest, file_manifest)
    files_by_key: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in files:
        files_by_key[(row["project"], row["commit_id"])].append(row)
    for rows in files_by_key.values():
        rows.sort(key=lambda row: (row.get("old_path", ""), row.get("new_path", ""), row.get("file_status", "")))

    root = Path(repository_root)
    if tokenizer is None:
        plan_rows = [
            _base_record(row, "tokenizer_unavailable", "pinned tokenizer assets could not be loaded")
            for row in commits
        ]
        _write_csv(plan_output, PLAN_FIELDS, plan_rows)
        _write_csv(chunks_output, CHUNK_FIELDS, [])
        return plan_rows, []

    url_to_path: dict[str, Path] = {}
    path_by_url: dict[str, Path] = {}
    url_conflicts: set[str] = set()
    for row in commits:
        url = row["repository_url"]
        try:
            path_by_url[url] = resolve_repository_path(root, url)
        except Stage2Failure:
            continue
        for other_url, other_path in path_by_url.items():
            if other_url != url and other_path == path_by_url[url]:
                url_conflicts.update((url, other_url))

    plan_rows: list[dict[str, object]] = []
    all_chunk_rows: list[dict[str, object]] = []
    repository_cache: dict[str, Any] = {}
    git_version_by_url: dict[str, str] = {}
    try:
        for commit in commits:
            key = (commit["project"], commit["commit_id"])
            url = commit["repository_url"]
            relative_path = ""
            commit_chunks: list[dict[str, object]] = []
            try:
                if url in url_conflicts:
                    raise Stage2Failure("repository_mapping_ambiguous", "distinct repository URLs resolve to one directory")
                if url not in repository_cache:
                    repo, repo_path = open_verified_repository(root, url, url_to_path=url_to_path)
                    repository_cache[url] = repo
                    relative_path = repo_path.relative_to(Path(root).resolve()).as_posix()
                    git_version_by_url[url] = git_version(repo)
                repository = repository_cache[url]
                repo_path = path_by_url.get(url) or resolve_repository_path(root, url)
                relative_path = repo_path.relative_to(Path(root).resolve()).as_posix()
                diff_cache: dict[str, list[Any]] = {}
                changes = [reconstruct_file(repository, commit, row, diff_cache) for row in files_by_key[key]]
                serialized_bytes = sum(len(change.serialized_bytes) for change in changes)
                if serialized_bytes > max_serialized_bytes_per_commit:
                    raise Stage2Failure("serialized_input_limit_exceeded", "commit serialized input exceeds configured byte limit")
                file_plans = [plan_file(tokenizer, change) for change in changes]
                candidate_count = sum(len(file_plan.chunks) for file_plan in file_plans)
                if candidate_count > max_chunks_per_commit:
                    raise Stage2Failure("chunk_limit_exceeded", "commit chunk count exceeds configured limit")
                commit_chunk_index = 0
                for file_plan in file_plans:
                    for chunk in file_plan.chunks:
                        chunk["commit_chunk_index"] = commit_chunk_index
                        chunk["schema_version"] = "step10-stage2-chunk-v1"
                        commit_chunks.append(chunk)
                        commit_chunk_index += 1
                totals = {
                    name: sum(getattr(file_plan, name) for file_plan in file_plans)
                    for name in (
                        "body_token_count", "unique_body_tokens_covered", "changed_token_count",
                        "unique_changed_tokens_covered", "body_overlap_duplicate_tokens",
                        "changed_overlap_duplicate_tokens", "header_token_count_total", "special_token_count_total",
                    )
                }
                row = _base_record(commit, "success", "", relative_path)
                row.update({
                    "git_version": git_version_by_url[url],
                    "serialized_bytes": serialized_bytes,
                    "file_count": len(changes),
                    "chunk_count": len(commit_chunks),
                    **totals,
                    "tokenizer_asset_sha256": tokenizer_asset_sha256,
                })
                digest_payload = {
                    "schema_version": row["schema_version"],
                    "identity": [commit["project"], commit["commit_id"], commit["repository_url"], commit["parent_sha"]],
                    "model_id": MODEL_ID,
                    "model_revision": MODEL_REVISION,
                    "tokenizer_asset_sha256": tokenizer_asset_sha256,
                    "limits": [MAX_SEQUENCE_LENGTH, TARGET_OVERLAP_TOKENS, MINIMUM_BODY_CAPACITY,
                               max_chunks_per_commit, max_serialized_bytes_per_commit],
                    "files": [change.serialized_sha256 for change in changes],
                    "chunks": [chunk["chunk_sha256"] for chunk in commit_chunks],
                    "totals": totals,
                }
                row["plan_sha256"] = hashlib.sha256(
                    json.dumps(digest_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                ).hexdigest()
            except Stage2Failure as exc:
                row = _base_record(commit, exc.status, exc.reason, relative_path)
                row["tokenizer_asset_sha256"] = tokenizer_asset_sha256
                row["git_version"] = git_version_by_url.get(url, "")
                commit_chunks = []
            except Exception:
                row = _base_record(commit, "tokenization_error", "unexpected Stage 2 failure")
                commit_chunks = []
            plan_rows.append(row)
            all_chunk_rows.extend(commit_chunks)
    finally:
        for repository in repository_cache.values():
            repository.close()

    _write_csv(plan_output, PLAN_FIELDS, plan_rows)
    _write_csv(chunks_output, CHUNK_FIELDS, all_chunk_rows)
    return plan_rows, all_chunk_rows
