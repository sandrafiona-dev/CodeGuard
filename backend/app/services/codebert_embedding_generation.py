"""Validated, resumable infrastructure for frozen CodeBERT chunk embeddings.

This module deliberately does not load a model. Callers that later add an
encoder must provide already computed chunk vectors to the artifact helpers.
"""

from __future__ import annotations

import csv
import ctypes
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
import uuid
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from git import Repo

from app.core.codebert_chunk_planning import (
    ALGORITHM_VERSION,
    MAX_SEQUENCE_LENGTH,
    MINIMUM_BODY_CAPACITY,
    MODEL_ID,
    MODEL_REVISION,
    TARGET_OVERLAP_TOKENS,
    _flat_ints,
    _ids_digest,
    _tokenize,
    plan_file,
)
from app.core.java_change_serialization import (
    SERIALIZATION_VERSION,
    Stage2Failure,
    open_verified_repository,
    reconstruct_file,
)
from app.services.apachejit_chunk_planning import (
    CHUNK_FIELDS as STAGE2_CHUNK_FIELDS,
    COMMIT_REQUIRED,
    FILE_REQUIRED,
    MAX_CHUNKS_PER_COMMIT,
    PLAN_FIELDS as STAGE2_PLAN_FIELDS,
    validate_stage1_manifests,
)


SCHEMA_VERSION = "1.0"
HIDDEN_DIMENSION = 768
DTYPE = "float32"
NORMALIZATION_EPSILON = 1e-12
EXPECTED_COMMIT_COUNT = 144
EXPECTED_CHUNK_COUNT = 2256
EXPECTED_EXCLUDED_COUNT = 6
PINNED_MODEL_FILE_SHA256 = {
    "config.json": "742474d6148a061fa975dadc09ce93725fa9673c55421ed316ef75532cc6b7aa",
    "pytorch_model.bin": "28b61fd8fa069f6bc966f4cb9572a4026ab2a784fca8fb224020d91b744e32d6",
}

CHUNK_ARTIFACT_FIELDS = (
    "schema_version", "project", "commit_id", "commit_chunk_index", "old_path", "new_path", "file_status",
    "serialized_sha256", "input_ids_sha256", "chunk_sha256", "vector_row", "vector_sha256",
    "status", "failure_reason",
)
FILE_ARTIFACT_FIELDS = (
    "schema_version", "project", "commit_id", "old_path", "new_path", "file_status", "expected_chunk_count",
    "completed_chunk_count", "vector_row", "vector_sha256", "status", "failure_reason",
)
COMMIT_ARTIFACT_FIELDS = (
    "schema_version", "project", "commit_id", "expected_file_count", "completed_file_count", "expected_chunk_count",
    "completed_chunk_count", "vector_row", "vector_sha256", "status", "failure_reason",
)


class EmbeddingPipelineError(ValueError):
    """Validation or artifact error with a stable, non-sensitive status."""

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


@dataclass(frozen=True)
class ValidatedManifests:
    commits: tuple[dict[str, str], ...]
    files: tuple[dict[str, str], ...]
    plans: tuple[dict[str, str], ...]
    chunks: tuple[dict[str, str], ...]
    successful_plans: tuple[dict[str, str], ...]
    excluded_plans: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class PreparedChunk:
    row: dict[str, str]
    input_ids: tuple[int, ...]


MIN_AVAILABLE_RAM_BYTES = 3 * 1024**3
CHECKPOINT_INTERVAL = 32


def available_system_memory_bytes() -> int:
    """Return Windows available physical memory without importing a model runtime."""
    if os.name != "nt":
        raise EmbeddingPipelineError("memory_check_unavailable", "The controlled runner requires Windows memory reporting")
    fields = [
        ("length", ctypes.c_uint32), ("memory_load", ctypes.c_uint32),
        ("total_phys", ctypes.c_uint64), ("avail_phys", ctypes.c_uint64),
        ("total_page", ctypes.c_uint64), ("avail_page", ctypes.c_uint64),
        ("total_virtual", ctypes.c_uint64), ("avail_virtual", ctypes.c_uint64),
        ("avail_ext", ctypes.c_uint64),
    ]
    memory_status = type("MEMORYSTATUSEX", (ctypes.Structure,), {"_fields_": fields})()
    memory_status.length = ctypes.sizeof(memory_status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory_status)):
        raise EmbeddingPipelineError("memory_check_unavailable", "Windows could not report available physical memory")
    return int(memory_status.avail_phys)


def require_available_memory(minimum_bytes: int = MIN_AVAILABLE_RAM_BYTES, *, available_bytes: int | None = None) -> int:
    available = available_system_memory_bytes() if available_bytes is None else int(available_bytes)
    if available < minimum_bytes:
        raise EmbeddingPipelineError("insufficient_ram", "Available system RAM is below the approved 3 GB model-load threshold")
    return available


def load_local_codebert(model_dir: str | Path, *, torch_module: Any | None = None, model_loader: Any | None = None) -> Any:
    """Load the pinned local model only after the mandatory RAM guard."""
    require_available_memory()
    root = Path(model_dir)
    if root.name != MODEL_REVISION or not root.is_dir():
        raise EmbeddingPipelineError("model_revision_mismatch", "Local model path is not the approved pinned revision directory")
    config_path, weights_path = root / "config.json", root / "pytorch_model.bin"
    if not config_path.is_file() or not weights_path.is_file():
        raise EmbeddingPipelineError("model_files_missing", "Pinned local PyTorch model files are incomplete")
    for name, expected_hash in PINNED_MODEL_FILE_SHA256.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected_hash:
            raise EmbeddingPipelineError("model_asset_hash_mismatch", f"Pinned local model asset {name} differs")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise EmbeddingPipelineError("model_config_invalid", "Pinned local model configuration is unreadable") from exc
    if config.get("model_type") != "roberta" or config.get("hidden_size") != HIDDEN_DIMENSION:
        raise EmbeddingPipelineError("model_config_mismatch", "Pinned model configuration does not match CodeBERT dimensions")
    try:
        if torch_module is None:
            import torch as torch_module
        if model_loader is None:
            from transformers import AutoModel
            model_loader = AutoModel
        model = model_loader.from_pretrained(
            root, local_files_only=True, trust_remote_code=False, use_safetensors=False,
        )
        model.to(torch_module.device("cpu"))
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    except EmbeddingPipelineError:
        raise
    except Exception as exc:
        raise EmbeddingPipelineError("model_load_failed", f"Pinned local CPU model could not be loaded ({type(exc).__name__})") from exc
    if any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise EmbeddingPipelineError("model_device_invalid", "Loaded model has a non-CPU parameter")
    if any(parameter.dtype != torch_module.float32 for parameter in model.parameters()):
        raise EmbeddingPipelineError("model_dtype_invalid", "Loaded model parameters are not float32")
    return model


def infer_chunk_vector(model: Any, input_ids: Sequence[int], *, torch_module: Any | None = None) -> np.ndarray:
    """Run one frozen CPU forward pass and return its normalized first-token vector."""
    if torch_module is None:
        import torch as torch_module
    if not input_ids or len(input_ids) > MAX_SEQUENCE_LENGTH:
        raise EmbeddingPipelineError("chunk_length_invalid", "Inference input length is outside the approved sequence limit")
    ids = torch_module.tensor([list(input_ids)], dtype=torch_module.long, device="cpu")
    attention = torch_module.ones_like(ids, device="cpu")
    try:
        with torch_module.inference_mode():
            output = model(input_ids=ids, attention_mask=attention)
    except Exception as exc:
        raise EmbeddingPipelineError("inference_failed", f"CPU model forward pass failed ({type(exc).__name__})") from exc
    return extract_chunk_vector(output.last_hidden_state)


def _read_csv(path: str | Path, required: Sequence[str], label: str) -> list[dict[str, str]]:
    try:
        with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            names = reader.fieldnames or []
            if len(names) != len(set(names)) or any(name not in names for name in required):
                raise EmbeddingPipelineError("manifest_schema_invalid", f"{label} has missing or duplicate columns")
            rows = [{name: (row.get(name) or "") for name in names} for row in reader]
    except EmbeddingPipelineError:
        raise
    except (OSError, UnicodeError, csv.Error) as exc:
        raise EmbeddingPipelineError("manifest_unreadable", f"{label} could not be read") from exc
    if any(None in row for row in rows):
        raise EmbeddingPipelineError("manifest_schema_invalid", f"{label} contains malformed rows")
    return rows


def _identity(row: Mapping[str, str]) -> tuple[str, str]:
    return row.get("project", ""), row.get("commit_id", "")


def _int_field(row: Mapping[str, str], name: str, label: str) -> int:
    try:
        return int(row[name])
    except (KeyError, TypeError, ValueError) as exc:
        raise EmbeddingPipelineError("manifest_value_invalid", f"{label} has invalid {name}") from exc


def validate_manifests(
    commit_manifest: str | Path,
    file_manifest: str | Path,
    plan_manifest: str | Path,
    chunk_manifest: str | Path,
    *,
    require_approved_scope: bool = True,
) -> ValidatedManifests:
    """Validate the four immutable manifest inputs without opening repositories."""
    commits = _read_csv(commit_manifest, COMMIT_REQUIRED, "Stage 1 commit manifest")
    files = _read_csv(file_manifest, FILE_REQUIRED, "Stage 1 file manifest")
    commit_keys = [_identity(row) for row in commits]
    if len(set(commit_keys)) != len(commit_keys):
        raise EmbeddingPipelineError("commit_identity_duplicate", "Stage 1 commit identity is duplicated")
    commit_by_key = {_identity(row): row for row in commits}
    files_by_key: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in commits:
        if row["extraction_status"] != "success":
            raise EmbeddingPipelineError("stage1_status_invalid", "Stage 1 contains an unsuccessful commit")
    for row in files:
        key = _identity(row)
        commit = commit_by_key.get(key)
        if commit is None or row["extraction_status"] != "ok":
            raise EmbeddingPipelineError("stage1_file_scope_invalid", "Stage 1 file row is not eligible")
        for field in ("repository_url", "resolved_commit_sha", "parent_sha"):
            if row[field] != commit[field]:
                raise EmbeddingPipelineError("stage1_identity_mismatch", f"Stage 1 file and commit disagree on {field}")
        files_by_key[key].append(row)
    if set(files_by_key) != set(commit_by_key):
        raise EmbeddingPipelineError("stage1_file_scope_invalid", "A Stage 1 commit has no file rows")
    for key, commit in commit_by_key.items():
        if (
            _int_field(commit, "java_files_count", "Stage 1 commit") != len(files_by_key[key])
            or _int_field(commit, "usable_java_files_count", "Stage 1 commit") != len(files_by_key[key])
        ):
            raise EmbeddingPipelineError("stage1_file_count_mismatch", "Stage 1 file count differs from file manifest")
    plans = _read_csv(plan_manifest, STAGE2_PLAN_FIELDS, "Stage 2 plan manifest")
    chunks = _read_csv(chunk_manifest, STAGE2_CHUNK_FIELDS, "Stage 2 chunk manifest")
    if len(plans) != len(commits):
        raise EmbeddingPipelineError("plan_scope_mismatch", "Stage 2 plan rows do not match Stage 1 commits")
    commit_keys = [_identity(row) for row in commits]
    plan_keys = [_identity(row) for row in plans]
    if len(set(commit_keys)) != len(commit_keys) or set(commit_keys) != set(plan_keys):
        raise EmbeddingPipelineError("plan_scope_mismatch", "Stage 1 and Stage 2 commit identities differ")

    plan_by_key = {_identity(row): row for row in plans}
    successful = tuple(sorted((r for r in plans if r["plan_status"] == "success"), key=_identity))
    excluded = tuple(sorted((r for r in plans if r["plan_status"] == "chunk_limit_exceeded"), key=_identity))
    if len(successful) + len(excluded) != len(plans):
        raise EmbeddingPipelineError("plan_status_invalid", "Stage 2 contains an unsupported plan status")
    for row in plans:
        if row["model_id"] != MODEL_ID or row["model_revision"] != MODEL_REVISION:
            raise EmbeddingPipelineError("model_revision_mismatch", "Stage 2 plan model identity differs")
        if _int_field(row, "max_sequence_length", "Stage 2 plan") != MAX_SEQUENCE_LENGTH:
            raise EmbeddingPipelineError("plan_configuration_mismatch", "Stage 2 sequence limit differs")
        if _int_field(row, "max_chunks_per_commit", "Stage 2 plan") != MAX_CHUNKS_PER_COMMIT:
            raise EmbeddingPipelineError("plan_configuration_mismatch", "Stage 2 chunk limit differs")
    if require_approved_scope and (
        len(successful) != EXPECTED_COMMIT_COUNT
        or len(excluded) != EXPECTED_EXCLUDED_COUNT
        or len(chunks) != EXPECTED_CHUNK_COUNT
    ):
        raise EmbeddingPipelineError("plan_scope_mismatch", "Stage 2 counts differ from approved scope")

    successful_keys = {_identity(row) for row in successful}
    excluded_keys = {_identity(row) for row in excluded}
    seen_chunks: set[tuple[str, str, int]] = set()
    chunk_counts: dict[tuple[str, str], int] = defaultdict(int)
    for row in chunks:
        key = _identity(row)
        if key not in successful_keys or key in excluded_keys:
            raise EmbeddingPipelineError("excluded_commit_included", "Chunk manifest contains a non-success commit")
        idx = _int_field(row, "commit_chunk_index", "Stage 2 chunk")
        chunk_key = (key[0], key[1], idx)
        if chunk_key in seen_chunks:
            raise EmbeddingPipelineError("chunk_identity_duplicate", "Stage 2 chunk identity is duplicated")
        seen_chunks.add(chunk_key)
        if row["schema_version"] != "step10-stage2-chunk-v1":
            raise EmbeddingPipelineError("chunk_schema_invalid", "Unsupported Stage 2 chunk schema")
        chunk_counts[key] += 1
        if _int_field(row, "sequence_token_count", "Stage 2 chunk") > MAX_SEQUENCE_LENGTH:
            raise EmbeddingPipelineError("chunk_length_invalid", "Chunk sequence exceeds the approved limit")
    for row in successful:
        key = _identity(row)
        expected = _int_field(row, "chunk_count", "Stage 2 plan")
        if expected != chunk_counts.get(key, 0) or not 0 < expected <= MAX_CHUNKS_PER_COMMIT:
            raise EmbeddingPipelineError("chunk_count_mismatch", "Successful plan chunk count is inconsistent")
    for row in excluded:
        if chunk_counts.get(_identity(row), 0):
            raise EmbeddingPipelineError("excluded_commit_included", "Excluded commit has chunk rows")
    # Make the local reference explicit so static analysis and reviewers see that
    # every Stage 2 row is linked to a Stage 1 commit before later processing.
    if any(key not in plan_by_key for key in commit_keys):
        raise EmbeddingPipelineError("plan_scope_mismatch", "A Stage 1 commit has no Stage 2 plan")
    chunks.sort(key=lambda r: (_identity(r), _int_field(r, "commit_chunk_index", "Stage 2 chunk")))
    return ValidatedManifests(tuple(commits), tuple(files), tuple(plans), tuple(chunks), successful, excluded)


def tokenizer_asset_sha256(snapshot_dir: str | Path) -> str:
    """Hash every tokenizer snapshot file using the Stage 2 digest contract."""
    root = Path(snapshot_dir)
    if not root.is_dir():
        raise EmbeddingPipelineError("tokenizer_missing", "Pinned tokenizer directory is unavailable")
    digest = hashlib.sha256()
    assets = sorted(path for path in root.rglob("*") if path.is_file())
    if not assets:
        raise EmbeddingPipelineError("tokenizer_missing", "Pinned tokenizer has no local asset files")
    for path in assets:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def run_fingerprint(
    manifest_paths: Mapping[str, str | Path],
    *,
    tokenizer_digest: str,
    runtime_versions: Mapping[str, str],
) -> str:
    """Fingerprint input bytes and fixed model/tokenizer/runtime configuration."""
    hashes: dict[str, str] = {}
    for name, path_value in sorted(manifest_paths.items()):
        try:
            hashes[name] = hashlib.sha256(Path(path_value).read_bytes()).hexdigest()
        except OSError as exc:
            raise EmbeddingPipelineError("manifest_unreadable", f"Cannot hash manifest {name}") from exc
    payload = {
        "schema_version": SCHEMA_VERSION,
        "manifests": hashes,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "tokenizer_asset_sha256": tokenizer_digest,
        "device": "cpu",
        "batch_size": 1,
        "hidden_dimension": HIDDEN_DIMENSION,
        "dtype": DTYPE,
        "normalization_epsilon": NORMALIZATION_EPSILON,
        "runtime_versions": dict(sorted(runtime_versions.items())),
    }
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def prepare_chunk_input(tokenizer: Any, change: Any, chunk_row: Mapping[str, str]) -> tuple[int, ...]:
    """Rebuild one exact Stage 2 input-ID sequence and verify its digest."""
    header, body = change.serialized_bytes.split(b"\n", 1)
    header_ids, _ = _tokenize(tokenizer, header.decode("utf-8", errors="strict"))
    body_ids, _ = _tokenize(tokenizer, body.decode("utf-8", errors="strict"))
    start = _int_field(chunk_row, "body_token_start", "Stage 2 chunk")
    end = _int_field(chunk_row, "body_token_end_exclusive", "Stage 2 chunk")
    if not 0 <= start < end <= len(body_ids):
        raise EmbeddingPipelineError("chunk_range_invalid", "Stage 2 body-token range is invalid")
    ids = _flat_ints(tokenizer.build_inputs_with_special_tokens(header_ids, body_ids[start:end]))
    if len(ids) != _int_field(chunk_row, "sequence_token_count", "Stage 2 chunk"):
        raise EmbeddingPipelineError("chunk_length_mismatch", "Reconstructed input length differs from Stage 2")
    if _ids_digest(ids) != chunk_row["input_ids_sha256"]:
        raise EmbeddingPipelineError("input_ids_hash_mismatch", "Reconstructed input IDs differ from Stage 2")
    return tuple(ids)


def verify_file_chunk_plan(tokenizer: Any, change: Any, chunk_rows: Sequence[Mapping[str, str]]) -> tuple[PreparedChunk, ...]:
    """Replan a reconstructed file and compare every persisted Stage 2 chunk field."""
    regenerated = plan_file(tokenizer, change).chunks
    expected_rows = sorted(chunk_rows, key=lambda row: _int_field(row, "file_chunk_index", "Stage 2 chunk"))
    if len(regenerated) != len(expected_rows):
        raise EmbeddingPipelineError("chunk_plan_mismatch", "Reconstructed file chunk count differs from Stage 2")
    prepared: list[PreparedChunk] = []
    for actual, expected in zip(regenerated, expected_rows, strict=True):
        for field in STAGE2_CHUNK_FIELDS:
            if field == "commit_chunk_index":
                continue  # assigned globally by Stage 2 after per-file planning
            if field == "schema_version":
                value = "step10-stage2-chunk-v1"
            else:
                value = str(actual.get(field, ""))
            if value != expected.get(field, ""):
                raise EmbeddingPipelineError("chunk_plan_mismatch", f"Reconstructed chunk field {field} differs")
        prepared.append(PreparedChunk(dict(expected), prepare_chunk_input(tokenizer, change, expected)))
    return tuple(prepared)


def verify_commit_repository(
    repository_root: str | Path,
    commit_row: Mapping[str, str],
    file_rows: Sequence[Mapping[str, str]],
    plan_row: Mapping[str, str],
    chunk_rows: Sequence[Mapping[str, str]],
    tokenizer: Any,
) -> tuple[PreparedChunk, ...]:
    """Reconstruct one successful commit through the existing security layer."""
    if plan_row.get("plan_status") != "success":
        raise EmbeddingPipelineError("commit_not_eligible", "Only successful Stage 2 plans can be reconstructed")
    if _identity(commit_row) != _identity(plan_row):
        raise EmbeddingPipelineError("commit_identity_mismatch", "Stage 1 and Stage 2 commit identities differ")
    if any(_identity(row) != _identity(commit_row) for row in file_rows):
        raise EmbeddingPipelineError("file_identity_mismatch", "Stage 1 file row belongs to another commit")
    repo, _ = open_verified_repository(repository_root, commit_row["repository_url"])
    try:
        diff_cache: dict[str, list[Any]] = {}
        ordered_files = sorted(file_rows, key=lambda row: (row.get("old_path", ""), row.get("new_path", ""), row.get("file_status", "")))
        changes = [reconstruct_file(repo, dict(commit_row), dict(row), diff_cache) for row in ordered_files]
    finally:
        repo.close()
    chunk_groups: dict[tuple[str, str, str], list[Mapping[str, str]]] = defaultdict(list)
    for row in chunk_rows:
        chunk_groups[(row["project"], row["commit_id"], row["old_path"] + "\0" + row["new_path"] + "\0" + row["file_status"])].append(row)
    prepared_all: list[PreparedChunk] = []
    for change in changes:
        key = (change.project, change.commit_id, change.old_path + "\0" + change.new_path + "\0" + change.file_status)
        prepared_all.extend(verify_file_chunk_plan(tokenizer, change, chunk_groups.get(key, ())))
    if len(prepared_all) != _int_field(plan_row, "chunk_count", "Stage 2 plan"):
        raise EmbeddingPipelineError("chunk_count_mismatch", "Verified commit chunk count differs from plan")
    for index, item in enumerate(sorted(prepared_all, key=lambda x: _int_field(x.row, "commit_chunk_index", "Stage 2 chunk"))):
        if _int_field(item.row, "commit_chunk_index", "Stage 2 chunk") != index:
            raise EmbeddingPipelineError("chunk_order_invalid", "Commit chunk indices are not contiguous")
    ordered_chunks = sorted(chunk_rows, key=lambda row: _int_field(row, "commit_chunk_index", "Stage 2 chunk"))
    plan_payload = {
        "schema_version": plan_row["schema_version"],
        "identity": [commit_row["project"], commit_row["commit_id"], commit_row["repository_url"], commit_row["parent_sha"]],
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "tokenizer_asset_sha256": plan_row["tokenizer_asset_sha256"],
        "limits": [MAX_SEQUENCE_LENGTH, TARGET_OVERLAP_TOKENS, MINIMUM_BODY_CAPACITY,
                   MAX_CHUNKS_PER_COMMIT, 10 * 1024 * 1024],
        "files": [change.serialized_sha256 for change in changes],
        "chunks": [row["chunk_sha256"] for row in ordered_chunks],
        "totals": {
            name: _int_field(plan_row, name, "Stage 2 plan")
            for name in (
                "body_token_count", "unique_body_tokens_covered", "changed_token_count",
                "unique_changed_tokens_covered", "body_overlap_duplicate_tokens",
                "changed_overlap_duplicate_tokens", "header_token_count_total", "special_token_count_total",
            )
        },
    }
    expected_plan_hash = hashlib.sha256(_canonical_json(plan_payload)).hexdigest()
    if expected_plan_hash != plan_row["plan_sha256"]:
        raise EmbeddingPipelineError("plan_hash_mismatch", "Reconstructed Stage 2 plan digest differs")
    if sum(len(change.serialized_bytes) for change in changes) != _int_field(plan_row, "serialized_bytes", "Stage 2 plan"):
        raise EmbeddingPipelineError("serialized_size_mismatch", "Verified serialized byte total differs from plan")
    return tuple(sorted(prepared_all, key=lambda item: _int_field(item.row, "commit_chunk_index", "Stage 2 chunk")))


def normalize_vector(vector: Any, *, dimension: int = HIDDEN_DIMENSION) -> np.ndarray:
    """Return a finite normalized float32 vector; reject invalid/zero vectors."""
    value = np.asarray(vector, dtype=np.float32)
    if value.shape != (dimension,):
        raise EmbeddingPipelineError("vector_shape_invalid", f"Expected vector dimension {dimension}")
    if not np.isfinite(value).all():
        raise EmbeddingPipelineError("vector_non_finite", "Vector contains NaN or infinity")
    norm = float(np.linalg.norm(value.astype(np.float64)))
    if not np.isfinite(norm) or norm <= NORMALIZATION_EPSILON:
        raise EmbeddingPipelineError("vector_zero_norm", "Vector norm is zero or below epsilon")
    result = np.asarray(value / np.float32(norm), dtype=np.float32)
    if not np.isfinite(result).all():
        raise EmbeddingPipelineError("vector_non_finite", "Normalized vector contains NaN or infinity")
    return result


def extract_chunk_vector(last_hidden_state: Any) -> np.ndarray:
    """Validate and extract the first-token vector from a supplied model output.

    This is a pure tensor/array adapter; it does not load a model or run forward.
    """
    value = last_hidden_state
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 3 or array.shape[0] != 1 or array.shape[2] != HIDDEN_DIMENSION:
        raise EmbeddingPipelineError("model_output_shape_invalid", "Expected last_hidden_state shape [1, sequence, 768]")
    if array.shape[1] < 1 or not np.isfinite(array).all():
        raise EmbeddingPipelineError("model_output_invalid", "Model output is empty or non-finite")
    return normalize_vector(array[0, 0, :])


def _aggregate(values: Sequence[Any], expected_count: int, label: str, *, dimension: int) -> np.ndarray:
    if len(values) != expected_count or expected_count <= 0:
        raise EmbeddingPipelineError("aggregation_incomplete", f"{label} is missing one or more child vectors")
    normalized = [normalize_vector(value, dimension=dimension) for value in values]
    mean = np.mean(np.stack(normalized), axis=0, dtype=np.float32)
    return normalize_vector(mean, dimension=dimension)


def aggregate_file_vectors(chunk_vectors: Sequence[Any], *, expected_chunk_count: int, dimension: int = HIDDEN_DIMENSION) -> np.ndarray:
    return _aggregate(chunk_vectors, expected_chunk_count, "File aggregation", dimension=dimension)


def aggregate_commit_vectors(file_vectors: Sequence[Any], *, expected_file_count: int, dimension: int = HIDDEN_DIMENSION) -> np.ndarray:
    return _aggregate(file_vectors, expected_file_count, "Commit aggregation", dimension=dimension)


def vector_sha256(vector: Any, *, dimension: int = HIDDEN_DIMENSION) -> str:
    value = np.asarray(vector, dtype="<f4")
    if value.shape != (dimension,) or not np.isfinite(value).all():
        raise EmbeddingPipelineError("vector_invalid", "Cannot hash an invalid vector")
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def chunk_artifact_record(
    stage2_row: Mapping[str, str], *, vector: Any | None, vector_row: int | None,
    failure_reason: str = "",
) -> dict[str, str | int]:
    """Create one explicit complete/failed chunk manifest row."""
    if vector is None:
        status = "failed" if failure_reason else "incomplete"
        digest = ""
    else:
        normalized = normalize_vector(vector)
        status = "complete"
        digest = vector_sha256(normalized)
    return {
        "schema_version": f"step10-stage3-chunk-v{SCHEMA_VERSION}",
        "project": stage2_row["project"], "commit_id": stage2_row["commit_id"],
        "commit_chunk_index": int(stage2_row["commit_chunk_index"]),
        "old_path": stage2_row["old_path"], "new_path": stage2_row["new_path"],
        "file_status": stage2_row["file_status"], "serialized_sha256": stage2_row["serialized_sha256"],
        "input_ids_sha256": stage2_row["input_ids_sha256"], "chunk_sha256": stage2_row["chunk_sha256"],
        "vector_row": "" if vector_row is None else vector_row, "vector_sha256": digest,
        "status": status, "failure_reason": failure_reason,
    }


def file_artifact_result(
    identity: Mapping[str, str], chunk_vectors: Sequence[Any], *, expected_chunk_count: int,
    chunk_statuses: Sequence[str], vector_row: int | None,
) -> tuple[dict[str, str | int], np.ndarray | None]:
    """Aggregate a file only when every expected chunk completed successfully."""
    if len(chunk_statuses) != expected_chunk_count or any(status != "complete" for status in chunk_statuses):
        status = "failed" if "failed" in chunk_statuses else "incomplete"
        reason = "one or more planned chunks failed" if status == "failed" else "not all planned chunks completed"
        return ({
            "schema_version": f"step10-stage3-file-v{SCHEMA_VERSION}",
            "project": identity["project"], "commit_id": identity["commit_id"],
            "old_path": identity.get("old_path", ""), "new_path": identity.get("new_path", ""),
            "file_status": identity.get("file_status", ""), "expected_chunk_count": expected_chunk_count,
            "completed_chunk_count": sum(status_value == "complete" for status_value in chunk_statuses),
            "vector_row": "", "vector_sha256": "", "status": status, "failure_reason": reason,
        }, None)
    vector = aggregate_file_vectors(chunk_vectors, expected_chunk_count=expected_chunk_count)
    return ({
        "schema_version": f"step10-stage3-file-v{SCHEMA_VERSION}",
        "project": identity["project"], "commit_id": identity["commit_id"],
        "old_path": identity.get("old_path", ""), "new_path": identity.get("new_path", ""),
        "file_status": identity.get("file_status", ""), "expected_chunk_count": expected_chunk_count,
        "completed_chunk_count": expected_chunk_count, "vector_row": "" if vector_row is None else vector_row,
        "vector_sha256": vector_sha256(vector), "status": "complete", "failure_reason": "",
    }, vector)


def commit_artifact_result(
    identity: Mapping[str, str], file_vectors: Sequence[Any], *, expected_file_count: int,
    file_statuses: Sequence[str], expected_chunk_count: int, completed_chunk_count: int,
    vector_row: int | None,
) -> tuple[dict[str, str | int], np.ndarray | None]:
    """Aggregate a commit only when every planned file and chunk is complete."""
    complete_files = sum(status == "complete" for status in file_statuses)
    if (
        len(file_statuses) != expected_file_count
        or complete_files != expected_file_count
        or completed_chunk_count != expected_chunk_count
    ):
        status = "failed" if "failed" in file_statuses else "incomplete"
        reason = "one or more planned files failed" if status == "failed" else "not all planned files and chunks completed"
        return ({
            "schema_version": f"step10-stage3-commit-v{SCHEMA_VERSION}",
            "project": identity["project"], "commit_id": identity["commit_id"],
            "expected_file_count": expected_file_count, "completed_file_count": complete_files,
            "expected_chunk_count": expected_chunk_count, "completed_chunk_count": completed_chunk_count,
            "vector_row": "", "vector_sha256": "", "status": status, "failure_reason": reason,
        }, None)
    vector = aggregate_commit_vectors(file_vectors, expected_file_count=expected_file_count)
    return ({
        "schema_version": f"step10-stage3-commit-v{SCHEMA_VERSION}",
        "project": identity["project"], "commit_id": identity["commit_id"],
        "expected_file_count": expected_file_count, "completed_file_count": expected_file_count,
        "expected_chunk_count": expected_chunk_count, "completed_chunk_count": completed_chunk_count,
        "vector_row": "" if vector_row is None else vector_row, "vector_sha256": vector_sha256(vector),
        "status": "complete", "failure_reason": "",
    }, vector)


def write_vector_artifact(path: str | Path, vectors: Sequence[Any], *, dimension: int = HIDDEN_DIMENSION) -> str:
    """Write a deterministic float32 NPY artifact without replacing existing output."""
    output = Path(path)
    if output.exists():
        raise EmbeddingPipelineError("artifact_exists", "Refusing to overwrite an existing vector artifact")
    rows = [np.asarray(vector, dtype=np.float32) for vector in vectors]
    if any(row.shape != (dimension,) or not np.isfinite(row).all() for row in rows):
        raise EmbeddingPipelineError("vector_invalid", "Artifact contains an invalid vector")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            np.save(handle, np.stack(rows) if rows else np.empty((0, dimension), dtype=np.float32), allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        # Hard-link creation is atomic and fails if the final path already exists.
        os.link(temp_path, output)
    except FileExistsError as exc:
        raise EmbeddingPipelineError("artifact_exists", "Refusing to overwrite an existing vector artifact") from exc
    except OSError as exc:
        raise EmbeddingPipelineError("artifact_write_failed", "Vector artifact could not be committed atomically") from exc
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return hashlib.sha256(output.read_bytes()).hexdigest()


def _checkpoint_payload(
    fingerprint: str, completed: Mapping[str, str], statuses: Mapping[str, str],
    shards: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_fingerprint": fingerprint,
        "completed": dict(sorted(completed.items())),
        "statuses": dict(sorted(statuses.items())),
        "shards": {key: dict(value) for key, value in sorted((shards or {}).items())},
    }


def save_checkpoint(
    path: str | Path, run_fingerprint_value: str, completed: Mapping[str, str], statuses: Mapping[str, str],
    shards: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """Atomically persist checkpoint state, allowing monotone updates per run."""
    target = Path(path)
    if target.exists():
        old = load_checkpoint(target, expected_fingerprint=run_fingerprint_value)
        if not set(old["completed"]).issubset(completed):
            raise EmbeddingPipelineError("checkpoint_regression", "Checkpoint cannot forget completed rows")
    payload = _checkpoint_payload(run_fingerprint_value, completed, statuses, shards)
    digest = hashlib.sha256(_canonical_json(payload)).hexdigest()
    envelope = {**payload, "checkpoint_sha256": digest}
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=target.parent,
                                         prefix=target.name + ".", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            json.dump(envelope, handle, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, target)
    except OSError as exc:
        raise EmbeddingPipelineError("checkpoint_write_failed", "Checkpoint could not be committed atomically") from exc
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return digest


def load_checkpoint(path: str | Path, *, expected_fingerprint: str) -> dict[str, Any]:
    try:
        envelope = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise EmbeddingPipelineError("checkpoint_invalid", "Checkpoint is missing or unreadable") from exc
    digest = envelope.pop("checkpoint_sha256", None)
    actual = hashlib.sha256(_canonical_json(envelope)).hexdigest()
    if not isinstance(digest, str) or digest != actual:
        raise EmbeddingPipelineError("checkpoint_integrity_error", "Checkpoint checksum does not match")
    if envelope.get("schema_version") != SCHEMA_VERSION:
        raise EmbeddingPipelineError("checkpoint_schema_mismatch", "Checkpoint schema version differs")
    if envelope.get("run_fingerprint") != expected_fingerprint:
        raise EmbeddingPipelineError("resume_fingerprint_mismatch", "Checkpoint belongs to different inputs or configuration")
    if not isinstance(envelope.get("completed"), dict) or not isinstance(envelope.get("statuses"), dict):
        raise EmbeddingPipelineError("checkpoint_invalid", "Checkpoint state fields are malformed")
    if not isinstance(envelope.get("shards", {}), dict):
        raise EmbeddingPipelineError("checkpoint_invalid", "Checkpoint shard references are malformed")
    return envelope


def _chunk_key(row: Mapping[str, str]) -> str:
    return hashlib.sha256(_canonical_json([
        row["project"], row["commit_id"], row["commit_chunk_index"],
        row["old_path"], row["new_path"], row["file_status"],
    ])).hexdigest()


def _file_key(row: Mapping[str, str]) -> tuple[str, str, str, str, str]:
    return (row["project"], row["commit_id"], row["old_path"], row["new_path"], row["file_status"])


def _write_csv_artifact(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    if path.exists():
        raise EmbeddingPipelineError("artifact_exists", "Refusing to overwrite an existing index artifact")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
            temp = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temp, path)
    except FileExistsError as exc:
        raise EmbeddingPipelineError("artifact_exists", "Refusing to overwrite an existing index artifact") from exc
    except OSError as exc:
        raise EmbeddingPipelineError("artifact_write_failed", "Index artifact could not be committed atomically") from exc
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_vector_index(rows: Sequence[Mapping[str, Any]], vectors: np.ndarray, *, key_fields: Sequence[str]) -> None:
    """Reject duplicate identities, duplicate/missing/orphaned rows and bad vector hashes."""
    if vectors.ndim != 2 or vectors.shape[1] != HIDDEN_DIMENSION or vectors.dtype != np.float32:
        raise EmbeddingPipelineError("artifact_shape_invalid", "Final vector array has an invalid shape or dtype")
    identities: set[tuple[str, ...]] = set()
    row_numbers: list[int] = []
    for row in rows:
        if row.get("status") not in {"complete", "failed", "incomplete", "excluded", "interrupted"}:
            raise EmbeddingPipelineError("artifact_mapping_invalid", "Index row has an unknown status")
        identity = tuple(str(row[field]) for field in key_fields)
        if identity in identities:
            raise EmbeddingPipelineError("artifact_mapping_invalid", "Index manifest contains a duplicate identity")
        identities.add(identity)
        value = row.get("vector_row", "")
        if row.get("status") == "complete":
            try:
                row_number = int(value)
            except (TypeError, ValueError) as exc:
                raise EmbeddingPipelineError("artifact_mapping_invalid", "Complete index row has no vector row") from exc
            if not 0 <= row_number < len(vectors):
                raise EmbeddingPipelineError("artifact_mapping_invalid", "Index vector row is outside the array")
            if vector_sha256(vectors[row_number]) != row.get("vector_sha256"):
                raise EmbeddingPipelineError("artifact_mapping_invalid", "Index vector hash does not match its array row")
            row_numbers.append(row_number)
        elif value not in (None, ""):
            raise EmbeddingPipelineError("artifact_mapping_invalid", "Non-complete index row references a vector")
    if sorted(row_numbers) != list(range(len(vectors))) or len(row_numbers) != len(set(row_numbers)):
        raise EmbeddingPipelineError("artifact_mapping_invalid", "Vector rows are missing, duplicated, or orphaned")


def _runtime_versions(torch_module: Any) -> dict[str, str]:
    versions = {"python": platform.python_version(), "platform": platform.platform(), "torch": str(torch_module.__version__)}
    for package in ("transformers", "tokenizers", "huggingface-hub", "numpy", "GitPython"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def execute_prepared_chunks(
    prepared_chunks: Sequence[PreparedChunk], plans: Sequence[Mapping[str, str]], *, model: Any,
    torch_module: Any, output_root: str | Path, run_fingerprint_value: str,
    manifest_sha256: Mapping[str, str], tokenizer_digest: str, checkpoint_interval: int = CHECKPOINT_INTERVAL,
    resume: bool = False,
) -> dict[str, Any]:
    """Infer already repository-verified chunks, checkpoint durable shards, and atomically finalize artifacts."""
    if checkpoint_interval < 1:
        raise EmbeddingPipelineError("checkpoint_interval_invalid", "Checkpoint interval must be positive")
    root = Path(output_root)
    final_dir = root / "runs" / run_fingerprint_value
    work_dir = root / ".work" / run_fingerprint_value
    checkpoint_path = work_dir / "checkpoint.json"
    if final_dir.exists():
        raise EmbeddingPipelineError("artifact_exists", "Refusing to overwrite an existing run directory")
    if work_dir.exists() and not resume:
        raise EmbeddingPipelineError("artifact_exists", "Run work directory exists; explicit resume is required")
    if not work_dir.exists():
        work_dir.mkdir(parents=True, exist_ok=False)
    (work_dir / "chunk_shards").mkdir(exist_ok=True)
    completed: dict[str, str] = {}
    statuses: dict[str, str] = {}
    shard_refs: dict[str, dict[str, Any]] = {}
    vectors_by_key: dict[str, np.ndarray] = {}
    if resume:
        state = load_checkpoint(checkpoint_path, expected_fingerprint=run_fingerprint_value)
        completed = dict(state["completed"])
        statuses = dict(state["statuses"])
        shard_refs = {key: dict(value) for key, value in state.get("shards", {}).items()}
        if set(completed) != set(shard_refs) or any(statuses.get(key) != "complete" for key in completed):
            raise EmbeddingPipelineError("checkpoint_integrity_error", "Completed checkpoint rows do not have exact durable shard references")
        for key, ref in shard_refs.items():
            shard_path = (work_dir / "chunk_shards" / str(ref.get("file", ""))).resolve()
            if shard_path.parent != (work_dir / "chunk_shards").resolve() or not shard_path.is_file():
                raise EmbeddingPipelineError("checkpoint_integrity_error", "Checkpoint references a missing or unsafe shard")
            if hashlib.sha256(shard_path.read_bytes()).hexdigest() != ref.get("sha256"):
                raise EmbeddingPipelineError("checkpoint_integrity_error", "Checkpoint shard file hash differs")
            try:
                shard = np.load(shard_path, allow_pickle=False)
                index = int(ref["row"])
                if shard.dtype != np.float32 or shard.ndim != 2 or shard.shape[1] != HIDDEN_DIMENSION:
                    raise EmbeddingPipelineError("checkpoint_integrity_error", "Checkpoint shard has an invalid shape or dtype")
                vector = shard[index]
            except EmbeddingPipelineError:
                raise
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                raise EmbeddingPipelineError("checkpoint_integrity_error", "Checkpoint shard row is unreadable") from exc
            if vector_sha256(vector) != completed.get(key) or vector_sha256(vector) != ref.get("vector_sha256"):
                raise EmbeddingPipelineError("checkpoint_integrity_error", "Checkpoint vector hash differs")
            vectors_by_key[key] = vector

    ordered = sorted(prepared_chunks, key=lambda item: (item.row["project"], item.row["commit_id"], int(item.row["commit_chunk_index"])))
    expected_keys = [_chunk_key(item.row) for item in ordered]
    if len(expected_keys) != len(set(expected_keys)):
        raise EmbeddingPipelineError("chunk_identity_duplicate", "Prepared chunk identities are not unique")
    if not set(completed).issubset(set(expected_keys)):
        raise EmbeddingPipelineError("resume_scope_mismatch", "Checkpoint contains chunks outside the validated input scope")
    pending_vectors: list[np.ndarray] = []
    pending_keys: list[str] = []
    shard_number = len({ref["file"] for ref in shard_refs.values()})

    def flush_checkpoint() -> None:
        nonlocal shard_number, pending_vectors, pending_keys
        if pending_vectors:
            shard_number += 1
            filename = f"chunk-shard-{shard_number:06d}.npy"
            shard_path = work_dir / "chunk_shards" / filename
            while shard_path.exists():
                shard_number += 1
                filename = f"chunk-shard-{shard_number:06d}.npy"
                shard_path = work_dir / "chunk_shards" / filename
            write_vector_artifact(shard_path, pending_vectors)
            shard_hash = hashlib.sha256(shard_path.read_bytes()).hexdigest()
            # References are created only after the immutable shard was fully written and hashed.
            for index, (key, vector) in enumerate(zip(pending_keys, pending_vectors, strict=True)):
                digest = vector_sha256(vector)
                completed[key] = digest
                statuses[key] = "complete"
                shard_refs[key] = {"file": filename, "row": index, "sha256": shard_hash, "vector_sha256": digest}
                vectors_by_key[key] = vector
        save_checkpoint(checkpoint_path, run_fingerprint_value, completed, statuses, shard_refs)
        pending_vectors = []
        pending_keys = []

    try:
        for index, item in enumerate(ordered, start=1):
            key = _chunk_key(item.row)
            if key in completed and statuses.get(key) == "complete":
                continue
            try:
                vector = infer_chunk_vector(model, item.input_ids, torch_module=torch_module)
                pending_vectors.append(vector)
                pending_keys.append(key)
            except EmbeddingPipelineError:
                statuses[key] = "failed"
            if index % checkpoint_interval == 0:
                flush_checkpoint()
        flush_checkpoint()
    except KeyboardInterrupt as exc:
        for item in ordered:
            key = _chunk_key(item.row)
            if key not in completed and key not in statuses:
                statuses[key] = "interrupted"
        flush_checkpoint()
        raise EmbeddingPipelineError("interrupted", "Inference was interrupted; durable checkpoint is available for resume") from exc

    chunk_rows: list[dict[str, Any]] = []
    chunk_vector_list: list[np.ndarray] = []
    chunk_key_to_row: dict[str, int] = {}
    for item in ordered:
        key = _chunk_key(item.row)
        vector = vectors_by_key.get(key)
        status = statuses.get(key, "incomplete")
        if vector is not None:
            vector_row = len(chunk_vector_list)
            chunk_vector_list.append(vector)
            chunk_key_to_row[key] = vector_row
            record = chunk_artifact_record(item.row, vector=vector, vector_row=vector_row)
        else:
            record = chunk_artifact_record(item.row, vector=None, vector_row=None,
                                           failure_reason="inference failed" if status == "failed" else "not completed")
            record["status"] = status
        chunk_rows.append(record)

    file_chunks: dict[tuple[str, str, str, str, str], list[tuple[PreparedChunk, np.ndarray | None, str]]] = defaultdict(list)
    for item, record in zip(ordered, chunk_rows, strict=True):
        file_chunks[_file_key(item.row)].append((item, vectors_by_key.get(_chunk_key(item.row)), str(record["status"])))
    file_rows: list[dict[str, Any]] = []
    file_vector_list: list[np.ndarray] = []
    file_vectors_by_commit: dict[tuple[str, str], list[tuple[dict[str, Any], np.ndarray | None]]] = defaultdict(list)
    for file_key in sorted(file_chunks):
        children = file_chunks[file_key]
        identity = dict(zip(("project", "commit_id", "old_path", "new_path", "file_status"), file_key, strict=True))
        vectors = [vector for _, vector, _ in children if vector is not None]
        statuses_for_file = [status for _, _, status in children]
        row, vector = file_artifact_result(identity, vectors, expected_chunk_count=len(children),
                                           chunk_statuses=statuses_for_file,
                                           vector_row=len(file_vector_list) if all(s == "complete" for s in statuses_for_file) else None)
        if vector is not None:
            file_vector_list.append(vector)
        file_rows.append(row)
        file_vectors_by_commit[(file_key[0], file_key[1])].append((row, vector))

    commit_rows: list[dict[str, Any]] = []
    commit_vector_list: list[np.ndarray] = []
    chunk_count_by_commit: dict[tuple[str, str], int] = defaultdict(int)
    for item in ordered:
        chunk_count_by_commit[(item.row["project"], item.row["commit_id"])] += 1
    for plan in sorted(plans, key=lambda row: (row["project"], row["commit_id"])):
        key = (plan["project"], plan["commit_id"])
        if plan["plan_status"] == "chunk_limit_exceeded":
            commit_rows.append({"schema_version": f"step10-stage3-commit-v{SCHEMA_VERSION}",
                                "project": key[0], "commit_id": key[1], "expected_file_count": plan["file_count"],
                                "completed_file_count": 0, "expected_chunk_count": 0, "completed_chunk_count": 0,
                                "vector_row": "", "vector_sha256": "", "status": "excluded", "failure_reason": "chunk_limit_exceeded"})
            continue
        children = file_vectors_by_commit.get(key, [])
        expected_files = int(plan["file_count"])
        expected_chunks = int(plan["chunk_count"])
        commit_completed_chunks = sum(1 for item in ordered if (item.row["project"], item.row["commit_id"]) == key and _chunk_key(item.row) in completed)
        statuses_for_files = [str(row["status"]) for row, _ in children]
        vectors = [vector for _, vector in children if vector is not None]
        row, vector = commit_artifact_result(
            {"project": key[0], "commit_id": key[1]}, vectors, expected_file_count=expected_files,
            file_statuses=statuses_for_files, expected_chunk_count=expected_chunks,
            completed_chunk_count=commit_completed_chunks,
            vector_row=len(commit_vector_list) if len(statuses_for_files) == expected_files and all(s == "complete" for s in statuses_for_files) and commit_completed_chunks == expected_chunks else None,
        )
        if vector is not None:
            commit_vector_list.append(vector)
        commit_rows.append(row)

    chunk_array = np.stack(chunk_vector_list).astype(np.float32, copy=False) if chunk_vector_list else np.empty((0, HIDDEN_DIMENSION), np.float32)
    file_array = np.stack(file_vector_list).astype(np.float32, copy=False) if file_vector_list else np.empty((0, HIDDEN_DIMENSION), np.float32)
    commit_array = np.stack(commit_vector_list).astype(np.float32, copy=False) if commit_vector_list else np.empty((0, HIDDEN_DIMENSION), np.float32)
    verify_vector_index(chunk_rows, chunk_array, key_fields=("project", "commit_id", "commit_chunk_index"))
    verify_vector_index(file_rows, file_array, key_fields=("project", "commit_id", "old_path", "new_path", "file_status"))
    verify_vector_index(commit_rows, commit_array, key_fields=("project", "commit_id"))

    complete = all(row["status"] in ("complete", "excluded") for row in commit_rows)
    run_status = "complete" if complete else ("partial_failed" if any(row["status"] == "failed" for row in commit_rows) else "incomplete")
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = final_dir.parent / (run_fingerprint_value + ".staging." + uuid.uuid4().hex)
    staging.mkdir()
    try:
        output_hashes = {
            "chunk_vectors.npy": write_vector_artifact(staging / "chunk_vectors.npy", chunk_array),
            "chunk_index.csv": _write_csv_artifact(staging / "chunk_index.csv", CHUNK_ARTIFACT_FIELDS, chunk_rows),
            "file_vectors.npy": write_vector_artifact(staging / "file_vectors.npy", file_array),
            "file_index.csv": _write_csv_artifact(staging / "file_index.csv", FILE_ARTIFACT_FIELDS, file_rows),
            "commit_vectors.npy": write_vector_artifact(staging / "commit_vectors.npy", commit_array),
            "commit_index.csv": _write_csv_artifact(staging / "commit_index.csv", COMMIT_ARTIFACT_FIELDS, commit_rows),
        }
        runtime = _runtime_versions(torch_module)
        metadata = artifact_metadata(
            run_fingerprint_value=run_fingerprint_value, manifest_sha256=manifest_sha256,
            tokenizer_digest=tokenizer_digest, runtime_versions=runtime,
            completed_counts={"chunks_complete": len(chunk_vector_list), "files_complete": len(file_vector_list),
                              "commits_complete": len(commit_vector_list), "commits_excluded": sum(r["status"] == "excluded" for r in commit_rows),
                              "commits_failed": sum(r["status"] == "failed" for r in commit_rows), "commits_incomplete": sum(r["status"] == "incomplete" for r in commit_rows)},
        )
        metadata.update({"run_status": run_status, "artifact_sha256": output_hashes,
                         "output_files": sorted(output_hashes), "checkpoint_interval": checkpoint_interval})
        write_metadata(staging / "run_metadata.json", metadata)
        if final_dir.exists():
            raise EmbeddingPipelineError("artifact_exists", "Refusing to overwrite an existing run directory")
        os.rename(staging, final_dir)
    except Exception:
        if staging.exists():
            for path in staging.iterdir():
                path.unlink(missing_ok=True)
            staging.rmdir()
        raise
    return {"status": run_status, "run_fingerprint": run_fingerprint_value, "output_dir": str(final_dir),
            "chunk_count": len(chunk_rows), "file_count": len(file_rows), "commit_count": len(commit_rows)}


def artifact_metadata(
    *, run_fingerprint_value: str, manifest_sha256: Mapping[str, str], tokenizer_digest: str,
    runtime_versions: Mapping[str, str], completed_counts: Mapping[str, int],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_fingerprint": run_fingerprint_value,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "device": "cpu",
        "batch_size": 1,
        "hidden_dimension": HIDDEN_DIMENSION,
        "dtype": DTYPE,
        "normalization": "l2",
        "normalization_epsilon": NORMALIZATION_EPSILON,
        "aggregation": {
            "file": "mean_of_normalized_chunk_vectors_then_l2_normalize",
            "commit": "mean_of_normalized_file_vectors_then_l2_normalize",
        },
        "manifest_sha256": dict(sorted(manifest_sha256.items())),
        "tokenizer_asset_sha256": tokenizer_digest,
        "runtime_versions": dict(sorted(runtime_versions.items())),
        "completed_counts": dict(sorted(completed_counts.items())),
    }


def write_metadata(path: str | Path, metadata: Mapping[str, Any]) -> str:
    target = Path(path)
    if target.exists():
        raise EmbeddingPipelineError("artifact_exists", "Refusing to overwrite existing metadata")
    data = _canonical_json(dict(metadata)) + b"\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name + ".", suffix=".tmp", delete=False) as handle:
            temp = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temp, target)
    except FileExistsError as exc:
        raise EmbeddingPipelineError("artifact_exists", "Refusing to overwrite existing metadata") from exc
    except OSError as exc:
        raise EmbeddingPipelineError("artifact_write_failed", "Metadata could not be committed atomically") from exc
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
    return hashlib.sha256(data).hexdigest()


def write_manifest_csv(path: str | Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    """Atomically create a deterministic CSV manifest without replacing output."""
    target = Path(path)
    if target.exists():
        raise EmbeddingPipelineError("artifact_exists", "Refusing to overwrite existing manifest")
    if len(fields) != len(set(fields)) or any(set(row) != set(fields) for row in rows):
        raise EmbeddingPipelineError("artifact_schema_invalid", "Manifest rows do not match the declared schema")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=target.parent,
                                         prefix=target.name + ".", suffix=".tmp", delete=False) as handle:
            temp = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temp, target)
    except FileExistsError as exc:
        raise EmbeddingPipelineError("artifact_exists", "Refusing to overwrite existing manifest") from exc
    except OSError as exc:
        raise EmbeddingPipelineError("artifact_write_failed", "Manifest could not be committed atomically") from exc
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
    return hashlib.sha256(target.read_bytes()).hexdigest()


def validate_repository_root(root: str | Path, repository_urls: Iterable[str]) -> dict[str, Path]:
    """Resolve every requested URL through the Stage 2 URL/path validation."""
    from app.services.apachejit_chunk_planning import resolve_repository_path

    result: dict[str, Path] = {}
    seen: dict[Path, str] = {}
    for url in sorted(set(repository_urls)):
        try:
            path = resolve_repository_path(root, url)
        except Stage2Failure as exc:
            raise EmbeddingPipelineError(exc.status, exc.reason) from exc
        previous = seen.get(path)
        if previous is not None and previous != url:
            raise EmbeddingPipelineError("repository_mapping_ambiguous", "Distinct URLs resolve to one repository")
        result[url] = path
        seen[path] = url
    return result
