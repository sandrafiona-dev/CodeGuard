"""Deterministic tokenizer-only CodeBERT chunk planning (no model weights)."""

from __future__ import annotations

import hashlib
import json
import struct
from bisect import bisect_left
from dataclasses import dataclass
from typing import Any

from app.core.java_change_serialization import SerializedJavaChange, Stage2Failure


MODEL_ID = "microsoft/codebert-base"
MODEL_REVISION = "3b0952feddeffad0063f274080e3c23d75e7eb39"
MAX_SEQUENCE_LENGTH = 512
TARGET_OVERLAP_TOKENS = 64
MINIMUM_BODY_CAPACITY = 128
ALGORITHM_VERSION = "hunk-line-token-overlap64-v1"


@dataclass(frozen=True)
class FileChunkPlan:
    chunks: tuple[dict[str, object], ...]
    body_token_count: int
    unique_body_tokens_covered: int
    changed_token_count: int
    unique_changed_tokens_covered: int
    body_overlap_duplicate_tokens: int
    changed_overlap_duplicate_tokens: int
    header_token_count_total: int
    special_token_count_total: int


def _flat_ints(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], (list, tuple)):
        if len(value) != 1:
            raise Stage2Failure("tokenization_error", "tokenizer returned more than one sequence")
        value = value[0]
    return [int(item) for item in value]


def _offsets(value: Any) -> list[tuple[int, int]]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], (list, tuple)) and value[0] and isinstance(value[0][0], (list, tuple)):
        if len(value) != 1:
            raise Stage2Failure("tokenization_error", "tokenizer returned more than one offset sequence")
        value = value[0]
    try:
        return [(int(start), int(end)) for start, end in value]
    except (TypeError, ValueError) as exc:
        raise Stage2Failure("invalid_token_offsets", "tokenizer returned malformed offsets") from exc


def _tokenize(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    try:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        ids = _flat_ints(encoded["input_ids"])
        offsets = _offsets(encoded["offset_mapping"])
    except Stage2Failure:
        raise
    except Exception as exc:
        raise Stage2Failure("tokenization_error", "pinned tokenizer failed to tokenize input") from exc
    if len(ids) != len(offsets):
        raise Stage2Failure("invalid_token_offsets", "token and offset counts differ")
    previous_start = 0
    previous_end = 0
    for start, end in offsets:
        if start < 0 or end < start or end > len(text) or start < previous_start or end < previous_end:
            raise Stage2Failure("invalid_token_offsets", "token offsets are unordered or outside the input text")
        previous_start, previous_end = start, end
    return ids, offsets


def _token_boundary(offsets: list[tuple[int, int]], character_offset: int) -> int:
    starts = [start for start, _ in offsets]
    return bisect_left(starts, character_offset)


def _boundaries(text: str, offsets: list[tuple[int, int]]) -> tuple[set[int], set[int]]:
    line_boundaries: set[int] = set()
    hunk_boundaries: set[int] = set()
    char_pos = 0
    hunk_active = False
    prior_hunk_end: int | None = None
    lines = text.splitlines(keepends=True)
    for line in lines:
        starts_hunk = line.startswith("@@")
        starts_file = line.startswith("diff --git ")
        if hunk_active and (starts_hunk or starts_file):
            prior_hunk_end = char_pos
            hunk_boundaries.add(_token_boundary(offsets, char_pos))
            hunk_active = False
        if starts_hunk:
            hunk_active = True
        char_pos += len(line)
        line_boundaries.add(_token_boundary(offsets, char_pos))
    if hunk_active:
        prior_hunk_end = char_pos
    if prior_hunk_end is not None:
        hunk_boundaries.add(_token_boundary(offsets, prior_hunk_end))
    return ({x for x in line_boundaries if 0 <= x <= len(offsets)},
            {x for x in hunk_boundaries if 0 <= x <= len(offsets)})


def _changed_indices(text: str, offsets: list[tuple[int, int]]) -> set[int]:
    changed_intervals: list[tuple[int, int]] = []
    char_pos = 0
    hunk_active = False
    for line in text.splitlines(keepends=True):
        if line.startswith("@@"):
            hunk_active = True
        elif line.startswith("diff --git "):
            hunk_active = False
        if hunk_active and line and line[0] in "+-":
            # File headers occur before a hunk. Inside a hunk, such prefixes are source lines.
            changed_intervals.append((char_pos, char_pos + len(line)))
        char_pos += len(line)

    result: set[int] = set()
    for index, (start, end) in enumerate(offsets):
        for line_start, line_end in changed_intervals:
            if start == end:
                intersects = line_start <= start < line_end
            else:
                intersects = start < line_end and end > line_start
            if intersects:
                result.add(index)
                break
    return result


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _ids_digest(ids: list[int]) -> str:
    digest = hashlib.sha256()
    for token_id in ids:
        if token_id < 0 or token_id >= 2**64:
            raise Stage2Failure("tokenization_error", "token ID is outside the canonical digest range")
        digest.update(struct.pack(">Q", token_id))
    return digest.hexdigest()


def plan_file(tokenizer: Any, change: SerializedJavaChange) -> FileChunkPlan:
    header_bytes, body_bytes = change.serialized_bytes.split(b"\n", 1)
    try:
        header_text = header_bytes.decode("utf-8", errors="strict")
        body_text = body_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise Stage2Failure("source_decode_failure", "canonical header or diff is not valid UTF-8") from exc
    header_ids, _ = _tokenize(tokenizer, header_text)
    body_ids, body_offsets = _tokenize(tokenizer, body_text)
    if not body_ids:
        raise Stage2Failure("empty_tokenized_body", "verified diff produced no body tokens")
    try:
        special_count = int(tokenizer.num_special_tokens_to_add(pair=True))
    except Exception as exc:
        raise Stage2Failure("tokenization_error", "tokenizer cannot report pair special-token count") from exc
    capacity = MAX_SEQUENCE_LENGTH - len(header_ids) - special_count
    if capacity < MINIMUM_BODY_CAPACITY:
        raise Stage2Failure("body_capacity_too_small", "canonical header leaves less than 128 body tokens")
    line_boundaries, hunk_boundaries = _boundaries(body_text, body_offsets)
    changed = _changed_indices(body_text, body_offsets)
    if any(index < 0 or index >= len(body_ids) for index in changed):
        raise Stage2Failure("invalid_token_offsets", "changed-token mapping is outside the body token sequence")

    windows: list[tuple[int, int, str, int]] = []
    start = 0
    previous_end: int | None = None
    while start < len(body_ids):
        remaining = len(body_ids) - start
        if remaining <= capacity:
            end = len(body_ids)
            reason = "final" if previous_end is not None else "single"
        else:
            min_end = start + MINIMUM_BODY_CAPACITY
            max_end = start + capacity
            eligible_hunks = [value for value in hunk_boundaries if min_end <= value <= max_end]
            eligible_lines = [value for value in line_boundaries if min_end <= value <= max_end]
            if eligible_hunks:
                end, reason = max(eligible_hunks), "hunk"
            elif eligible_lines:
                end, reason = max(eligible_lines), "line"
            else:
                end, reason = max_end, "token"
        overlap = 0 if previous_end is None else previous_end - start
        if previous_end is not None and overlap != TARGET_OVERLAP_TOKENS:
            raise Stage2Failure("coverage_validation_failed", "non-final chunk overlap is not exactly 64 tokens")
        if end <= start or end - start > capacity:
            raise Stage2Failure("coverage_validation_failed", "planned body range is empty or exceeds capacity")
        body_slice = body_ids[start:end]
        try:
            input_ids = _flat_ints(tokenizer.build_inputs_with_special_tokens(header_ids, body_slice))
        except Exception as exc:
            raise Stage2Failure("tokenization_error", "tokenizer pair special-token builder failed") from exc
        actual_special_count = len(input_ids) - len(header_ids) - len(body_slice)
        if actual_special_count != special_count:
            raise Stage2Failure("tokenization_error", "pair special-token count differs from tokenizer report")
        if len(input_ids) > MAX_SEQUENCE_LENGTH:
            raise Stage2Failure("coverage_validation_failed", "final sequence exceeds 512 tokens")
        changed_in_chunk = sum(1 for index in changed if start <= index < end)
        ids_digest = _ids_digest(input_ids)
        windows.append((start, end, reason, overlap))
        if previous_end is not None and start != previous_end - TARGET_OVERLAP_TOKENS:
            raise Stage2Failure("coverage_validation_failed", "chunk start does not implement exact overlap")
        previous_end = end
        if end == len(body_ids):
            break
        start = end - TARGET_OVERLAP_TOKENS

    appearances = [0] * len(body_ids)
    changed_appearances = 0
    chunk_records: list[dict[str, object]] = []
    # Rebuild the tokenizer inputs deterministically for row digests and validation.
    for file_index, (start, end, reason, overlap) in enumerate(windows):
        for index in range(start, end):
            appearances[index] += 1
        changed_appearances += sum(1 for index in changed if start <= index < end)
        input_ids = _flat_ints(tokenizer.build_inputs_with_special_tokens(header_ids, body_ids[start:end]))
        input_digest = _ids_digest(input_ids)
        special_actual = len(input_ids) - len(header_ids) - (end - start)
        payload = {
            "algorithm_version": ALGORITHM_VERSION,
            "input_ids_sha256": input_digest,
            "project": change.project,
            "commit_id": change.commit_id,
            "old_path": change.old_path,
            "new_path": change.new_path,
            "file_status": change.file_status,
            "body_token_start": start,
            "body_token_end_exclusive": end,
            "header_token_count": len(header_ids),
            "special_token_count": special_actual,
            "sequence_token_count": len(input_ids),
            "overlap_with_previous_tokens": overlap,
        }
        chunk_digest = hashlib.sha256(_canonical_json(payload)).hexdigest()
        chunk_records.append({
            "project": change.project,
            "commit_id": change.commit_id,
            "commit_chunk_index": 0,  # Assigned deterministically by the service.
            "file_chunk_index": file_index,
            "old_path": change.old_path,
            "new_path": change.new_path,
            "file_status": change.file_status,
            "old_source_sha256": change.old_source_sha256,
            "new_source_sha256": change.new_source_sha256,
            "diff_sha256": change.diff_sha256,
            "serialized_sha256": change.serialized_sha256,
            "body_token_start": start,
            "body_token_end_exclusive": end,
            "body_token_count": end - start,
            "changed_token_appearances": sum(1 for index in changed if start <= index < end),
            "overlap_with_previous_tokens": overlap,
            "boundary_reason": reason,
            "header_token_count": len(header_ids),
            "special_token_count": special_actual,
            "sequence_token_count": len(input_ids),
            "input_ids_sha256": input_digest,
            "chunk_sha256": chunk_digest,
        })
    if any(count == 0 for count in appearances):
        raise Stage2Failure("coverage_validation_failed", "one or more body tokens were not covered")
    unique_covered = sum(count > 0 for count in appearances)
    changed_covered = sum(1 for index in changed if appearances[index] > 0)
    if unique_covered != len(body_ids) or changed_covered != len(changed):
        raise Stage2Failure("coverage_validation_failed", "body or changed-token coverage is incomplete")
    if sum(appearances) - unique_covered != sum(end - start for start, end, _, _ in windows) - len(body_ids):
        raise Stage2Failure("coverage_validation_failed", "body overlap duplication failed recomputation")
    if changed_appearances - changed_covered < 0:
        raise Stage2Failure("coverage_validation_failed", "changed-token duplication is negative")
    return FileChunkPlan(
        chunks=tuple(chunk_records),
        body_token_count=len(body_ids),
        unique_body_tokens_covered=unique_covered,
        changed_token_count=len(changed),
        unique_changed_tokens_covered=changed_covered,
        body_overlap_duplicate_tokens=sum(appearances) - unique_covered,
        changed_overlap_duplicate_tokens=changed_appearances - changed_covered,
        header_token_count_total=len(header_ids) * len(windows),
        special_token_count_total=sum(int(row["special_token_count"]) for row in chunk_records),
    )
