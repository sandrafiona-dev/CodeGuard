from __future__ import annotations

import hashlib
import json

import pytest

from app.core.codebert_chunk_planning import (
    MAX_SEQUENCE_LENGTH,
    MINIMUM_BODY_CAPACITY,
    TARGET_OVERLAP_TOKENS,
    plan_file,
)
from app.core.java_change_serialization import SerializedJavaChange, Stage2Failure


class CharacterTokenizer:
    is_fast = True

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping, truncation):
        return {"input_ids": [ord(ch) for ch in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def num_special_tokens_to_add(self, pair=True):
        assert pair is True
        return 4

    def build_inputs_with_special_tokens(self, first, second=None):
        if second is None:
            return [1, *first, 2]
        return [1, *first, 2, 2, *second, 2]


def _change(body: str) -> SerializedJavaChange:
    header = json.dumps({
        "project": "apache/test", "commit_sha": "a" * 40, "parent_sha": "b" * 40,
        "file_status": "modified_java", "old_path": "A.java", "new_path": "A.java",
    }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    raw = body.encode("utf-8")
    serialized = header + raw
    return SerializedJavaChange(
        project="apache/test", commit_id="a" * 40, repository_url="https://github.com/apache/test.git",
        resolved_commit_sha="a" * 40, parent_sha="b" * 40, old_path="A.java", new_path="A.java",
        file_status="modified_java", old_source_sha256="", new_source_sha256="",
        diff_sha256=hashlib.sha256(raw).hexdigest(), serialized_sha256=hashlib.sha256(serialized).hexdigest(),
        serialized_bytes=serialized, diff_text=body,
    )


def _header_chars() -> int:
    return len(_change("").serialized_bytes) - 1


def test_single_chunk_and_exact_512_sequence_limit() -> None:
    capacity = MAX_SEQUENCE_LENGTH - _header_chars() - 4
    plan = plan_file(CharacterTokenizer(), _change("x" * capacity))
    assert len(plan.chunks) == 1
    assert plan.chunks[0]["sequence_token_count"] == 512
    assert plan.body_token_count == plan.unique_body_tokens_covered == capacity
    assert plan.body_overlap_duplicate_tokens == 0


def test_multi_chunk_has_exact_64_token_overlap_and_full_coverage() -> None:
    capacity = MAX_SEQUENCE_LENGTH - _header_chars() - 4
    plan = plan_file(CharacterTokenizer(), _change("x" * (capacity * 2 + 37)))
    chunks = plan.chunks
    assert len(chunks) == 3
    assert [row["overlap_with_previous_tokens"] for row in chunks] == [0, 64, 64]
    assert chunks[1]["body_token_start"] == chunks[0]["body_token_end_exclusive"] - 64
    assert chunks[2]["body_token_start"] == chunks[1]["body_token_end_exclusive"] - 64
    assert all(row["sequence_token_count"] <= 512 for row in chunks)
    assert plan.unique_body_tokens_covered == plan.body_token_count
    assert plan.body_overlap_duplicate_tokens == 128


def test_hunk_boundaries_are_preferred() -> None:
    body = "@@ -1 +1 @@\n" + "a" * 150 + "\n" + "@@ -2 +2 @@\n" + "b" * 150 + "\n" + "@@ -3 +3 @@\n" + "c" * 250
    plan = plan_file(CharacterTokenizer(), _change(body))
    assert plan.chunks[0]["boundary_reason"] == "hunk"


def test_line_boundaries_are_preferred_before_token_boundaries() -> None:
    body = ("a" * 170 + "\n") * 4
    plan = plan_file(CharacterTokenizer(), _change(body))
    assert plan.chunks[0]["boundary_reason"] == "line"


def test_long_line_falls_back_to_token_boundary() -> None:
    body = "a" * 1000
    plan = plan_file(CharacterTokenizer(), _change(body))
    assert plan.chunks[0]["boundary_reason"] == "token"
    assert plan.chunks[0]["body_token_end_exclusive"] == MAX_SEQUENCE_LENGTH - _header_chars() - 4


def test_changed_tokens_include_plus_minus_lines_but_not_file_headers_or_context() -> None:
    body = (
        "diff --git a/A.java b/A.java\nindex 1..2\n--- a/A.java\n+++ b/A.java\n"
        "@@ -1,2 +1,2 @@\n-old\n+new\n context\n"
    )
    plan = plan_file(CharacterTokenizer(), _change(body))
    assert plan.changed_token_count == len("-old\n+new\n")
    assert plan.unique_changed_tokens_covered == plan.changed_token_count
    assert plan.changed_overlap_duplicate_tokens == 0


class ZeroOffsetTokenizer(CharacterTokenizer):
    def __call__(self, text, *, add_special_tokens, return_offsets_mapping, truncation):
        result = super().__call__(text, add_special_tokens=add_special_tokens,
                                  return_offsets_mapping=return_offsets_mapping, truncation=truncation)
        if text.startswith("@@"):
            marker = text.index("+new")
            result["offset_mapping"][marker] = (marker, marker)
        return result


def test_zero_length_offset_uses_half_open_point_semantics() -> None:
    body = "@@ -1 +1 @@\n+new\n"
    plan = plan_file(ZeroOffsetTokenizer(), _change(body))
    assert plan.changed_token_count == len("+new\n")


def test_capacity_below_128_fails_explicitly() -> None:
    class HugeHeaderTokenizer(CharacterTokenizer):
        def __call__(self, text, *, add_special_tokens, return_offsets_mapping, truncation):
            if text.startswith("{"):
                ids = [1] * (512 - 4 - MINIMUM_BODY_CAPACITY + 1)
                offsets = [(min(i, len(text)), min(i + 1, len(text))) for i in range(len(ids))]
                return {"input_ids": ids, "offset_mapping": offsets}
            return super().__call__(text, add_special_tokens=add_special_tokens,
                                    return_offsets_mapping=return_offsets_mapping, truncation=truncation)

    with pytest.raises(Stage2Failure) as exc:
        plan_file(HugeHeaderTokenizer(), _change("body"))
    assert exc.value.status == "body_capacity_too_small"


def test_invalid_offsets_fail_explicitly() -> None:
    class BadOffsetsTokenizer(CharacterTokenizer):
        def __call__(self, text, *, add_special_tokens, return_offsets_mapping, truncation):
            result = super().__call__(text, add_special_tokens=add_special_tokens,
                                      return_offsets_mapping=return_offsets_mapping, truncation=truncation)
            if not text.startswith("{"):
                result["offset_mapping"][0] = (-1, 1)
            return result

    with pytest.raises(Stage2Failure) as exc:
        plan_file(BadOffsetsTokenizer(), _change("diff\n"))
    assert exc.value.status == "invalid_token_offsets"


def test_deterministic_plan_and_digests() -> None:
    change = _change("@@ -1 +1 @@\n-old\n+new\n" + "x" * 600)
    first = plan_file(CharacterTokenizer(), change)
    second = plan_file(CharacterTokenizer(), change)
    assert first == second
