from __future__ import annotations

import csv
import hashlib
import json
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from git import Repo

from app.core.codebert_chunk_planning import MODEL_ID, MODEL_REVISION, plan_file
from app.core.java_change_serialization import SerializedJavaChange, Stage2Failure, open_verified_repository
from app.services.apachejit_chunk_planning import CHUNK_FIELDS, PLAN_FIELDS
from app.services.codebert_embedding_generation import (
    EmbeddingPipelineError,
    aggregate_commit_vectors,
    aggregate_file_vectors,
    chunk_artifact_record,
    commit_artifact_result,
    extract_chunk_vector,
    file_artifact_result,
    load_checkpoint,
    normalize_vector,
    run_fingerprint,
    save_checkpoint,
    validate_manifests,
    validate_repository_root,
    verify_file_chunk_plan,
    vector_sha256,
    write_vector_artifact,
    tokenizer_asset_sha256,
    MIN_AVAILABLE_RAM_BYTES,
    PreparedChunk,
    execute_prepared_chunks,
    infer_chunk_vector,
    require_available_memory,
    verify_vector_index,
)


class TinyTokenizer:
    is_fast = True

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping, truncation):
        return {"input_ids": [ord(ch) for ch in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def num_special_tokens_to_add(self, pair=True):
        assert pair
        return 4

    def build_inputs_with_special_tokens(self, first, second=None):
        return [1, *first, 2, 2, *second, 2]


def _change(body: str = "@@ -1 +1 @@\n-old\n+new\n") -> SerializedJavaChange:
    project = "apache/synthetic"
    commit_id = "a" * 40
    parent = "b" * 40
    old_path = new_path = "A.java"
    status = "modified_java"
    header = json.dumps({
        "project": project, "commit_sha": commit_id, "parent_sha": parent,
        "file_status": status, "old_path": old_path, "new_path": new_path,
    }, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    raw = body.encode()
    serialized = header + raw
    return SerializedJavaChange(
        project, commit_id, "https://github.com/apache/synthetic.git", commit_id, parent,
        old_path, new_path, status, "1" * 64, "2" * 64, hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(serialized).hexdigest(), serialized, body,
    )


def _manifests(tmp_path: Path):
    commits = []
    files = []
    plans = []
    chunks = []
    for i, status in enumerate(("success", "chunk_limit_exceeded")):
        project = f"apache/synthetic{i}"
        sha = ("a" if i == 0 else "c") * 40
        parent = "b" * 40
        url = f"https://github.com/apache/synthetic{i}.git"
        commits.append({
            "project": project, "commit_id": sha, "repository_url": url,
            "resolved_commit_sha": sha, "parent_sha": parent, "extraction_status": "success",
            "failure_reason": "", "java_files_count": "1", "usable_java_files_count": "1",
            "changed_files_count": "1", "additions": "1", "deletions": "1", "diff_bytes": "20",
        })
        files.append({
            "project": project, "commit_id": sha, "repository_url": url,
            "resolved_commit_sha": sha, "parent_sha": parent, "old_path": "A.java", "new_path": "A.java",
            "file_status": "modified_java", "old_blob_id": "1" * 40, "new_blob_id": "2" * 40,
            "old_source_sha256": "3" * 64, "new_source_sha256": "4" * 64, "diff_sha256": "5" * 64,
            "old_source_bytes": "10", "new_source_bytes": "10", "diff_bytes": "20",
            "additions": "1", "deletions": "1", "extraction_status": "ok", "failure_reason": "",
        })
        plan = {field: "0" for field in PLAN_FIELDS}
        plan.update({
            "schema_version": "step10-stage2-plan-v1", "project": project, "commit_id": sha,
            "repository_url": url, "resolved_commit_sha": sha, "parent_sha": parent,
            "plan_status": status, "failure_reason": "" if status == "success" else "over limit",
            "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
            "serialization_version": "java-change-json-header-diff-v1",
            "algorithm_version": "hunk-line-token-overlap64-v1", "max_sequence_length": "512",
            "max_chunks_per_commit": "128", "tokenizer_asset_sha256": "6" * 64,
            "plan_sha256": "7" * 64, "chunk_count": "1" if status == "success" else "0",
            "serialized_bytes": "100", "file_count": "1",
        })
        plans.append(plan)
        if status == "success":
            chunk = {field: "" for field in CHUNK_FIELDS}
            chunk.update({
                "schema_version": "step10-stage2-chunk-v1", "project": project, "commit_id": sha,
                "commit_chunk_index": "0", "file_chunk_index": "0", "old_path": "A.java",
                "new_path": "A.java", "file_status": "modified_java", "sequence_token_count": "32",
                "input_ids_sha256": "8" * 64, "chunk_sha256": "9" * 64,
            })
            chunks.append(chunk)
    output_paths = {
        "commit": tmp_path / "commit.csv", "file": tmp_path / "file.csv",
        "plan": tmp_path / "plan.csv", "chunk": tmp_path / "chunk.csv",
    }
    for name, rows in (("commit", commits), ("file", files), ("plan", plans), ("chunk", chunks)):
        with output_paths[name].open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return output_paths


def test_normalization_is_float32_finite_and_unit_length() -> None:
    result = normalize_vector([3.0, 4.0], dimension=2)
    assert result.dtype == np.float32
    assert np.linalg.norm(result) == pytest.approx(1.0)


def test_hierarchical_aggregation_uses_equal_child_means() -> None:
    left = aggregate_file_vectors([[1, 0], [1, 0]], expected_chunk_count=2, dimension=2)
    right = aggregate_file_vectors([[0, 1]], expected_chunk_count=1, dimension=2)
    commit = aggregate_commit_vectors([left, right], expected_file_count=2, dimension=2)
    assert commit == pytest.approx([2**-0.5, 2**-0.5])


@pytest.mark.parametrize("value,status", [([0.0, 0.0], "vector_zero_norm"), ([1.0, float("nan")], "vector_non_finite")])
def test_rejects_zero_norm_and_non_finite_vectors(value, status: str) -> None:
    with pytest.raises(EmbeddingPipelineError) as error:
        normalize_vector(value, dimension=2)
    assert error.value.status == status


def test_incomplete_file_and_commit_aggregation_are_rejected() -> None:
    with pytest.raises(EmbeddingPipelineError, match="missing one or more"):
        aggregate_file_vectors([[1, 0]], expected_chunk_count=2, dimension=2)
    with pytest.raises(EmbeddingPipelineError, match="missing one or more"):
        aggregate_commit_vectors([], expected_file_count=1, dimension=2)


def test_incomplete_file_or_commit_never_gets_a_vector() -> None:
    identity = {"project": "apache/synthetic", "commit_id": "a" * 40, "old_path": "A.java", "new_path": "A.java"}
    file_row, file_vector = file_artifact_result(
        identity, [], expected_chunk_count=2, chunk_statuses=["complete"], vector_row=0,
    )
    assert file_row["status"] == "incomplete"
    assert file_vector is None
    commit_row, commit_vector = commit_artifact_result(
        identity, [], expected_file_count=1, file_statuses=["incomplete"],
        expected_chunk_count=2, completed_chunk_count=1, vector_row=0,
    )
    assert commit_row["status"] == "incomplete"
    assert commit_vector is None
    failed_row, failed_vector = file_artifact_result(
        identity, [], expected_chunk_count=1, chunk_statuses=["failed"], vector_row=0,
    )
    assert failed_row["status"] == "failed"
    assert failed_vector is None


def test_extracts_first_special_token_vector_from_supplied_output() -> None:
    output = np.zeros((1, 5, 768), dtype=np.float32)
    output[0, 0, 0] = 3.0
    output[0, 0, 1] = 4.0
    vector = extract_chunk_vector(output)
    assert vector.shape == (768,)
    assert vector[:2] == pytest.approx([0.6, 0.8])


def test_checkpoint_integrity_resume_and_fingerprint_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.json"
    save_checkpoint(path, "a" * 64, {"chunk-0": "f" * 64}, {"chunk-0": "complete"})
    state = load_checkpoint(path, expected_fingerprint="a" * 64)
    assert state["completed"] == {"chunk-0": "f" * 64}
    with pytest.raises(EmbeddingPipelineError) as error:
        load_checkpoint(path, expected_fingerprint="b" * 64)
    assert error.value.status == "resume_fingerprint_mismatch"
    data = json.loads(path.read_text())
    data["completed"]["chunk-0"] = "0" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(EmbeddingPipelineError) as error:
        load_checkpoint(path, expected_fingerprint="a" * 64)
    assert error.value.status == "checkpoint_integrity_error"


def test_checkpoint_cannot_regress_completed_rows(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.json"
    save_checkpoint(path, "a" * 64, {"one": "1" * 64}, {"one": "complete"})
    with pytest.raises(EmbeddingPipelineError) as error:
        save_checkpoint(path, "a" * 64, {}, {})
    assert error.value.status == "checkpoint_regression"


def test_deterministic_manifest_order_and_excluded_commits(tmp_path: Path) -> None:
    paths = _manifests(tmp_path)
    result = validate_manifests(paths["commit"], paths["file"], paths["plan"], paths["chunk"], require_approved_scope=False)
    assert len(result.successful_plans) == 1
    assert len(result.excluded_plans) == 1
    assert len(result.chunks) == 1
    assert result.chunks[0]["commit_id"] == result.successful_plans[0]["commit_id"]
    incomplete = chunk_artifact_record(result.chunks[0], vector=None, vector_row=None)
    assert incomplete["status"] == "incomplete"
    # A chunk row for the excluded commit is never accepted.
    chunk_rows = list(csv.DictReader(paths["chunk"].open(encoding="utf-8")))
    excluded = result.excluded_plans[0]
    chunk_rows.append({**chunk_rows[0], "project": excluded["project"], "commit_id": excluded["commit_id"]})
    with paths["chunk"].open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CHUNK_FIELDS)
        writer.writeheader()
        writer.writerows(chunk_rows)
    with pytest.raises(EmbeddingPipelineError) as error:
        validate_manifests(paths["commit"], paths["file"], paths["plan"], paths["chunk"], require_approved_scope=False)
    assert error.value.status == "excluded_commit_included"


def test_chunk_plan_and_input_ids_are_reconstructed_exactly() -> None:
    tokenizer = TinyTokenizer()
    change = _change()
    plan = plan_file(tokenizer, change)
    rows = []
    for index, planned in enumerate(plan.chunks):
        row = {key: str(value) for key, value in planned.items()}
        row.update({"schema_version": "step10-stage2-chunk-v1", "commit_chunk_index": str(index)})
        rows.append(row)
    prepared = verify_file_chunk_plan(tokenizer, change, rows)
    assert len(prepared) == 1
    assert hashlib.sha256(b"".join(int(x).to_bytes(8, "big") for x in prepared[0].input_ids)).hexdigest() == rows[0]["input_ids_sha256"]


def test_vector_artifact_is_float32_deterministic_and_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "vectors.npy"
    expected = normalize_vector([3, 4], dimension=2)
    digest = write_vector_artifact(path, [expected], dimension=2)
    saved = np.load(path, allow_pickle=False)
    assert saved.dtype == np.float32
    assert np.allclose(saved[0], expected, rtol=0, atol=0)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert vector_sha256(expected, dimension=2)
    with pytest.raises(EmbeddingPipelineError) as error:
        write_vector_artifact(path, [expected], dimension=2)
    assert error.value.status == "artifact_exists"


def test_manifest_fingerprint_changes_when_an_input_changes(tmp_path: Path) -> None:
    manifest = tmp_path / "input.csv"
    manifest.write_text("first\n")
    a = run_fingerprint({"input": manifest}, tokenizer_digest="a" * 64, runtime_versions={"python": "3.11"})
    manifest.write_text("second\n")
    b = run_fingerprint({"input": manifest}, tokenizer_digest="a" * 64, runtime_versions={"python": "3.11"})
    assert a != b


def test_repository_mapping_and_origin_failures_are_explicit(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    url = "https://github.com/apache/synthetic.git"
    with pytest.raises(EmbeddingPipelineError) as missing:
        validate_repository_root(root, [url])
    assert missing.value.status == "repository_path_missing"

    repo_path = root / "synthetic.git"
    repo = Repo.init(repo_path, bare=True)
    repo.create_remote("origin", "https://github.com/apache/other.git")
    repo.close()
    with pytest.raises(Stage2Failure) as mismatch:
        open_verified_repository(root, url)
    assert mismatch.value.status == "repository_url_mismatch"


def _stage2_digest_reference(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def test_tokenizer_digest_includes_nested_files_and_matches_stage2_contract(tmp_path: Path) -> None:
    root = tmp_path / "tokenizer"
    (root / "nested" / "deeper").mkdir(parents=True)
    (root / "z.txt").write_bytes(b"z")
    (root / "nested" / "deeper" / "asset.bin").write_bytes(b"nested asset")
    (root / "nested" / "a.txt").write_bytes(b"a")

    assert tokenizer_asset_sha256(root) == _stage2_digest_reference(root)
    assert tokenizer_asset_sha256(root) != tokenizer_asset_sha256(root / "nested")


def test_tokenizer_digest_uses_deterministic_order_and_relative_posix_paths(tmp_path: Path) -> None:
    root = tmp_path / "tokenizer"
    root.mkdir()
    # Create in reverse lexical order; enumeration must still follow sorted paths.
    (root / "z" / "same.txt").parent.mkdir()
    (root / "z" / "same.txt").write_bytes(b"shared")
    (root / "a").mkdir()
    (root / "a" / "same.txt").write_bytes(b"shared")
    (root / "root.txt").write_bytes(b"root")

    expected = hashlib.sha256()
    for relative_path, content in (("a/same.txt", b"shared"), ("root.txt", b"root"), ("z/same.txt", b"shared")):
        encoded_path = relative_path.encode("utf-8")
        expected.update(len(encoded_path).to_bytes(4, "big"))
        expected.update(encoded_path)
        expected.update(hashlib.sha256(content).digest())
    assert tokenizer_asset_sha256(root) == expected.hexdigest()


def test_tokenizer_digest_changes_when_a_file_changes_or_is_missing(tmp_path: Path) -> None:
    root = tmp_path / "tokenizer"
    (root / "nested").mkdir(parents=True)
    first = root / "config.json"
    second = root / "nested" / "vocab.json"
    first.write_bytes(b"config")
    second.write_bytes(b"vocab")
    original = tokenizer_asset_sha256(root)

    second.write_bytes(b"changed vocab")
    assert tokenizer_asset_sha256(root) != original
    second.write_bytes(b"vocab")
    second.unlink()
    assert tokenizer_asset_sha256(root) != original


def test_current_pinned_tokenizer_matches_stage2_recorded_digest() -> None:
    tokenizer_dir = os.environ.get("CODEGUARD_TOKENIZER_DIR")
    root = (
        Path(tokenizer_dir)
        if tokenizer_dir
        else Path.home() / "AppData" / "Local" / "CodeGuard" / "codebert-tokenizer" / MODEL_REVISION
    )
    if not root.is_dir():
        pytest.skip("Pinned tokenizer directory is unavailable in this environment")
    assert tokenizer_asset_sha256(root) == "822338c125a1fb0a7bc8e1b73c8a7af1ad8ae905e65598380940446cf67d6305"


class FakeTorch:
    long = np.int64
    __version__ = "synthetic-torch"

    @staticmethod
    def tensor(value, *, dtype, device):
        assert device == "cpu"
        return np.asarray(value, dtype=dtype)

    @staticmethod
    def ones_like(value, *, device):
        assert device == "cpu"
        return np.ones_like(value)

    @staticmethod
    def inference_mode():
        return nullcontext()


class FakeModel:
    def __init__(self, *, interrupt_once: bool = False):
        self.interrupt_once = interrupt_once
        self.calls = 0

    def __call__(self, *, input_ids, attention_mask):
        self.calls += 1
        assert attention_mask.shape == input_ids.shape
        if self.interrupt_once:
            self.interrupt_once = False
            raise KeyboardInterrupt()
        result = np.zeros((1, input_ids.shape[1], 768), dtype=np.float32)
        result[:, 0, 0] = 3.0
        result[:, 0, 1] = 4.0
        return SimpleNamespace(last_hidden_state=result)


def _prepared_and_plans():
    success = {
        "project": "apache/synthetic", "commit_id": "a" * 40, "commit_chunk_index": "0",
        "file_chunk_index": "0", "old_path": "A.java", "new_path": "A.java",
        "file_status": "modified_java", "serialized_sha256": "1" * 64,
        "input_ids_sha256": "2" * 64, "chunk_sha256": "3" * 64,
    }
    excluded = {"project": "apache/excluded", "commit_id": "c" * 40,
                "plan_status": "chunk_limit_exceeded", "file_count": "1", "chunk_count": "0"}
    successful_plan = {"project": success["project"], "commit_id": success["commit_id"],
                       "plan_status": "success", "file_count": "1", "chunk_count": "1"}
    return [PreparedChunk(success, (11, 12, 13))], [successful_plan, excluded]


def test_memory_guard_rejects_below_three_gib_without_loading() -> None:
    with pytest.raises(EmbeddingPipelineError) as error:
        require_available_memory(MIN_AVAILABLE_RAM_BYTES, available_bytes=MIN_AVAILABLE_RAM_BYTES - 1)
    assert error.value.status == "insufficient_ram"


def test_fake_model_inference_uses_cpu_inference_adapter() -> None:
    vector = infer_chunk_vector(FakeModel(), [11, 12], torch_module=FakeTorch())
    assert vector.dtype == np.float32
    assert vector.shape == (768,)
    assert vector[:2] == pytest.approx([0.6, 0.8])


def test_synthetic_pipeline_finalizes_all_indexes_and_exclusion(tmp_path: Path) -> None:
    prepared, plans = _prepared_and_plans()
    result = execute_prepared_chunks(
        prepared, plans, model=FakeModel(), torch_module=FakeTorch(), output_root=tmp_path,
        run_fingerprint_value="a" * 64, manifest_sha256={"synthetic": "b" * 64},
        tokenizer_digest="c" * 64, checkpoint_interval=1,
    )
    assert result["status"] == "complete"
    run = Path(result["output_dir"])
    assert np.load(run / "chunk_vectors.npy", allow_pickle=False).shape == (1, 768)
    chunk_rows = list(csv.DictReader((run / "chunk_index.csv").open(encoding="utf-8")))
    file_rows = list(csv.DictReader((run / "file_index.csv").open(encoding="utf-8")))
    commit_rows = list(csv.DictReader((run / "commit_index.csv").open(encoding="utf-8")))
    assert [row["status"] for row in chunk_rows] == ["complete"]
    assert [row["status"] for row in file_rows] == ["complete"]
    assert sorted(row["status"] for row in commit_rows) == ["complete", "excluded"]


def test_interrupted_run_resumes_only_after_durable_checkpoint(tmp_path: Path) -> None:
    prepared, plans = _prepared_and_plans()
    kwargs = dict(output_root=tmp_path, run_fingerprint_value="d" * 64,
                  manifest_sha256={"synthetic": "e" * 64}, tokenizer_digest="f" * 64,
                  checkpoint_interval=1)
    with pytest.raises(EmbeddingPipelineError) as error:
        execute_prepared_chunks(prepared, plans, model=FakeModel(interrupt_once=True),
                                torch_module=FakeTorch(), **kwargs)
    assert error.value.status == "interrupted"
    checkpoint = tmp_path / ".work" / ("d" * 64) / "checkpoint.json"
    assert checkpoint.is_file()
    result = execute_prepared_chunks(prepared, plans, model=FakeModel(), torch_module=FakeTorch(),
                                     resume=True, **kwargs)
    assert result["status"] == "complete"


def test_final_vector_index_rejects_duplicate_or_orphan_rows() -> None:
    vectors = np.zeros((1, 768), dtype=np.float32)
    vector = normalize_vector(np.eye(1, 768, dtype=np.float32)[0])
    vectors[0] = vector
    row = {"project": "apache/synthetic", "commit_id": "a" * 40, "status": "complete",
           "vector_row": "0", "vector_sha256": vector_sha256(vector)}
    with pytest.raises(EmbeddingPipelineError) as error:
        verify_vector_index([row, row], vectors, key_fields=("project", "commit_id"))
    assert error.value.status == "artifact_mapping_invalid"
    with pytest.raises(EmbeddingPipelineError) as error:
        verify_vector_index([], vectors, key_fields=("project", "commit_id"))
    assert error.value.status == "artifact_mapping_invalid"
