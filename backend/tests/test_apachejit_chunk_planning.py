from __future__ import annotations

import csv
import hashlib
import sys
import types
from pathlib import Path

from git import Repo
from git.diff import NULL_TREE

from app.services import apachejit_chunk_planning as service


URL = "https://github.com/apache/example.git"


class FakeTokenizer:
    is_fast = True

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping, truncation):
        return {"input_ids": [ord(char) for char in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def num_special_tokens_to_add(self, pair=True):
        return 4

    def build_inputs_with_special_tokens(self, first, second=None):
        return [1, *first, 2, 2, *(second or []), 2]


def _fixture(tmp_path: Path, *, corrupt: str = "") -> tuple[Path, Path, Path]:
    root = tmp_path / "repositories"
    root.mkdir()
    path = root / "example.git"
    repo = Repo.init(path)
    writer = repo.config_writer()
    writer.set_value("user", "name", "test").set_value("user", "email", "test@example.invalid").release()
    repo.create_remote("origin", URL)
    (path / "A.java").write_bytes(b"class A {}\n")
    repo.index.add(["A.java"])
    commit = repo.index.commit("root add")
    parent_sha = ""
    diff_item = commit.diff(NULL_TREE, create_patch=True, find_renames=True)[0]
    patch = diff_item.diff or b""
    old_hash = hashlib.sha256(b"").hexdigest()
    new_bytes = diff_item.b_blob.data_stream.read()
    new_hash = hashlib.sha256(new_bytes).hexdigest()
    file_row = {
        "project": "apache/example", "commit_id": commit.hexsha, "repository_url": URL,
        "resolved_commit_sha": commit.hexsha, "parent_sha": parent_sha, "old_path": "", "new_path": "A.java",
        "file_status": "added_java", "old_blob_id": "", "new_blob_id": diff_item.b_blob.hexsha,
        "old_source_sha256": "", "new_source_sha256": new_hash,
        "diff_sha256": hashlib.sha256(patch).hexdigest(), "old_source_bytes": "0",
        "new_source_bytes": str(diff_item.b_blob.size), "diff_bytes": str(len(patch)),
        "additions": "1", "deletions": "0", "extraction_status": "ok", "failure_reason": "",
    }
    if corrupt:
        file_row[corrupt] = "bad"
    commit_row = {
        "project": "apache/example", "commit_id": commit.hexsha, "repository_url": URL,
        "resolved_commit_sha": commit.hexsha, "parent_sha": "", "extraction_status": "success",
        "java_files_count": "1", "usable_java_files_count": "1", "changed_files_count": "1",
        "additions": "1", "deletions": "0", "diff_bytes": str(len(patch)),
    }
    commit_csv = tmp_path / "commit.csv"
    file_csv = tmp_path / "file.csv"
    for output, row in ((commit_csv, commit_row), (file_csv, file_row)):
        with output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
            writer.writerow(row)
    return root, commit_csv, file_csv


def _run(tmp_path: Path, monkeypatch, *, corrupt: str = "", chunks_limit: int = 128, bytes_limit: int = 10 * 1024 * 1024):
    root, commit_csv, file_csv = _fixture(tmp_path, corrupt=corrupt)
    monkeypatch.setattr(service, "EXPECTED_COMMIT_ROWS", 1)
    plan_path, chunks_path = tmp_path / "plan.csv", tmp_path / "chunks.csv"
    plans, chunks = service.run_chunk_planning(
        commit_manifest=commit_csv,
        file_manifest=file_csv,
        repository_root=root,
        tokenizer=FakeTokenizer(),
        tokenizer_asset_sha256="a" * 64,
        plan_output=plan_path,
        chunks_output=chunks_path,
        max_chunks_per_commit=chunks_limit,
        max_serialized_bytes_per_commit=bytes_limit,
    )
    return plans, chunks, plan_path, chunks_path


def test_successful_commit_outputs_complete_manifests_without_labels(tmp_path: Path, monkeypatch) -> None:
    plans, chunks, plan_path, chunks_path = _run(tmp_path, monkeypatch)
    assert len(plans) == 1 and plans[0]["plan_status"] == "success"
    assert len(chunks) == 1
    assert int(plans[0]["unique_body_tokens_covered"]) == int(plans[0]["body_token_count"])
    expected_forbidden = {"buggy", "fix", "la", "ld", "nf", "nd", "ns", "ent", "ndev", "age", "nuc", "aexp", "arexp", "asexp"}
    for path in (plan_path, chunks_path):
        fields = next(csv.reader(path.open(encoding="utf-8")))
        assert not expected_forbidden.intersection(fields)
        assert "class A" not in path.read_text(encoding="utf-8")


def test_hash_failure_is_commit_fatal_and_emits_no_chunk_rows(tmp_path: Path, monkeypatch) -> None:
    plans, chunks, _, _ = _run(tmp_path, monkeypatch, corrupt="diff_sha256")
    assert plans[0]["plan_status"] == "diff_hash_mismatch"
    assert chunks == []


def test_serialized_byte_limit_is_commit_fatal(tmp_path: Path, monkeypatch) -> None:
    plans, chunks, _, _ = _run(tmp_path, monkeypatch, bytes_limit=1)
    assert plans[0]["plan_status"] == "serialized_input_limit_exceeded"
    assert chunks == []


def test_chunk_limit_is_commit_fatal(tmp_path: Path, monkeypatch) -> None:
    plans, chunks, _, _ = _run(tmp_path, monkeypatch, chunks_limit=0)
    assert plans[0]["plan_status"] == "chunk_limit_exceeded"
    assert chunks == []


def test_tokenizer_unavailable_records_every_commit_and_no_chunks(tmp_path: Path, monkeypatch) -> None:
    root, commit_csv, file_csv = _fixture(tmp_path)
    monkeypatch.setattr(service, "EXPECTED_COMMIT_ROWS", 1)
    plan_path, chunks_path = tmp_path / "plan.csv", tmp_path / "chunks.csv"
    plans, chunks = service.run_chunk_planning(
        commit_manifest=commit_csv, file_manifest=file_csv, repository_root=root, tokenizer=None,
        tokenizer_asset_sha256="", plan_output=plan_path, chunks_output=chunks_path,
    )
    assert plans[0]["plan_status"] == "tokenizer_unavailable"
    assert chunks == []
    assert len(list(csv.DictReader(chunks_path.open(encoding="utf-8")))) == 0


def test_stage1_inputs_with_labels_do_not_copy_them_to_outputs(tmp_path: Path, monkeypatch) -> None:
    root, commit_csv, file_csv = _fixture(tmp_path)
    monkeypatch.setattr(service, "EXPECTED_COMMIT_ROWS", 1)
    for path in (commit_csv, file_csv):
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or []) + ["buggy", "la"]
            rows = list(reader)
        for row in rows:
            row["buggy"] = "1"
            row["la"] = "999"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    plan_path, chunks_path = tmp_path / "plan.csv", tmp_path / "chunks.csv"
    plans, chunks = service.run_chunk_planning(
        commit_manifest=commit_csv, file_manifest=file_csv, repository_root=root,
        tokenizer=FakeTokenizer(), tokenizer_asset_sha256="b" * 64,
        plan_output=plan_path, chunks_output=chunks_path,
    )
    assert plans[0]["plan_status"] == "success"
    assert "buggy" not in plan_path.read_text(encoding="utf-8")
    assert "buggy" not in chunks_path.read_text(encoding="utf-8")
    assert set(csv.DictReader(plan_path.open(encoding="utf-8")).fieldnames or []).isdisjoint({"buggy", "la"})
    assert set(csv.DictReader(chunks_path.open(encoding="utf-8")).fieldnames or []).isdisjoint({"buggy", "la"})


def test_pinned_tokenizer_loader_uses_exact_revision_without_model_loading(tmp_path: Path, monkeypatch) -> None:
    calls = {}
    snapshot = tmp_path / "3b0952feddeffad0063f274080e3c23d75e7eb39"
    snapshot.mkdir()
    (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")

    def snapshot_download(**kwargs):
        calls["snapshot"] = kwargs
        return str(snapshot)

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls["load"] = (path, kwargs)
            return FakeTokenizer()

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=AutoTokenizer))
    tokenizer, digest = service.load_pinned_tokenizer()
    assert tokenizer.is_fast
    assert len(digest) == 64
    assert calls["snapshot"]["repo_id"] == "microsoft/codebert-base"
    assert calls["snapshot"]["revision"] == "3b0952feddeffad0063f274080e3c23d75e7eb39"
    assert "model.safetensors" not in calls["snapshot"]["allow_patterns"]
    assert calls["load"][1]["trust_remote_code"] is False
    assert calls["load"][1]["use_fast"] is True
    assert "torch" not in sys.modules
