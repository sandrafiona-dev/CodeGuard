from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from git import Repo
from git.diff import NULL_TREE

from app.core.java_change_extraction import extract_java_commit
from app.core.java_change_serialization import (
    Stage2Failure,
    open_verified_repository,
    reconstruct_file,
    resolve_repository_path,
    validate_repository_url,
)


URL = "https://github.com/apache/example.git"


def _repo(root: Path) -> tuple[Repo, str, str]:
    path = root / "example.git"
    repo = Repo.init(path)
    repo.config_writer().set_value("user", "name", "Test User").release()
    repo.config_writer().set_value("user", "email", "test@example.invalid").release()
    repo.create_remote("origin", URL)
    (path / "A.java").write_bytes(
        b"class A {\n" + b"\n".join(f" int value{i} = {i};".encode() for i in range(20)) + b"\n}\n"
    )
    repo.index.add(["A.java"])
    first = repo.index.commit("root")
    (path / "A.java").write_bytes(
        b"class A {\n" + b"\n".join(f" int value{i} = {i + (i == 0)};".encode() for i in range(20)) + b"\n}\n"
    )
    repo.index.add(["A.java"])
    second = repo.index.commit("change")
    return repo, first.hexsha, second.hexsha


def _row(repo: Repo, parent_sha: str, commit_sha: str) -> tuple[dict[str, str], dict[str, str]]:
    commit = repo.commit(commit_sha)
    parent = repo.commit(parent_sha)
    diff = parent.diff(commit, create_patch=True, find_renames=True)[0]
    patch = diff.diff or b""
    file_row = {
        "project": "apache/example", "commit_id": commit_sha, "repository_url": URL,
        "resolved_commit_sha": commit_sha, "parent_sha": parent_sha,
        "old_path": "A.java", "new_path": "A.java", "file_status": "modified_java",
        "old_blob_id": diff.a_blob.hexsha, "new_blob_id": diff.b_blob.hexsha,
        "old_source_sha256": hashlib.sha256(diff.a_blob.data_stream.read()).hexdigest(),
        "new_source_sha256": hashlib.sha256(diff.b_blob.data_stream.read()).hexdigest(),
        "diff_sha256": hashlib.sha256(patch).hexdigest(),
        "old_source_bytes": str(diff.a_blob.size), "new_source_bytes": str(diff.b_blob.size),
        "diff_bytes": str(len(patch)),
    }
    commit_row = {
        "project": "apache/example", "commit_id": commit_sha, "repository_url": URL,
        "resolved_commit_sha": commit_sha, "parent_sha": parent_sha,
    }
    return commit_row, file_row


def test_exact_url_and_literal_path_mapping(tmp_path: Path) -> None:
    assert validate_repository_url(URL) == "example"
    repo, _, _ = _repo(tmp_path)
    assert resolve_repository_path(tmp_path, URL) == (tmp_path / "example.git").resolve()
    opened, path = open_verified_repository(tmp_path, URL)
    try:
        assert path.name == "example.git"
        assert opened.git_dir == repo.git_dir
    finally:
        opened.close()


@pytest.mark.parametrize("url", [
    "http://github.com/apache/example.git",
    "https://evil.example/apache/example.git",
    "https://user@github.com/apache/example.git",
    "https://github.com/apache/example.git?x=1",
    "https://github.com/apache/example",
    "https://github.com/apache/nested/example.git",
])
def test_rejects_non_exact_repository_urls(url: str) -> None:
    with pytest.raises(Stage2Failure, match="approved Apache GitHub URL") as exc:
        validate_repository_url(url)
    assert exc.value.status == "repository_url_invalid"


def test_rejects_repository_symlink_escaping_root(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    try:
        (tmp_path / "example.git").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")
    with pytest.raises(Stage2Failure) as exc:
        resolve_repository_path(tmp_path, URL)
    assert exc.value.status == "repository_path_outside_root"


def test_origin_url_mismatch_is_explicit(tmp_path: Path) -> None:
    repo, _, _ = _repo(tmp_path)
    repo.delete_remote("origin")
    repo.create_remote("origin", "https://github.com/apache/other.git")
    with pytest.raises(Stage2Failure) as exc:
        open_verified_repository(tmp_path, URL)
    assert exc.value.status == "repository_url_mismatch"


def test_reconstructs_exact_bytes_and_hashes(tmp_path: Path) -> None:
    repo, parent_sha, commit_sha = _repo(tmp_path)
    commit_row, file_row = _row(repo, parent_sha, commit_sha)
    result = reconstruct_file(repo, commit_row, file_row, {})
    header = b'{"commit_sha":"' + commit_sha.encode() + b'","file_status":"modified_java","new_path":"A.java","old_path":"A.java","parent_sha":"' + parent_sha.encode() + b'","project":"apache/example"}\n'
    expected = header + repo.commit(parent_sha).diff(repo.commit(commit_sha), create_patch=True, find_renames=True)[0].diff
    assert result.serialized_bytes == expected
    assert result.serialized_sha256 == hashlib.sha256(expected).hexdigest()
    assert result.diff_sha256 == file_row["diff_sha256"]


@pytest.mark.parametrize(("field", "status"), [
    ("old_source_sha256", "source_hash_mismatch"),
    ("old_source_bytes", "source_size_mismatch"),
    ("diff_sha256", "diff_hash_mismatch"),
    ("diff_bytes", "diff_size_mismatch"),
    ("old_blob_id", "file_identity_mismatch"),
])
def test_reconstruction_fails_on_stage1_mismatch(tmp_path: Path, field: str, status: str) -> None:
    repo, parent_sha, commit_sha = _repo(tmp_path)
    commit_row, file_row = _row(repo, parent_sha, commit_sha)
    file_row[field] = "0" if field.endswith("bytes") else "bad"
    with pytest.raises(Stage2Failure) as exc:
        reconstruct_file(repo, commit_row, file_row, {})
    assert exc.value.status == status


def test_commit_and_parent_identity_mismatches_fail(tmp_path: Path) -> None:
    repo, parent_sha, commit_sha = _repo(tmp_path)
    commit_row, file_row = _row(repo, parent_sha, commit_sha)
    wrong_commit = dict(commit_row, resolved_commit_sha=parent_sha)
    with pytest.raises(Stage2Failure) as exc:
        reconstruct_file(repo, wrong_commit, file_row, {})
    assert exc.value.status == "commit_identity_mismatch"
    wrong_parent = dict(commit_row, parent_sha="f" * 40)
    with pytest.raises(Stage2Failure) as exc:
        reconstruct_file(repo, wrong_parent, file_row, {})
    assert exc.value.status == "parent_identity_mismatch"


def test_source_and_diff_are_not_rewritten(tmp_path: Path) -> None:
    repo, parent_sha, commit_sha = _repo(tmp_path)
    commit_row, file_row = _row(repo, parent_sha, commit_sha)
    result = reconstruct_file(repo, commit_row, file_row, {})
    assert result.serialized_bytes.endswith(result.diff_text.encode("utf-8"))
    assert result.serialized_bytes.count(b"\r\n") == result.diff_text.encode("utf-8").count(b"\r\n")


def test_root_add_modified_delete_and_java_rename_are_reconstructed(tmp_path: Path) -> None:
    repo, _, modified_sha = _repo(tmp_path)
    root_sha = repo.commit(modified_sha).parents[0].hexsha
    commits = [(root_sha, "added_java"), (modified_sha, "modified_java")]
    (Path(repo.working_tree_dir) / "B.java").write_bytes(b"class B {}\n")
    repo.index.add(["B.java"])
    added = repo.index.commit("add B")
    commits.append((added.hexsha, "added_java"))
    (Path(repo.working_tree_dir) / "B.java").unlink()
    repo.index.remove(["B.java"])
    deleted = repo.index.commit("delete B")
    commits.append((deleted.hexsha, "deleted_java"))
    target = Path(repo.working_tree_dir) / "Renamed.java"
    repo.git.mv("A.java", "Renamed.java")
    target.write_bytes(
        b"class A {\n" + b"\n".join(f" int value{i} = {i + 2 * (i == 0)};".encode() for i in range(20)) + b"\n}\n"
    )
    repo.index.add(["Renamed.java"])
    renamed = repo.index.commit("rename A")
    commits.append((renamed.hexsha, "renamed_java"))

    for sha, expected_status in commits:
        extraction = extract_java_commit(
            repo, project="apache/example", commit_id=sha, repository_url=URL,
        )
        matching = [row for row in extraction.files if row.file_status == expected_status]
        assert matching, f"expected {expected_status} for {sha}, saw {[row.file_status for row in extraction.files]}"
        parent_sha = extraction.parent_sha
        commit_row = extraction.commit_record()
        for file_change in matching:
            reconstructed = reconstruct_file(repo, commit_row, file_change.as_record(), {})
            assert reconstructed.diff_sha256 == file_change.diff_sha256
            assert reconstructed.serialized_bytes.endswith(reconstructed.diff_text.encode("utf-8"))
