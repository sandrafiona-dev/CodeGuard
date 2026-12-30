from __future__ import annotations

from pathlib import Path

import pytest
from git import Repo

from app.core.java_change_extraction import extract_java_commit
from app.core.repository_access import RepositoryInspection


def _write(path: Path, content: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))


def _repo(path: Path) -> Repo:
    repo = Repo.init(path)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Stage One Test")
        config.set_value("user", "email", "stage-one@example.invalid")
    return repo


def _commit(repo: Repo, message: str):
    repo.git.add(A=True)
    return repo.index.commit(message)


def _extract(repo: Repo, commit) :
    return extract_java_commit(
        repo,
        project="apache/test",
        commit_id=commit.hexsha,
        repository_url="https://github.com/apache/test.git",
    )


def test_added_modified_and_deleted_java_files_have_paths_hashes_and_counts(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    _write(Path(repo.working_tree_dir) / "src/Modify.java", "class Modify {}\n")
    _write(Path(repo.working_tree_dir) / "src/Delete.java", "class Delete {}\n")
    first = _commit(repo, "first")
    (Path(repo.working_tree_dir) / "src/Delete.java").unlink()
    _write(Path(repo.working_tree_dir) / "src/Modify.java", "class Modify { int x; }\n")
    _write(Path(repo.working_tree_dir) / "src/Add.java", "class Add {}\n")
    second = _commit(repo, "change java files")

    result = _extract(repo, second)
    by_status = {item.file_status: item for item in result.files}

    assert result.parent_sha == first.hexsha
    assert result.extraction_status == "success"
    assert set(by_status) == {"added_java", "modified_java", "deleted_java"}
    assert by_status["added_java"].old_path == ""
    assert by_status["added_java"].new_path == "src/Add.java"
    assert by_status["modified_java"].old_path == "src/Modify.java"
    assert by_status["modified_java"].new_path == "src/Modify.java"
    assert by_status["deleted_java"].old_path == "src/Delete.java"
    assert by_status["deleted_java"].new_path == ""
    assert all(item.diff_sha256 and item.diff_bytes > 0 for item in result.files)
    assert all(item.old_source_sha256 or item.new_source_sha256 for item in result.files)
    assert result.additions > 0 and result.deletions > 0


@pytest.mark.parametrize(
    ("old_name", "new_name", "expected_status"),
    [
        ("Old.java", "New.java", "renamed_java"),
        ("Old.txt", "New.java", "renamed_into_java"),
        ("Old.java", "New.txt", "renamed_out_of_java"),
    ],
)
def test_java_rename_directions_are_explicit(
    tmp_path: Path,
    old_name: str,
    new_name: str,
    expected_status: str,
) -> None:
    repo = _repo(tmp_path / "repo")
    old_path = Path(repo.working_tree_dir) / old_name
    new_path = Path(repo.working_tree_dir) / new_name
    _write(old_path, "class Moved { int value; }\n")
    _commit(repo, "before rename")
    new_path.parent.mkdir(parents=True, exist_ok=True)
    old_path.rename(new_path)
    renamed = _commit(repo, "rename file")

    result = _extract(repo, renamed)

    assert len(result.files) == 1
    assert result.files[0].file_status == expected_status
    assert result.files[0].old_path == (old_name if old_name.endswith(".java") else "")
    assert result.files[0].new_path == (new_name if new_name.endswith(".java") else "")
    assert result.files[0].extraction_status == "empty_java_diff"


def test_root_commit_uses_empty_tree_and_records_no_parent(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    _write(Path(repo.working_tree_dir) / "Root.java", "class Root {}\n")
    root_commit = _commit(repo, "root")

    result = _extract(repo, root_commit)

    assert result.parent_sha == ""
    assert result.extraction_status == "success"
    assert result.files[0].file_status == "added_java"
    assert result.files[0].additions == 1


def test_merge_commit_is_compared_to_first_parent(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    worktree = Path(repo.working_tree_dir)
    _write(worktree / "Base.java", "class Base {}\n")
    base = _commit(repo, "base")
    main_branch = repo.active_branch.name
    repo.git.branch("side")
    _write(worktree / "FirstParent.java", "class FirstParent {}\n")
    first_parent = _commit(repo, "first parent change")
    repo.git.checkout("side")
    _write(worktree / "Side.java", "class Side {}\n")
    _commit(repo, "side change")
    repo.git.checkout(main_branch)
    repo.git.merge("side", no_edit=True)
    merge = repo.head.commit

    result = _extract(repo, merge)

    assert len(merge.parents) == 2
    assert result.parent_sha == first_parent.hexsha
    assert result.parent_sha != base.hexsha
    assert [item.new_path for item in result.files] == ["Side.java"]


@pytest.mark.parametrize(
    ("contents", "expected_status"),
    [(b"\x00\x01binary", "binary_java_file"), (b"class Bad { \xff }", "unreadable_java_content")],
)
def test_binary_and_unreadable_java_sources_are_reported(
    tmp_path: Path,
    contents: bytes,
    expected_status: str,
) -> None:
    repo = _repo(tmp_path / "repo")
    _write(Path(repo.working_tree_dir) / "Bad.java", contents)
    commit = _commit(repo, "bad java source")

    result = _extract(repo, commit)

    assert result.extraction_status == expected_status
    assert result.files[0].extraction_status == expected_status
    assert result.files[0].failure_reason
    assert result.files[0].diff_sha256


def test_no_java_changes_has_commit_record_and_no_file_records(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    _write(Path(repo.working_tree_dir) / "README.md", "one\n")
    _commit(repo, "first")
    _write(Path(repo.working_tree_dir) / "README.md", "two\n")
    commit = _commit(repo, "docs only")

    result = _extract(repo, commit)

    assert result.extraction_status == "no_java_changes"
    assert result.files == ()
    assert result.changed_files_count == 1


def test_missing_commit_is_explicit(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    _write(Path(repo.working_tree_dir) / "A.java", "class A {}\n")
    _commit(repo, "present")

    result = extract_java_commit(
        repo,
        project="apache/test",
        commit_id="f" * 40,
        repository_url="https://github.com/apache/test.git",
    )

    assert result.extraction_status == "commit_missing"
    assert result.files == ()


def test_hash_mismatch_is_explicit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    _write(Path(repo.working_tree_dir) / "A.java", "class A {}\n")
    commit = _commit(repo, "present")
    wrong = "a" * 40 if commit.hexsha[0] != "a" else "b" * 40
    monkeypatch.setattr(
        "app.core.java_change_extraction.inspect_commit",
        lambda repository, sha: RepositoryInspection("repo", None, wrong, None),
    )

    result = extract_java_commit(
        repo,
        project="apache/test",
        commit_id=commit.hexsha,
        repository_url="https://github.com/apache/test.git",
    )

    assert result.extraction_status == "hash_mismatch"
    assert result.resolved_commit_sha == wrong


def test_missing_parent_is_explicit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    _write(Path(repo.working_tree_dir) / "A.java", "class A {}\n")
    commit = _commit(repo, "present")
    missing_parent = "e" * 40
    monkeypatch.setattr(
        "app.core.java_change_extraction.inspect_commit",
        lambda repository, sha: RepositoryInspection("repo", None, commit.hexsha, missing_parent),
    )

    result = extract_java_commit(
        repo,
        project="apache/test",
        commit_id=commit.hexsha,
        repository_url="https://github.com/apache/test.git",
    )

    assert result.extraction_status == "parent_missing"
    assert result.parent_sha == missing_parent
