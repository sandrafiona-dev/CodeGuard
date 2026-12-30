from pathlib import Path

import pytest
from git import Repo

from app.core.change_metrics import extract_commit_changes, extract_repository_changes
from app.schemas.project import ChangedFileStatus


def make_commit(repository: Repo, files: dict[str, bytes | str], message: str):
    for filename, content in files.items():
        path = Path(repository.working_tree_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
        repository.index.add([filename])
    return repository.index.commit(message)


@pytest.fixture
def repository_root(tmp_path: Path) -> Path:
    root = tmp_path / "repositories"
    root.mkdir()
    return root


def test_extracts_root_commit_with_multiple_java_and_non_java_files(
    repository_root: Path,
) -> None:
    repo = Repo.init(repository_root / "project")
    commit = make_commit(
        repo,
        {"src/Main.java": "class Main {}\n", "docs/Read Me.md": "intro\n"},
        "root",
    )

    result = extract_repository_changes("project", commit.hexsha, repository_root)
    files = {item.new_path: item for item in result.changed_files}

    assert result.commit.first_parent_sha is None
    assert result.metrics.changed_files_count == 2
    assert result.metrics.java_files_count == 1
    assert result.metrics.additions == 2
    assert result.metrics.deletions == 0
    assert result.metrics.java_additions == 1
    assert result.metrics.java_deletions == 0
    assert files["src/Main.java"].status == ChangedFileStatus.ADDED
    assert files["docs/Read Me.md"].additions == 1


def test_extracts_modified_deleted_and_added_files(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    make_commit(
        repo,
        {"src/Keep.java": "class Keep {}\n", "old.txt": "old\n", "gone.txt": "gone\n"},
        "initial",
    )
    (Path(repo.working_tree_dir) / "gone.txt").unlink()
    repo.index.remove(["gone.txt"])
    commit = make_commit(
        repo,
        {"src/Keep.java": "class Keep { int x; }\n", "old.txt": "new\n", "new.txt": "added\n"},
        "change files",
    )

    result = extract_commit_changes(repo, commit.hexsha)
    by_status = {item.status for item in result.changed_files}

    assert by_status == {
        ChangedFileStatus.MODIFIED,
        ChangedFileStatus.DELETED,
        ChangedFileStatus.ADDED,
    }
    assert result.metrics.changed_files_count == 4
    assert result.metrics.java_files_count == 1
    assert result.metrics.java_additions == 1
    assert result.metrics.java_deletions == 1


def test_detects_rename_as_one_changed_file(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    make_commit(repo, {"old name.java": "class Same {}\n"}, "initial")
    old = Path(repo.working_tree_dir) / "old name.java"
    new = Path(repo.working_tree_dir) / "資料 New.java"
    old.rename(new)
    repo.index.remove(["old name.java"])
    repo.index.add(["資料 New.java"])
    commit = repo.index.commit("rename")

    result = extract_commit_changes(repo, commit.hexsha)

    assert len(result.changed_files) == 1
    changed_file = result.changed_files[0]
    assert changed_file.status == ChangedFileStatus.RENAMED
    assert changed_file.old_path == "old name.java"
    assert changed_file.new_path == "資料 New.java"
    assert result.metrics.changed_files_count == 1
    assert result.metrics.java_files_count == 1


def test_binary_file_line_counts_are_null(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    commit = make_commit(repo, {"images/photo.png": b"\x89PNG\r\n\x1a\n\x00\xff"}, "binary")

    result = extract_commit_changes(repo, commit.hexsha)

    assert result.changed_files[0].additions is None
    assert result.changed_files[0].deletions is None
    assert result.metrics.additions is None
    assert result.metrics.deletions is None
    assert result.metrics.java_additions == 0
    assert result.metrics.java_deletions == 0


def test_merge_commit_compares_with_first_parent(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    root = make_commit(repo, {"base.txt": "base\n"}, "root")
    main_branch = repo.active_branch.name
    repo.git.checkout("-b", "feature")
    feature = make_commit(repo, {"feature.java": "class Feature {}\n"}, "feature")
    repo.git.checkout(main_branch)
    main = make_commit(repo, {"main.txt": "main\n"}, "main")
    repo.git.merge("--no-ff", "feature", m="merge")
    merge_commit = repo.head.commit

    result = extract_commit_changes(repo, merge_commit.hexsha)

    assert merge_commit.parents[0].hexsha == main.hexsha
    assert merge_commit.parents[1].hexsha == feature.hexsha
    assert result.commit.first_parent_sha == main.hexsha
    assert {item.new_path for item in result.changed_files} == {"feature.java"}
    assert result.metrics.java_files_count == 1
    assert result.commit.first_parent_sha != root.hexsha


def test_no_change_commit_has_zero_metrics(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    make_commit(repo, {"same.txt": "same\n"}, "initial")
    repo.index.commit("empty change")
    commit = repo.head.commit

    result = extract_commit_changes(repo, commit.hexsha)

    assert result.changed_files == ()
    assert result.metrics.changed_files_count == 0
    assert result.metrics.java_files_count == 0
    assert result.metrics.additions == 0
    assert result.metrics.deletions == 0
    assert result.metrics.java_additions == 0
    assert result.metrics.java_deletions == 0


def test_paths_with_spaces_and_unicode_are_posix_relative(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    commit = make_commit(repo, {"資料 Folder/名 file.java": "class Name {}\n"}, "unicode")

    result = extract_commit_changes(repo, commit.hexsha)

    assert result.changed_files[0].new_path == "資料 Folder/名 file.java"
    assert not Path(result.changed_files[0].new_path).is_absolute()
    assert "\\" not in result.changed_files[0].new_path
