from pathlib import Path

import pytest
from git import Repo

from app.core.exceptions import CodeGuardException
from app.schemas.project import (
    ChangedFileStatus,
    RepositoryAnalysisResponse,
)
from app.services.repository_analysis import analyze_repository


def make_commit(repository: Repo, files: dict[str, str], message: str):
    for filename, content in files.items():
        path = Path(repository.working_tree_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        repository.index.add([filename])
    return repository.index.commit(message)


@pytest.fixture
def repository_root(tmp_path: Path) -> Path:
    root = tmp_path / "repositories"
    root.mkdir()
    return root


def test_successful_analysis_builds_complete_response(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "sample-project")
    commit = make_commit(
        repo,
        {"src/Main.java": "class Main {}\n", "README.md": "sample\n"},
        "initial",
    )

    response = analyze_repository("sample-project", repository_root=repository_root)

    assert isinstance(response, RepositoryAnalysisResponse)
    assert response.repository.repository_name == "sample-project"
    assert response.repository.branch_name == repo.active_branch.name
    assert response.commit.commit_sha == commit.hexsha
    assert response.commit.first_parent_sha is None
    assert response.metrics.changed_files_count == 2
    assert response.metrics.java_files_count == 1
    assert response.metrics.additions == 2
    assert response.metrics.java_additions == 1
    assert {file.status for file in response.changed_files} == {ChangedFileStatus.ADDED}


def test_supplied_hash_analyzes_selected_commit_not_head(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    first = make_commit(repo, {"one.java": "class One {}\n"}, "first")
    second = make_commit(repo, {"two.txt": "second\n"}, "second")

    response = analyze_repository("project", first.hexsha[:12], repository_root)

    assert response.commit.commit_sha == first.hexsha
    assert response.commit.commit_sha != second.hexsha
    assert response.commit.first_parent_sha is None
    assert [file.new_path for file in response.changed_files] == ["one.java"]


def test_default_commit_selection_uses_head_and_parent_metrics(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    first = make_commit(repo, {"file.java": "class File {}\n"}, "first")
    second = make_commit(repo, {"file.java": "class File { int n; }\n"}, "second")

    response = analyze_repository("project", repository_root=repository_root)

    assert response.commit.commit_sha == second.hexsha
    assert response.commit.first_parent_sha == first.hexsha
    assert response.metrics.changed_files_count == 1
    assert response.metrics.java_files_count == 1
    assert response.metrics.java_additions == 1
    assert response.metrics.java_deletions == 1


def test_merge_analysis_uses_first_parent(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    make_commit(repo, {"base.txt": "base\n"}, "root")
    main_branch = repo.active_branch.name
    repo.git.checkout("-b", "feature")
    feature = make_commit(repo, {"feature.java": "class Feature {}\n"}, "feature")
    repo.git.checkout(main_branch)
    first_parent = make_commit(repo, {"main.txt": "main\n"}, "main")
    repo.git.merge("--no-ff", "feature", m="merge")
    merge_commit = repo.head.commit

    response = analyze_repository("project", merge_commit.hexsha, repository_root)

    assert response.commit.commit_sha == merge_commit.hexsha
    assert response.commit.first_parent_sha == first_parent.hexsha
    assert response.commit.first_parent_sha != feature.hexsha
    assert [file.new_path for file in response.changed_files] == ["feature.java"]
    assert response.metrics.java_files_count == 1


def test_detached_head_returns_null_branch_name(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    commit = make_commit(repo, {"file.txt": "content\n"}, "initial")
    repo.git.checkout("--detach", commit.hexsha)

    response = analyze_repository("project", repository_root=repository_root)

    assert response.repository.branch_name is None
    assert response.commit.commit_sha == commit.hexsha


@pytest.mark.parametrize("repository_path", ["missing", "../outside"])
def test_invalid_repository_paths_raise_sanitized_application_error(
    repository_root: Path,
    repository_path: str,
) -> None:
    with pytest.raises(CodeGuardException) as error:
        analyze_repository(repository_path, repository_root=repository_root)

    assert str(repository_root) not in error.value.message


def test_non_git_directory_raises_sanitized_application_error(repository_root: Path) -> None:
    non_git = repository_root / "not-git"
    non_git.mkdir()

    with pytest.raises(CodeGuardException) as error:
        analyze_repository("not-git", repository_root=repository_root)

    assert error.value.message == "Path is not a valid Git repository"
    assert str(repository_root) not in error.value.message


def test_empty_repository_raises_sanitized_application_error(repository_root: Path) -> None:
    Repo.init(repository_root / "empty")

    with pytest.raises(CodeGuardException) as error:
        analyze_repository("empty", repository_root=repository_root)

    assert error.value.message == "Commit hash is invalid, missing, or ambiguous"
    assert str(repository_root) not in error.value.message


@pytest.mark.parametrize("commit_hash", ["HEAD", "not-a-sha"])
def test_invalid_commit_hash_raises_sanitized_application_error(
    repository_root: Path,
    commit_hash: str,
) -> None:
    repo = Repo.init(repository_root / "project")
    make_commit(repo, {"file.txt": "content\n"}, "initial")

    with pytest.raises(CodeGuardException) as error:
        analyze_repository("project", commit_hash, repository_root)

    assert error.value.message == "Commit hash must be a valid hexadecimal SHA"
    assert str(repository_root) not in error.value.message


def test_nonexistent_commit_hash_raises_sanitized_application_error(
    repository_root: Path,
) -> None:
    repo = Repo.init(repository_root / "project")
    make_commit(repo, {"file.txt": "content\n"}, "initial")

    with pytest.raises(CodeGuardException) as error:
        analyze_repository("project", "f" * 40, repository_root)

    assert error.value.message == "Commit hash is invalid, missing, or ambiguous"
    assert str(repository_root) not in error.value.message
