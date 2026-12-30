import os
from pathlib import Path

import pytest
from git import Repo

from app.core.repository_access import (
    RepositoryAccessError,
    inspect_commit,
    inspect_repository_commit,
    open_repository,
)


def make_commit(repository: Repo, filename: str, content: str, message: str):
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


def test_opens_valid_repository_and_returns_branch_metadata(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "sample-project")
    commit = make_commit(repo, "README.md", "sample", "initial")

    opened = open_repository("sample-project", repository_root)
    metadata = inspect_commit(opened)

    assert metadata.repository_name == "sample-project"
    assert metadata.branch_name == "master" or metadata.branch_name == "main"
    assert metadata.commit_sha == commit.hexsha
    assert metadata.first_parent_sha is None


def test_rejects_repository_outside_allowlist(tmp_path: Path) -> None:
    root = tmp_path / "allowed"
    root.mkdir()
    outside = Repo.init(tmp_path / "outside")
    make_commit(outside, "file.txt", "content", "initial")

    with pytest.raises(RepositoryAccessError, match="outside the allowed root"):
        open_repository(tmp_path / "outside", root)


def test_rejects_external_git_pointer_file(tmp_path: Path) -> None:
    root = tmp_path / "allowed"
    root.mkdir()
    external = Repo.init(tmp_path / "external")
    make_commit(external, "secret.txt", "outside", "external commit")
    linked = root / "linked"
    linked.mkdir()
    (linked / ".git").write_text(f"gitdir: {external.git_dir}\n", encoding="utf-8")

    with pytest.raises(RepositoryAccessError, match="outside the allowed root"):
        open_repository("linked", root)


def test_rejects_external_git_metadata_symlink(tmp_path: Path) -> None:
    root = tmp_path / "allowed"
    root.mkdir()
    external = Repo.init(tmp_path / "external")
    make_commit(external, "secret.txt", "outside", "external commit")
    linked = root / "linked"
    linked.mkdir()
    try:
        os.symlink(external.git_dir, linked / ".git", target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Directory symlinks are unavailable: {exc}")

    with pytest.raises(RepositoryAccessError, match="outside the allowed root"):
        open_repository("linked", root)


def test_rejects_external_object_alternate(tmp_path: Path) -> None:
    root = tmp_path / "allowed"
    root.mkdir()
    external = Repo.init(tmp_path / "external")
    make_commit(external, "secret.txt", "outside", "external commit")
    repo = Repo.init(root / "project")
    alternates = Path(repo.git_dir) / "objects" / "info" / "alternates"
    alternates.parent.mkdir(parents=True, exist_ok=True)
    alternates.write_text(str(Path(external.git_dir) / "objects"), encoding="utf-8")

    with pytest.raises(RepositoryAccessError, match="outside the allowed root"):
        open_repository("project", root)


def test_allows_object_alternate_inside_root(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    alternate_store = repository_root / "alternate-store"
    (alternate_store / "info").mkdir(parents=True)
    alternates = Path(repo.git_dir) / "objects" / "info" / "alternates"
    alternates.parent.mkdir(parents=True, exist_ok=True)
    alternates.write_text(str(alternate_store), encoding="utf-8")

    opened = open_repository("project", repository_root)

    assert Path(opened.git_dir).resolve().is_relative_to(repository_root.resolve())


def test_rejects_nested_external_object_alternate(tmp_path: Path) -> None:
    root = tmp_path / "allowed"
    root.mkdir()
    external = Repo.init(tmp_path / "external")
    make_commit(external, "secret.txt", "outside", "external commit")
    repo = Repo.init(root / "project")
    alternate_store = root / "alternate-store"
    nested_alternates = alternate_store / "info" / "alternates"
    nested_alternates.parent.mkdir(parents=True)
    nested_alternates.write_text(
        str(Path(external.git_dir) / "objects"),
        encoding="utf-8",
    )
    alternates = Path(repo.git_dir) / "objects" / "info" / "alternates"
    alternates.parent.mkdir(parents=True, exist_ok=True)
    alternates.write_text(str(alternate_store), encoding="utf-8")

    with pytest.raises(RepositoryAccessError, match="outside the allowed root"):
        open_repository("project", root)


def test_allows_linked_worktree_when_all_git_directories_are_in_root(
    repository_root: Path,
) -> None:
    main = Repo.init(repository_root / "main")
    make_commit(main, "file.txt", "content", "initial")
    linked_path = repository_root / "linked"
    main.git.worktree("add", "-b", "linked", str(linked_path))

    linked = open_repository("linked", repository_root)

    assert Path(linked.working_tree_dir).resolve() == linked_path.resolve()
    assert Path(linked.git_dir).resolve().is_relative_to(repository_root.resolve())
    assert Path(linked.common_dir).resolve().is_relative_to(repository_root.resolve())


def test_rejects_linked_worktree_with_common_directory_outside_root(
    tmp_path: Path,
) -> None:
    root = tmp_path / "allowed"
    root.mkdir()
    main = Repo.init(tmp_path / "external-main")
    make_commit(main, "file.txt", "content", "initial")
    linked_path = root / "linked"
    main.git.worktree("add", "-b", "linked", str(linked_path))

    with pytest.raises(RepositoryAccessError, match="outside the allowed root"):
        open_repository("linked", root)


def test_allows_bare_repository_inside_root(repository_root: Path) -> None:
    Repo.init(repository_root / "bare.git", bare=True)

    repository = open_repository("bare.git", repository_root)

    assert repository.bare
    assert Path(repository.git_dir).resolve().is_relative_to(repository_root.resolve())


def test_rejects_malformed_git_pointer_file(repository_root: Path) -> None:
    linked = repository_root / "malformed"
    linked.mkdir()
    (linked / ".git").write_text("gitdir is not valid\n", encoding="utf-8")

    with pytest.raises(RepositoryAccessError, match="Git metadata is invalid"):
        open_repository("malformed", repository_root)


def test_rejects_external_git_config_include(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    config_path = Path(repo.git_dir) / "config"
    with config_path.open("a", encoding="utf-8") as config:
        config.write("\n[include]\n\tpath = ../outside.config\n")

    with pytest.raises(RepositoryAccessError, match="External Git configuration"):
        open_repository("project", repository_root)


def test_rejects_external_core_worktree(repository_root: Path, tmp_path: Path) -> None:
    repo = Repo.init(repository_root / "project")
    outside_worktree = tmp_path / "outside-worktree"
    outside_worktree.mkdir()
    writer = repo.config_writer()
    writer.set_value("core", "worktree", outside_worktree.as_posix())
    writer.release()

    with pytest.raises(RepositoryAccessError, match="outside the allowed root"):
        open_repository("project", repository_root)


def test_ignores_git_environment_config_overrides(
    repository_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = Repo.init(repository_root / "project")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.worktree")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", (repository_root.parent / "outside").as_posix())

    opened = open_repository("project", repository_root)

    assert Path(opened.working_tree_dir).resolve() == Path(repo.working_tree_dir).resolve()


def test_rejects_environment_object_alternate(
    repository_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Repo.init(repository_root / "project")
    monkeypatch.setenv("GIT_ALTERNATE_OBJECT_DIRECTORIES", str(tmp_path / "outside-objects"))

    with pytest.raises(RepositoryAccessError, match="environment redirection"):
        open_repository("project", repository_root)


def test_rejects_non_git_directory_without_exposing_path(repository_root: Path) -> None:
    (repository_root / "not-repo").mkdir()

    with pytest.raises(RepositoryAccessError) as error:
        open_repository("not-repo", repository_root)

    assert str(repository_root) not in str(error.value)
    assert str(error.value) == "Path is not a valid Git repository"


def test_empty_repository_has_no_commit_to_inspect(repository_root: Path) -> None:
    Repo.init(repository_root / "empty")
    with pytest.raises(RepositoryAccessError, match="invalid, missing, or ambiguous"):
        inspect_repository_commit("empty", repository_root=repository_root)


def test_resolves_full_and_abbreviated_commit_hashes(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    first = make_commit(repo, "one.txt", "one", "first")
    second = make_commit(repo, "two.txt", "two", "second")

    full = inspect_repository_commit("project", second.hexsha, repository_root)
    abbreviated = inspect_repository_commit("project", first.hexsha[:12], repository_root)

    assert full.commit_sha == second.hexsha
    assert full.first_parent_sha == first.hexsha
    assert abbreviated.commit_sha == first.hexsha
    assert abbreviated.first_parent_sha is None


@pytest.mark.parametrize("commit_hash", ["HEAD", "../main", "xyzxyzx", "a" * 6])
def test_rejects_invalid_commit_references(repository_root: Path, commit_hash: str) -> None:
    repo = Repo.init(repository_root / "project")
    make_commit(repo, "file.txt", "content", "initial")

    with pytest.raises(RepositoryAccessError, match="valid hexadecimal SHA"):
        inspect_repository_commit("project", commit_hash, repository_root)


def test_rejects_nonexistent_commit_sha(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    make_commit(repo, "file.txt", "content", "initial")
    with pytest.raises(RepositoryAccessError, match="invalid, missing, or ambiguous"):
        inspect_repository_commit("project", "f" * 40, repository_root)


def test_rejects_ambiguous_abbreviation_when_available(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    commits = [
        make_commit(repo, f"files/{index}.txt", str(index), f"commit {index}")
        for index in range(80)
    ]
    prefixes: dict[str, set[str]] = {}
    for commit in commits:
        prefixes.setdefault(commit.hexsha[:7], set()).add(commit.hexsha)
    ambiguous = next((prefix for prefix, shas in prefixes.items() if len(shas) > 1), None)
    if ambiguous is None:
        pytest.skip("No seven-character SHA collision found in temporary commits")

    with pytest.raises(RepositoryAccessError, match="invalid, missing, or ambiguous"):
        inspect_repository_commit("project", ambiguous, repository_root)


def test_detached_head_returns_null_branch_name(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    commit = make_commit(repo, "file.txt", "content", "initial")
    repo.git.checkout("--detach", commit.hexsha)

    metadata = inspect_repository_commit("project", repository_root=repository_root)

    assert metadata.branch_name is None


def test_merge_commit_uses_first_parent(repository_root: Path) -> None:
    repo = Repo.init(repository_root / "project")
    root_commit = make_commit(repo, "root.txt", "root", "root")
    repo.git.checkout("-b", "feature")
    make_commit(repo, "feature.txt", "feature", "feature")
    repo.git.checkout("master" if "master" in [head.name for head in repo.heads] else "main")
    make_commit(repo, "main.txt", "main", "main")
    repo.git.merge("--no-ff", "feature", m="merge feature")

    merge_commit = repo.head.commit
    metadata = inspect_commit(repo)

    assert len(merge_commit.parents) == 2
    assert metadata.first_parent_sha == merge_commit.parents[0].hexsha
    assert metadata.first_parent_sha != root_commit.hexsha
