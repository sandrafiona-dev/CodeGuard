import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.repository_paths import (
    InvalidRepositoryRootError,
    RepositoryPathNotFoundError,
    RepositoryPathOutsideRootError,
    RepositoryRootNotConfiguredError,
    resolve_repository_path,
)


def test_resolves_relative_path_under_allowed_root(tmp_path: Path) -> None:
    root = tmp_path / "repositories"
    repo = root / "project"
    repo.mkdir(parents=True)

    assert resolve_repository_path("project", root) == repo.resolve()


def test_accepts_absolute_path_under_allowed_root(tmp_path: Path) -> None:
    root = tmp_path / "repositories"
    repo = root / "project"
    repo.mkdir(parents=True)

    assert resolve_repository_path(repo, root) == repo.resolve()


def test_rejects_parent_traversal(tmp_path: Path) -> None:
    root = tmp_path / "repositories"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()

    with pytest.raises(RepositoryPathOutsideRootError):
        resolve_repository_path("../outside", root)


def test_rejects_absolute_path_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "repositories"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()

    with pytest.raises(RepositoryPathOutsideRootError):
        resolve_repository_path(outside, root)


def test_rejects_symlink_that_resolves_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "repositories"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    link = root / "linked-project"

    try:
        os.symlink(outside, link, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Directory symlinks are unavailable: {exc}")

    with pytest.raises(RepositoryPathOutsideRootError):
        resolve_repository_path(link, root)


def test_rejects_missing_path(tmp_path: Path) -> None:
    root = tmp_path / "repositories"
    root.mkdir()

    with pytest.raises(RepositoryPathNotFoundError):
        resolve_repository_path("missing", root)


def test_rejects_empty_path(tmp_path: Path) -> None:
    root = tmp_path / "repositories"
    root.mkdir()

    with pytest.raises(RepositoryPathNotFoundError):
        resolve_repository_path("", root)


def test_rejects_unavailable_or_non_directory_root(tmp_path: Path) -> None:
    with pytest.raises(InvalidRepositoryRootError):
        resolve_repository_path("project", tmp_path / "missing-root")

    file_root = tmp_path / "file-root"
    file_root.touch()
    with pytest.raises(InvalidRepositoryRootError):
        resolve_repository_path("project", file_root)


def test_requires_configured_root_when_no_override_is_supplied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.core.repository_paths.settings",
        SimpleNamespace(CODEGUARD_REPOSITORY_ROOT=None),
    )

    with pytest.raises(RepositoryRootNotConfiguredError):
        resolve_repository_path("project")
