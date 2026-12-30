from pathlib import Path

from app.core.config import settings


class RepositoryPathError(ValueError):
    """Base error for repository path configuration and validation."""


class RepositoryRootNotConfiguredError(RepositoryPathError):
    def __init__(self) -> None:
        super().__init__("Repository access is not configured")


class InvalidRepositoryRootError(RepositoryPathError):
    def __init__(self) -> None:
        super().__init__("Configured repository root is unavailable")


class RepositoryPathNotFoundError(RepositoryPathError):
    def __init__(self) -> None:
        super().__init__("Repository path does not exist")


class RepositoryPathOutsideRootError(RepositoryPathError):
    def __init__(self) -> None:
        super().__init__("Repository path is outside the allowed root")


def resolve_repository_path(
    repository_path: str | Path,
    repository_root: str | Path | None = None,
) -> Path:
    """Resolve a repository directory and ensure it stays in the allowlist.

    Relative request paths are interpreted relative to the configured root.
    Both paths are resolved before the containment check, which also blocks
    symlinks that point outside the allowed directory.
    """
    if not str(repository_path).strip():
        raise RepositoryPathNotFoundError

    configured_root = (
        repository_root
        if repository_root is not None
        else settings.CODEGUARD_REPOSITORY_ROOT
    )
    if configured_root is None or not str(configured_root).strip():
        raise RepositoryRootNotConfiguredError

    try:
        root = Path(configured_root).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise InvalidRepositoryRootError from exc

    if not root.is_dir():
        raise InvalidRepositoryRootError

    raw_path = Path(repository_path).expanduser()
    if ".." in raw_path.parts:
        raise RepositoryPathOutsideRootError

    candidate = raw_path if raw_path.is_absolute() else root / raw_path
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise RepositoryPathNotFoundError from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise RepositoryPathNotFoundError from exc

    if not resolved.is_dir():
        raise RepositoryPathNotFoundError

    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise RepositoryPathOutsideRootError from exc

    return resolved
