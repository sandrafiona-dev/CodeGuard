import re
import os
from dataclasses import dataclass
from pathlib import Path

from git import Git, Repo
from git.exc import BadName, BadObject, GitCommandError, InvalidGitRepositoryError, NoSuchPathError

from app.core import repository_paths
from app.core.repository_paths import RepositoryPathError, resolve_repository_path


_COMMIT_HASH_PATTERN = re.compile(r"^(?:[0-9a-fA-F]{7,40}|[0-9a-fA-F]{64})$")
_GIT_REDIRECTION_ENV_VARS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_INDEX_FILE",
)


class RepositoryAccessError(ValueError):
    """Safe, API-facing repository access failure with no filesystem details."""


def _resolved_inside_root(path: Path, root: Path) -> Path:
    try:
        resolved = path.expanduser().resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise RepositoryAccessError("Repository metadata is outside the allowed root") from exc
    return resolved


def _git_directory_from_worktree(worktree: Path, root: Path) -> Path:
    git_entry = worktree / ".git"
    try:
        git_entry.lstat()
    except FileNotFoundError:
        # A missing .git entry is valid for a bare repository located at worktree.
        if (worktree / "HEAD").is_file() and (worktree / "objects").is_dir():
            return _resolved_inside_root(worktree, root)
        raise RepositoryAccessError("Path is not a valid Git repository") from None
    except OSError as exc:
        raise RepositoryAccessError("Git metadata is unavailable") from exc

    git_entry_resolved = _resolved_inside_root(git_entry, root)

    if git_entry_resolved.is_dir():
        return git_entry_resolved
    if not git_entry_resolved.is_file():
        raise RepositoryAccessError("Git metadata is invalid")

    try:
        lines = git_entry_resolved.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise RepositoryAccessError("Git metadata is invalid") from exc
    nonempty_lines = [line.strip() for line in lines if line.strip()]
    if len(nonempty_lines) != 1 or not nonempty_lines[0].startswith("gitdir:"):
        raise RepositoryAccessError("Git metadata is invalid")
    target = nonempty_lines[0][len("gitdir:") :].strip()
    if not target:
        raise RepositoryAccessError("Git metadata is invalid")
    git_dir_path = Path(target)
    if not git_dir_path.is_absolute():
        git_dir_path = git_entry_resolved.parent / git_dir_path
    resolved_git_dir = _resolved_inside_root(git_dir_path, root)
    if not resolved_git_dir.is_dir():
        raise RepositoryAccessError("Git metadata is invalid")
    return resolved_git_dir


def _common_git_directory(git_dir: Path, root: Path) -> Path:
    commondir_file = git_dir / "commondir"
    try:
        commondir_file.lstat()
    except FileNotFoundError:
        return git_dir
    except OSError as exc:
        raise RepositoryAccessError("Git metadata is invalid") from exc

    _resolved_inside_root(commondir_file, root)
    try:
        target = commondir_file.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as exc:
        raise RepositoryAccessError("Git metadata is invalid") from exc
    if not target:
        raise RepositoryAccessError("Git metadata is invalid")
    common_path = Path(target)
    if not common_path.is_absolute():
        common_path = git_dir / common_path
    resolved_common = _resolved_inside_root(common_path, root)
    if not resolved_common.is_dir():
        raise RepositoryAccessError("Git metadata is invalid")
    return resolved_common


def _git_config_command() -> Git:
    command = Git()
    command.update_environment(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_COUNT="0",
        GIT_CONFIG_PARAMETERS="",
    )
    return command


def _validate_git_config(config_path: Path, root: Path) -> None:
    try:
        config_path.lstat()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise RepositoryAccessError("Git configuration is unavailable") from exc

    config_path = _resolved_inside_root(config_path, root)
    if not config_path.is_file():
        raise RepositoryAccessError("Git configuration is invalid")
    command = _git_config_command()
    try:
        include_keys = command.config(
            "--no-includes",
            "--file",
            str(config_path),
            "--name-only",
            "--get-regexp",
            r"^include",
        )
    except GitCommandError as exc:
        if exc.status != 1:
            raise RepositoryAccessError("Git configuration is invalid") from None
        include_keys = ""
    if include_keys.strip():
        # Git config includes can direct Git to read files outside the allowlist.
        raise RepositoryAccessError("External Git configuration is not allowed")

    try:
        worktree_value = command.config(
            "--no-includes",
            "--file",
            str(config_path),
            "--path",
            "--get",
            "core.worktree",
        )
    except GitCommandError as exc:
        if exc.status != 1:
            raise RepositoryAccessError("Git configuration is invalid") from None
        return
    configured_worktree = Path(worktree_value.strip())
    if not configured_worktree.is_absolute():
        configured_worktree = config_path.parent / configured_worktree
    _resolved_inside_root(configured_worktree, root)


def _validate_object_store(object_dir: Path, root: Path, visited: set[Path]) -> None:
    resolved_object_dir = _resolved_inside_root(object_dir, root)
    if not resolved_object_dir.is_dir():
        raise RepositoryAccessError("Git object storage is invalid")
    if resolved_object_dir in visited:
        return
    visited.add(resolved_object_dir)

    alternates_file = resolved_object_dir / "info" / "alternates"
    try:
        alternates_file.lstat()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise RepositoryAccessError("Git object alternates are unavailable") from exc

    resolved_alternates_file = _resolved_inside_root(alternates_file, root)
    try:
        alternate_entries = resolved_alternates_file.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise RepositoryAccessError("Git object alternates are invalid") from exc

    for entry in alternate_entries:
        alternate = entry.strip()
        if not alternate or alternate.startswith('"'):
            raise RepositoryAccessError("Git object alternates are invalid")
        alternate_path = Path(alternate)
        if not alternate_path.is_absolute():
            alternate_path = resolved_object_dir / alternate_path
        resolved_alternate = _resolved_inside_root(alternate_path, root)
        if not resolved_alternate.is_dir():
            raise RepositoryAccessError("Git object alternates are invalid")
        _validate_object_store(resolved_alternate, root, visited)


def _validate_git_metadata(worktree: Path, root: Path) -> tuple[Path, Path]:
    git_dir = _git_directory_from_worktree(worktree, root)
    common_dir = _common_git_directory(git_dir, root)

    config_paths = {
        git_dir / "config",
        git_dir / "config.worktree",
        common_dir / "config",
        common_dir / "config.worktree",
    }
    for config_path in config_paths:
        _validate_git_config(config_path, root)

    _validate_object_store(common_dir / "objects", root, set())
    if git_dir != common_dir:
        git_objects = git_dir / "objects"
        try:
            git_objects.lstat()
        except FileNotFoundError:
            pass
        else:
            _validate_object_store(git_objects, root, set())
    return git_dir, common_dir


@dataclass(frozen=True)
class RepositoryInspection:
    repository_name: str
    branch_name: str | None
    commit_sha: str
    first_parent_sha: str | None


def open_repository(
    repository_path: str | Path,
    repository_root: str | Path | None = None,
) -> Repo:
    """Open a Git repository only after resolving it inside the configured root."""
    try:
        path = resolve_repository_path(repository_path, repository_root)
    except RepositoryPathError as exc:
        raise RepositoryAccessError(str(exc)) from None

    configured_root = (
        repository_root
        if repository_root is not None
        else repository_paths.settings.CODEGUARD_REPOSITORY_ROOT
    )
    try:
        root = Path(configured_root).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, TypeError, ValueError):
        raise RepositoryAccessError("Configured repository root is unavailable") from None
    path = _resolved_inside_root(path, root)

    if any(os.environ.get(name) for name in _GIT_REDIRECTION_ENV_VARS):
        raise RepositoryAccessError("Git environment redirection is not allowed")

    expected_git_dir, expected_common_dir = _validate_git_metadata(path, root)

    try:
        repository = Repo(path, search_parent_directories=False)
        actual_git_dir = _resolved_inside_root(Path(repository.git_dir), root)
        actual_common_dir = _resolved_inside_root(Path(repository.common_dir), root)
        if actual_git_dir != expected_git_dir or actual_common_dir != expected_common_dir:
            raise RepositoryAccessError("Git metadata does not match the validated repository")
        if repository.working_tree_dir is None:
            if actual_git_dir != path:
                raise RepositoryAccessError("Bare repository metadata is outside the allowed root")
        elif _resolved_inside_root(Path(repository.working_tree_dir), root) != path:
            raise RepositoryAccessError("Repository working directory is outside the allowed root")
        repository.git.update_environment(
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_COUNT="0",
            GIT_CONFIG_PARAMETERS="",
        )
        repository.git.rev_parse("--git-dir")
        return repository
    except RepositoryAccessError:
        raise
    except (InvalidGitRepositoryError, NoSuchPathError, GitCommandError, OSError, TypeError, ValueError):
        raise RepositoryAccessError("Path is not a valid Git repository") from None


def inspect_commit(repository: Repo, commit_hash: str | None = None) -> RepositoryInspection:
    """Inspect a selected commit, or HEAD, using only a hexadecimal SHA reference."""
    branch_name = None
    try:
        if not repository.head.is_detached:
            branch_name = repository.active_branch.name
    except (TypeError, ValueError, GitCommandError):
        branch_name = None

    try:
        if commit_hash is None:
            commit = repository.head.commit
        else:
            if not _COMMIT_HASH_PATTERN.fullmatch(commit_hash):
                raise RepositoryAccessError("Commit hash must be a valid hexadecimal SHA")
            commit = repository.commit(commit_hash)
    except RepositoryAccessError:
        raise
    except (BadName, BadObject, ValueError, GitCommandError, IndexError):
        raise RepositoryAccessError("Commit hash is invalid, missing, or ambiguous") from None

    parents = commit.parents
    return RepositoryInspection(
        repository_name=repository.working_tree_dir and Path(repository.working_tree_dir).name
        or "repository",
        branch_name=branch_name,
        commit_sha=commit.hexsha,
        first_parent_sha=parents[0].hexsha if parents else None,
    )


def inspect_repository_commit(
    repository_path: str | Path,
    commit_hash: str | None = None,
    repository_root: str | Path | None = None,
) -> RepositoryInspection:
    """Open an allowlisted Git repository and return safe commit metadata."""
    return inspect_commit(open_repository(repository_path, repository_root), commit_hash)
