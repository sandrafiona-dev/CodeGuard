from dataclasses import dataclass
from pathlib import PurePosixPath

from git import Repo
from git.diff import NULL_TREE
from git.exc import GitCommandError
from git.objects.commit import Commit

from app.core.repository_access import (
    RepositoryAccessError,
    RepositoryInspection,
    inspect_commit,
    open_repository,
)
from app.schemas.project import (
    ChangeMetricsResponse,
    ChangedFileResponse,
    ChangedFileStatus,
)


class ChangeMetricsError(ValueError):
    """Safe error raised when Git change information cannot be extracted."""


@dataclass(frozen=True)
class ChangeMetricsExtraction:
    commit: RepositoryInspection
    changed_files: tuple[ChangedFileResponse, ...]
    metrics: ChangeMetricsResponse


def _line_counts(patch: bytes | None) -> tuple[int | None, int | None]:
    if patch is None:
        return None, None
    if b"GIT binary patch" in patch or b"Binary files " in patch:
        return None, None

    additions = 0
    deletions = 0
    for line in patch.splitlines():
        if line.startswith(b"+++") or line.startswith(b"---"):
            continue
        if line.startswith(b"+"):
            additions += 1
        elif line.startswith(b"-"):
            deletions += 1
    return additions, deletions


def _status(item) -> ChangedFileStatus:
    if item.renamed_file:
        return ChangedFileStatus.RENAMED
    if item.new_file:
        return ChangedFileStatus.ADDED
    if item.deleted_file:
        return ChangedFileStatus.DELETED
    return ChangedFileStatus.MODIFIED


def _posix_path(path: str | None) -> str | None:
    if path is None:
        return None
    return PurePosixPath(path.replace("\\", "/")).as_posix()


def _diff_for_commit(repository: Repo, commit: Commit):
    if commit.parents:
        return commit.parents[0].diff(commit, create_patch=True)
    return commit.diff(NULL_TREE, create_patch=True)


def _safe_sum(values: list[int | None]) -> int | None:
    if any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


def extract_commit_changes(
    repository: Repo,
    commit_hash: str | None = None,
) -> ChangeMetricsExtraction:
    """Extract file-level and aggregate Git metrics for a selected commit."""
    try:
        inspection = inspect_commit(repository, commit_hash)
        commit = repository.commit(inspection.commit_sha)
        diff = _diff_for_commit(repository, commit)
    except RepositoryAccessError:
        raise
    except (GitCommandError, ValueError, OSError):
        raise ChangeMetricsError("Git changes could not be inspected") from None

    changed_files: list[ChangedFileResponse] = []
    java_counts: list[tuple[int | None, int | None]] = []
    for item in diff:
        status = _status(item)
        old_path = _posix_path(item.a_path)
        new_path = _posix_path(item.b_path)
        if status == ChangedFileStatus.ADDED:
            old_path = None
            new_path = new_path or _posix_path(item.a_path)
        elif status == ChangedFileStatus.DELETED:
            new_path = None
            old_path = old_path or _posix_path(item.b_path)
        additions, deletions = _line_counts(item.diff)
        changed_files.append(
            ChangedFileResponse(
                status=status,
                old_path=old_path,
                new_path=new_path,
                additions=additions,
                deletions=deletions,
            )
        )
        if any(
            path is not None and path.lower().endswith(".java")
            for path in (old_path, new_path)
        ):
            java_counts.append((additions, deletions))

    metrics = ChangeMetricsResponse(
        changed_files_count=len(changed_files),
        java_files_count=len(java_counts),
        additions=_safe_sum([item.additions for item in changed_files]),
        deletions=_safe_sum([item.deletions for item in changed_files]),
        java_additions=_safe_sum([counts[0] for counts in java_counts]),
        java_deletions=_safe_sum([counts[1] for counts in java_counts]),
    )
    return ChangeMetricsExtraction(inspection, tuple(changed_files), metrics)


def extract_repository_changes(
    repository_path: str,
    commit_hash: str | None = None,
    repository_root: str | None = None,
) -> ChangeMetricsExtraction:
    """Open an allowlisted repository and extract changes for one commit."""
    try:
        repository = open_repository(repository_path, repository_root)
    except RepositoryAccessError:
        raise
    return extract_commit_changes(repository, commit_hash)
