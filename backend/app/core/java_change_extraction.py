"""Read-only extraction of Java-side Git changes for one commit."""

from __future__ import annotations

import codecs
import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath

from git import Repo
from git.diff import Diff, NULL_TREE
from git.exc import BadName, BadObject, GitCommandError

from app.core.repository_access import (
    RepositoryAccessError,
    RepositoryInspection,
    inspect_commit,
)


_FULL_SHA = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
_JAVA_SUFFIX = ".java"
_HASH_EMPTY = hashlib.sha256(b"").hexdigest()


@dataclass(frozen=True)
class JavaFileChange:
    project: str
    commit_id: str
    repository_url: str
    resolved_commit_sha: str
    parent_sha: str
    old_path: str
    new_path: str
    file_status: str
    old_blob_id: str
    new_blob_id: str
    old_source_sha256: str
    new_source_sha256: str
    diff_sha256: str
    old_source_bytes: int
    new_source_bytes: int
    diff_bytes: int
    additions: int
    deletions: int
    extraction_status: str
    failure_reason: str

    def as_record(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class JavaCommitExtraction:
    project: str
    commit_id: str
    repository_url: str
    resolved_commit_sha: str
    parent_sha: str
    extraction_status: str
    failure_reason: str
    java_files_count: int
    usable_java_files_count: int
    changed_files_count: int
    additions: int
    deletions: int
    diff_bytes: int
    files: tuple[JavaFileChange, ...]

    def commit_record(self) -> dict[str, object]:
        return {
            "project": self.project,
            "commit_id": self.commit_id,
            "repository_url": self.repository_url,
            "resolved_commit_sha": self.resolved_commit_sha,
            "parent_sha": self.parent_sha,
            "extraction_status": self.extraction_status,
            "failure_reason": self.failure_reason,
            "java_files_count": self.java_files_count,
            "usable_java_files_count": self.usable_java_files_count,
            "changed_files_count": self.changed_files_count,
            "additions": self.additions,
            "deletions": self.deletions,
            "diff_bytes": self.diff_bytes,
        }


class JavaChangeExtractionError(ValueError):
    """An extraction error with a stable manifest status and safe reason."""

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


def _normal_path(path: str | None) -> str:
    if path is None:
        return ""
    return PurePosixPath(path.replace("\\", "/")).as_posix()


def _is_java(path: str) -> bool:
    return path.lower().endswith(_JAVA_SUFFIX)


def _diff_status(item: Diff) -> str:
    if item.renamed_file:
        old_java = _is_java(_normal_path(item.a_path))
        new_java = _is_java(_normal_path(item.b_path))
        if old_java and new_java:
            return "renamed_java"
        if old_java:
            return "renamed_out_of_java"
        return "renamed_into_java"
    if item.new_file:
        return "added_java"
    if item.deleted_file:
        return "deleted_java"
    return "modified_java"


def _blob_metadata(blob) -> tuple[str, str, int, str]:
    """Return blob SHA, SHA-256, size, and content status without persisting bytes."""
    if blob is None:
        return "", _HASH_EMPTY, 0, "ok"
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    has_nul = False
    try:
        stream = blob.data_stream
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            digest.update(chunk)
            has_nul = has_nul or b"\x00" in chunk
            if not has_nul:
                decoder.decode(chunk, final=False)
        if not has_nul:
            decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return blob.hexsha, digest.hexdigest(), blob.size, "unreadable_java_content"
    except (OSError, GitCommandError, BadObject) as exc:
        raise JavaChangeExtractionError("extraction_error", "source blob could not be read") from exc
    if has_nul:
        return blob.hexsha, digest.hexdigest(), blob.size, "binary_java_file"
    return blob.hexsha, digest.hexdigest(), blob.size, "ok"


def _line_counts(patch: bytes | None) -> tuple[int, int]:
    if not patch:
        return 0, 0
    additions = deletions = 0
    for line in patch.splitlines():
        if line.startswith((b"+++", b"---")):
            continue
        if line.startswith(b"+"):
            additions += 1
        elif line.startswith(b"-"):
            deletions += 1
    return additions, deletions


def _one_file(
    item: Diff,
    *,
    project: str,
    commit_id: str,
    repository_url: str,
    resolved_sha: str,
    parent_sha: str,
) -> JavaFileChange:
    old_path = _normal_path(item.a_path)
    new_path = _normal_path(item.b_path)
    file_status = _diff_status(item)
    old_blob_id, old_hash, old_bytes, old_content_status = _blob_metadata(item.a_blob)
    new_blob_id, new_hash, new_bytes, new_content_status = _blob_metadata(item.b_blob)
    patch = item.diff
    if patch is None:
        patch = b""
    diff_hash = hashlib.sha256(patch).hexdigest()
    additions, deletions = _line_counts(patch)

    failure = ""
    if b"Binary files " in patch or b"GIT binary patch" in patch:
        status = "binary_java_file"
        failure = "Git reports a binary diff for a Java path"
    elif "binary_java_file" in (old_content_status, new_content_status):
        status = "binary_java_file"
        failure = "Java-side source blob contains a NUL byte"
    elif "unreadable_java_content" in (old_content_status, new_content_status):
        status = "unreadable_java_content"
        failure = "Java-side source blob is not valid UTF-8"
    elif not patch:
        status = "empty_java_diff"
        failure = "Java path changed but Git returned an empty textual diff"
    else:
        status = "ok"

    return JavaFileChange(
        project=project,
        commit_id=commit_id,
        repository_url=repository_url,
        resolved_commit_sha=resolved_sha,
        parent_sha=parent_sha,
        old_path=old_path if _is_java(old_path) else "",
        new_path=new_path if _is_java(new_path) else "",
        file_status=file_status,
        old_blob_id=old_blob_id,
        new_blob_id=new_blob_id,
        old_source_sha256=old_hash if _is_java(old_path) else "",
        new_source_sha256=new_hash if _is_java(new_path) else "",
        diff_sha256=diff_hash,
        old_source_bytes=old_bytes if _is_java(old_path) else 0,
        new_source_bytes=new_bytes if _is_java(new_path) else 0,
        diff_bytes=len(patch),
        additions=additions,
        deletions=deletions,
        extraction_status=status,
        failure_reason=failure,
    )


def _failed(
    project: str,
    commit_id: str,
    repository_url: str,
    status: str,
    reason: str,
    *,
    resolved_sha: str = "",
    parent_sha: str = "",
) -> JavaCommitExtraction:
    return JavaCommitExtraction(
        project=project,
        commit_id=commit_id,
        repository_url=repository_url,
        resolved_commit_sha=resolved_sha,
        parent_sha=parent_sha,
        extraction_status=status,
        failure_reason=reason,
        java_files_count=0,
        usable_java_files_count=0,
        changed_files_count=0,
        additions=0,
        deletions=0,
        diff_bytes=0,
        files=(),
    )


def extract_java_commit(
    repository,
    *,
    project: str,
    commit_id: str,
    repository_url: str,
) -> JavaCommitExtraction:
    """Extract Java-side metadata and hashes for one exact dataset commit."""
    if not _FULL_SHA.fullmatch(commit_id):
        return _failed(project, commit_id, repository_url, "invalid_commit_id", "commit_id is not a full Git SHA")
    try:
        inspection: RepositoryInspection = inspect_commit(repository, commit_id)
        if inspection.commit_sha.lower() != commit_id.lower():
            return _failed(
                project,
                commit_id,
                repository_url,
                "hash_mismatch",
                "resolved full SHA differs from the dataset SHA",
                resolved_sha=inspection.commit_sha,
            )
        commit = repository.commit(inspection.commit_sha)
        parent_sha = inspection.first_parent_sha or ""
        if parent_sha:
            try:
                parent = repository.commit(parent_sha)
            except (BadName, BadObject, GitCommandError, ValueError) as exc:
                return _failed(
                    project,
                    commit_id,
                    repository_url,
                    "parent_missing",
                    "first parent commit object is unavailable",
                    resolved_sha=inspection.commit_sha,
                    parent_sha=parent_sha,
                )
            diff = parent.diff(commit, create_patch=True, find_renames=True)
        else:
            diff = commit.diff(NULL_TREE, create_patch=True, find_renames=True)
    except RepositoryAccessError as exc:
        reason = str(exc)
        status = "commit_missing" if "missing" in reason.lower() or "invalid" in reason.lower() else "extraction_error"
        return _failed(project, commit_id, repository_url, status, reason)
    except (BadName, BadObject, GitCommandError, OSError, ValueError) as exc:
        reason = "commit or first-parent diff could not be inspected"
        return _failed(project, commit_id, repository_url, "extraction_error", reason)

    changed_files = [
        item
        for item in diff
        if _is_java(_normal_path(item.a_path)) or _is_java(_normal_path(item.b_path))
    ]
    if not changed_files:
        return JavaCommitExtraction(
            project=project,
            commit_id=commit_id,
            repository_url=repository_url,
            resolved_commit_sha=inspection.commit_sha,
            parent_sha=parent_sha,
            extraction_status="no_java_changes",
            failure_reason="commit changes no Java paths",
            java_files_count=0,
            usable_java_files_count=0,
            changed_files_count=len(diff),
            additions=0,
            deletions=0,
            diff_bytes=0,
            files=(),
        )

    file_rows: list[JavaFileChange] = []
    try:
        for item in changed_files:
            file_rows.append(
                _one_file(
                    item,
                    project=project,
                    commit_id=commit_id,
                    repository_url=repository_url,
                    resolved_sha=inspection.commit_sha,
                    parent_sha=parent_sha,
                )
            )
    except JavaChangeExtractionError as exc:
        return _failed(
            project,
            commit_id,
            repository_url,
            exc.status,
            exc.reason,
            resolved_sha=inspection.commit_sha,
            parent_sha=parent_sha,
        )

    failures = [row for row in file_rows if row.extraction_status != "ok"]
    usable = len(file_rows) - len(failures)
    status = "success" if usable else failures[0].extraction_status
    reason = "; ".join(
        f"{row.file_status}: {row.failure_reason}"
        for row in failures
        if row.failure_reason
    )
    return JavaCommitExtraction(
        project=project,
        commit_id=commit_id,
        repository_url=repository_url,
        resolved_commit_sha=inspection.commit_sha,
        parent_sha=parent_sha,
        extraction_status=status,
        failure_reason=reason,
        java_files_count=len(file_rows),
        usable_java_files_count=usable,
        changed_files_count=len(diff),
        additions=sum(row.additions for row in file_rows if row.extraction_status == "ok"),
        deletions=sum(row.deletions for row in file_rows if row.extraction_status == "ok"),
        diff_bytes=sum(row.diff_bytes for row in file_rows),
        files=tuple(file_rows),
    )
