"""Reconstruct and verify canonical Stage 1 Java change serializations."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from git import Repo
from git.diff import Diff, NULL_TREE
from git.exc import BadName, BadObject, GitCommandError

from app.core.repository_access import RepositoryAccessError, inspect_commit, open_repository


SERIALIZATION_VERSION = "java-change-json-header-diff-v1"
_APACHE_REPOSITORY_PATH = re.compile(r"^/apache/([A-Za-z0-9][A-Za-z0-9._-]*)\.git$")


class Stage2Failure(RuntimeError):
    """Expected, manifest-safe Stage 2 failure."""

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


@dataclass(frozen=True)
class SerializedJavaChange:
    project: str
    commit_id: str
    repository_url: str
    resolved_commit_sha: str
    parent_sha: str
    old_path: str
    new_path: str
    file_status: str
    old_source_sha256: str
    new_source_sha256: str
    diff_sha256: str
    serialized_sha256: str
    serialized_bytes: bytes
    diff_text: str


def _is_java(path: str | None) -> bool:
    return bool(path and path.lower().endswith(".java"))


def _path(path: str | None) -> str:
    return PurePosixPath((path or "").replace("\\", "/")).as_posix() if path else ""


def _status(item: Diff) -> str:
    if item.renamed_file:
        old_java = _is_java(_path(item.a_path))
        new_java = _is_java(_path(item.b_path))
        if old_java and new_java:
            return "renamed_java"
        return "renamed_out_of_java" if old_java else "renamed_into_java"
    if item.new_file:
        return "added_java"
    if item.deleted_file:
        return "deleted_java"
    return "modified_java"


def validate_repository_url(repository_url: str) -> str:
    """Return the repository slug only for the exact approved URL form."""
    try:
        parsed = urlsplit(repository_url)
        path_match = _APACHE_REPOSITORY_PATH.fullmatch(parsed.path)
        valid = (
            parsed.scheme == "https"
            and parsed.netloc == "github.com"
            and parsed.username is None
            and parsed.password is None
            and parsed.query == ""
            and parsed.fragment == ""
            and path_match is not None
        )
    except (TypeError, ValueError):
        valid = False
        path_match = None
    if not valid or path_match is None:
        raise Stage2Failure("repository_url_invalid", "repository URL is not an exact approved Apache GitHub URL")
    return path_match.group(1)


def resolve_repository_path(repository_root: str | Path, repository_url: str) -> Path:
    slug = validate_repository_url(repository_url)
    try:
        root = Path(repository_root).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise Stage2Failure("repository_path_missing", "repository root is unavailable")
        candidate = root / f"{slug}.git"
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise Stage2Failure("repository_path_missing", "mapped repository directory is unavailable") from exc
    except Stage2Failure:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise Stage2Failure("repository_invalid", "mapped repository path could not be resolved") from exc
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise Stage2Failure("repository_path_outside_root", "mapped repository resolves outside the approved root") from exc
    if not resolved.is_dir():
        raise Stage2Failure("repository_path_missing", "mapped repository directory is unavailable")
    return resolved


def open_verified_repository(
    repository_root: str | Path,
    repository_url: str,
    *,
    url_to_path: dict[str, Path] | None = None,
) -> tuple[Repo, Path]:
    path = resolve_repository_path(repository_root, repository_url)
    if url_to_path is not None:
        previous = url_to_path.get(repository_url)
        if previous is not None and previous != path:
            raise Stage2Failure("repository_mapping_ambiguous", "one repository URL resolved to conflicting directories")
        for other_url, other_path in url_to_path.items():
            if other_url != repository_url and other_path == path:
                raise Stage2Failure("repository_mapping_ambiguous", "distinct repository URLs resolve to one directory")
        url_to_path[repository_url] = path
    try:
        repository = open_repository(path, repository_root)
    except RepositoryAccessError as exc:
        message = str(exc).lower()
        if "configured repository root" in message or "repository path does not exist" in message:
            code = "repository_path_missing"
        else:
            code = "repository_invalid"
        raise Stage2Failure(code, "mapped repository failed the existing repository security checks") from exc
    try:
        if not repository.bare and repository.working_tree_dir is None:
            raise Stage2Failure("repository_invalid", "mapped Git repository has no accessible worktree metadata")
        try:
            origin_url = repository.remotes.origin.url
        except (AttributeError, IndexError, ValueError, GitCommandError) as exc:
            raise Stage2Failure("repository_url_mismatch", "mapped repository has no readable origin URL") from exc
        if origin_url != repository_url:
            raise Stage2Failure("repository_url_mismatch", "repository origin URL differs from the Stage 1 URL")
    except Exception:
        repository.close()
        raise
    return repository, path


def _expected_int(row: dict[str, str], name: str) -> int:
    try:
        return int(row[name])
    except (KeyError, TypeError, ValueError) as exc:
        raise Stage2Failure("input_manifest_invalid", f"Stage 1 field {name} is not an integer") from exc


def _verify_blob(row: dict[str, str], side: str, blob) -> tuple[str, str, int]:
    blob_id_name = f"{side}_blob_id"
    expected_blob = row.get(blob_id_name, "")
    actual_blob = blob.hexsha if blob is not None else ""
    if expected_blob != actual_blob:
        raise Stage2Failure("file_identity_mismatch", f"{side} source blob ID differs from Stage 1")
    digest = hashlib.sha256()
    size = 0
    if blob is not None:
        try:
            stream = blob.data_stream
            while True:
                block = stream.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
                size += len(block)
        except (OSError, GitCommandError, BadObject) as exc:
            raise Stage2Failure("source_hash_mismatch", f"{side} source blob could not be read") from exc
    actual_hash = digest.hexdigest()
    expected_hash = row.get(f"{side}_source_sha256", "")
    expected_size_text = row.get(f"{side}_source_bytes", "")
    if expected_hash and actual_hash != expected_hash:
        raise Stage2Failure("source_hash_mismatch", f"{side} source SHA-256 differs from Stage 1")
    if expected_size_text and size != _expected_int(row, f"{side}_source_bytes"):
        raise Stage2Failure("source_size_mismatch", f"{side} source byte size differs from Stage 1")
    return actual_hash, actual_blob, size


def _diff_rows(repository: Repo, commit_sha: str, parent_sha: str) -> list[Diff]:
    try:
        commit = repository.commit(commit_sha)
        if parent_sha:
            parent = repository.commit(parent_sha)
            if not commit.parents or commit.parents[0].hexsha != parent_sha:
                raise Stage2Failure("parent_identity_mismatch", "recorded parent is not the commit first parent")
            return list(parent.diff(commit, create_patch=True, find_renames=True))
        if commit.parents:
            raise Stage2Failure("parent_identity_mismatch", "Stage 1 records a root commit with a parent")
        return list(commit.diff(NULL_TREE, create_patch=True, find_renames=True))
    except Stage2Failure:
        raise
    except (BadName, BadObject, GitCommandError, ValueError, IndexError) as exc:
        status = "commit_missing" if "parent" not in str(exc).lower() else "parent_identity_mismatch"
        raise Stage2Failure(status, "commit or first-parent diff could not be resolved") from exc


def _candidate_identity(item: Diff) -> tuple[str, str, str]:
    old = _path(item.a_path)
    new = _path(item.b_path)
    return (old if _is_java(old) else "", new if _is_java(new) else "", _status(item))


def reconstruct_file(
    repository: Repo,
    commit_row: dict[str, str],
    file_row: dict[str, str],
    diff_cache: dict[str, list[Diff]],
) -> SerializedJavaChange:
    project = commit_row["project"]
    commit_id = commit_row["commit_id"]
    if (file_row.get("project"), file_row.get("commit_id")) != (project, commit_id):
        raise Stage2Failure("file_identity_mismatch", "file manifest identity does not match its commit")
    resolved_sha = commit_row.get("resolved_commit_sha", "")
    parent_sha = commit_row.get("parent_sha", "")
    if not resolved_sha or resolved_sha.lower() != commit_id.lower():
        raise Stage2Failure("commit_identity_mismatch", "resolved commit SHA differs from the dataset commit SHA")
    try:
        inspection = inspect_commit(repository, resolved_sha)
    except RepositoryAccessError as exc:
        raise Stage2Failure("commit_missing", "recorded commit is unavailable in the mapped repository") from exc
    if inspection.commit_sha.lower() != resolved_sha.lower():
        raise Stage2Failure("commit_identity_mismatch", "resolved Git commit differs from Stage 1")
    if (inspection.first_parent_sha or "").lower() != parent_sha.lower():
        raise Stage2Failure("parent_identity_mismatch", "first-parent SHA differs from Stage 1")
    diffs = diff_cache.get(resolved_sha)
    if diffs is None:
        diffs = _diff_rows(repository, resolved_sha, parent_sha)
        diff_cache[resolved_sha] = diffs
    wanted = (file_row.get("old_path", ""), file_row.get("new_path", ""), file_row.get("file_status", ""))
    matches = [item for item in diffs if _candidate_identity(item) == wanted]
    if not matches:
        raise Stage2Failure("file_missing", "Stage 1 Java file change was not found in the reconstructed diff")
    if len(matches) != 1:
        raise Stage2Failure("repository_mapping_ambiguous", "multiple Git diff entries match one Stage 1 Java file row")
    item = matches[0]
    old_hash, old_blob_id, old_size = _verify_blob(file_row, "old", item.a_blob)
    new_hash, new_blob_id, new_size = _verify_blob(file_row, "new", item.b_blob)
    patch = item.diff or b""
    diff_digest = hashlib.sha256(patch).hexdigest()
    if diff_digest != file_row.get("diff_sha256", ""):
        raise Stage2Failure("diff_hash_mismatch", "reconstructed raw patch SHA-256 differs from Stage 1")
    if len(patch) != _expected_int(file_row, "diff_bytes"):
        raise Stage2Failure("diff_size_mismatch", "reconstructed raw patch byte size differs from Stage 1")
    try:
        diff_text = patch.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise Stage2Failure("source_decode_failure", "verified diff is not valid UTF-8") from exc
    header = {
        "project": project,
        "commit_sha": resolved_sha,
        "parent_sha": parent_sha,
        "file_status": file_row["file_status"],
        "old_path": file_row.get("old_path", ""),
        "new_path": file_row.get("new_path", ""),
    }
    header_bytes = json.dumps(header, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    serialized = header_bytes + patch
    return SerializedJavaChange(
        project=project,
        commit_id=commit_id,
        repository_url=commit_row.get("repository_url", ""),
        resolved_commit_sha=resolved_sha,
        parent_sha=parent_sha,
        old_path=file_row.get("old_path", ""),
        new_path=file_row.get("new_path", ""),
        file_status=file_row["file_status"],
        old_source_sha256=old_hash if file_row.get("old_source_sha256") else "",
        new_source_sha256=new_hash if file_row.get("new_source_sha256") else "",
        diff_sha256=diff_digest,
        serialized_sha256=hashlib.sha256(serialized).hexdigest(),
        serialized_bytes=serialized,
        diff_text=diff_text,
    )


def git_version(repository: Repo) -> str:
    try:
        return repository.git.version().strip()
    except GitCommandError as exc:
        raise Stage2Failure("repository_invalid", "Git version could not be determined") from exc
