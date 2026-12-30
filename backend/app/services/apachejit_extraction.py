"""Stage 1 orchestration for the 150-row ApacheJIT sample."""

from __future__ import annotations

import csv
from pathlib import Path
from urllib.parse import urlparse

from git import Repo

from app.core.java_change_extraction import (
    JavaCommitExtraction,
    extract_java_commit,
)
from app.core.repository_access import RepositoryAccessError, open_repository


EXPECTED_SAMPLE_ROWS = 150
SAMPLE_COLUMNS = ("project", "commit_id")
MAPPING_COLUMNS = ("project", "repository_url")
COMMIT_FIELDS = (
    "project",
    "commit_id",
    "repository_url",
    "resolved_commit_sha",
    "parent_sha",
    "extraction_status",
    "failure_reason",
    "java_files_count",
    "usable_java_files_count",
    "changed_files_count",
    "additions",
    "deletions",
    "diff_bytes",
)
FILE_FIELDS = (
    "project",
    "commit_id",
    "repository_url",
    "resolved_commit_sha",
    "parent_sha",
    "old_path",
    "new_path",
    "file_status",
    "old_blob_id",
    "new_blob_id",
    "old_source_sha256",
    "new_source_sha256",
    "diff_sha256",
    "old_source_bytes",
    "new_source_bytes",
    "diff_bytes",
    "additions",
    "deletions",
    "extraction_status",
    "failure_reason",
)


class SampleValidationError(ValueError):
    """The approved Step 9 sample or repository mapping is malformed."""


def _read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise SampleValidationError(f"CSV has no header: {path.name}")
        return reader.fieldnames, list(reader)


def load_project_mapping(mapping_csv: str | Path) -> dict[str, str]:
    """Read only the project and URL fields from Step 9's verified result file."""
    path = Path(mapping_csv)
    headers, rows = _read_rows(path)
    if any(column not in headers for column in MAPPING_COLUMNS):
        raise SampleValidationError("Step 9 mapping file lacks project/repository_url columns")
    mapping: dict[str, str] = {}
    for row in rows:
        project = (row.get("project") or "").strip()
        repository_url = (row.get("repository_url") or "").strip()
        if not project or not repository_url:
            continue
        prior = mapping.get(project)
        if prior is not None and prior != repository_url:
            raise SampleValidationError(f"conflicting Step 9 repository URLs for {project}")
        mapping[project] = repository_url
    return mapping


def _repository_directory(repository_root: Path, repository_url: str) -> Path:
    parsed = urlparse(repository_url)
    if parsed.scheme != "https" or parsed.netloc.lower() != "github.com":
        raise ValueError("verified repository URL is not an HTTPS GitHub URL")
    slug = parsed.path.rstrip("/").split("/")[-1]
    if slug.endswith(".git"):
        slug = slug[:-4]
    if not slug or slug in {".", ".."}:
        raise ValueError("verified repository URL has no repository name")
    worktree_or_bare = repository_root / slug
    if worktree_or_bare.exists():
        return worktree_or_bare
    bare_clone = repository_root / f"{slug}.git"
    return bare_clone if bare_clone.exists() else worktree_or_bare


def _failure(
    project: str,
    commit_id: str,
    repository_url: str,
    status: str,
    reason: str,
) -> JavaCommitExtraction:
    return JavaCommitExtraction(
        project=project,
        commit_id=commit_id,
        repository_url=repository_url,
        resolved_commit_sha="",
        parent_sha="",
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


def extract_sample(
    *,
    sample_csv: str | Path,
    mapping_csv: str | Path,
    repository_root: str | Path,
    commit_manifest_csv: str | Path,
    file_manifest_csv: str | Path,
    expected_rows: int = EXPECTED_SAMPLE_ROWS,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Extract Java metadata for only the approved sample and write two manifests.

    Only project and commit_id are copied from sample rows into extraction logic.
    The other source columns are never copied to output records.
    """
    sample_path = Path(sample_csv)
    headers, raw_rows = _read_rows(sample_path)
    if any(column not in headers for column in SAMPLE_COLUMNS):
        raise SampleValidationError("sample CSV lacks project/commit_id columns")
    if len(raw_rows) != expected_rows:
        raise SampleValidationError(
            f"sample must contain exactly {expected_rows} rows; found {len(raw_rows)}"
        )
    sample_rows = [
        {"project": (row.get("project") or "").strip(), "commit_id": (row.get("commit_id") or "").strip()}
        for row in raw_rows
    ]
    if any(not row["project"] or not row["commit_id"] for row in sample_rows):
        raise SampleValidationError("sample contains an empty project or commit_id")
    keys = [(row["project"], row["commit_id"]) for row in sample_rows]
    if len(set(keys)) != expected_rows:
        raise SampleValidationError("sample contains duplicate (project, commit_id) pairs")

    project_mapping = load_project_mapping(mapping_csv)
    root = Path(repository_root)
    repository_cache: dict[str, Repo | RepositoryAccessError] = {}
    commit_records: list[dict[str, object]] = []
    file_records: list[dict[str, object]] = []

    for row in sample_rows:
        project = row["project"]
        commit_id = row["commit_id"]
        repository_url = project_mapping.get(project, "")
        if not repository_url:
            result = _failure(
                project,
                commit_id,
                "",
                "repository_mapping_missing",
                "project has no mapping in the Step 9 result file",
            )
        else:
            repository = repository_cache.get(repository_url)
            if repository is None:
                try:
                    repository_path = _repository_directory(root, repository_url)
                    repository = open_repository(repository_path, root)
                except (RepositoryAccessError, OSError, ValueError) as exc:
                    repository = RepositoryAccessError(str(exc))
                repository_cache[repository_url] = repository
            if isinstance(repository, RepositoryAccessError):
                result = _failure(
                    project,
                    commit_id,
                    repository_url,
                    "repository_unavailable",
                    str(repository),
                )
            else:
                try:
                    result = extract_java_commit(
                        repository,
                        project=project,
                        commit_id=commit_id,
                        repository_url=repository_url,
                    )
                except Exception:
                    result = _failure(
                        project,
                        commit_id,
                        repository_url,
                        "extraction_error",
                        "unexpected extraction error; inspect local logs for details",
                    )
        commit_records.append(result.commit_record())
        file_records.extend(file.as_record() for file in result.files)

    _write_manifest(commit_manifest_csv, COMMIT_FIELDS, commit_records)
    _write_manifest(file_manifest_csv, FILE_FIELDS, file_records)
    for repository in repository_cache.values():
        if isinstance(repository, Repo):
            repository.close()
    return commit_records, file_records


def _write_manifest(
    path: str | Path,
    fields: tuple[str, ...],
    rows: list[dict[str, object]],
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
