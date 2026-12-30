import pytest
from pydantic import ValidationError

from app.schemas.project import (
    ChangeMetricsResponse,
    ChangedFileResponse,
    ChangedFileStatus,
    CommitMetadataResponse,
    RepositoryAnalysisResponse,
    RepositoryMetadataResponse,
    ProjectAnalysisRequest,
)


SHA = "a" * 40
PARENT_SHA = "b" * 40


@pytest.mark.parametrize("commit_hash", ["a" * 7, "A" * 40, "f" * 64])
def test_project_analysis_request_accepts_supported_commit_hashes(
    commit_hash: str,
) -> None:
    request = ProjectAnalysisRequest(
        repository_path="/repos/sample-project",
        commit_hash=commit_hash,
    )

    assert request.commit_hash == commit_hash


@pytest.mark.parametrize("commit_hash", ["a" * 6, "a" * 41, "a" * 63, "a" * 65])
def test_project_analysis_request_rejects_unsupported_commit_hash_lengths(
    commit_hash: str,
) -> None:
    with pytest.raises(ValidationError):
        ProjectAnalysisRequest(
            repository_path="/repos/sample-project",
            commit_hash=commit_hash,
        )


def valid_analysis_response() -> RepositoryAnalysisResponse:
    return RepositoryAnalysisResponse(
        repository=RepositoryMetadataResponse(
            repository_name="sample-project",
            branch_name="main",
        ),
        commit=CommitMetadataResponse(
            commit_sha=SHA,
            first_parent_sha=PARENT_SHA,
        ),
        changed_files=[
            ChangedFileResponse(
                status=ChangedFileStatus.MODIFIED,
                old_path="src/Example.java",
                new_path="src/Example.java",
                additions=3,
                deletions=1,
            )
        ],
        metrics=ChangeMetricsResponse(
            changed_files_count=1,
            java_files_count=1,
            additions=3,
            deletions=1,
            java_additions=3,
            java_deletions=1,
        ),
    )


def test_valid_repository_analysis_response() -> None:
    response = valid_analysis_response()

    assert response.repository.repository_name == "sample-project"
    assert response.commit.commit_sha == SHA
    assert response.metrics.java_files_count == 1
    assert "repository_path" not in response.model_dump()
    assert "prediction_available" not in response.model_dump()


def test_negative_change_counts_are_rejected() -> None:
    with pytest.raises(ValidationError):
        ChangeMetricsResponse(
            changed_files_count=-1,
            java_files_count=0,
        )

    with pytest.raises(ValidationError):
        ChangedFileResponse(
            status=ChangedFileStatus.MODIFIED,
            old_path="A.java",
            new_path="A.java",
            additions=-1,
        )


def test_optional_metadata_and_binary_line_counts_can_be_null() -> None:
    response = RepositoryAnalysisResponse(
        repository=RepositoryMetadataResponse(
            repository_name="detached-project",
            branch_name=None,
        ),
        commit=CommitMetadataResponse(
            commit_sha=SHA,
            first_parent_sha=None,
        ),
        changed_files=[
            ChangedFileResponse(
                status=ChangedFileStatus.ADDED,
                new_path="assets/image.bin",
                additions=None,
                deletions=None,
            )
        ],
        metrics=ChangeMetricsResponse(
            changed_files_count=1,
            java_files_count=0,
            additions=None,
            deletions=None,
            java_additions=0,
            java_deletions=0,
        ),
    )

    assert response.repository.branch_name is None
    assert response.commit.first_parent_sha is None
    assert response.changed_files[0].additions is None
    assert response.metrics.additions is None


@pytest.mark.parametrize(
    "field_value",
    [
        "/srv/repos/project/A.java",
        r"C:\repos\project\A.java",
        r"C:folder\file.java",
        "../A.java",
        "src/Bad\x00Name.java",
    ],
)
def test_changed_file_paths_must_be_repository_relative(field_value: str) -> None:
    with pytest.raises(ValidationError):
        ChangedFileResponse(
            status=ChangedFileStatus.MODIFIED,
            old_path=field_value,
            new_path="A.java",
        )


def test_file_status_requires_matching_old_and_new_paths() -> None:
    with pytest.raises(ValidationError):
        ChangedFileResponse(
            status=ChangedFileStatus.RENAMED,
            old_path="src/Old.java",
        )


@pytest.mark.parametrize(
    ("status", "old_path", "new_path"),
    [
        (ChangedFileStatus.ADDED, None, "src/New.java"),
        (ChangedFileStatus.MODIFIED, "src/File.java", "src/File.java"),
        (ChangedFileStatus.DELETED, "src/Old.java", None),
        (ChangedFileStatus.RENAMED, "src/Old.java", "src/New.java"),
    ],
)
def test_all_supported_file_statuses_validate(
    status: ChangedFileStatus,
    old_path: str | None,
    new_path: str | None,
) -> None:
    changed_file = ChangedFileResponse(
        status=status,
        old_path=old_path,
        new_path=new_path,
    )

    assert changed_file.status == status
