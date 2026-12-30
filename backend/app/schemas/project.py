
from enum import StrEnum
from pathlib import PurePosixPath, PureWindowsPath

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ProjectAnalysisRequest(BaseModel):
    repository_path: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Local path to the Git repository"
    )

    commit_hash: str | None = Field(
        default=None,
        pattern=r"^(?:[0-9a-fA-F]{7,40}|[0-9a-fA-F]{64})$",
        description="Optional Git commit SHA"
    )


class ProjectAnalysisResponse(BaseModel):
    project_name: str
    commit_hash: str
    analysis_status: str
    message: str
    changed_files_count: int | None = None
    prediction_available: bool = False


class AnalysisResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RepositoryMetadataResponse(AnalysisResponseModel):
    repository_name: str = Field(min_length=1)
    branch_name: str | None = None


class CommitMetadataResponse(AnalysisResponseModel):
    commit_sha: str = Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    first_parent_sha: str | None = Field(
        default=None,
        pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$",
    )


class ChangedFileStatus(StrEnum):
    ADDED = "added"
    MODIFIED = "modified"
    DELETED = "deleted"
    RENAMED = "renamed"


class ChangedFileResponse(AnalysisResponseModel):
    status: ChangedFileStatus
    old_path: str | None = None
    new_path: str | None = None
    additions: int | None = Field(default=None, ge=0)
    deletions: int | None = Field(default=None, ge=0)

    @field_validator("old_path", "new_path")
    @classmethod
    def validate_relative_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Changed-file paths must not be empty")
        if "\x00" in value:
            raise ValueError("Changed-file paths must not contain null bytes")

        posix_path = PurePosixPath(value)
        windows_path = PureWindowsPath(value)
        if (
            posix_path.is_absolute()
            or windows_path.is_absolute()
            or bool(windows_path.drive)
            or ".." in posix_path.parts
            or ".." in windows_path.parts
        ):
            raise ValueError("Changed-file paths must be repository-relative")
        return value

    @model_validator(mode="after")
    def validate_paths_for_status(self) -> "ChangedFileResponse":
        if self.status == ChangedFileStatus.ADDED:
            valid = self.old_path is None and self.new_path is not None
        elif self.status == ChangedFileStatus.DELETED:
            valid = self.old_path is not None and self.new_path is None
        else:
            valid = self.old_path is not None and self.new_path is not None

        if not valid:
            raise ValueError("Changed-file paths do not match the file status")
        return self


class ChangeMetricsResponse(AnalysisResponseModel):
    changed_files_count: int = Field(ge=0)
    java_files_count: int = Field(ge=0)
    additions: int | None = Field(default=None, ge=0)
    deletions: int | None = Field(default=None, ge=0)
    java_additions: int | None = Field(default=None, ge=0)
    java_deletions: int | None = Field(default=None, ge=0)


class RepositoryAnalysisResponse(AnalysisResponseModel):
    repository: RepositoryMetadataResponse
    commit: CommitMetadataResponse
    changed_files: list[ChangedFileResponse]
    metrics: ChangeMetricsResponse
