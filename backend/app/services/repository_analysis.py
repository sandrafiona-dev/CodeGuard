from pathlib import Path

from app.core.change_metrics import ChangeMetricsError, extract_commit_changes
from app.core.exceptions import CodeGuardException
from app.core.repository_access import RepositoryAccessError, open_repository
from app.schemas.project import (
    CommitMetadataResponse,
    RepositoryAnalysisResponse,
    RepositoryMetadataResponse,
)


def analyze_repository(
    repository_path: str | Path,
    commit_hash: str | None = None,
    repository_root: str | Path | None = None,
) -> RepositoryAnalysisResponse:
    """Build a complete repository analysis response for one commit."""
    try:
        repository = open_repository(repository_path, repository_root)
        extraction = extract_commit_changes(repository, commit_hash)
    except (RepositoryAccessError, ChangeMetricsError) as exc:
        raise CodeGuardException(str(exc), status_code=400) from None

    return RepositoryAnalysisResponse(
        repository=RepositoryMetadataResponse(
            repository_name=extraction.commit.repository_name,
            branch_name=extraction.commit.branch_name,
        ),
        commit=CommitMetadataResponse(
            commit_sha=extraction.commit.commit_sha,
            first_parent_sha=extraction.commit.first_parent_sha,
        ),
        changed_files=list(extraction.changed_files),
        metrics=extraction.metrics,
    )
