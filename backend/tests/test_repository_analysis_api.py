from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from git import Repo

from app.main import app


ENDPOINT = "/api/v1/repositories/analyze"


def make_commit(repository: Repo, filename: str, content: str, message: str):
    path = Path(repository.working_tree_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    repository.index.add([filename])
    return repository.index.commit(message)


@pytest.fixture
def analysis_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "repositories"
    root.mkdir()
    monkeypatch.setattr(
        "app.core.repository_paths.settings",
        SimpleNamespace(CODEGUARD_REPOSITORY_ROOT=str(root)),
    )
    return root, TestClient(app)


def test_analysis_endpoint_returns_complete_response_with_default_head(
    analysis_environment,
) -> None:
    root, client = analysis_environment
    repo = Repo.init(root / "sample")
    first = make_commit(repo, "src/Main.java", "class Main {}\n", "first")
    head = make_commit(repo, "src/Main.java", "class Main { int x; }\n", "second")

    response = client.post(ENDPOINT, json={"repository_path": "sample"})

    assert response.status_code == 200
    data = response.json()
    assert data["repository"]["repository_name"] == "sample"
    assert data["repository"]["branch_name"] == repo.active_branch.name
    assert data["commit"] == {
        "commit_sha": head.hexsha,
        "first_parent_sha": first.hexsha,
    }
    assert data["changed_files"][0]["new_path"] == "src/Main.java"
    assert data["metrics"]["changed_files_count"] == 1
    assert data["metrics"]["java_files_count"] == 1
    assert data["metrics"]["java_additions"] == 1


def test_analysis_endpoint_accepts_explicit_commit_hash(analysis_environment) -> None:
    root, client = analysis_environment
    repo = Repo.init(root / "sample")
    selected = make_commit(repo, "selected.txt", "selected\n", "selected")
    make_commit(repo, "head.txt", "head\n", "head")

    response = client.post(
        ENDPOINT,
        json={"repository_path": "sample", "commit_hash": selected.hexsha},
    )

    assert response.status_code == 200
    assert response.json()["commit"]["commit_sha"] == selected.hexsha
    assert [item["new_path"] for item in response.json()["changed_files"]] == [
        "selected.txt"
    ]


def test_invalid_request_validation_is_sanitized(analysis_environment) -> None:
    root, client = analysis_environment
    private_path = root / "private-repository"

    response = client.post(
        ENDPOINT,
        json={"repository_path": str(private_path), "commit_hash": "not-a-sha"},
    )

    assert response.status_code == 422
    assert response.json() == {
        "error": "Invalid analysis request",
        "path": ENDPOINT,
    }
    assert str(root) not in response.text


def test_api_rejects_external_git_metadata_without_returning_commit_sha(
    analysis_environment,
) -> None:
    root, client = analysis_environment
    external = Repo.init(root.parent / "external-repository")
    external_commit = make_commit(external, "external.txt", "outside\n", "external")
    linked = root / "linked"
    linked.mkdir()
    (linked / ".git").write_text(f"gitdir: {external.git_dir}\n", encoding="utf-8")

    response = client.post(ENDPOINT, json={"repository_path": "linked"})

    assert response.status_code == 400
    assert external_commit.hexsha not in response.text
    assert str(root.parent) not in response.text
    assert "commit" not in response.json()


@pytest.mark.parametrize(
    ("repository_path", "commit_hash", "expected_error"),
    [
        ("missing", None, "Repository path does not exist"),
        ("not-git", None, "Path is not a valid Git repository"),
        ("empty", None, "Commit hash is invalid, missing, or ambiguous"),
        ("sample", "f" * 40, "Commit hash is invalid, missing, or ambiguous"),
    ],
)
def test_service_errors_use_sanitized_application_response(
    analysis_environment,
    repository_path: str,
    commit_hash: str | None,
    expected_error: str,
) -> None:
    root, client = analysis_environment
    (root / "not-git").mkdir()
    Repo.init(root / "empty")
    repo = Repo.init(root / "sample")
    make_commit(repo, "file.txt", "content\n", "initial")
    payload = {"repository_path": repository_path}
    if commit_hash is not None:
        payload["commit_hash"] = commit_hash

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 400
    assert response.json() == {"error": expected_error, "path": ENDPOINT}
    assert str(root) not in response.text


def test_existing_root_and_health_endpoints_remain_available(analysis_environment) -> None:
    _, client = analysis_environment

    root_response = client.get("/")
    health_response = client.get("/health")
    info_response = client.get("/api/v1/info")

    assert root_response.status_code == 200
    assert health_response.status_code == 200
    assert info_response.status_code == 200
