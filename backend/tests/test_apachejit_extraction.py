from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest
from git import Repo

from app.services.apachejit_extraction import (
    SampleValidationError,
    extract_sample,
    load_project_mapping,
)


def _repo(path: Path) -> Repo:
    repo = Repo.init(path)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Stage One Test")
        config.set_value("user", "email", "stage-one@example.invalid")
    source = path / "src" / "Sample.java"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("class Sample {}\n", encoding="utf-8")
    repo.index.add(["src/Sample.java"])
    repo.index.commit("initial")
    return repo


def _write_csv(path: Path, headers: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_sample_manifests_are_complete_and_exclude_labels(tmp_path: Path) -> None:
    root = tmp_path / "repositories"
    root.mkdir()
    repository = _repo(root / "sample")
    sample = tmp_path / "step9_sample.csv"
    mapping = tmp_path / "step9_results.csv"
    commit_manifest = tmp_path / "out" / "commits.csv"
    file_manifest = tmp_path / "out" / "files.csv"
    url = "https://github.com/apache/sample.git"
    _write_csv(
        sample,
        ["project", "commit_id", "buggy", "fix", "la"],
        [
            {"project": "apache/sample", "commit_id": repository.head.commit.hexsha, "buggy": "True", "fix": "False", "la": "1"},
            {"project": "apache/missing", "commit_id": "f" * 40, "buggy": "False", "fix": "True", "la": "999"},
        ],
    )
    _write_csv(
        mapping,
        ["project", "repository_url", "buggy"],
        [
            {"project": "apache/sample", "repository_url": url, "buggy": "True"},
            {"project": "apache/missing", "repository_url": "https://github.com/apache/missing.git", "buggy": "False"},
        ],
    )

    commits, files = extract_sample(
        sample_csv=sample,
        mapping_csv=mapping,
        repository_root=root,
        commit_manifest_csv=commit_manifest,
        file_manifest_csv=file_manifest,
        expected_rows=2,
    )

    assert len(commits) == 2
    assert [row["extraction_status"] for row in commits] == ["success", "repository_unavailable"]
    assert len(files) == 1
    with commit_manifest.open(encoding="utf-8", newline="") as handle:
        commit_headers = next(csv.reader(handle))
    with file_manifest.open(encoding="utf-8", newline="") as handle:
        file_headers = next(csv.reader(handle))
    assert not {"buggy", "fix", "la"} & set(commit_headers)
    assert not {"buggy", "fix", "la"} & set(file_headers)
    with commit_manifest.open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 2


def test_sample_row_count_is_validated_before_manifests_are_written(tmp_path: Path) -> None:
    sample = tmp_path / "sample.csv"
    mapping = tmp_path / "mapping.csv"
    _write_csv(sample, ["project", "commit_id", "buggy"], [{"project": "apache/x", "commit_id": "a" * 40, "buggy": "True"}])
    _write_csv(mapping, ["project", "repository_url"], [{"project": "apache/x", "repository_url": "https://github.com/apache/x.git"}])

    with pytest.raises(SampleValidationError, match="exactly 2 rows"):
        extract_sample(
            sample_csv=sample,
            mapping_csv=mapping,
            repository_root=tmp_path,
            commit_manifest_csv=tmp_path / "commit.csv",
            file_manifest_csv=tmp_path / "file.csv",
            expected_rows=2,
        )
    assert not (tmp_path / "commit.csv").exists()
    assert not (tmp_path / "file.csv").exists()


def test_conflicting_step9_mapping_is_rejected(tmp_path: Path) -> None:
    mapping = tmp_path / "mapping.csv"
    _write_csv(
        mapping,
        ["project", "repository_url"],
        [
            {"project": "apache/x", "repository_url": "https://github.com/apache/x.git"},
            {"project": "apache/x", "repository_url": "https://github.com/apache/other.git"},
        ],
    )

    with pytest.raises(SampleValidationError, match="conflicting"):
        load_project_mapping(mapping)


def test_stage_one_import_has_no_ml_package_imports() -> None:
    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules
    assert "tokenizers" not in sys.modules
