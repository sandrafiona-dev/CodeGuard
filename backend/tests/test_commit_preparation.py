import numpy as np
import pandas as pd
import pytest
from git import Actor, Repo

from app.ml.apachejit_dataset import select_training_subset
from app.ml.commit_preparation import (
    MAX_CHUNKS_PER_COMMIT,
    prepare_repository,
    read_prepared,
    write_prepared,
)


AUTHOR = Actor("Test", "test@example.com")


class CharacterTokenizer:
    """One token per character, so token counts are easy to predict."""

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping, truncation):
        return {"input_ids": [ord(ch) for ch in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def num_special_tokens_to_add(self, pair=True):
        return 4

    def build_inputs_with_special_tokens(self, first, second=None):
        return [1, *first, 2, 2, *second, 2]


@pytest.fixture
def repository(tmp_path):
    with Repo.init(tmp_path / "repo", initial_branch="main") as repo:
        yield repo


def commit(repo, message, files):
    for name, content in files.items():
        path = f"{repo.working_tree_dir}/{name}"
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        repo.index.add([path])
    return repo.index.commit(message, author=AUTHOR, committer=AUTHOR).hexsha


def prepare_one(repo, sha):
    return list(prepare_repository(repo, [{"project": "apache/test", "commit_id": sha}], CharacterTokenizer()))[0]


def text_of(chunk):
    return "".join(chr(token) for token in chunk if token > 2)


def test_subset_takes_the_same_number_from_each_repository_and_is_repeatable():
    data = pd.DataFrame(
        {"commit_id": [f"{i:040x}" for i in range(90)], "repository": np.repeat(["a", "b", "c"], [50, 30, 10])}
    )
    subset = select_training_subset(data, per_repository=20)
    assert subset["repository"].value_counts().to_dict() == {"a": 20, "b": 20, "c": 10}
    assert subset.equals(select_training_subset(data, per_repository=20))


def test_chunk_holds_the_file_path_and_the_changed_lines(repository):
    commit(repository, "Start", {"A.java": "class A {\n int x;\n}\n"})
    sha = commit(repository, "Change", {"A.java": "class A {\n int y;\n}\n"})
    result = prepare_one(repository, sha)
    text = text_of(result["files"][0][0])
    assert result["status"] == "ok"
    assert text.startswith("A.java")
    assert "- int x;" in text and "+ int y;" in text


def test_project_name_and_commit_id_never_reach_the_model(repository):
    sha = commit(repository, "Start", {"A.java": "class A {}\n"})
    text = text_of(prepare_one(repository, sha)["files"][0][0])
    assert "apache/test" not in text and sha not in text


def test_large_commit_is_cut_and_every_file_is_read_first(repository):
    big = "".join(f"int value{i};\n" for i in range(1000))
    sha = commit(repository, "Start", {"A.java": big, "B.java": big, "C.java": "class C {}\n"})
    result = prepare_one(repository, sha)
    assert sum(len(chunks) for chunks in result["files"]) == MAX_CHUNKS_PER_COMMIT
    assert [len(chunks) for chunks in result["files"]] == [4, 3, 1]
    assert result["cut"] is True


def test_every_chunk_fits_the_codebert_limit(repository):
    sha = commit(repository, "Start", {"A.java": "int value;\n" * 500})
    assert all(len(chunk) <= 512 for chunk in prepare_one(repository, sha)["files"][0])


def test_commit_without_java_changes_is_marked(repository):
    sha = commit(repository, "Start", {"notes.txt": "hello\n"})
    result = prepare_one(repository, sha)
    assert (result["status"], result["files"]) == ("no_java_diff", [])


def test_missing_commit_is_marked_and_does_not_stop_the_others(repository):
    sha = commit(repository, "Start", {"A.java": "class A {}\n"})
    rows = [{"project": "apache/test", "commit_id": value} for value in ("0" * 40, sha)]
    results = list(prepare_repository(repository, rows, CharacterTokenizer()))
    assert [result["status"] for result in results] == ["missing_commit", "ok"]


def test_bug_history_is_added(repository):
    commit(repository, "Start", {"A.java": "class A {}\n"})
    commit(repository, "Fix A", {"A.java": "class A { }\n"})
    sha = commit(repository, "Change A", {"A.java": "class A {  }\n"})
    result = prepare_one(repository, sha)
    assert (result["earlier_fixes_average"], result["earlier_fixes_highest"]) == (1.0, 1)


def test_text_that_is_not_utf8_is_still_read(repository):
    path = f"{repository.working_tree_dir}/A.java"
    with open(path, "wb") as handle:
        handle.write(b"// caf\xe9\nclass A {}\n")
    repository.index.add([path])
    sha = repository.index.commit("Start", author=AUTHOR, committer=AUTHOR).hexsha
    assert "class A {}" in text_of(prepare_one(repository, sha)["files"][0][0])


def test_prepared_commits_survive_saving(repository, tmp_path):
    sha = commit(repository, "Start", {"A.java": "class A {}\n"})
    result = prepare_one(repository, sha)
    write_prepared(tmp_path / "a.jsonl.gz", [result])
    assert read_prepared(tmp_path / "a.jsonl.gz") == [result]


def test_stopped_run_leaves_no_half_written_file(tmp_path):
    def stops_early():
        yield {"commit_id": "a"}
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError):
        write_prepared(tmp_path / "a.jsonl.gz", stops_early())
    assert not (tmp_path / "a.jsonl.gz").exists()
