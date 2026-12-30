"""Turn commits into CodeBERT inputs, together with their past bug history."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from git import NULL_TREE, Repo
from git.exc import GitCommandError
from git.objects.commit import Commit

from app.core.bug_history import count_earlier_fixes
from app.core.codebert_chunk_planning import plan_file
from app.core.java_change_serialization import SerializedJavaChange, Stage2Failure
from app.services.codebert_embedding_generation import prepare_chunk_input


MAX_CHUNKS_PER_COMMIT = 8
# Far more text than 8 chunks can hold, so cutting here only saves time.
MAX_CHARACTERS_PER_FILE = 40_000


def _java_changes(commit: Commit) -> list[tuple[str, str]]:
    """Return (path, diff text) for every changed Java file that has text changes."""
    if commit.parents:
        diff = commit.parents[0].diff(commit, create_patch=True)
    else:
        diff = commit.diff(NULL_TREE, create_patch=True)
    changes = []
    for item in diff:
        path = item.b_path or item.a_path
        text = (item.diff or b"").decode("utf-8", errors="replace")
        if path.lower().endswith(".java") and text.startswith("@@"):
            changes.append((path, text))
    return changes


def _file_chunks(tokenizer, path: str, text: str) -> list[list[int]]:
    """Split one file's diff with the Stage 2 planner and return its token ids.

    Only the file path goes in front of the diff. The project name and commit id
    are left out, so the model cannot use them to recognise a project.
    """
    content = f"{path}\n{text[:MAX_CHARACTERS_PER_FILE]}".encode()
    change = SerializedJavaChange(
        project="", commit_id="", repository_url="", resolved_commit_sha="", parent_sha="",
        old_path=path, new_path=path, file_status="", old_source_sha256="", new_source_sha256="",
        diff_sha256="", serialized_sha256=hashlib.sha256(content).hexdigest(),
        serialized_bytes=content, diff_text=text,
    )
    chunks = plan_file(tokenizer, change).chunks[:MAX_CHUNKS_PER_COMMIT]
    return [list(prepare_chunk_input(tokenizer, change, chunk)) for chunk in chunks]


def _commit_chunks(tokenizer, changes: list[tuple[str, str]]) -> tuple[list[list[list[int]]], bool]:
    """Keep at most 8 chunks, reading the start of every file before going deeper."""
    files = []
    cut = len(changes) > MAX_CHUNKS_PER_COMMIT
    for path, text in changes[:MAX_CHUNKS_PER_COMMIT]:
        try:
            files.append(_file_chunks(tokenizer, path, text))
        except Stage2Failure:
            cut = True
        cut = cut or len(text) > MAX_CHARACTERS_PER_FILE
    order = sorted((depth, number) for number, chunks in enumerate(files) for depth in range(len(chunks)))
    keep = [0] * len(files)
    for _, number in order[:MAX_CHUNKS_PER_COMMIT]:
        keep[number] += 1
    kept = [chunks[:count] for chunks, count in zip(files, keep) if count]
    return kept, cut or len(order) > MAX_CHUNKS_PER_COMMIT


def prepare_repository(repository: Repo, rows: list[dict], tokenizer) -> Iterator[dict]:
    """Prepare each commit in `rows`, which need `project` and `commit_id`."""
    ids = [row["commit_id"] for row in rows]
    found = {sha for sha in ids if _is_commit(repository, sha)}
    bug_history = count_earlier_fixes(repository, [sha for sha in ids if sha in found]) if found else {}
    for row in rows:
        result = {"project": row["project"], "commit_id": row["commit_id"]}
        if row["commit_id"] not in found:
            yield {**result, "status": "missing_commit", "files": []}
            continue
        files, cut = _commit_chunks(tokenizer, _java_changes(repository.commit(row["commit_id"])))
        history = bug_history[row["commit_id"]]
        yield {
            **result,
            "status": "ok" if files else "no_java_diff",
            "cut": cut,
            "earlier_fixes_average": history.average,
            "earlier_fixes_highest": history.highest,
            "files": files,
        }


def _is_commit(repository: Repo, sha: str) -> bool:
    try:
        return repository.git.cat_file("-t", sha) == "commit"
    except GitCommandError:
        return False


def write_prepared(path: str | Path, results: Iterable[dict]) -> None:
    """Write one commit per line. The final name appears only when all are written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(path.name + ".part")
    with gzip.open(unfinished, "wt", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result) + "\n")
    unfinished.replace(path)


def read_prepared(path: str | Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]
