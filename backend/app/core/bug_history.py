"""Past bug history: how often the changed files were fixed before a commit."""

from __future__ import annotations

import re
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass

from git import Repo
from git.exc import GitCommandError


# Only the subject line is checked. A fix whose subject does not say so is missed.
FIX_WORDS = re.compile(r"\b(fix(es|ed|ing)?|bugs?|bugfix(es)?)\b", re.IGNORECASE)


class BugHistoryError(ValueError):
    """The repository cannot give a reliable bug history."""


@dataclass(frozen=True)
class BugHistory:
    """Earlier bug-fixing commits per changed file: the average and the highest."""

    average: float
    highest: int


def is_bug_fix(subject: str) -> bool:
    return FIX_WORDS.search(subject) is not None


def _earlier_commits(commit: str, parents: dict[str, list[str]]) -> set[str]:
    """Every commit that `commit` was built on, not including itself."""
    seen: set[str] = set()
    waiting = list(parents[commit])
    while waiting:
        current = waiting.pop()
        if current not in seen:
            seen.add(current)
            waiting.extend(parents[current])
    return seen


def _changed_files(repository: Repo, commit: str, parents: list[str]) -> list[str]:
    options = ["-z", "--name-only", "--no-renames"]
    if parents:
        output = repository.git.diff_tree("-r", *options, parents[0], commit)
    else:
        output = repository.git.diff_tree("-r", "--root", "--no-commit-id", *options, commit)
    return [name for name in output.split("\0") if name]


def count_earlier_fixes(repository: Repo, commits: Iterable[str]) -> dict[str, BugHistory]:
    """Count earlier fixes for the files changed by each commit (full SHAs).

    Only commits that the scored commit was built on are counted. Later commits
    and unmerged branches stay hidden, so training sees exactly what the live
    system would have seen.
    """
    commits = list(commits)
    try:
        if repository.git.rev_parse("--is-shallow-repository") == "true":
            raise BugHistoryError("bug history needs a clone with the full history")
        with tempfile.TemporaryFile() as wanted:
            wanted.write("".join(f"{commit}\n" for commit in commits).encode())
            wanted.seek(0)
            log = repository.git.log(
                "--stdin", "-z", "--name-only", "--no-renames",
                "--format=%x1e%H%x1f%P%x1f%s%x1f", istream=wanted,
            )
        parents: dict[str, list[str]] = {}
        fixes_of_file: dict[str, list[str]] = {}
        for record in log.split("\x1e")[1:]:
            commit, parent_text, subject, names = record.split("\x1f", 3)
            parents[commit] = parent_text.split()
            if is_bug_fix(subject):
                for name in names.replace("\n", "\0").split("\0"):
                    if name:
                        fixes_of_file.setdefault(name, []).append(commit)

        result = {}
        for commit in commits:
            earlier = _earlier_commits(commit, parents)
            counts = [
                sum(fix in earlier for fix in fixes_of_file.get(name, []))
                for name in _changed_files(repository, commit, parents[commit])
            ]
            result[commit] = BugHistory(
                average=sum(counts) / len(counts) if counts else 0.0,
                highest=max(counts, default=0),
            )
        return result
    except (GitCommandError, KeyError):
        raise BugHistoryError("the commit history could not be read") from None
