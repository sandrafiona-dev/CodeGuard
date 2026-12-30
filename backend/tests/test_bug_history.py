import pytest
from git import Actor, Repo

from app.core.bug_history import BugHistoryError, count_earlier_fixes, is_bug_fix


AUTHOR = Actor("Test", "test@example.com")


@pytest.fixture
def repository(tmp_path):
    with Repo.init(tmp_path / "repo", initial_branch="main") as repo:
        yield repo


def commit(repo, message, **files):
    for name, content in files.items():
        path = f"{repo.working_tree_dir}/{name}.java"
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(content)
        repo.index.add([path])
    return repo.index.commit(message, author=AUTHOR, committer=AUTHOR).hexsha


@pytest.mark.parametrize(
    "subject",
    ["Fix crash on start", "HBASE-12: fixes a leak", "KAFKA-3 Bug in parser", "Fixed typo", "bugfix for cache"],
)
def test_fix_subjects_are_recognised(subject):
    assert is_bug_fix(subject)


@pytest.mark.parametrize("subject", ["Add prefix option", "Support suffixes", "Debug logging added", "New feature"])
def test_other_subjects_are_not_fixes(subject):
    assert not is_bug_fix(subject)


def test_counts_only_fixes_that_touched_the_changed_files(repository):
    commit(repository, "Start", A="1", B="1")
    commit(repository, "Fix A", A="2")
    commit(repository, "Improve A", A="3")
    commit(repository, "Fix A again", A="4")
    commit(repository, "Fix B", B="2")
    target = commit(repository, "Change A", A="5")
    history = count_earlier_fixes(repository, [target])[target]
    assert (history.average, history.highest) == (2.0, 2)


def test_average_and_highest_cover_every_changed_file(repository):
    commit(repository, "Start", A="1", B="1")
    commit(repository, "Fix A", A="2")
    commit(repository, "Fix A more", A="3")
    target = commit(repository, "Change both", A="4", B="2")
    history = count_earlier_fixes(repository, [target])[target]
    assert (history.average, history.highest) == (1.0, 2)


def test_later_fixes_and_the_commit_itself_are_not_counted(repository):
    commit(repository, "Start", A="1")
    target = commit(repository, "Fix A", A="2")
    commit(repository, "Fix A later", A="3")
    assert count_earlier_fixes(repository, [target])[target].highest == 0


def test_later_fix_stays_hidden_when_scoring_several_commits_together(repository):
    commit(repository, "Start", A="1")
    first = commit(repository, "Change A", A="2")
    commit(repository, "Fix A", A="3")
    second = commit(repository, "Change A more", A="4")
    counts = count_earlier_fixes(repository, [first, second])
    assert (counts[first].highest, counts[second].highest) == (0, 1)


def test_fix_on_an_unmerged_branch_is_not_counted(repository):
    commit(repository, "Start", A="1")
    repository.git.checkout("-b", "other")
    other = commit(repository, "Fix A", A="2")
    repository.git.checkout("main")
    target = commit(repository, "Change A", A="3")
    assert count_earlier_fixes(repository, [other, target])[target].highest == 0


def test_first_commit_has_no_bug_history(repository):
    target = commit(repository, "Fix everything", A="1")
    history = count_earlier_fixes(repository, [target])[target]
    assert (history.average, history.highest) == (0.0, 0)


def test_unknown_commit_is_reported(repository):
    commit(repository, "Start", A="1")
    with pytest.raises(BugHistoryError):
        count_earlier_fixes(repository, ["0" * 40])


def test_shallow_clone_is_rejected(repository, tmp_path):
    commit(repository, "Start", A="1")
    target = commit(repository, "Change A", A="2")
    url = (tmp_path / "repo").as_uri()
    with Repo.clone_from(url, tmp_path / "shallow", depth=1) as shallow:
        with pytest.raises(BugHistoryError, match="full history"):
            count_earlier_fixes(shallow, [target])
