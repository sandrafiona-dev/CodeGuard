"""Load ApacheJIT for training, and select commits from it."""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd


# Metrics known when the commit is made. Dates, ids and project names are left
# out so the model cannot recognise a project or a time period.
FEATURE_COLUMNS = (
    "la", "ld", "nf", "nd", "ns", "ent",
    "ndev", "age", "nuc", "aexp", "arexp", "asexp", "fix",
)
REQUIRED_COLUMNS = ("commit_id", "project", "buggy", "author_date", *FEATURE_COLUMNS)

# HDFS and MapReduce live in the Hadoop repository. They must stay together,
# or related code would appear in both training and testing.
REPOSITORY_OF_PROJECT = {
    "apache/hadoop-hdfs": "apache/hadoop",
    "apache/hadoop-mapreduce": "apache/hadoop",
}
# ApacheJIT labels all 11,964 rows of this project clean, so the labels carry
# no information about bugs.
PROJECTS_WITHOUT_USABLE_LABELS = ("apache/hadoop",)

SAMPLE_SEED = 20261221
SUBSET_SEED = 20261231


class DatasetError(ValueError):
    """The ApacheJIT file cannot be used for training."""


def load_apachejit(path: str | Path) -> pd.DataFrame:
    """Read the CSV, check it, and add the `repository` column used for splitting."""
    data = pd.read_csv(path)
    missing = [name for name in REQUIRED_COLUMNS if name not in data.columns]
    if missing:
        raise DatasetError(f"missing columns: {', '.join(missing)}")
    empty = [name for name in REQUIRED_COLUMNS if data[name].isna().any()]
    if empty:
        raise DatasetError(f"empty values in columns: {', '.join(empty)}")
    if data.duplicated(["project", "commit_id"]).any():
        raise DatasetError("duplicate commits found")

    data = data[~data["project"].isin(PROJECTS_WITHOUT_USABLE_LABELS)].reset_index(drop=True)
    data["repository"] = data["project"].replace(REPOSITORY_OF_PROJECT)
    data["buggy"] = data["buggy"].astype(int)
    data["fix"] = data["fix"].astype(int)
    return data


def select_training_subset(data: pd.DataFrame, per_repository: int) -> pd.DataFrame:
    """Pick the same number of commits at random from each repository.

    Labels are not looked at, so each repository keeps its natural share of
    buggy commits. A smaller repository gives everything it has.
    """
    mixed = data.sample(frac=1, random_state=SUBSET_SEED)
    chosen = mixed.groupby("repository", sort=True).head(per_repository)
    return chosen.sort_index().reset_index(drop=True)


def select_feasibility_sample(rows: list[dict]) -> list[dict]:
    """Pick the Step 9 sample: 5 buggy and 5 clean commits from each project.

    A project with no buggy commits gives 10 clean ones. The order of the random
    draws matters, because one seeded generator is shared by all projects.
    """
    generator = random.Random(SAMPLE_SEED)
    chosen: set[int] = set()
    for project in sorted({row["project"] for row in rows}):
        positions = [i for i, row in enumerate(rows) if row["project"] == project]
        buggy = [i for i in positions if str(rows[i]["buggy"]) == "True"]
        clean = [i for i in positions if str(rows[i]["buggy"]) != "True"]
        if buggy:
            chosen.update(generator.sample(buggy, 5))
            chosen.update(generator.sample(clean, 5))
        else:
            chosen.update(generator.sample(clean, 10))
    return [rows[i] for i in sorted(chosen)]
