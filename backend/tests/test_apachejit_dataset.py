import pandas as pd
import pytest

from app.ml.apachejit_dataset import (
    FEATURE_COLUMNS,
    DatasetError,
    load_apachejit,
    select_feasibility_sample,
)


def make_rows(project, count, buggy_every=2):
    return [
        {
            "commit_id": f"{abs(hash((project, i))) :040x}"[-40:],
            "project": project,
            "buggy": i % buggy_every == 0,
            "fix": i % 3 == 0,
            "year": 2010,
            "author_date": 1_300_000_000 + i,
            **{name: float(i) for name in FEATURE_COLUMNS if name != "fix"},
        }
        for i in range(count)
    ]


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_hadoop_components_share_one_repository_group(tmp_path):
    path = write_csv(
        tmp_path / "a.csv",
        make_rows("apache/hadoop-hdfs", 4) + make_rows("apache/hadoop-mapreduce", 4) + make_rows("apache/kafka", 4),
    )
    data = load_apachejit(path)
    assert set(data["repository"]) == {"apache/hadoop", "apache/kafka"}


def test_all_clean_hadoop_rows_are_left_out(tmp_path):
    path = write_csv(tmp_path / "a.csv", make_rows("apache/hadoop", 5) + make_rows("apache/kafka", 4))
    data = load_apachejit(path)
    assert list(data["project"].unique()) == ["apache/kafka"]
    assert list(data.index) == [0, 1, 2, 3]


def test_label_and_identity_columns_are_not_features():
    assert not {"buggy", "commit_id", "project", "repository", "year", "author_date"} & set(FEATURE_COLUMNS)


def test_missing_column_is_reported(tmp_path):
    rows = make_rows("apache/kafka", 4)
    for row in rows:
        del row["ent"]
    with pytest.raises(DatasetError, match="ent"):
        load_apachejit(write_csv(tmp_path / "a.csv", rows))


def test_empty_metric_value_is_reported(tmp_path):
    rows = make_rows("apache/kafka", 4)
    rows[1]["age"] = None
    with pytest.raises(DatasetError, match="age"):
        load_apachejit(write_csv(tmp_path / "a.csv", rows))


def test_duplicate_commit_is_reported(tmp_path):
    rows = make_rows("apache/kafka", 4)
    with pytest.raises(DatasetError, match="duplicate"):
        load_apachejit(write_csv(tmp_path / "a.csv", rows + rows[:1]))


def test_feasibility_sample_is_balanced_and_repeatable():
    rows = make_rows("apache/kafka", 40) + make_rows("apache/hive", 40)
    first = select_feasibility_sample(rows)
    assert first == select_feasibility_sample(rows)
    for project in ("apache/kafka", "apache/hive"):
        labels = [row["buggy"] for row in first if row["project"] == project]
        assert (labels.count(True), labels.count(False)) == (5, 5)


def test_feasibility_sample_takes_ten_clean_rows_when_project_has_no_bugs():
    rows = [{**row, "buggy": False} for row in make_rows("apache/hadoop", 40)]
    assert len(select_feasibility_sample(rows)) == 10


def test_feasibility_sample_accepts_csv_text_labels_and_keeps_source_order():
    rows = [{**row, "buggy": str(row["buggy"])} for row in make_rows("apache/kafka", 40)]
    sample = select_feasibility_sample(rows)
    positions = [rows.index(row) for row in sample]
    assert len(sample) == 10
    assert positions == sorted(positions)
