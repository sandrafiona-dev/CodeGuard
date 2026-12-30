"""Read-only schema and integrity report for the official ApacheJIT CSVs."""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[2] / "datasets" / "raw" / "apachejit"
FILES = (
    "apachejit_total.csv",
    "apachejit_train.csv",
    "apachejit_test_large.csv",
    "apachejit_test_small.csv",
)
HASH_RE = re.compile(r"^[0-9a-fA-F]{40}$")
MISSING = {"", "na", "n/a", "null", "none", "nan"}


def inferred_type(values: list[str]) -> str:
    present = [v.strip() for v in values if v.strip().lower() not in MISSING]
    if not present:
        return "empty"
    if all(v.lower() in {"true", "false"} for v in present):
        return "boolean"
    try:
        for value in present:
            int(value)
        return "integer"
    except ValueError:
        pass
    try:
        for value in present:
            float(value)
        return "float"
    except ValueError:
        return "string"


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No CSV header: {path}")
        return reader.fieldnames, list(reader)


def main() -> int:
    datasets: dict[str, tuple[list[str], list[dict[str, str]]]] = {}
    for filename in FILES:
        path = DATA_DIR / filename
        if not path.is_file():
            print(f"MISSING FILE: {path}")
            return 2
        fields, rows = read_csv(path)
        datasets[filename] = (fields, rows)
        print(f"\n## {filename}")
        print(f"bytes={path.stat().st_size} rows={len(rows)} columns={len(fields)}")
        print("columns/types=" + ", ".join(
            f"{field}:{inferred_type([row.get(field, '') or '' for row in rows])}"
            for field in fields
        ))
        missing = {
            field: sum((row.get(field) or "").strip().lower() in MISSING for row in rows)
            for field in fields
        }
        print("missing=" + repr({k: v for k, v in missing.items() if v}))
        full_rows = [tuple(row.get(field, "") for field in fields) for row in rows]
        print(f"duplicate_full_rows={len(rows) - len(set(full_rows))}")

        lower_fields = {field.lower(): field for field in fields}
        hash_field = next((lower_fields[k] for k in ("commit_id", "commit", "commit_hash", "sha") if k in lower_fields), None)
        project_field = next((lower_fields[k] for k in ("project", "project_name", "repository") if k in lower_fields), None)
        label_field = next((lower_fields[k] for k in ("buggy", "label", "defect") if k in lower_fields), None)
        print(f"identified_fields project={project_field!r} commit={hash_field!r} label={label_field!r}")
        if hash_field and project_field:
            pairs = [(row.get(project_field, "").strip(), row.get(hash_field, "").strip().lower()) for row in rows]
            counts = Counter(pairs)
            print(f"duplicate_project_commit_pairs={sum(n - 1 for n in counts.values() if n > 1)}")
            invalid = [h for _, h in pairs if not HASH_RE.fullmatch(h)]
            print(f"invalid_commit_hashes={len(invalid)} examples={invalid[:5]}")
        if label_field:
            print("label_distribution=" + repr(dict(Counter((row.get(label_field) or "").strip() for row in rows))))

    total_name = "apachejit_total.csv"
    total_fields, total_rows = datasets[total_name]
    lower = {field.lower(): field for field in total_fields}
    hash_field = next((lower[k] for k in ("commit_id", "commit", "commit_hash", "sha") if k in lower), None)
    project_field = next((lower[k] for k in ("project", "project_name", "repository") if k in lower), None)
    if not hash_field or not project_field:
        print("OVERLAP CHECK unavailable: project and commit columns not identified")
        return 3
    total_pairs = {(r[project_field].strip(), r[hash_field].strip().lower()) for r in total_rows}
    for name in FILES[1:]:
        _, rows = datasets[name]
        pairs = [(r[project_field].strip(), r[hash_field].strip().lower()) for r in rows]
        in_total = sum(pair in total_pairs for pair in pairs)
        unique = len(set(pairs))
        print(f"overlap {name}: rows_in_total={in_total}/{len(rows)} unique_pairs={unique} duplicate_pairs={len(pairs)-unique}")
    pair_sets = {
        name: {(r[project_field].strip(), r[hash_field].strip().lower()) for r in datasets[name][1]}
        for name in FILES
    }
    for left, right in ((FILES[1], FILES[2]), (FILES[1], FILES[3]), (FILES[3], FILES[2])):
        print(f"overlap {left} vs {right}: shared_pairs={len(pair_sets[left] & pair_sets[right])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
