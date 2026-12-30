"""Download each Apache repository in turn and save its commits' diffs and bug history."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from git import Repo

from app.core.codebert_chunk_planning import MODEL_ID, MODEL_REVISION
from app.ml.apachejit_dataset import load_apachejit, select_training_subset
from app.ml.commit_preparation import prepare_repository, read_prepared, write_prepared


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "datasets/raw/apachejit/apachejit_total.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--clone-dir", type=Path, required=True, help="temporary space for one repository at a time")
    parser.add_argument("--per-repository", type=int, default=500)
    parser.add_argument("--repositories", nargs="*", help="only these, such as apache/zookeeper")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, use_fast=True)
    subset = select_training_subset(load_apachejit(args.dataset), args.per_repository)
    args.clone_dir.mkdir(parents=True, exist_ok=True)
    for name, commits in subset.groupby("repository"):
        if args.repositories and name not in args.repositories:
            continue
        slug = name.split("/")[1]
        output = args.output_dir / f"{slug}.jsonl.gz"
        if output.exists():
            print(f"{name}: already done", flush=True)
            continue
        clone = args.clone_dir / f"{slug}.git"
        shutil.rmtree(clone, ignore_errors=True)
        print(f"{name}: downloading", flush=True)
        subprocess.run(
            ["git", "clone", "--quiet", "--bare", f"https://github.com/{name}.git", str(clone)], check=True
        )
        rows = commits[["project", "commit_id"]].to_dict("records")
        with Repo(clone) as repository:
            write_prepared(output, prepare_repository(repository, rows, tokenizer))
        shutil.rmtree(clone, ignore_errors=True)
        print(f"{name}: {dict(Counter(row['status'] for row in read_prepared(output)))}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
