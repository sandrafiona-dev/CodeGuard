"""Run CodeBERT on prepared commits. Saves the vectors and a small bug history table."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.codebert_chunk_planning import MODEL_ID, MODEL_REVISION
from app.ml.commit_embeddings import embed_commits, save_embeddings
from app.ml.commit_preparation import read_prepared


HISTORY_FIELDS = ("project", "commit_id", "status", "cut", "earlier_fixes_average", "earlier_fixes_highest")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--allow-cpu", action="store_true", help="run without a GPU, which is much slower")
    args = parser.parse_args()

    import torch
    from transformers import AutoModel

    if not torch.cuda.is_available() and not args.allow_cpu:
        parser.error("no GPU found; turn on the GPU accelerator, or pass --allow-cpu")
    rows = [row for path in sorted(args.prepared_dir.glob("*.jsonl.gz")) for row in read_prepared(path)]
    if not rows:
        parser.error(f"no prepared commits in {args.prepared_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "bug_history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION, add_pooling_layer=False)
    result = embed_commits(model.eval().to(device), rows, args.batch_size)
    save_embeddings(args.output_dir / "commit_embeddings.npz", result)
    print(f"commits={len(rows)} embedded={len(result['commit_id'])} output={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
