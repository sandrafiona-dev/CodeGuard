"""Run frozen CodeBERT over prepared commits and save one vector per commit."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.services.codebert_embedding_generation import aggregate_commit_vectors, aggregate_file_vectors


# Two common ways to summarise a chunk. "first_token" is the project's original
# choice. "mean_token" is saved as well, so trying it later needs no new GPU run.
VECTOR_KINDS = ("first_token", "mean_token")
PADDING_ID = 1


def _chunk_vectors(model, chunks: list[list[int]], batch_size: int) -> dict[str, np.ndarray]:
    import torch

    device = next(model.parameters()).device
    # Similar lengths go together, so little time is spent on padding.
    order = sorted(range(len(chunks)), key=lambda index: len(chunks[index]))
    vectors = {kind: [None] * len(chunks) for kind in VECTOR_KINDS}
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            longest = max(len(chunks[index]) for index in batch)
            ids = torch.full((len(batch), longest), PADDING_ID, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for line, index in enumerate(batch):
                ids[line, : len(chunks[index])] = torch.tensor(chunks[index])
                mask[line, : len(chunks[index])] = 1
            ids, mask = ids.to(device), mask.to(device)
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
            weights = mask.unsqueeze(-1).float()
            summaries = {
                "first_token": hidden[:, 0],
                "mean_token": (hidden * weights).sum(dim=1) / weights.sum(dim=1),
            }
            for kind, values in summaries.items():
                for index, vector in zip(batch, values.cpu().numpy()):
                    vectors[kind][index] = vector
            if (start // batch_size) % 100 == 0:
                print(f"chunks {start + len(batch)} of {len(chunks)}", flush=True)
    return vectors


def _commit_vector(files: list[list[np.ndarray]]) -> np.ndarray:
    """Average chunks into files, then files into the commit, so a long file does not dominate."""
    size = len(files[0][0])
    file_vectors = [
        aggregate_file_vectors(chunks, expected_chunk_count=len(chunks), dimension=size) for chunks in files
    ]
    return aggregate_commit_vectors(file_vectors, expected_file_count=len(files), dimension=size)


def embed_commits(model, rows: list[dict], batch_size: int = 32) -> dict[str, np.ndarray]:
    """Return commit ids, projects and both kinds of vector, in matching order."""
    rows = [row for row in rows if row["files"]]
    chunks = [chunk for row in rows for chunks in row["files"] for chunk in chunks]
    vectors = _chunk_vectors(model, chunks, batch_size)
    result = {
        "commit_id": np.array([row["commit_id"] for row in rows]),
        "project": np.array([row["project"] for row in rows]),
    }
    for kind in VECTOR_KINDS:
        remaining = iter(vectors[kind])
        result[kind] = np.stack(
            [_commit_vector([[next(remaining) for _ in chunks] for chunks in row["files"]]) for row in rows]
        )
    return result


def save_embeddings(path: str | Path, result: dict[str, np.ndarray]) -> None:
    """Save as 16-bit numbers, which halves the download and keeps enough precision."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    small = {name: value.astype(np.float16) if name in VECTOR_KINDS else value for name, value in result.items()}
    np.savez_compressed(path, **small)


def load_embeddings(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as stored:
        return {name: stored[name].astype(np.float32) if name in VECTOR_KINDS else stored[name] for name in stored}
