"""Every script must start from the repository root exactly as the README shows."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "script",
    [
        "create_apachejit_sample.py",
        "extract_apachejit_sample.py",
        "plan_apachejit_chunks.py",
        "generate_codebert_embeddings.py",
        "run_codebert_embeddings.py",
        "train_metrics_model.py",
        "prepare_commits.py",
        "embed_commits.py",
    ],
)
def test_script_help_works_without_pythonpath(script):
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, str(Path("backend") / "scripts" / script), "--help"],
        cwd=ROOT, env=environment, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout
