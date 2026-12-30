# CodeGuard: Explainable Software Defect Prediction Using Code Embeddings and Historical Metrics

CodeGuard is a research-oriented software defect prediction system designed to identify defect-prone commits by combining semantic representations of Java code changes (CodeBERT embeddings) with historical/change-level software metrics, served through a FastAPI backend with LightGBM classification (metrics-only model so far) and planned SHAP explainability.

> **Project status:** Active development. The FastAPI repository-analysis service, ApacheJIT Stage 1 extraction, Stage 2 deterministic CodeBERT chunk planning, and Stage 3 controlled inference *preparation and validation* pipeline are implemented and tested (latest verified test result: **183 passed, 2 skipped**). A **metrics-only LightGBM model** is trained and evaluated across projects (see [Results so far](#results-so-far)). Embedding generation, the combined model, probability calibration, SHAP explanations, and the frontend UI have **not** been executed or completed yet.

---

## 1. Project Overview

CodeGuard implements a staged, reproducible pipeline for just-in-time (JIT) commit-level defect prediction on Apache Java repositories benchmarked in the ApacheJIT dataset. The repository currently contains:

- A validated **FastAPI backend** with strict repository-path allowlisting, Git metadata validation, commit/first-parent resolution, and changed-file/Java line-count metrics.
- A **deterministic data-preparation pipeline** covering ApacheJIT schema validation, repository-to-commit mapping verification, Stage 1 Java change extraction, and Stage 2 tokenizer-only CodeBERT chunk planning.
- A **Stage 3 controlled CPU inference pipeline** with manifest/digest verification, RAM guards, checkpointing/resume logic, and unit tests using synthetic fixtures—ready for controlled execution, with no generated embedding artifacts produced or committed yet.

---

## 2. Problem Statement

Just-in-time defect prediction aims to flag commits likely to introduce defects early in the software development lifecycle. Traditional models rely primarily on tabular process and change metrics (e.g., lines added/deleted, entropy, developer experience), which capture *how much* changed but miss the *semantic meaning* of the code diff. Conversely, black-box neural models are difficult for developers to trust without transparent feature attributions.

CodeGuard is designed to address this gap by combining frozen semantic representations of Java diffs with historical commit metrics, with planned SHAP explainability to attribute predictions to interpretable features.

---

## 3. Objectives

1. **Validate and map real-world defect data** from ApacheJIT to exact, verifiable public Apache Git commit SHAs and Java diffs.
2. **Preserve strict reproducibility and data integrity** through deterministic sampling, SHA-256 content digests, pinned model/tokenizer revisions, and separation of defect labels from extraction/tokenization manifests.
3. **Prepare leakage-free, bounded CodeBERT inputs** for Java changes within the 512-token sequence limit using deterministic hunk/line/token chunking with overlap.
4. **Build a secure, testable analysis backend** that restricts Git access to an allowlisted root directory and sanitizes validation/application error responses.
5. **Integrate hybrid defect modeling and explainability** *(planned)* by combining CodeBERT commit embeddings with historical metrics in LightGBM, evaluating with calibration, and explaining predictions with SHAP.

---

## 4. Architecture and Workflow

```text
ApacheJIT CSVs (local only, excluded from Git)
          │
          ▼
[Step 8] Schema & Integrity Validation (implemented)
          │
          ▼
[Step 9] Stratified 150-Commit Sample & Repo Mapping (implemented; verbatim sample/results CSVs kept local)
          │  (15 Apache projects -> 13 public ASF GitHub repos;
          │   hadoop/hadoop-hdfs/hadoop-mapreduce -> apache/hadoop)
          ▼
[Step 10 - Stage 1] Java Change Extraction & SHA-256 Manifests (implemented)
          │  (150/150 commits, 839 changed Java file records)
          ▼
[Step 10 - Stage 2] Deterministic CodeBERT Chunk Planning (implemented)
          │  (microsoft/codebert-base @ pinned rev, max 512 tokens, 64 overlap;
          │   144 commits / 2,256 chunks planned, 6 chunk_limit_exceeded)
          ▼
[Step 10 - Stage 3] Controlled Frozen CPU Embedding Pipeline (prepared; not run)
          │  (manifest/tokenizer/repo verification, RAM guard, checkpoints)
          ▼
[Metrics-only model implemented; combined model, calibration & SHAP planned]
          │
          ▼
FastAPI Backend (implemented for repository analysis; model_loaded = false)
          │
          ▼
[Planned] Frontend Web UI
```

---

## 5. Technologies Used

### Implemented & Verified
- **Language / Runtime:** Python (tested on Python 3.11)
- **Web API:** FastAPI, Uvicorn, Pydantic v2
- **Git & Diff Inspection:** GitPython (`git` CLI under hardened, allowlisted environment settings)
- **Tokenization / Model Interface:** Hugging Face `transformers`, `tokenizers`, `huggingface_hub` targeting `microsoft/codebert-base` (pinned revision `3b0952feddeffad0063f274080e3c23d75e7eb39`)
- **Numerical & Data Utilities:** NumPy, pandas, Python `csv` / `hashlib`
- **Tabular Modeling & Metrics:** `lightgbm`, `scikit-learn` (metrics-only model)
- **Testing:** `pytest` (with `httpx` / FastAPI `TestClient`)

### Pinned Dependencies for Planned Pipeline Components
Listed in `backend/requirements.txt` but **not yet wired into completed training/serving workflows**:
- **Deep Learning Inference:** PyTorch (`torch==2.14.1+cpu`, used by the Stage 3 loader once executed)
- **Explainability:** `shap`

---

## 6. Repository Structure

```text
CodeGuard/
├── .gitignore                         # Excludes venvs, caches, raw data, secrets, models, embeddings
├── README.md                          # Project overview and usage documentation
├── backend/
│   ├── main.py                        # Uvicorn entry point re-exporting app
│   ├── requirements.txt               # Full pinned backend + broader ML stack dependencies
│   ├── requirements-stage2-tokenization.txt  # Minimal tokenizer-only dependencies (Stage 2)
│   ├── app/
│   │   ├── main.py                    # FastAPI app factory, CORS, routes, error handlers
│   │   ├── api/routes/
│   │   │   ├── health.py              # GET /health and GET /api/v1/info
│   │   │   └── repository_analysis.py # POST /api/v1/repositories/analyze
│   │   ├── core/
│   │   │   ├── config.py              # Environment-based Settings dataclass
│   │   │   ├── exceptions.py          # Domain exception types
│   │   │   ├── exception_handlers.py  # Sanitized JSON error responses
│   │   │   ├── logging_config.py      # stdout logging configuration
│   │   │   ├── repository_paths.py    # Allowlisted root path resolution
│   │   │   ├── repository_access.py   # Safe Git metadata/commit validation
│   │   │   ├── change_metrics.py      # Changed-file and Java line-count metrics
│   │   │   ├── java_change_extraction.py     # Stage 1 Java change extraction core
│   │   │   ├── java_change_serialization.py  # Exact diff/source verification & serialization
│   │   │   └── codebert_chunk_planning.py    # Stage 2 deterministic chunk planner
│   │   ├── ml/
│   │   │   ├── apachejit_dataset.py   # Dataset loading, repository groups, Step 9 sample selection
│   │   │   ├── evaluation.py          # Cross-project and later-commits evaluation
│   │   │   └── metrics_model.py       # Metrics-only LightGBM model, size baseline, save/load
│   │   ├── schemas/
│   │   │   ├── common.py              # Health and API info schemas
│   │   │   └── project.py             # Request/response schemas for repo analysis
│   │   └── services/
│   │       ├── repository_analysis.py        # Orchestrates repo analysis endpoint
│   │       ├── apachejit_extraction.py       # Stage 1 manifest generation service
│   │       ├── apachejit_chunk_planning.py   # Stage 2 tokenizer/plan runner service
│   │       └── codebert_embedding_generation.py # Stage 3 validation, inference & checkpointing
│   ├── scripts/
│   │   ├── inspect_apachejit.py       # Read-only ApacheJIT CSV validator
│   │   ├── create_apachejit_sample.py # Recreates the local Step 9 sample and mapping files
│   │   ├── train_metrics_model.py     # Evaluates, trains and saves the metrics-only model
│   │   ├── extract_apachejit_sample.py       # Stage 1 runner for Step 9 150-row sample
│   │   ├── plan_apachejit_chunks.py   # Stage 2 tokenizer-only chunk planner CLI
│   │   ├── generate_codebert_embeddings.py   # Stage 3 preflight/input validation CLI (no model load)
│   │   └── run_codebert_embeddings.py # Stage 3 explicit opt-in (--execute) CPU inference CLI
│   └── tests/                         # 17 test modules (latest verified result: 183 passed, 2 skipped)
├── datasets/
│   ├── raw/                           # Excluded from repository (download ApacheJIT locally)
│   └── processed/                     # Publication-intended manifests vs. excluded/local artifacts:
│       ├── step10_stage1_commit_manifest.csv  # Intended for publication (commit IDs, statuses, counts)
│       ├── step10_stage1_file_manifest.csv    # Intended for publication (file paths, blob IDs, SHA-256 digests)
│       ├── step10_stage2_chunk_plan_v1.csv    # Intended for publication (chunk plan metadata & digests)
│       └── step10_stage2_chunks_v1.csv        # Intended for publication (chunk boundaries, token counts, digests)
│       # Excluded from the initial public release (kept local only):
│       # - step9_sample_commits.csv (verbatim ApacheJIT subset; redistribution rights unresolved)
│       # - step9_commit_results.csv (contains verbatim ApacheJIT columns; redistribution rights unresolved)
│       # Generated locally when executed (ignored by .gitignore):
│       # - step10_stage3_embeddings_v1/ (not yet generated)
├── results/                           # Scores written by train_metrics_model.py
└── docs/
    ├── apachejit_dataset_assessment.md       # Step 8 acquisition, schema & checksum validation
    └── step9_repository_mapping_feasibility.md # Step 9 150-commit mapping & diff feasibility
```

*(Planned future directories such as `frontend/`, `models/`, and `notebooks/` are omitted from the tree above because they do not contain tracked project files yet; see Section 13.)*

---

## 7. Current Implementation Status

| Component | Status | Notes |
| :--- | :--- | :--- |
| FastAPI core, health, info & CORS | **Implemented** | `GET /`, `GET /health`, `GET /api/v1/info` (`model_loaded: false`) |
| Secure repository analysis endpoint | **Implemented** | `POST /api/v1/repositories/analyze` with allowlisted root, Git metadata checks & sanitized errors |
| Step 8: ApacheJIT schema/checksum validation | **Implemented** | Validated 4 CSVs (106,674 total rows, 0 missing cells, 0 malformed SHAs) |
| Step 9: 150-commit feasibility mapping | **Implemented** | 150/150 commits resolved across 13 public Apache repos with usable Java diffs; verbatim sample/results CSVs kept local |
| Step 10 Stage 1: Java change extraction | **Implemented** | 150/150 commits succeeded; 839 Java file records with SHA-256 digests |
| Step 10 Stage 2: CodeBERT chunk planning | **Implemented** | 144/150 commits planned (2,256 chunks); 6 excluded (`chunk_limit_exceeded`) |
| Step 10 Stage 3: Controlled CPU inference pipeline | **Prepared (not run)** | Preflight validation, local model/tokenizer checks, RAM guard, checkpoint/resume implemented and unit-tested; **no embeddings generated yet** |
| Automated backend test suite | **Passing** | Latest verified test result: `183 passed, 2 skipped` |
| Embedding generation artifacts | **Not completed** | `datasets/processed/step10_stage3_embeddings_v1/` not present |
| Metrics-only LightGBM model | **Implemented** | Trained and tested across 13 repositories; see [Results so far](#results-so-far) |
| Combined LightGBM model & calibration | **Planned** | Needs the CodeBERT embeddings |
| SHAP explainability | **Planned** | Not yet implemented or executed |
| Final evaluation & ablation | **Planned** | Only the metrics-only scores exist so far |
| Defect prediction API integration | **Planned** | `/api/v1/info` currently reports `model_loaded: false` |
| Frontend web interface | **Planned** | Not yet created |

---

### Results so far

Metrics-only LightGBM, tested on one repository at a time after training on the other 12. Each number is the plain average over 13 repositories, at a fixed 0.5 threshold with untuned settings. Per-repository scores are in [`results/`](results/).

| Model | ROC-AUC | Precision | Recall | F1 | MCC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Size baseline (lines changed only) | 0.760 | 0.550 | 0.712 | 0.603 | 0.356 |
| **Metrics-only LightGBM** | **0.842** | 0.640 | 0.746 | 0.682 | 0.490 |
| Size baseline, later commits only | 0.771 | 0.466 | 0.756 | 0.547 | 0.343 |
| Metrics-only LightGBM, later commits only | 0.844 | 0.509 | 0.820 | 0.611 | 0.438 |

- **Later commits only** is a stricter check: train on other repositories' commits before 1 January 2016, test on commits from that date onwards.
- `apache/hadoop-hdfs` and `apache/hadoop-mapreduce` count as one repository, because they share the Hadoop code. The 11,964 `apache/hadoop` rows are left out, because every one is labeled clean. That leaves 94,710 commits.
- F1 and precision depend on how many buggy commits a repository has, so do not compare them between projects or between the two test setups. For example, F1 is lowest for `apache/camel`, where only 14% of commits are buggy.

Reproduce it from the repository root (about 25 seconds on 4 CPU cores; close other heavy programs, as it slows down a lot when the CPU is shared):

```bash
python backend/scripts/train_metrics_model.py
```

This rewrites `results/` and saves the model to `models/` (not committed).

---

## 8. Dataset Source and Attribution

CodeGuard uses the **ApacheJIT** dataset:

- **Official Zenodo record:** [Zenodo 5907002](https://zenodo.org/records/5907002) — DOI: [10.5281/zenodo.5907002](https://doi.org/10.5281/zenodo.5907002)
- **Updated replication record:** Zenodo record `5907847` (linked from the official record; contains the four published CSVs)
- **Upstream project:** [hosseinkshvrz/apachejit](https://github.com/hosseinkshvrz/apachejit)
- **Coverage:** `106,674` commits across `15` Apache Java project identifiers (`28,239` `buggy=True`, `78,435` `buggy=False`), with `18` columns (40-char commit SHA, project, `buggy`, `fix`, `year`, `author_date`, and change/author metrics).

**Redistribution and licensing status:** Raw ApacheJIT CSV files (`datasets/raw/`) are **not** included in this repository. In addition, the two Step 9 files that copy verbatim ApacheJIT columns (`step9_sample_commits.csv` and `step9_commit_results.csv`) are excluded from the initial public release because no dataset license has been established: the inspected Zenodo record leaves the Rights/License field blank, and the upstream repository does not specify a dataset license. Check with the dataset authors before redistributing raw or verbatim derived files. See [docs/apachejit_dataset_assessment.md](docs/apachejit_dataset_assessment.md) and [docs/step9_repository_mapping_feasibility.md](docs/step9_repository_mapping_feasibility.md) for validation and methodology notes.

---

## 9. Dataset Download and Reproduction Instructions

> **Only want to train the metrics-only model?** You need just one file (about 16 MB), [`apachejit_total.csv`](https://zenodo.org/records/5907002/files/apachejit_total.csv?download=1), saved as `datasets/raw/apachejit/apachejit_total.csv`. The steps below are for the full pipeline.

1. Download the replication archive from the official Zenodo record (`5907002` / linked update `5907847`).
2. Extract the four CSV files into `datasets/raw/apachejit/` without modifying their contents:
   - `apachejit_total.csv` (`16,467,692` bytes; expected MD5: `98e102741020b3b13798d1e10a350689`)
   - `apachejit_train.csv` (`7,038,900` bytes; expected MD5: `b744138eadb6efa8822ff2e2038702ad`)
   - `apachejit_test_large.csv` (`4,689,193` bytes; no published checksum on the inspected Zenodo listing)
   - `apachejit_test_small.csv` (`1,167,149` bytes; no published checksum on the inspected Zenodo listing)
3. Verify schema, integrity, hashes, and split overlaps (read-only) from the repository root:

   **Windows (PowerShell):**
   ```powershell
   python backend\scripts\inspect_apachejit.py
   ```

   **Linux / macOS (Bash):**
   ```bash
   python backend/scripts/inspect_apachejit.py
   ```

4. **Repository-backed pipeline stages** require bare/local clones of the mapped public Apache GitHub repositories under a single allowlisted directory configured via `CODEGUARD_REPOSITORY_ROOT` (note that `apache/hadoop`, `apache/hadoop-hdfs`, and `apache/hadoop-mapreduce` all map to `apache/hadoop`). Stage 1 also needs two local Step 9 files, which `create_apachejit_sample.py` recreates from `apachejit_total.csv` (`seed=20261221`). They copy ApacheJIT columns, so they are not committed.

   **Windows (PowerShell):**
   ```powershell
   # Step 9 sample and repository mapping
   python backend\scripts\create_apachejit_sample.py

   # Stage 1 extraction (requires local Step 9 sample & mapping CSVs)
   python backend\scripts\extract_apachejit_sample.py --repository-root "C:\path\to\apache-repos" --overwrite

   # Stage 2 chunk planning (requires local pinned microsoft/codebert-base tokenizer snapshot)
   python backend\scripts\plan_apachejit_chunks.py --repository-root "C:\path\to\apache-repos" --overwrite

   # Stage 3 preflight validation (does NOT load model weights or run inference)
   python backend\scripts\generate_codebert_embeddings.py
   ```

   **Linux / macOS (Bash):**
   ```bash
   # Step 9 sample and repository mapping
   python backend/scripts/create_apachejit_sample.py

   # Stage 1 extraction (requires local Step 9 sample & mapping CSVs)
   python backend/scripts/extract_apachejit_sample.py --repository-root /path/to/apache-repos --overwrite

   # Stage 2 chunk planning (requires local pinned microsoft/codebert-base tokenizer snapshot)
   python backend/scripts/plan_apachejit_chunks.py --repository-root /path/to/apache-repos --overwrite

   # Stage 3 preflight validation (does NOT load model weights or run inference)
   python backend/scripts/generate_codebert_embeddings.py
   ```

   - **Note on Stage 3 controlled inference:** Running `run_codebert_embeddings.py` requires additional CLI arguments, including model and tokenizer paths, explicit opt-in (`--execute`), local pinned model/tokenizer snapshots matching revision `3b0952feddeffad0063f274080e3c23d75e7eb39`, and at least 3 GiB of available physical RAM. Consult `python backend/scripts/run_codebert_embeddings.py --help` before execution to identify all required arguments. Do not run it unless you intentionally want to execute local CPU inference.

---

## 10. Installation and Setup

### Prerequisites
- Python 3.11+
- Git CLI available on `PATH`

### Virtual Environment and Dependencies

From the repository root:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS (Bash):**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Choose the dependency file that matches your goal:

- **Full environment (`backend/requirements.txt`):** Installs the FastAPI backend dependencies together with the **broader ML stack** (PyTorch CPU, LightGBM, scikit-learn, SciPy, pandas, SHAP, Transformers, etc.), which is significantly larger to download and install.
  ```bash
  pip install -r backend/requirements.txt
  ```
- **Tokenizer-only environment (`backend/requirements-stage2-tokenization.txt`):** Lightweight option if you only want to reproduce Stage 2 tokenizer-only chunk planning without installing PyTorch, LightGBM, or SHAP.
  ```bash
  pip install -r backend/requirements-stage2-tokenization.txt
  ```

### Environment Variables
| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `ENVIRONMENT` | Reported runtime environment name | `development` |
| `CODEGUARD_REPOSITORY_ROOT` | Allowlisted root directory for local Git repository analysis | unset (required for repo analysis) |
| `CORS_ORIGINS` | Comma-separated allowed frontend origins | `http://localhost:5173,http://127.0.0.1:5173` |
| `CODEGUARD_TOKENIZER_DIR` | Optional path to local pinned CodeBERT tokenizer snapshot for tests | OS user local AppData path (skipped if absent) |

---

## 11. Running the Backend

Start the FastAPI development server from the `backend/` directory with `CODEGUARD_REPOSITORY_ROOT` set to your allowlisted repository directory:

**Windows (PowerShell):**
```powershell
Set-Location backend
$env:CODEGUARD_REPOSITORY_ROOT = "C:\path\to\allowed\repos"
uvicorn main:app --reload
```

**Linux / macOS (Bash):**
```bash
cd backend
export CODEGUARD_REPOSITORY_ROOT="/path/to/allowed/repos"
uvicorn main:app --reload
```

Available endpoints:
- `GET /` — basic service status and links
- `GET /health` — health check (`status`, `application`, `version`, `environment`)
- `GET /api/v1/info` — API metadata (currently returns `model_loaded: false`)
- `POST /api/v1/repositories/analyze` — analyze a local Git repository inside `CODEGUARD_REPOSITORY_ROOT`
  - Request body:
    ```json
    {
      "repository_path": "relative/path/to/repo",
      "commit_hash": null
    }
    ```
  - Interactive OpenAPI docs: `/docs` and `/redoc`

---

## 12. Running Tests

From the repository root (with the virtual environment activated):

**Windows (PowerShell):**
```powershell
pytest backend\tests
```
If Windows restricts access to the default temp directory, pass an explicit writable `--basetemp`:
```powershell
pytest backend\tests --basetemp=.pytest-tmp
```

**Linux / macOS (Bash):**
```bash
pytest backend/tests
```
With an explicit writable `--basetemp` (if needed):
```bash
pytest backend/tests --basetemp=.pytest-tmp
```

**Latest verified test result:** **`183 passed, 2 skipped`** (with 1 non-blocking `StarletteDeprecationWarning` regarding `httpx` / `httpx2` in `TestClient`).

---

## 13. Planned Work

- Execute controlled Stage 3 frozen CPU CodeBERT embedding generation on the validated 144-commit / 2,256-chunk scope.
- Scale extraction and chunk planning beyond the initial 150-commit feasibility sample while preserving leak-free train/test separation.
- Train the embeddings-only and hybrid **LightGBM** models and compare them with the metrics-only model on the same commits.
- Apply **probability calibration** and report comprehensive defect-prediction evaluation metrics.
- Integrate **SHAP** explanations for global and commit-level feature attributions.
- Wire trained artifacts and prediction endpoints into the FastAPI backend (`model_loaded: true`).
- Populate planned repository directories as development advances:
  - `frontend/` — web dashboard for commit analysis and SHAP explanations
  - `models/` — local storage for trained models and checkpoints (binaries excluded by `.gitignore`)
  - `notebooks/` — exploratory analysis and evaluation notebooks

---

## 14. Limitations

- **Feasibility sample scope:** Current processed manifests cover a deterministic **150-commit stratified sample** (not the full 106,674-row dataset and not representative of ApacheJIT's natural class balance).
- **Apache Hadoop labels:** In `apachejit_total.csv`, all `11,964` rows for `apache/hadoop` are labeled `buggy=False`; `apache/hadoop-hdfs` and `apache/hadoop-mapreduce` supply buggy examples within the same monorepo.
- **Stage 2 exclusions:** `6` of the `150` sampled commits exceed the configured chunk limit and are explicitly excluded from Stage 3 planning.
- **Upstream label noise:** ApacheJIT `buggy` labels are used as published; commit resolution verifies availability, not SZZ ground-truth correctness.
- **Only the metrics-only model is evaluated:** No embeddings, combined model, calibrated probabilities, or SHAP explanations exist yet. The model's output is a risk score, not a calibrated probability.
- **Windows default paths:** `backend/scripts/run_codebert_embeddings.py` defaults model/tokenizer paths to a Windows `AppData\Local` layout under `Path.home()`; pass `--model-dir` and `--tokenizer-dir` explicitly on other platforms.
- **Unresolved upstream dataset license:** ApacheJIT's Zenodo record omits a license field; raw CSVs and verbatim Step 9 sample/results CSVs are excluded from the initial public release until reuse rights are clarified.

---

## 15. License and Acknowledgements

- **Repository license:** *Not yet selected.* A `LICENSE` file has not been added to this repository yet.
- **Acknowledgements:**
  - [ApacheJIT](https://doi.org/10.5281/zenodo.5907002) dataset authors (`hosseinkshvrz/apachejit`)
  - The Apache Software Foundation (public Git repositories used for commit verification)
  - Microsoft Research for **CodeBERT** (`microsoft/codebert-base`)
  - Maintainers of FastAPI, GitPython, Hugging Face Transformers, LightGBM, scikit-learn, and SHAP
