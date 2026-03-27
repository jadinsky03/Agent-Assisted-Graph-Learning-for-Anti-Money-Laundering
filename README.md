# Co-Investigator AML

An agentic framework for accelerating compliant Suspicious Activity Report (SAR) narrative drafting with human-in-the-loop review. Built as a research prototype to investigate how ML-detected risk signals from transaction graph models can be turned into draft SAR narratives by an LLM agent, with compliance verification before a human analyst approves the final report.

**This submitted prototype is intended to be run with `LLM_PROVIDER=mock`.** Mock mode produces deterministic, schema-valid SAR drafts without any external API calls or credentials. The OpenAI mode used during my own project evaluation is retained in the codebase but is not part of the documented external usage workflow.

---

## System Overview

The system has two distinct layers that can be operated independently.

### Detection Layer (`services/aml-ml`)

A Python-based machine learning service that scores financial transactions for AML risk. It trains and serves tabular models (Random Forest, XGBoost, LightGBM) and graph neural networks (GraphSAGE, GIN, PNA) on public AML benchmark datasets (SAML-D, AMLWorld, AMLsim). The output is a list of `RiskSignal` objects — scored, ranked alerts with feature explanations — written as JSON.

**Does not call any external LLM. No API key is needed to run the detection layer.**

### Interpretation Layer (`apps/api` and `packages/`)

A Node.js/TypeScript API server that takes `RiskSignal` output from the detection layer, assembles cases, generates SAR narrative drafts, runs a deterministic compliance verifier, and manages a human review workflow. In mock mode the narrative generation step is handled by a built-in client that requires no API key.

### High-Level Pipeline

```
Detection layer (aml-ml):
  Raw CSV → prepare → train GNN/tabular → infer → RiskSignal JSONL

Interpretation layer (API + agents):
  RiskSignal JSONL → assemble Cases → draft SAR → verify → human review → final SAR
```

---

## Repository Structure

```
co-investigator-aml/
├── apps/
│   └── api/                  # Fastify REST API (port 3001) — main entry point
│       ├── src/
│       │   ├── index.ts      # Server startup
│       │   └── caseRoutes.ts # Case management endpoints
│       └── data/             # Runtime artefacts written here (not tracked)
│           └── cases/        # Cases, drafts, verifier reports, reviews
├── packages/
│   ├── agents/               # Agent orchestration (CaseAssembler, SARWriter, SARVerifier)
│   ├── tools/
│   │   └── llm/              # LLM client factory (mock / openai)
│   └── schemas/              # Zod schemas shared across packages
├── services/
│   └── aml-ml/               # Python ML training + scoring service (port 4004)
├── data/
│   ├── datasets/             # Raw + processed AML datasets (not tracked)
│   ├── models/               # Trained model checkpoints (not tracked)
│   └── experiments/          # Experiment outputs (not tracked)
├── docs/                     # Architecture and runbook documentation
├── eval/                     # Evaluation scripts and metrics
├── scripts/                  # Utility scripts
├── .env.example              # Template — copy to apps/api/.env to configure
└── apps/api/.env             # Runtime config (not tracked)
```

---

## Large Artefacts via GitHub Releases

Processed datasets and trained model checkpoints **are not stored in the Git repository** due to GitHub's 100 MB per-file hard limit. They are distributed as release assets attached to the [GitHub Release](https://github.com/jadinsky03/Agent-Assisted-Graph-Learning-for-Anti-Money-Laundering/releases).

### What is provided as release assets

| Archive | Contents | Extract to |
|---|---|---|
| `samld_processed_bundle.zip` | SAML-D processed graph, transactions, splits, accounts, labels | repo root |
| `amlworld_li_small_processed_bundle.zip` | AMLWorld LI-Small processed graph, transactions, splits, accounts, labels | repo root |
| `amlsim_processed_bundle.zip` | AMLSim processed graph, transactions, splits, accounts, labels | repo root |

Each archive preserves the full path from the repository root. After extraction the following directories are restored:

```
data/datasets/saml-d/processed/
data/datasets/amlworld/processed/LI-Small/
data/datasets/amlsim/processed/
```

### How to obtain and extract

1. Go to the [Releases page](https://github.com/jadinsky03/Agent-Assisted-Graph-Learning-for-Anti-Money-Laundering/releases)
2. Download the relevant bundles for the datasets you intend to use
3. Extract each archive **at the repository root**:

```bash
# From the repository root
unzip samld_processed_bundle.zip
unzip amlworld_li_small_processed_bundle.zip
unzip amlsim_processed_bundle.zip
```

> **Note:** The `data/datasets/*/raw/` directories are not distributed. Raw source files must be obtained directly from the original dataset authors (SAML-D, AMLWorld, AMLSim). The processed files above are sufficient for running inference and reproducing the reported results — raw files are only needed if you wish to re-run the data preparation pipeline from scratch.

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Node.js | 24.x | Matches `@types/node ^24` in package.json |
| pnpm | 9.12.3 | Pinned in `packageManager` field |
| Python | 3.10+ | Required for detection layer only |
| pip | Latest | Detection layer uses `pyproject.toml` |

Verify your versions:

```bash
node --version    # should be v24.x
pnpm --version    # should be 9.x
python --version  # should be 3.10 or higher (detection layer only)
```

---

## Installation

### 1. Obtain the repository files and enter the project root

```bash
cd co-investigator-aml
pnpm install
```

### 2. Set up environment configuration

The API server reads its `.env` from its working directory (`apps/api/`). Copy the template there:

```bash
cp .env.example apps/api/.env
# The defaults work for mock mode with no further changes
```

### 3. Set up the ML service (detection layer only)

The detection layer is not required to evaluate the interpretation layer. With `LLM_PROVIDER=mock`, the full interpretation pipeline runs from a pre-generated JSONL file without the ML service. Skip this step unless you intend to train ML models.

```bash
cd services/aml-ml
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -e .

# Optional: boosting libraries (XGBoost, LightGBM)
pip install -e ".[boosting]"

# PyTorch — Apple Silicon
pip install torch torchvision torchaudio
pip install torch-geometric

# PyTorch — CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install torch-geometric
```

---

## Running Locally (Mock Mode)

Mock mode is the supported and recommended mode for local execution. No API key or external service is required.

### Step 1 — Start the API server

From the `apps/api/` directory so that `DATA_DIR` and `.env` resolve correctly:

```bash
cd apps/api
pnpm dev
```

### Step 2 — Verify

```bash
curl http://localhost:3001/health
# → {"status":"ok","service":"api"}
```

---

## Detection Layer Usage

All commands run from `services/aml-ml/` with the virtual environment activated.

```bash
cd services/aml-ml
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 1. Place raw data

```
data/datasets/saml-d/raw/SAML-D.csv
data/datasets/amlsim/raw/accounts.csv
data/datasets/amlsim/raw/alerts.csv
data/datasets/amlsim/raw/transactions.csv
```

Paths are relative to the **repository root**. The CLI resolves them automatically.

### 2. Prepare datasets

```bash
python main.py prepare --dataset saml-d
python main.py prepare --dataset amlsim
# Or all at once:
python main.py prepare --dataset all
```

### 3. Train models

```bash
# Random Forest
python main.py train --dataset saml-d --model random_forest --experiment rf-baseline

# XGBoost (requires [boosting] extra)
python main.py train --dataset saml-d --model xgboost --experiment xgb-baseline

# Graph Neural Network
python main.py train-gnn --dataset saml-d --models graphsage --neighbor-sampling --device mps
```

### 4. Run offline inference (produces JSONL for the interpretation layer)

```bash
python main.py infer \
  --dataset saml-d \
  --model graphsage \
  --policy-type top_k \
  --k 100 \
  --out /absolute/path/to/risk_signals.jsonl
```

Use an **absolute path** for `--out`. The interpretation layer API requires an absolute path when ingesting the file.

### 5. Start the scoring API (optional — for real-time mode)

```bash
python main.py serve --port 4004
```

---

## Interpretation Layer Usage

Start the API server as described in "Running Locally" above.

### 1. Ingest risk signals and assemble cases

The `path` field must be an **absolute path** to a JSONL file readable by the API server process. Replace `/absolute/path/to/` with the real path on your system.

```bash
curl -X POST http://localhost:3001/cases/from-risk-signals \
  -H "Content-Type: application/json" \
  -d '{
    "source": "jsonl",
    "path": "/absolute/path/to/risk_signals.jsonl"
  }'
```

Response contains case IDs and a risk summary for each assembled case.

### 2. List cases (sorted by risk score)

```bash
curl http://localhost:3001/cases
```

### 3. Inspect a case

```bash
curl http://localhost:3001/cases/<case_id>
```

### 4. Generate a SAR draft

```bash
curl -X POST http://localhost:3001/cases/<case_id>/draft-sar
```

In mock mode this calls the built-in mock writer. Returns a structured `SARDraft` and a `VerifierReport`. All claims in the draft are grounded in signal IDs from the case.

### 5. Retrieve drafts

```bash
# Latest draft + verifier report
curl http://localhost:3001/cases/<case_id>/drafts

# Specific draft
curl http://localhost:3001/cases/<case_id>/drafts/<draft_id>
```

### 6. Submit a human review

```bash
# Approve
curl -X POST http://localhost:3001/cases/<case_id>/submit-review \
  -H "Content-Type: application/json" \
  -d '{"status": "approved", "reviewer_id": "analyst-1"}'

# Reject with notes
curl -X POST http://localhost:3001/cases/<case_id>/submit-review \
  -H "Content-Type: application/json" \
  -d '{"status": "rejected", "reviewer_notes": "Insufficient evidence cited"}'

# Approve with edits
curl -X POST http://localhost:3001/cases/<case_id>/submit-review \
  -H "Content-Type: application/json" \
  -d '{"status": "approved", "reviewer_id": "analyst-1", "edited_draft": { ... }}'
```

### 7. Retrieve the final approved SAR

```bash
curl http://localhost:3001/cases/<case_id>/final-sar
```

---

## Outputs and Artefacts

### Detection layer outputs

Written to `data/` at the **repository root**:

| Artefact | Path |
|---|---|
| Trained model (tabular) | `data/models/checkpoints/<experiment>/model.pkl` |
| Trained model (GNN) | `data/models/checkpoints/<dataset>/<model>/<run_id>/best.pt` |
| Experiment metrics | `data/experiments/<dataset>/tabular/<model>/metrics.json` |
| Processed dataset | `data/datasets/<dataset>/processed/transactions.parquet` |
| Graph tensors | `data/datasets/<dataset>/processed/graph.pt` |
| Split indices | `data/datasets/<dataset>/processed/splits.json` |

### Interpretation layer outputs

Written to **`apps/api/data/`** — the working directory of the API server process. The base path can be changed by setting `DATA_DIR` in `apps/api/.env`.

| Artefact | Path |
|---|---|
| Assembled case | `apps/api/data/cases/<case_id>/case.json` |
| SAR draft | `apps/api/data/cases/<case_id>/drafts/<draft_id>.json` |
| Verifier report | `apps/api/data/cases/<case_id>/verifier/<draft_id>.json` |
| Prompt log | `apps/api/data/cases/<case_id>/prompt_logs/<draft_id>.json` |
| Human review | `apps/api/data/cases/<case_id>/reviews/<review_id>.json` |
| Final approved SAR | `apps/api/data/cases/<case_id>/final_sar.json` |

Both `data/` directories are excluded from version control via `.gitignore`.

---

## Troubleshooting

**`Unknown LLM_PROVIDER "...", falling back to mock`**
`LLM_PROVIDER` must be exactly `mock` or `openai`. Any other value silently falls back to mock.

**`No risk signals found`**
The `path` field in the `/cases/from-risk-signals` request must be an **absolute** filesystem path to a valid JSONL file, readable by the API server process. Relative paths will not work.

**Cases not appearing / wrong data directory**
Case artefacts are written relative to the API server's working directory. Always start the server from `apps/api/` (`cd apps/api && npx tsx src/index.ts`) so `DATA_DIR` resolves to `apps/api/data/`. Set `DATA_DIR` to an absolute path in `apps/api/.env` to make this unambiguous on any machine.

**`.env` not loaded / `LLM_PROVIDER` shows `mock` unexpectedly**
The API server reads `.env` from its working directory. Make sure you have copied the template: `cp .env.example apps/api/.env` and that you start the server from `apps/api/`.

**Port already in use**
Default port: 3001 (API), 4004 (aml-ml scoring service). Change the port by passing `--port` to the server start command and updating the corresponding URL in `apps/api/.env`.

**`pnpm: command not found`**
Install pnpm: `npm install -g pnpm@9.12.3`

**TypeScript errors on startup**
Run `pnpm install` from the repo root before starting the API server. Workspace packages must be resolved before `tsx` can import them.

**Detection layer: training takes very long**
GNN training on AMLWorld can take hours. Use `--dataset saml-d` for faster runs, or `python scripts/smoke_test.py --dataset saml-d` for a minimal end-to-end check.

---

## Minimal Quickstart

Fastest way to see the full interpretation pipeline run locally, with no API key. A sample fixture (`data/fixtures/sample_risk_signals.jsonl`) is included in the repository — no ML training required.

**Terminal 1 — start the API server:**

```bash
# From the repository root
pnpm install
cp .env.example apps/api/.env

cd apps/api
pnpm dev
```

**Terminal 2 — run the pipeline:**

```bash
# Confirm the server is up
curl http://localhost:3001/health
# → {"status":"ok","service":"api"}

# The path must be absolute. $(pwd) expands to the current directory.
# Run this from the repository root so the path resolves correctly.
cd /path/to/co-investigator-aml   # replace with your actual repo location

FIXTURE="$(pwd)/data/fixtures/sample_risk_signals.jsonl"

# Ingest the fixture and assemble cases
curl -X POST http://localhost:3001/cases/from-risk-signals \
  -H "Content-Type: application/json" \
  -d "{\"source\": \"jsonl\", \"path\": \"$FIXTURE\"}"

# Copy a case_id from the response above, then:
CASE_ID="<paste case_id here>"

# Draft a SAR
curl -X POST http://localhost:3001/cases/$CASE_ID/draft-sar

# Approve it
curl -X POST http://localhost:3001/cases/$CASE_ID/submit-review \
  -H "Content-Type: application/json" \
  -d '{"status": "approved", "reviewer_id": "analyst-1"}'

# Retrieve the final SAR
curl http://localhost:3001/cases/$CASE_ID/final-sar
```