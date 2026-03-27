# AML-ML Runbook

This runbook documents all commands, artifact locations, and reproducible workflows for the AML machine learning pipeline.

## Table of Contents

1. [Environment Setup](#environment-setup)
2. [Dataset Pipeline](#dataset-pipeline)
3. [Training Commands](#training-commands)
4. [Serving Commands](#serving-commands)
5. [Inference Commands](#inference-commands)
6. [Troubleshooting](#troubleshooting)
7. [Artifact Locations](#artifact-locations)

---

## Environment Setup

### Prerequisites

- Python 3.10+
- PyTorch (with CUDA, MPS, or CPU)
- PyTorch Geometric

All commands in this runbook run from `services/aml-ml/` with the virtual environment activated. The CLI automatically resolves dataset and checkpoint paths to the repository root — you do not need to pass `--data-root` or `--experiments-dir` unless overriding defaults.

### Installation

```bash
cd services/aml-ml

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install package with dependencies
pip install -e .

# Optional: boosting models (XGBoost, LightGBM)
pip install -e ".[boosting]"

# Optional: development tools
pip install -e ".[dev]"
```

### PyTorch Installation (Platform-Specific)

**Apple Silicon (M1/M2/M3):**
```bash
pip install torch torchvision torchaudio
pip install torch-geometric
```

**CUDA (Linux/Windows):**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install torch-geometric
```

### Verify Installation

```bash
python main.py where
# Prints resolved paths: repo_root, datasets_root, experiments_root, checkpoints_root
```

---

## Dataset Pipeline

### AMLWorld LI-Small

AMLWorld is an IBM benchmark for AML detection with multiple variants (LI/HI = Low/High Illicit ratio).

#### 1. Prepare Data

Convert raw CSV files to normalized parquet:

```bash
python main.py prepare --dataset amlworld --variant LI-Small
```

**Input:** `data/datasets/amlworld/raw/LI-Small/`
- `Transactions.csv`
- `Accounts.csv` (if available)

**Output:** `data/datasets/amlworld/processed/LI-Small/`
- `transactions.parquet`
- `accounts.parquet`

#### 2. Create Splits

Create temporal train/val/test splits (prevents data leakage):

```bash
python main.py split --dataset amlworld --variant LI-Small \
    --train-ratio 0.6 --val-ratio 0.2 --test-ratio 0.2 \
    --seed 42
```

**Output:** `data/datasets/amlworld/processed/LI-Small/splits.json`

#### 3. Build Graph

Create PyTorch Geometric graph for GNN training:

```bash
python main.py build-graph --dataset amlworld --variant LI-Small
```

**Output:** `data/datasets/amlworld/processed/LI-Small/graph.pt`

### SAML-D

Synthetic AML detection benchmark (~5M transactions).

```bash
# Prepare
python main.py prepare --dataset saml-d

# Split
python main.py split --dataset saml-d --train-ratio 0.6 --val-ratio 0.2 --test-ratio 0.2

# Build graph
python main.py build-graph --dataset saml-d
```

**Paths:**
- Input: `data/datasets/saml-d/raw/SAML-D.csv`
- Output: `data/datasets/saml-d/processed/`

### AMLSim

Multi-agent AML simulation (variable size).

```bash
python main.py prepare --dataset amlsim
python main.py split --dataset amlsim
python main.py build-graph --dataset amlsim
```

**Paths:**
- Input: `data/datasets/amlsim/raw/` (accounts.csv, alerts.csv, transactions.csv)
- Output: `data/datasets/amlsim/processed/`

---

## Training Commands

### Tabular Baselines

Train sklearn models (Random Forest, Logistic Regression, etc.):

```bash
# Single dataset
python main.py baselines --dataset amlworld --variant LI-Small --seed 42

# All datasets
python main.py baselines --dataset all --seed 42
```

**Output:** `data/experiments/<dataset>/tabular/`

### GNN Training

Train graph neural networks (GraphSAGE, GIN, PNA):

#### AMLWorld LI-Small: GraphSAGE + GIN

```bash
python main.py train-gnn \
    --dataset amlworld \
    --variant LI-Small \
    --models graphsage gin \
    --hidden-dim 128 \
    --num-layers 2 \
    --dropout 0.3 \
    --lr 1e-3 \
    --epochs 100 \
    --patience 15 \
    --batch-size 4096 \
    --seed 42
```

**Example Result (GIN on LI-Small):**
- Test PR-AUC: ~0.0212
- Note: Low PR-AUC is expected due to extreme class imbalance (~0.1% illicit)

**Output:**
- `data/models/checkpoints/amlworld/LI-Small/graphsage_best.pt`
- `data/models/checkpoints/amlworld/LI-Small/gin_best.pt`

#### SAML-D: GNN Training on MPS (OOM-Safe)

SAML-D has ~9.5M edges. Full-batch GNN training will OOM on Apple MPS (and most consumer GPUs) because `model.encode(x, edge_index)` materializes message-passing buffers for ALL edges simultaneously (9.5M × 128 dim × 4 bytes ≈ 4.8 GB of intermediate tensors).

The fix is **neighbor sampling** via `--neighbor-sampling`, which samples k-hop subgraphs per mini-batch so GPU memory is bounded regardless of full graph size.

**Recommended command for Apple Silicon (M1/M2/M3):**

```bash
python main.py train-gnn \
    --dataset saml-d \
    --models graphsage \
    --hidden-dim 64 \
    --num-layers 2 \
    --dropout 0.3 \
    --lr 1e-3 \
    --epochs 100 \
    --patience 15 \
    --batch-size 4096 \
    --neighbor-sampling \
    --num-neighbors 15,10 \
    --accum-steps 2 \
    --resume \
    --device mps \
    --seed 42
```

**Train multiple architectures:**

```bash
python main.py train-gnn \
    --dataset saml-d \
    --models graphsage gin \
    --hidden-dim 64 \
    --neighbor-sampling \
    --num-neighbors 15,10 \
    --accum-steps 2 \
    --resume \
    --device mps \
    --seed 42
```

**NVIDIA GPU (CUDA) — larger hidden dim is fine with more VRAM:**

```bash
python main.py train-gnn \
    --dataset saml-d \
    --models graphsage gin \
    --hidden-dim 128 \
    --neighbor-sampling \
    --num-neighbors 15,10 \
    --resume \
    --device cuda \
    --seed 42
```

**Resume from a crash or interrupted run:**

```bash
# --resume is on by default; it picks up from the last saved epoch
python main.py train-gnn \
    --dataset saml-d \
    --models graphsage \
    --neighbor-sampling \
    --num-neighbors 15,10 \
    --resume \
    --device mps
```

**Key flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--neighbor-sampling` | Auto (on for MPS + >5M edges) | Use LinkNeighborLoader mini-batches |
| `--num-neighbors` | `15,10` | Neighbors sampled per GNN layer (comma-separated) |
| `--accum-steps` | `1` | Gradient accumulation steps (increase for smaller batch sizes) |
| `--resume` | off | Resume from last checkpoint (safe: checks config compatibility) |
| `--force-resume` | off | Bypass compatibility checks on resume (use with caution) |
| `--run-id` | auto | Override deterministic run ID (advanced) |
| `--hidden-dim` | `128` | Use `64` on MPS to halve peak memory |
| `--batch-size` | `4096` | Edge mini-batch size; reduce if still OOM |

**Auto-detection:** If you omit `--neighbor-sampling` on MPS with >5M edges, it enables automatically with a log message.

**Output checkpoints (run-specific directories):**
```
data/models/checkpoints/saml-d/
  graphsage/
    <run_id>/           # e.g., a1b2c3d4
      best.pt           # Best validation PR-AUC
      last.pt           # Last epoch (for resume)
      run_config.json   # Hyperparams for this run
  graphsage_best.pt     # Legacy copy for inference registry
```

The `run_id` is a deterministic 8-char hash of hyperparameters (`hidden_dim`, `num_layers`, `dropout`, `neighbor_sampling`, `num_neighbors`, `learning_rate`, `seed`, `edge_batch_size`, `accum_steps`). Different hyperparams → different run directories → no checkpoint collisions.

---

## Troubleshooting

### Safe Resume: Can't Resume Across Shape Changes

**Symptom:** You changed `--hidden-dim` (or other shape-affecting params) and got a state_dict size mismatch error on resume.

**Root cause:** PyTorch model weights have fixed shapes. If you trained with `hidden_dim=128` and try to resume with `hidden_dim=64`, the checkpoint's weight matrices don't match the new model architecture.

**Solution:** The trainer now automatically detects incompatible checkpoints and starts fresh from epoch 0 instead of crashing. You'll see a warning:
```
WARNING: Checkpoint at model_last.pt is INCOMPATIBLE with current run config: hidden_dim: checkpoint=128, current=64
WARNING: Starting fresh from epoch 0 (use --force-resume to override)
```

**Shape-relevant fields** (must match exactly to resume):
- `model_type`, `hidden_dim`, `num_layers`, `node_in_dim`, `edge_in_dim`

**Training-relevant fields** (included in run_id, but don't affect shapes):
- `dropout`, `neighbor_sampling`, `num_neighbors`, `learning_rate`, `seed`, `edge_batch_size`, `accum_steps`

**To force resume anyway** (advanced, will likely crash):
```bash
python main.py train-gnn --dataset saml-d --models graphsage \
    --hidden-dim 64 --resume --force-resume --device mps
```

### OOM on MPS Despite Small `--batch-size`

**Symptom:** `RuntimeError: MPS backend out of memory` even with `--batch-size 2048`.

**Root cause:** The `--batch-size` flag controls how many *edges are classified* per step, but in **full-batch mode** the GNN encoder still runs message passing across ALL edges in the graph. For SAML-D (9.5M edges × hidden_dim), this alone needs ~4.8 GB of intermediate tensors.

**Fix:**
```bash
# Add --neighbor-sampling to bound encoder memory
python main.py train-gnn --dataset saml-d --models graphsage \
    --neighbor-sampling --num-neighbors 15,10 --device mps
```

With neighbor sampling, each batch samples a small subgraph (~`num_neighbors^num_layers` nodes), so encoder memory is typically 10–100 MB per batch regardless of full graph size.

### When to Use CPU vs MPS vs CUDA

| Graph size | MPS (Apple) | CUDA | CPU |
|------------|-------------|------|-----|
| < 1M edges | Full-batch ✓ | Full-batch ✓ | Full-batch (slow) |
| 1–5M edges | Full-batch ✓ (monitor memory) | Full-batch ✓ | Neighbor sampling |
| 5–50M edges | Neighbor sampling required | Full-batch (≥16 GB VRAM) or neighbor sampling | Neighbor sampling |
| > 50M edges | Neighbor sampling | Neighbor sampling | Neighbor sampling |

### Resuming After a Crash

If training crashes (OOM, power loss, Ctrl+C), the trainer saves `last.pt` atomically every epoch. Re-run **the exact same command** with `--resume`:

```bash
python main.py train-gnn --dataset saml-d --models graphsage \
    --hidden-dim 64 --neighbor-sampling --num-neighbors 15,10 \
    --resume --device mps
```

The trainer:
1. Looks for `<checkpoint_dir>/<model>/<run_id>/last.pt`
2. Checks if checkpoint's `run_config` is compatible with the current run
3. If compatible: restores model, optimizer, and RNG states from the last completed epoch
4. If incompatible: logs a warning and starts fresh from epoch 0 (safe default)

**Important:** Resume only works if you use the **same hyperparameters**. Changing `--hidden-dim` or `--num-layers` creates a new run_id and starts fresh automatically.

### LinkNeighborLoader "invalid feature tensor type" Error

**Symptom:**
```
ValueError: Encountered invalid feature tensor type (got '<class 'list'>')
```

**Root cause:** The graph.pt file contains Python `list` or `dict` attributes (like `node_ids`, `node_id_map`) that PyG's `LinkNeighborLoader` cannot index. These metadata fields are needed for inference but break neighbor sampling.

**Solution (automatic):** The trainer now automatically sanitizes the Data object before creating the loader:
1. Detects non-tensor attributes (`node_ids`, `node_id_map`)
2. Removes them from the Data object (logs what was removed)
3. Validates that all remaining attributes are Tensors

**For new graphs:** Re-run `build-graph` to generate a metadata sidecar file:
```bash
python main.py build-graph --dataset saml-d
```

This creates:
- `data/datasets/saml-d/processed/graph.pt` — tensors only (safe for neighbor sampling)
- `data/datasets/saml-d/processed/graph_metadata.json` — node_id_map and node_ids

**For existing graphs:** The sanitizer handles old graph.pt files automatically during training. Inference code reads metadata from either the Data object or the sidecar file.

**Non-tensor attributes detected in SAML-D:**
- `node_id_map`: `dict` with 855,680 entries (account_id → node index)
- `node_ids`: `list` with 855,680 entries (original account IDs)

---

## Serving Commands

### Start API Server

**Development (with auto-reload):**

```bash
python main.py serve --port 4004 --reload
```

**Production:**

```bash
python main.py serve --host 0.0.0.0 --port 4004
```

**Alternative (uvicorn directly):**

```bash
cd services/aml-ml
uvicorn aml_ml.api:app --host 0.0.0.0 --port 4004
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/v1/models` | GET | List available models |
| `/v1/risk-signals` | POST | Score transactions |

### Example API Requests

```bash
# Health check
curl http://localhost:4004/health

# List models
curl "http://localhost:4004/v1/models?dataset=amlworld&variant=LI-Small"

# Score with top-K alerting
curl -X POST http://localhost:4004/v1/risk-signals \
  -H "Content-Type: application/json" \
  -d '{
    "dataset": "amlworld",
    "variant": "LI-Small",
    "split": "test",
    "policy_type": "top_k",
    "policy_params": {"k": 50},
    "limit": 100
  }'
```

---

## Inference Commands

### Offline Inference (JSONL Output)

Generate RiskSignal JSONL files for downstream consumption by agents or demos.

The `--out` flag accepts any writable path. Use an **absolute path** when the output will be consumed by the interpretation layer API — the API server cannot resolve relative paths.

#### Basic Usage

```bash
# Ranking only (no alerting policy)
python main.py infer \
    --dataset saml-d \
    --split test \
    --limit 1000 \
    --out /absolute/path/to/risk_signals.jsonl

# With GIN model explicitly
python main.py infer \
    --dataset amlworld \
    --variant LI-Small \
    --model gin \
    --split test \
    --limit 500 \
    --out /absolute/path/to/risk_signals_gin.jsonl
```

#### With Alerting Policies

**Top-K (alert top K signals):**

```bash
python main.py infer \
    --dataset saml-d \
    --split test \
    --policy-type top_k \
    --k 100 \
    --out /absolute/path/to/risk_signals_top100.jsonl
```

**Top-Quantile (alert top q%):**

```bash
python main.py infer \
    --dataset saml-d \
    --split test \
    --policy-type top_quantile \
    --q 0.001 \
    --out /absolute/path/to/risk_signals_top0.1pct.jsonl
```

**Threshold (alert all above threshold):**

```bash
python main.py infer \
    --dataset saml-d \
    --split test \
    --policy-type threshold \
    --threshold 0.5 \
    --out /absolute/path/to/risk_signals_thresh0.5.jsonl
```

### Validate JSONL

```bash
python main.py validate-jsonl /absolute/path/to/risk_signals.jsonl
```

### Smoke Test

```bash
python scripts/smoke_infer_jsonl.py --dataset saml-d --limit 10
```

---

## Artifact Locations

### Directory Structure

```
data/
├── datasets/
│   ├── amlworld/
│   │   ├── raw/
│   │   │   └── LI-Small/           # Raw CSV files
│   │   └── processed/
│   │       └── LI-Small/
│   │           ├── transactions.parquet
│   │           ├── accounts.parquet
│   │           ├── splits.json     # Train/val/test indices
│   │           └── graph.pt        # PyG graph object
│   ├── saml-d/
│   │   ├── raw/SAML-D.csv
│   │   └── processed/
│   └── amlsim/
│       ├── raw/
│       └── processed/
│
├── models/
│   └── checkpoints/
│       ├── amlworld/
│       │   └── LI-Small/
│       │       ├── graphsage_best.pt    # Best GraphSAGE checkpoint
│       │       ├── gin_best.pt          # Best GIN checkpoint
│       │       └── training_results.json
│       └── saml-d/
│           ├── graphsage/
│           │   └── <run_id>/            # e.g., a1b2c3d4
│           │       ├── best.pt          # Best checkpoint for this run
│           │       ├── last.pt          # Last epoch (for resume)
│           │       └── run_config.json  # Hyperparams
│           ├── graphsage_best.pt        # Legacy copy for inference
│           └── _old_checkpoints/        # Moved incompatible checkpoints
│
└── experiments/
    └── amlworld/
        └── LI-Small/
            ├── tabular/             # Sklearn baseline results
            └── risk_signals.jsonl   # Inference output
```

### Key Artifact Paths

| Artifact | Path Pattern |
|----------|-------------|
| Raw data | `data/datasets/<dataset>/raw/` |
| Processed parquet | `data/datasets/<dataset>/processed/<variant>/` |
| Splits | `data/datasets/<dataset>/processed/<variant>/splits.json` |
| Graph | `data/datasets/<dataset>/processed/<variant>/graph.pt` |
| GNN best checkpoint | `data/models/checkpoints/<dataset>/<model>/<run_id>/best.pt` |
| GNN last checkpoint | `data/models/checkpoints/<dataset>/<model>/<run_id>/last.pt` |
| GNN run config | `data/models/checkpoints/<dataset>/<model>/<run_id>/run_config.json` |
| GNN legacy best | `data/models/checkpoints/<dataset>/<model>_best.pt` (for inference registry) |
| Tabular model | `data/experiments/<dataset>/tabular/<model>/model.pkl` |
| Inference output | `data/experiments/<dataset>/<variant>/risk_signals.jsonl` |

---

## Quick Reference

### Full Pipeline (SAML-D)

All commands run from `services/aml-ml/` with the virtual environment activated.

```bash
# 1. Prepare data
python main.py prepare --dataset saml-d

# 2. Create splits
python main.py split --dataset saml-d

# 3. Build graph
python main.py build-graph --dataset saml-d

# 4. Train GNN (Apple Silicon example; use --device cuda or --device cpu as appropriate)
python main.py train-gnn --dataset saml-d --models graphsage \
  --neighbor-sampling --num-neighbors 15,10 --device mps

# 5. Run offline inference — use an absolute path for --out
python main.py infer \
  --dataset saml-d \
  --model graphsage \
  --policy-type top_k \
  --k 100 \
  --out /absolute/path/to/risk_signals.jsonl

# 6. Or start the live scoring API
python main.py serve --port 4004
```

### CLI Help

```bash
python main.py --help
python main.py infer --help
python main.py train-gnn --help
```
