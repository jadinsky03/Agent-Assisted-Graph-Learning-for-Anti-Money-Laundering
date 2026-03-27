# AML-ML Service

Machine Learning models for Anti-Money Laundering detection. This service provides:

- **Tabular models**: Random Forest, Logistic Regression, XGBoost, LightGBM
- **Graph Neural Networks**: GCN, GraphSAGE, GAT for transaction graph analysis
- **FastAPI service**: REST API for real-time scoring

## Directory Structure

```
services/aml-ml/
├── main.py                    # Thin CLI entrypoint
├── pyproject.toml             # Dependencies and build config
├── README.md
└── src/
    └── aml_ml/
        ├── __init__.py
        ├── cli.py             # CLI commands
        ├── api.py             # FastAPI scoring service
        ├── data/              # Data loading & normalization
        │   ├── loaders.py
        │   ├── schema.py
        │   └── splits.py
        ├── features/          # Feature engineering
        │   ├── tabular.py
        │   └── graph.py
        ├── models/
        │   ├── tabular/       # sklearn baselines
        │   │   └── sklearn_models.py
        │   └── gnn/           # PyTorch Geometric models
        │       └── models.py
        ├── train/             # Training loops
        │   ├── trainer.py
        │   └── gnn_trainer.py
        ├── scripts/           # CLI script implementations
        │   ├── prepare.py
        │   ├── train.py
        │   └── summarize.py
        └── utils/             # Utilities
            ├── config.py
            ├── logging.py
            ├── seed.py
            └── metrics.py
```

## Dataset Locations

Raw and processed datasets are stored in the repository root:

```
/data/datasets/
├── amlworld/
│   ├── raw/           # Original AMLWorld files
│   └── processed/     # Normalized parquet files
├── synthaml/
│   ├── raw/
│   └── processed/
├── amlsim/
│   ├── raw/
│   └── processed/
└── saml-d/
    ├── raw/           # Place SAML-D.csv here
    └── processed/
```

## Output Locations

```
/data/models/
├── checkpoints/       # Training checkpoints and experiment results
│   └── <experiment>/
│       ├── model.pkl  # Trained model (tabular)
│       ├── model.pt   # Trained model (GNN)
│       ├── results.json
│       └── history.json
└── exported/          # Production-ready models

/data/experiments/     # Experiment logs and configs
```

## Installation

All commands below assume you are inside `services/aml-ml/` with the virtual environment activated.

```bash
cd services/aml-ml

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -e .

# Optional: Install boosting libraries (XGBoost, LightGBM)
pip install -e ".[boosting]"

# Optional: Install dev dependencies
pip install -e ".[dev]"
```

### PyTorch Installation Note

For Apple Silicon (M1/M2/M3):
```bash
pip install torch torchvision torchaudio
pip install torch-geometric
```

For CUDA:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install torch-geometric
```

## Quick Start: Smoke Test

Run a fast end-to-end validation of the entire pipeline:

```bash
# Run smoke test on AMLSim dataset (default)
python scripts/smoke_test.py

# Run on a specific dataset
python scripts/smoke_test.py --dataset amlsim
python scripts/smoke_test.py --dataset saml-d

# Skip data preparation if already done
python scripts/smoke_test.py --skip-prepare
```

The smoke test validates the complete pipeline:
1. **Prepare dataset** - Convert raw CSV to normalized parquet
2. **Create splits** - Generate train/val/test splits (60/20/20)
3. **Build graph** - Create PyG graph with aligned edge tensors
4. **Train baseline** - Train logistic regression with minimal config
5. **Print outputs** - Show paths to all generated artifacts

Expected output paths:
```
data/datasets/<dataset>/processed/
├── transactions.parquet    # Normalized transactions
├── accounts.parquet        # Account information
├── splits.json             # Split indices and metadata
└── graph.pt                # PyG graph

data/experiments/<dataset>/tabular/smoke_test/
├── model.pkl               # Trained logistic regression
├── feature_extractor.pkl   # Fitted feature transformer
└── metrics.json            # Evaluation metrics
```

If the smoke test fails, check:
- Raw data exists in `data/datasets/<dataset>/raw/`
- Required dependencies are installed (`pip install -e .`)
- For AMLSim: `accounts.csv`, `alerts.csv`, `transactions.csv`
- For SAML-D: `SAML-D.csv`

## Commands

All commands run from `services/aml-ml/` with the virtual environment activated. The CLI automatically resolves dataset and checkpoint paths relative to the repository root — you do not need to pass `--data-root` unless you want to override the default location.

### 1. Prepare Data

Convert raw CSV files to normalised parquet format:

```bash
# Prepare all datasets
python main.py prepare --dataset all

# Prepare a specific dataset
python main.py prepare --dataset saml-d
```

### 2. Train Models

Train a model on a dataset:

```bash
# Train Random Forest (default)
python main.py train --dataset saml-d --model random_forest --experiment rf-baseline

# Train with XGBoost (requires [boosting] extra)
python main.py train --dataset saml-d --model xgboost --experiment xgb-baseline

# Train GNN
python main.py train --dataset saml-d --model gnn --experiment gnn-sage

# Train with custom config
python main.py train --config config.json
```

Example config file:
```json
{
  "experiment_name": "rf-tuned",
  "seed": 42,
  "data": {
    "dataset": "saml-d",
    "data_root": "../../data/datasets",
    "train_ratio": 0.7,
    "val_ratio": 0.15,
    "test_ratio": 0.15
  },
  "model": {
    "model_type": "random_forest",
    "n_estimators": 200,
    "max_depth": 20
  },
  "train": {
    "checkpoint_dir": "../../data/models/checkpoints"
  }
}
```

### 3. Summarize Results

Generate a summary of all experiments:

```bash
# Print summary to stdout (paths auto-resolved from repo root)
python main.py summarize

# Save summary to a file
python main.py summarize --output summary.txt

# Save as CSV
python main.py summarize --output results.csv
```

### 4. Start API Server

Run the FastAPI scoring service:

```bash
# Production
python main.py serve --port 4004

# Development with auto-reload
python main.py serve --port 4004 --reload
```

Or with uvicorn directly:
```bash
uvicorn aml_ml.api:app --reload --port 4004
```

API endpoints:
- `GET /health` - Health check
- `GET /v1/models` - List available models for a dataset
- `POST /v1/risk-signals` - Score transactions and return RiskSignal[]
- `POST /v1/typology-scores` - Score entities for AML typologies (legacy)

### `/v1/risk-signals` Endpoint

Score dataset transactions using trained GNN models and optionally apply alerting policies.

**Request:**
```bash
curl -X POST http://localhost:4004/v1/risk-signals \
  -H "Content-Type: application/json" \
  -d '{
    "dataset": "amlworld",
    "variant": "LI-Small",
    "split": "test",
    "model_type": "graphsage",
    "policy_type": "top_k",
    "policy_params": { "k": 50 },
    "limit": 100
  }'
```

**Request Parameters:**
| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `dataset` | string | Yes | - | Dataset name (amlworld, amlsim, saml-d) |
| `variant` | string | No | auto | Dataset variant (e.g., LI-Small, HI-Large) |
| `split` | string | No | "test" | Data split to score: test, val, train |
| `model_type` | string | No | auto | Model type: graphsage, gin, pna |
| `policy_type` | string | No | null | Alerting policy: top_k, top_quantile, threshold |
| `policy_params` | object | No | null | Policy parameters (k, q, threshold, window) |
| `limit` | int | No | 100 | Maximum signals to return |

**Response (RiskSignal[]):**
```json
{
  "signals": [
    {
      "dataset": "amlworld",
      "variant": "LI-Small",
      "task": "edge_classification",
      "subject_type": "transaction",
      "subject_id": "amlworld_4521893",
      "timestamp": "2026-01-27T10:30:00Z",
      "model_name": "graphsage",
      "model_version": "amlworld-li-small-graphsage-v1.0",
      "score_raw": 0.8723,
      "calibrated_score": 0.71,
      "decision": "alert",
      "alert_policy": {
        "type": "top_k",
        "params": { "k": 50 },
        "selected_rank": 12,
        "population": 28500
      },
      "evidence": {
        "top_features": [
          { "name": "src_out_degree_log", "value": 4.2, "contribution": 0.31 },
          { "name": "amount_zscore", "value": 2.8, "contribution": 0.22 }
        ],
        "graph_summary": {
          "src_id": "bank1_acct789",
          "dst_id": "bank3_acct123",
          "src_degree": 67,
          "dst_degree": 12
        }
      }
    }
  ],
  "model_info": {
    "model_type": "graphsage",
    "version": "amlworld-li-small-graphsage-v1.0",
    "dataset": "amlworld",
    "variant": "LI-Small"
  },
  "policy_applied": {
    "type": "top_k",
    "params": { "k": 50 }
  }
}
```

**Alerting Policies:**

| Policy | Parameters | Description |
|--------|------------|-------------|
| `top_k` | `k: int` | Alert top-K highest scoring transactions |
| `top_quantile` | `q: float, window?: string` | Alert top q% (e.g., q=0.001 = top 0.1%) |
| `threshold` | `threshold: float` | Alert all scores >= threshold |

When no policy is specified, signals are returned with `score_raw` only (no `decision` field).

### `/v1/models` Endpoint

List available trained models for a dataset.

```bash
curl "http://localhost:4004/v1/models?dataset=amlworld&variant=LI-Small"
```

**Response:**
```json
{
  "dataset": "amlworld",
  "variant": "LI-Small",
  "models": {
    "gnn": ["graphsage", "gin", "pna"],
    "tabular": ["random_forest", "lightgbm"]
  },
  "default": {
    "category": "gnn",
    "model_type": "graphsage"
  }
}
```

### Smoke Test

Run the risk-signals smoke test to validate the endpoint:

```bash
python scripts/smoke_risk_signals.py --base-url http://localhost:4004
```

## Typical Workflow

All commands run from `services/aml-ml/` with the virtual environment activated.

```bash
# 1. Download datasets to data/datasets/<name>/raw/ (repo root)

# 2. Prepare datasets
python main.py prepare --dataset saml-d

# 3. Train baseline models
python main.py train --dataset saml-d --model random_forest --experiment rf-baseline
python main.py train --dataset saml-d --model xgboost --experiment xgb-baseline

# 4. Train GNN
python main.py train-gnn --dataset saml-d --models graphsage \
  --neighbor-sampling --device mps   # use --device cuda or --device cpu as appropriate

# 5. Compare results
python main.py summarize

# 6. Run offline inference to produce a JSONL for the interpretation layer
#    Use an absolute path for --out so the API server can read it
python main.py infer \
  --dataset saml-d \
  --model graphsage \
  --policy-type top_k \
  --k 100 \
  --out /absolute/path/to/risk_signals.jsonl

# 7. Or start the live scoring API
python main.py serve --port 4004
```

## Supported Datasets

| Dataset  | Description | Typical Size |
|----------|-------------|--------------|
| SAML-D   | Synthetic AML detection benchmark | ~5M transactions |
| AMLWorld | IBM large-scale AML benchmark | ~180M transactions |
| AMLsim   | Multi-agent AML simulation | Variable |
| SynthAML | Kaggle synthetic AML data | ~500K transactions |

## Model Performance

Expected baseline performance on SAML-D:

| Model | ROC-AUC | F1 | Notes |
|-------|---------|-----|-------|
| Random Forest | 0.85-0.90 | 0.60-0.70 | Good baseline |
| XGBoost | 0.87-0.92 | 0.65-0.75 | Better with tuning |
| GraphSAGE | 0.88-0.93 | 0.68-0.78 | Captures network patterns |
