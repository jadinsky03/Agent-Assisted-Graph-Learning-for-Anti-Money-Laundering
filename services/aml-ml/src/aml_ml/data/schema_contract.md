# AML-ML Data Schema Contract

This document defines the required schema for all data artifacts in the AML-ML pipeline.
All components (data loaders, graph builders, training scripts) depend on this contract.

## Directory Structure

```
data/datasets/<dataset>/
├── raw/                        # Original source files (dataset-specific format)
│   └── ...
└── processed/                  # Normalized artifacts (unified format)
    ├── transactions.parquet    # Required: Transaction records
    ├── accounts.parquet        # Optional: Account metadata
    ├── labels.parquet          # Optional: Pattern-level labels
    ├── splits.json             # Created by: split command
    └── graph.pt                # Created by: build-graph command
```

---

## 1. Transactions Schema (`transactions.parquet`)

The core transaction dataset. All columns are **required** unless marked optional.

| Column     | Type      | Description                                      | Example                    |
|------------|-----------|--------------------------------------------------|----------------------------|
| `tx_id`    | string    | Unique transaction identifier                    | `"TXN_00001"`              |
| `src_id`   | string    | Sender account ID                                | `"ACC_123"`                |
| `dst_id`   | string    | Receiver account ID                              | `"ACC_456"`                |
| `ts`       | datetime  | Transaction timestamp (ISO 8601 or Unix)         | `"2023-01-15T10:30:00"`    |
| `amount`   | float64   | Transaction amount (non-negative)                | `1500.00`                  |
| `currency` | string    | Currency code (ISO 4217 or custom)               | `"USD"`, `"EUR"`, `"BTC"`  |
| `type`     | string    | Transaction type/category                        | `"WIRE"`, `"CASH"`, `"P2P"`|
| `label`    | int8      | Binary label: 0=normal, 1=suspicious/laundering  | `0` or `1`                 |

### Validation Rules

- **tx_id**: Must be unique across all transactions
- **src_id, dst_id**: Cannot be null; self-loops (`src_id == dst_id`) are allowed
- **ts**: Should be parseable as datetime; at least 90% valid for temporal features
- **amount**: Must be numeric; negative values are converted to absolute value
- **currency**: Can be null (defaults to `"UNKNOWN"`)
- **type**: Can be null (defaults to `"UNKNOWN"`)
- **label**: Must be 0 or 1; no null values allowed

### Example

```python
import pandas as pd

transactions = pd.DataFrame({
    "tx_id": ["TXN_001", "TXN_002", "TXN_003"],
    "src_id": ["ACC_A", "ACC_B", "ACC_A"],
    "dst_id": ["ACC_B", "ACC_C", "ACC_C"],
    "ts": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03"]),
    "amount": [1000.0, 500.0, 2500.0],
    "currency": ["USD", "USD", "EUR"],
    "type": ["WIRE", "CASH", "WIRE"],
    "label": [0, 0, 1],
})
```

---

## 2. Accounts Schema (`accounts.parquet`) - Optional

Account metadata for node features and labels. If not provided, node features
are computed solely from transaction aggregates.

| Column       | Type    | Required | Description                              |
|--------------|---------|----------|------------------------------------------|
| `account_id` | string  | Yes      | Unique account identifier (matches src_id/dst_id) |
| `is_sar`     | int8    | No       | SAR-flagged account: 0=no, 1=yes         |
| `bank_id`    | string  | No       | Bank/institution identifier              |
| `country`    | string  | No       | Account country (ISO 3166-1 alpha-2)     |
| `type`       | string  | No       | Account type (e.g., "PERSONAL", "BUSINESS") |

### Validation Rules

- **account_id**: Must be unique; should cover all `src_id` and `dst_id` in transactions
- **is_sar**: If present, used as node labels in graph.pt

---

## 3. Labels Schema (`labels.parquet`) - Optional

Pattern-level labels for multi-label classification or typology detection.

| Column       | Type    | Required | Description                              |
|--------------|---------|----------|------------------------------------------|
| `pattern_id` | string  | Yes      | Unique pattern/alert identifier          |
| `tx_ids`     | list    | Yes      | List of transaction IDs in the pattern   |
| `typology`   | string  | No       | AML typology (e.g., "LAYERING", "STRUCTURING") |
| `is_sar`     | int8    | No       | Whether pattern triggered SAR            |

---

## 4. Splits Schema (`splits.json`)

Train/validation/test split metadata. Created by `python main.py split`.

```json
{
  "split_type": "temporal",
  "train_ratio": 0.6,
  "val_ratio": 0.2,
  "test_ratio": 0.2,

  "train_edge_idx": [0, 1, 2, ...],
  "val_edge_idx": [1000, 1001, ...],
  "test_edge_idx": [1500, 1501, ...],

  "t1": 1672531200.0,
  "t2": 1675209600.0,
  "timestamp_unit": "seconds",

  "train_size": 1000,
  "val_size": 250,
  "test_size": 250,
  "train_positive_rate": 0.02,
  "val_positive_rate": 0.02,
  "test_positive_rate": 0.02,

  "leakage_prevention": "temporal",
  "shared_accounts_train_val": 150,
  "shared_accounts_train_test": 120,
  "created_at": "2024-01-15T10:30:00",
  "seed": 42
}
```

### Required Fields

| Field             | Type        | Description                                          |
|-------------------|-------------|------------------------------------------------------|
| `split_type`      | string      | `"temporal"` or `"stratified"`                       |
| `train_edge_idx`  | list[int]   | Edge indices for training (aligned with graph.pt)   |
| `val_edge_idx`    | list[int]   | Edge indices for validation                          |
| `test_edge_idx`   | list[int]   | Edge indices for test                                |
| `train_size`      | int         | Number of training edges                             |
| `val_size`        | int         | Number of validation edges                           |
| `test_size`       | int         | Number of test edges                                 |

### Temporal Split Fields (when `split_type == "temporal"`)

| Field             | Type        | Description                                          |
|-------------------|-------------|------------------------------------------------------|
| `t1`              | float       | Train/val boundary (seconds since epoch)             |
| `t2`              | float       | Val/test boundary (seconds since epoch)              |
| `timestamp_unit`  | string      | Always `"seconds"`                                   |

### Invariants

- `len(train_edge_idx) + len(val_edge_idx) + len(test_edge_idx) == total_edges`
- No overlap between train/val/test indices
- All indices are in range `[0, total_edges)`
- For temporal splits: `max(train_ts) <= t1 <= min(val_ts)`

---

## 5. Graph Schema (`graph.pt`)

PyTorch Geometric Data object. Created by `python main.py build-graph`.

### Required Attributes

| Attribute      | Shape                    | Dtype     | Description                              |
|----------------|--------------------------|-----------|------------------------------------------|
| `x`            | `[num_nodes, node_dim]`  | float32   | Node feature matrix                      |
| `edge_index`   | `[2, num_edges]`         | int64     | Edge connectivity (src, dst)             |
| `edge_attr`    | `[num_edges, edge_dim]`  | float32   | Edge feature matrix                      |
| `edge_y`       | `[num_edges]`            | int64     | Edge labels (0=normal, 1=suspicious)     |
| `edge_ts`      | `[num_edges]`            | float64   | Edge timestamps (seconds since epoch)    |
| `num_nodes`    | scalar                   | int       | Number of nodes                          |
| `node_id_map`  | dict                     | -         | Mapping: original_id -> node_index       |
| `node_ids`     | list[str]                | -         | Original account IDs in node order       |

### Optional Attributes

| Attribute      | Shape                    | Dtype     | Description                              |
|----------------|--------------------------|-----------|------------------------------------------|
| `y`            | `[num_nodes]`            | int64     | Node labels (from accounts.is_sar)       |

### Alignment Invariants

All edge-level tensors must have the same first dimension:

```python
assert graph.edge_index.size(1) == graph.edge_attr.size(0)
assert graph.edge_index.size(1) == graph.edge_y.size(0)
assert graph.edge_index.size(1) == graph.edge_ts.size(0)
```

### Edge Ordering

Edges are sorted by timestamp (if available) or by `(src_id, dst_id, tx_id)`.
This ordering matches the row order in `transactions.parquet` after sorting,
ensuring that `splits.json` edge indices align correctly.

### Node Features (`x`)

Default node features (10 dimensions):

| Index | Feature           | Description                          |
|-------|-------------------|--------------------------------------|
| 0     | out_degree        | Number of outgoing edges             |
| 1     | in_degree         | Number of incoming edges             |
| 2     | log_out_degree    | log1p(out_degree)                    |
| 3     | log_in_degree     | log1p(in_degree)                     |
| 4     | out_volume        | Sum of outgoing amounts              |
| 5     | in_volume         | Sum of incoming amounts              |
| 6     | log_out_volume    | log1p(out_volume)                    |
| 7     | log_in_volume     | log1p(in_volume)                     |
| 8     | avg_out_amount    | out_volume / out_degree              |
| 9     | avg_in_amount     | in_volume / in_degree                |

### Edge Features (`edge_attr`)

Default edge features (13 dimensions):

| Index | Feature           | Description                          |
|-------|-------------------|--------------------------------------|
| 0     | log_amount        | log1p(amount)                        |
| 1     | norm_amount       | Normalized amount (z-score)          |
| 2     | hour_sin          | sin(2π * hour / 24)                  |
| 3     | hour_cos          | cos(2π * hour / 24)                  |
| 4     | dow_sin           | sin(2π * day_of_week / 7)            |
| 5     | dow_cos           | cos(2π * day_of_week / 7)            |
| 6     | is_weekend        | 1 if Saturday/Sunday                 |
| 7     | is_night          | 1 if 22:00-06:00                     |
| 8-12  | type_onehot       | One-hot encoded transaction type     |

### Edge Timestamps (`edge_ts`)

- **With timestamps**: Seconds since Unix epoch (float64)
- **Without timestamps**: Monotonic indices (0, 1, 2, ...) preserving sort order

Check if real timestamps exist:
```python
is_real_ts = graph.edge_ts.min().item() > 1e9  # After year 2001
```

---

## 6. Validation

### Quick Validation

```bash
# Validate processed data
python -c "from aml_ml.data import load_processed; load_processed('data/datasets', 'amlsim')"

# Validate graph alignment
python scripts/smoke_graph.py --dataset amlsim

# Validate splits
python scripts/smoke_splits.py --dataset amlsim

# Full pipeline smoke test
python scripts/smoke_test.py --dataset amlsim
```

### Programmatic Validation

```python
from aml_ml.data.schema import validate_transactions, validate_graph, validate_splits

# Validate transactions DataFrame
errors = validate_transactions(transactions_df)
if errors:
    for e in errors:
        print(f"ERROR: {e}")

# Validate graph
errors = validate_graph(graph)

# Validate splits against graph
errors = validate_splits(splits_info, graph)
```

---

## 7. Error Messages

Common validation errors and fixes:

| Error | Cause | Fix |
|-------|-------|-----|
| `Missing required column: label` | Raw data doesn't have labels | Add `is_laundering` or `label` column |
| `tx_id contains duplicates` | Non-unique transaction IDs | De-duplicate or add suffix |
| `edge_attr misaligned` | Bug in graph building | Rebuild graph with `build-graph` |
| `splits overlap detected` | Bug in split creation | Recreate splits with `split` command |
| `temporal violation` | Future data in training | Check timestamp parsing |

---

## 8. Dataset-Specific Notes

### AMLSim

- Raw files: `accounts.csv`, `alerts.csv`, `transactions.csv`
- Labels from: `alerts.csv` (alerts linked to transactions)
- Timestamps: Unix milliseconds

### SAML-D

- Raw file: `SAML-D.csv`
- Labels from: `Is Laundering` column
- Timestamps: ISO 8601 format

### AMLWorld

- Raw files: `{variant}_Trans.csv`, `{variant}_accounts.csv`
- Variants: `HI-Small`, `HI-Medium`, `HI-Large`, `LI-Small`, etc.
- Labels from: `Is Laundering` column
- Timestamps: Integer format (days or step number)
