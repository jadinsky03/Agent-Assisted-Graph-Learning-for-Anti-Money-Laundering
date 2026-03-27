"""Unified schema definitions for cross-dataset compatibility.

All datasets are normalized to these common schemas:

Transaction Schema (transactions.parquet):
    - tx_id: str          # Unique transaction identifier
    - src_id: str         # Source account/entity ID
    - dst_id: str         # Destination account/entity ID
    - ts: datetime64[ns]  # Timestamp
    - amount: float64     # Transaction amount
    - currency: str       # Currency code (e.g., "USD", "EUR")
    - type: str           # Transaction type (e.g., "TRANSFER", "ACH")
    - label: int8         # 0 = legitimate, 1 = laundering/fraud

Account Schema (accounts.parquet):
    - account_id: str     # Unique account identifier
    - bank_id: str        # Bank identifier (null if not available)
    - entity_id: str      # Entity/customer ID (null if not available)
    - country: str        # Country code (null if not available)
    - account_type: str   # Account type (null if not available)
    - label: int8         # 0 = legitimate, 1 = flagged/SAR

Labels Schema (labels.parquet) - optional, for pattern-level labels:
    - pattern_id: str     # Pattern/case identifier
    - pattern_type: str   # Type of laundering pattern
    - tx_ids: list[str]   # List of transaction IDs in pattern
    - account_ids: list[str]  # List of account IDs involved

Field Defaults by Dataset:
    AMLSim:
        - currency: "USD" (not in source)
        - bank_id: null (not in source)
    SAML-D:
        - tx_id: generated from index
        - bank_id: derived from location
    AMLworld:
        - tx_id: generated from index
        - type: from "Payment Format"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import pandas as pd
import pyarrow as pa


# PyArrow schemas for parquet output
TRANSACTION_SCHEMA = pa.schema([
    ("tx_id", pa.string()),
    ("src_id", pa.string()),
    ("dst_id", pa.string()),
    ("ts", pa.timestamp("ns")),
    ("amount", pa.float64()),
    ("currency", pa.string()),
    ("type", pa.string()),
    ("label", pa.int8()),
])

ACCOUNT_SCHEMA = pa.schema([
    ("account_id", pa.string()),
    ("bank_id", pa.string()),
    ("entity_id", pa.string()),
    ("country", pa.string()),
    ("account_type", pa.string()),
    ("label", pa.int8()),
])

LABEL_SCHEMA = pa.schema([
    ("pattern_id", pa.string()),
    ("pattern_type", pa.string()),
    ("tx_ids", pa.list_(pa.string())),
    ("account_ids", pa.list_(pa.string())),
])


@dataclass
class DatasetInfo:
    """Metadata about a loaded dataset."""

    name: str
    n_transactions: int
    n_accounts: int
    n_patterns: int
    positive_rate: float
    date_range: tuple
    currencies: List[str]
    tx_types: List[str]

    def __str__(self) -> str:
        return (
            f"Dataset: {self.name}\n"
            f"  Transactions: {self.n_transactions:,}\n"
            f"  Accounts: {self.n_accounts:,}\n"
            f"  Patterns: {self.n_patterns:,}\n"
            f"  Positive rate: {self.positive_rate:.4%}\n"
            f"  Date range: {self.date_range[0]} to {self.date_range[1]}\n"
            f"  Currencies: {self.currencies}\n"
            f"  Transaction types: {self.tx_types[:5]}{'...' if len(self.tx_types) > 5 else ''}"
        )


def validate_transaction_df(df: pd.DataFrame) -> None:
    """Validate that a DataFrame conforms to the transaction schema."""
    required_cols = ["tx_id", "src_id", "dst_id", "ts", "amount", "currency", "type", "label"]
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Check types
    if not pd.api.types.is_string_dtype(df["tx_id"]):
        raise ValueError("tx_id must be string type")
    if not pd.api.types.is_datetime64_any_dtype(df["ts"]):
        raise ValueError("ts must be datetime type")
    if not pd.api.types.is_numeric_dtype(df["amount"]):
        raise ValueError("amount must be numeric type")
    if not df["label"].isin([0, 1]).all():
        raise ValueError("label must be 0 or 1")


def validate_account_df(df: pd.DataFrame) -> None:
    """Validate that a DataFrame conforms to the account schema."""
    required_cols = ["account_id", "label"]
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def compute_dataset_info(
    name: str,
    transactions_df: pd.DataFrame,
    accounts_df: Optional[pd.DataFrame] = None,
    labels_df: Optional[pd.DataFrame] = None,
) -> DatasetInfo:
    """Compute dataset statistics."""
    return DatasetInfo(
        name=name,
        n_transactions=len(transactions_df),
        n_accounts=len(accounts_df) if accounts_df is not None else 0,
        n_patterns=len(labels_df) if labels_df is not None else 0,
        positive_rate=transactions_df["label"].mean(),
        date_range=(
            transactions_df["ts"].min().isoformat() if pd.notna(transactions_df["ts"].min()) else "N/A",
            transactions_df["ts"].max().isoformat() if pd.notna(transactions_df["ts"].max()) else "N/A",
        ),
        currencies=transactions_df["currency"].dropna().unique().tolist(),
        tx_types=transactions_df["type"].dropna().unique().tolist(),
    )


# =============================================================================
# Comprehensive Validation
# =============================================================================

@dataclass
class ValidationError:
    """A single validation error."""
    field: str
    message: str
    severity: str = "error"  # "error" or "warning"

    def __str__(self) -> str:
        prefix = "ERROR" if self.severity == "error" else "WARNING"
        return f"[{prefix}] {self.field}: {self.message}"


@dataclass
class ValidationResult:
    """Result of schema validation."""
    valid: bool
    errors: List[ValidationError]
    warnings: List[ValidationError]

    def __bool__(self) -> bool:
        return self.valid

    def print_report(self, logger=None) -> None:
        """Print validation report."""
        if logger is None:
            import logging
            logger = logging.getLogger(__name__)

        if self.valid and not self.warnings:
            logger.info("Validation passed")
            return

        for err in self.errors:
            logger.error(str(err))
        for warn in self.warnings:
            logger.warning(str(warn))

        if self.valid:
            logger.info(f"Validation passed with {len(self.warnings)} warnings")
        else:
            logger.error(f"Validation failed: {len(self.errors)} errors, {len(self.warnings)} warnings")


def validate_transactions_comprehensive(
    df: pd.DataFrame,
    strict: bool = False,
) -> ValidationResult:
    """Comprehensive validation of transactions DataFrame.

    Args:
        df: Transactions DataFrame to validate.
        strict: If True, treat warnings as errors.

    Returns:
        ValidationResult with errors and warnings.
    """
    errors: List[ValidationError] = []
    warnings: List[ValidationError] = []

    required_cols = ["tx_id", "src_id", "dst_id", "ts", "amount", "currency", "type", "label"]

    # Check required columns exist
    for col in required_cols:
        if col not in df.columns:
            errors.append(ValidationError(
                field=col,
                message=f"Missing required column '{col}'",
            ))

    # If missing required columns, can't continue validation
    if errors:
        return ValidationResult(valid=False, errors=errors, warnings=warnings)

    # Validate tx_id uniqueness
    if df["tx_id"].duplicated().any():
        n_dups = df["tx_id"].duplicated().sum()
        errors.append(ValidationError(
            field="tx_id",
            message=f"Contains {n_dups:,} duplicate values (must be unique)",
        ))

    # Validate src_id/dst_id not null
    for col in ["src_id", "dst_id"]:
        null_count = df[col].isna().sum()
        if null_count > 0:
            errors.append(ValidationError(
                field=col,
                message=f"Contains {null_count:,} null values (not allowed)",
            ))

    # Validate label values
    if "label" in df.columns:
        label_vals = df["label"].dropna().unique()
        invalid_labels = set(label_vals) - {0, 1}
        if invalid_labels:
            errors.append(ValidationError(
                field="label",
                message=f"Contains invalid values {invalid_labels} (must be 0 or 1)",
            ))

        null_labels = df["label"].isna().sum()
        if null_labels > 0:
            errors.append(ValidationError(
                field="label",
                message=f"Contains {null_labels:,} null values (not allowed)",
            ))

    # Validate amount is numeric
    if "amount" in df.columns:
        if not pd.api.types.is_numeric_dtype(df["amount"]):
            try:
                pd.to_numeric(df["amount"], errors="raise")
            except (ValueError, TypeError):
                errors.append(ValidationError(
                    field="amount",
                    message="Contains non-numeric values",
                ))

        neg_count = (df["amount"] < 0).sum()
        if neg_count > 0:
            warnings.append(ValidationError(
                field="amount",
                message=f"Contains {neg_count:,} negative values (will use absolute value)",
                severity="warning",
            ))

    # Validate timestamp parseability
    if "ts" in df.columns:
        try:
            ts = pd.to_datetime(df["ts"], errors="coerce")
            invalid_ts = ts.isna().sum()
            valid_pct = 1 - (invalid_ts / len(df))

            if valid_pct < 0.5:
                errors.append(ValidationError(
                    field="ts",
                    message=f"Only {valid_pct:.1%} of timestamps are valid (need >50%)",
                ))
            elif valid_pct < 0.9:
                warnings.append(ValidationError(
                    field="ts",
                    message=f"Only {valid_pct:.1%} of timestamps are valid (>90% recommended for temporal features)",
                    severity="warning",
                ))
        except Exception as e:
            errors.append(ValidationError(
                field="ts",
                message=f"Cannot parse timestamps: {e}",
            ))

    # Check for empty DataFrame
    if len(df) == 0:
        errors.append(ValidationError(
            field="transactions",
            message="DataFrame is empty (no transactions)",
        ))

    # Check label distribution
    if "label" in df.columns and len(df) > 0:
        pos_rate = df["label"].mean()
        if pos_rate == 0:
            warnings.append(ValidationError(
                field="label",
                message="No positive labels (all transactions are normal)",
                severity="warning",
            ))
        elif pos_rate == 1:
            warnings.append(ValidationError(
                field="label",
                message="All labels are positive (no normal transactions)",
                severity="warning",
            ))

    valid = len(errors) == 0
    if strict:
        valid = valid and len(warnings) == 0

    return ValidationResult(valid=valid, errors=errors, warnings=warnings)


def validate_graph(graph) -> ValidationResult:
    """Validate PyG graph against schema contract.

    Args:
        graph: PyTorch Geometric Data object.

    Returns:
        ValidationResult with errors and warnings.
    """
    errors: List[ValidationError] = []
    warnings: List[ValidationError] = []

    required_attrs = ["x", "edge_index", "edge_attr", "edge_y", "edge_ts", "num_nodes", "node_id_map", "node_ids"]

    # Check required attributes
    for attr in required_attrs:
        if not hasattr(graph, attr) or getattr(graph, attr) is None:
            errors.append(ValidationError(
                field=attr,
                message=f"Missing required attribute '{attr}'",
            ))

    if errors:
        return ValidationResult(valid=False, errors=errors, warnings=warnings)

    # Get edge count for alignment checks
    n_edges = graph.edge_index.size(1)

    # Check edge_attr alignment
    if graph.edge_attr.size(0) != n_edges:
        errors.append(ValidationError(
            field="edge_attr",
            message=f"Size mismatch: edge_attr.size(0)={graph.edge_attr.size(0)} != edge_index.size(1)={n_edges}",
        ))

    # Check edge_y alignment
    if graph.edge_y.size(0) != n_edges:
        errors.append(ValidationError(
            field="edge_y",
            message=f"Size mismatch: edge_y.size(0)={graph.edge_y.size(0)} != edge_index.size(1)={n_edges}",
        ))

    # Check edge_ts alignment
    if graph.edge_ts.size(0) != n_edges:
        errors.append(ValidationError(
            field="edge_ts",
            message=f"Size mismatch: edge_ts.size(0)={graph.edge_ts.size(0)} != edge_index.size(1)={n_edges}",
        ))

    # Check node features alignment
    if graph.x.size(0) != graph.num_nodes:
        errors.append(ValidationError(
            field="x",
            message=f"Size mismatch: x.size(0)={graph.x.size(0)} != num_nodes={graph.num_nodes}",
        ))

    # Check node_id_map alignment
    if len(graph.node_id_map) != graph.num_nodes:
        errors.append(ValidationError(
            field="node_id_map",
            message=f"Size mismatch: len(node_id_map)={len(graph.node_id_map)} != num_nodes={graph.num_nodes}",
        ))

    # Check node_ids alignment
    if len(graph.node_ids) != graph.num_nodes:
        errors.append(ValidationError(
            field="node_ids",
            message=f"Size mismatch: len(node_ids)={len(graph.node_ids)} != num_nodes={graph.num_nodes}",
        ))

    # Check edge_index values are valid
    max_node = graph.edge_index.max().item()
    if max_node >= graph.num_nodes:
        errors.append(ValidationError(
            field="edge_index",
            message=f"Contains node index {max_node} >= num_nodes={graph.num_nodes}",
        ))

    min_node = graph.edge_index.min().item()
    if min_node < 0:
        errors.append(ValidationError(
            field="edge_index",
            message=f"Contains negative node index {min_node}",
        ))

    # Check edge_y values
    unique_labels = graph.edge_y.unique().tolist()
    invalid_labels = [l for l in unique_labels if l not in [0, 1]]
    if invalid_labels:
        errors.append(ValidationError(
            field="edge_y",
            message=f"Contains invalid label values {invalid_labels} (must be 0 or 1)",
        ))

    # Warnings for data quality
    pos_rate = (graph.edge_y == 1).float().mean().item()
    if pos_rate == 0:
        warnings.append(ValidationError(
            field="edge_y",
            message="No positive labels in graph",
            severity="warning",
        ))
    elif pos_rate == 1:
        warnings.append(ValidationError(
            field="edge_y",
            message="All edges are positive (suspicious)",
            severity="warning",
        ))

    valid = len(errors) == 0
    return ValidationResult(valid=valid, errors=errors, warnings=warnings)


def validate_splits(splits_data: dict, graph=None) -> ValidationResult:
    """Validate splits.json against schema contract.

    Args:
        splits_data: Parsed splits.json dictionary.
        graph: Optional PyG graph for cross-validation.

    Returns:
        ValidationResult with errors and warnings.
    """
    errors: List[ValidationError] = []
    warnings: List[ValidationError] = []

    required_fields = ["split_type", "train_edge_idx", "val_edge_idx", "test_edge_idx", "train_size", "val_size", "test_size"]

    # Check required fields
    for field in required_fields:
        if field not in splits_data:
            errors.append(ValidationError(
                field=field,
                message=f"Missing required field '{field}'",
            ))

    if errors:
        return ValidationResult(valid=False, errors=errors, warnings=warnings)

    # Get indices
    train_idx = set(splits_data["train_edge_idx"])
    val_idx = set(splits_data["val_edge_idx"])
    test_idx = set(splits_data["test_edge_idx"])

    # Check no overlap
    train_val = train_idx & val_idx
    if train_val:
        errors.append(ValidationError(
            field="train_edge_idx/val_edge_idx",
            message=f"Overlap detected: {len(train_val)} shared indices",
        ))

    train_test = train_idx & test_idx
    if train_test:
        errors.append(ValidationError(
            field="train_edge_idx/test_edge_idx",
            message=f"Overlap detected: {len(train_test)} shared indices",
        ))

    val_test = val_idx & test_idx
    if val_test:
        errors.append(ValidationError(
            field="val_edge_idx/test_edge_idx",
            message=f"Overlap detected: {len(val_test)} shared indices",
        ))

    # Check sizes match
    if len(train_idx) != splits_data["train_size"]:
        errors.append(ValidationError(
            field="train_size",
            message=f"Mismatch: train_size={splits_data['train_size']} != len(train_edge_idx)={len(train_idx)}",
        ))

    # Validate against graph if provided
    if graph is not None:
        n_edges = graph.edge_index.size(1)
        all_idx = train_idx | val_idx | test_idx

        # Check coverage
        if len(all_idx) != n_edges:
            warnings.append(ValidationError(
                field="splits",
                message=f"Splits cover {len(all_idx)} edges, graph has {n_edges} edges",
                severity="warning",
            ))

        # Check index range
        max_idx = max(all_idx) if all_idx else 0
        if max_idx >= n_edges:
            errors.append(ValidationError(
                field="edge_idx",
                message=f"Index {max_idx} >= n_edges={n_edges}",
            ))

        min_idx = min(all_idx) if all_idx else 0
        if min_idx < 0:
            errors.append(ValidationError(
                field="edge_idx",
                message=f"Negative index {min_idx}",
            ))

        # Temporal ordering check
        if splits_data.get("split_type") == "temporal" and hasattr(graph, "edge_ts"):
            train_list = list(train_idx)
            val_list = list(val_idx)
            test_list = list(test_idx)

            if train_list and val_list:
                train_max = graph.edge_ts[train_list].max().item()
                val_min = graph.edge_ts[val_list].min().item()
                if train_max > val_min:
                    errors.append(ValidationError(
                        field="temporal_order",
                        message=f"Temporal violation: max(train_ts)={train_max:.2f} > min(val_ts)={val_min:.2f}",
                    ))

            if val_list and test_list:
                val_max = graph.edge_ts[val_list].max().item()
                test_min = graph.edge_ts[test_list].min().item()
                if val_max > test_min:
                    errors.append(ValidationError(
                        field="temporal_order",
                        message=f"Temporal violation: max(val_ts)={val_max:.2f} > min(test_ts)={test_min:.2f}",
                    ))

    valid = len(errors) == 0
    return ValidationResult(valid=valid, errors=errors, warnings=warnings)
