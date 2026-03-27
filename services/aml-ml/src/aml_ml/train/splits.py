"""Advanced split utilities for AML model training.

This module provides:
- Temporal splits (60/20/20) when timestamps are available
- Stratified splits with leakage prevention when timestamps are unavailable
- Graph snapshot utilities for GNN training
- Split artifact persistence

Leakage Prevention Strategy:
---------------------------
For transaction data, information leakage can occur when:
1. Same account appears in both train and test (account-level features leak)
2. Same transaction pattern spans train and test
3. Future information is used to predict past events

Temporal splits naturally prevent (3) but not (1) or (2).
For stratified splits, we attempt to prevent (1) by optionally grouping
by account, but this has limitations (see documentation in functions).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit

from ..utils import get_logger

logger = get_logger(__name__)


@dataclass
class SplitInfo:
    """Metadata about a dataset split.

    The edge indices (train_edge_idx, val_edge_idx, test_edge_idx) refer to
    edge positions in the graph.pt file, which are sorted by timestamp.
    This ensures consistency between splits.json and graph.pt.
    """

    split_type: str  # "temporal" or "stratified"
    train_ratio: float
    val_ratio: float
    test_ratio: float

    # Edge indices - aligned with graph.pt edge ordering
    train_edge_idx: List[int]
    val_edge_idx: List[int]
    test_edge_idx: List[int]

    # Temporal boundaries (only for temporal splits)
    # t1: boundary between train and val (seconds since epoch)
    # t2: boundary between val and test (seconds since epoch)
    t1: Optional[float] = None
    t2: Optional[float] = None
    timestamp_unit: str = "seconds"  # "seconds" or "milliseconds"

    # Statistics
    train_size: int = 0
    val_size: int = 0
    test_size: int = 0
    train_positive_rate: float = 0.0
    val_positive_rate: float = 0.0
    test_positive_rate: float = 0.0

    # Leakage info
    leakage_prevention: str = "none"
    shared_accounts_train_val: int = 0
    shared_accounts_train_test: int = 0

    # Metadata
    created_at: str = ""
    seed: int = 42

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "SplitInfo":
        """Create from dictionary.

        Handles backward compatibility with old field names.
        """
        # Handle backward compatibility
        if "train_indices" in d and "train_edge_idx" not in d:
            d["train_edge_idx"] = d.pop("train_indices")
            d["val_edge_idx"] = d.pop("val_indices")
            d["test_edge_idx"] = d.pop("test_indices")

        # Handle old temporal boundary names
        if "train_end_ts" in d and "t1" not in d:
            d.pop("train_end_ts", None)
            d.pop("val_end_ts", None)
            d.pop("test_end_ts", None)
            d.setdefault("t1", None)
            d.setdefault("t2", None)
            d.setdefault("timestamp_unit", "seconds")

        # Add defaults for new fields
        d.setdefault("t1", None)
        d.setdefault("t2", None)
        d.setdefault("timestamp_unit", "seconds")

        return cls(**d)


def create_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    timestamp_col: str = "ts",
    label_col: str = "label",
    account_cols: Optional[List[str]] = None,
    seed: int = 42,
    prevent_leakage: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitInfo]:
    """Create train/val/test splits with automatic strategy selection.

    Strategy:
    - If valid timestamps exist: use temporal split (preferred for AML)
    - Else: use stratified split with optional leakage prevention

    Args:
        df: Input DataFrame with unified schema.
        train_ratio: Proportion for training (default 0.6).
        val_ratio: Proportion for validation (default 0.2).
        test_ratio: Proportion for test (default 0.2).
        timestamp_col: Column containing timestamps.
        label_col: Column containing labels (0/1).
        account_cols: Columns identifying accounts for leakage prevention.
                     Default: ["src_id", "dst_id"]
        seed: Random seed.
        prevent_leakage: If True, attempt to prevent account leakage.

    Returns:
        Tuple of (train_df, val_df, test_df, split_info).
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1"

    if account_cols is None:
        account_cols = ["src_id", "dst_id"]

    # Check if we have valid timestamps
    has_timestamps = (
        timestamp_col in df.columns
        and pd.api.types.is_datetime64_any_dtype(df[timestamp_col])
        and df[timestamp_col].notna().sum() > len(df) * 0.9  # >90% non-null
    )

    if has_timestamps:
        logger.info("Using temporal split (timestamps available)")
        return create_temporal_split(
            df,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            timestamp_col=timestamp_col,
            label_col=label_col,
            account_cols=account_cols,
            seed=seed,
        )
    else:
        logger.info("Using stratified split (no valid timestamps)")
        return create_stratified_split(
            df,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            label_col=label_col,
            account_cols=account_cols,
            seed=seed,
            prevent_leakage=prevent_leakage,
        )


def create_temporal_split(
    df: pd.DataFrame,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    timestamp_col: str = "ts",
    label_col: str = "label",
    account_cols: Optional[List[str]] = None,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitInfo]:
    """Create temporal split based on timestamps.

    Transactions are sorted by time and split into consecutive windows:
    - Train: [t0, t1)
    - Val:   [t1, t2)
    - Test:  [t2, t3]

    This prevents future information leakage but accounts may appear
    across splits (which is realistic for AML).

    The returned indices are aligned with the sorted order (by timestamp),
    matching the edge ordering in graph.pt.

    Args:
        df: Input DataFrame.
        train_ratio: Proportion for training.
        val_ratio: Proportion for validation.
        test_ratio: Proportion for test.
        timestamp_col: Column with timestamps.
        label_col: Column with labels.
        account_cols: Account columns for leakage analysis.
        seed: Random seed (unused for temporal, kept for API consistency).

    Returns:
        Tuple of (train_df, val_df, test_df, split_info).
    """
    if account_cols is None:
        account_cols = ["src_id", "dst_id"]

    # Sort by timestamp - this matches graph.pt edge ordering
    df_sorted = df.sort_values(timestamp_col).reset_index(drop=True)
    n = len(df_sorted)

    # Calculate split points
    train_end_idx = int(n * train_ratio)
    val_end_idx = int(n * (train_ratio + val_ratio))

    # Edge indices in sorted order (matching graph.pt)
    train_edge_idx = list(range(0, train_end_idx))
    val_edge_idx = list(range(train_end_idx, val_end_idx))
    test_edge_idx = list(range(val_end_idx, n))

    # Split DataFrames
    train_df = df_sorted.iloc[train_edge_idx].copy()
    val_df = df_sorted.iloc[val_edge_idx].copy()
    test_df = df_sorted.iloc[test_edge_idx].copy()

    # Get temporal boundaries in seconds since epoch
    train_end_ts = train_df[timestamp_col].max()
    val_end_ts = val_df[timestamp_col].max()

    # Convert to seconds since epoch
    t1 = None
    t2 = None
    if pd.notna(train_end_ts):
        t1 = pd.Timestamp(train_end_ts).timestamp()  # seconds since epoch
    if pd.notna(val_end_ts):
        t2 = pd.Timestamp(val_end_ts).timestamp()

    # Analyze account overlap
    train_accounts = _get_accounts(train_df, account_cols)
    val_accounts = _get_accounts(val_df, account_cols)
    test_accounts = _get_accounts(test_df, account_cols)

    shared_train_val = len(train_accounts & val_accounts)
    shared_train_test = len(train_accounts & test_accounts)

    # Create split info with edge indices
    split_info = SplitInfo(
        split_type="temporal",
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        train_edge_idx=train_edge_idx,
        val_edge_idx=val_edge_idx,
        test_edge_idx=test_edge_idx,
        t1=t1,
        t2=t2,
        timestamp_unit="seconds",
        train_size=len(train_df),
        val_size=len(val_df),
        test_size=len(test_df),
        train_positive_rate=train_df[label_col].mean() if label_col in train_df else 0,
        val_positive_rate=val_df[label_col].mean() if label_col in val_df else 0,
        test_positive_rate=test_df[label_col].mean() if label_col in test_df else 0,
        leakage_prevention="temporal",
        shared_accounts_train_val=shared_train_val,
        shared_accounts_train_test=shared_train_test,
        created_at=datetime.now().isoformat(),
        seed=seed,
    )

    logger.info(f"Temporal split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    logger.info(f"Time boundaries: t1={t1} (train/val), t2={t2} (val/test) [seconds since epoch]")
    logger.info(f"Account overlap: train-val={shared_train_val}, train-test={shared_train_test}")

    return train_df, val_df, test_df, split_info


def create_stratified_split(
    df: pd.DataFrame,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    label_col: str = "label",
    account_cols: Optional[List[str]] = None,
    seed: int = 42,
    prevent_leakage: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitInfo]:
    """Create stratified split with optional leakage prevention.

    When prevent_leakage=True, we attempt to group transactions by
    account and ensure accounts don't span train/test. However, this
    has limitations:

    Limitations:
    1. If an account has very few transactions, it may be entirely
       in one split (reducing generalization).
    2. Multi-account transactions (sender in train, receiver in test)
       still have some leakage risk.
    3. Stratification by label may conflict with account grouping.

    For best results, use temporal splits when timestamps are available.

    Args:
        df: Input DataFrame.
        train_ratio: Proportion for training.
        val_ratio: Proportion for validation.
        test_ratio: Proportion for test.
        label_col: Column with labels.
        account_cols: Account columns for grouping.
        seed: Random seed.
        prevent_leakage: If True, group by accounts.

    Returns:
        Tuple of (train_df, val_df, test_df, split_info).
    """
    if account_cols is None:
        account_cols = ["src_id", "dst_id"]

    if prevent_leakage and account_cols:
        return _create_grouped_split(
            df, train_ratio, val_ratio, test_ratio,
            label_col, account_cols, seed
        )
    else:
        return _create_simple_stratified_split(
            df, train_ratio, val_ratio, test_ratio,
            label_col, account_cols, seed
        )


def _create_simple_stratified_split(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    label_col: str,
    account_cols: List[str],
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitInfo]:
    """Simple stratified split without leakage prevention.

    For stratified splits, the edge indices still refer to graph.pt ordering
    (which is sorted by timestamp or monotonic). We return the indices that
    correspond to each split in the sorted order.
    """
    # Reset index to have clean 0..n-1 indexing
    df = df.reset_index(drop=True)

    stratify = df[label_col] if label_col in df.columns else None

    # First split: train vs (val + test)
    train_idx, temp_idx = train_test_split(
        np.arange(len(df)),
        train_size=train_ratio,
        stratify=stratify,
        random_state=seed,
    )

    # Second split: val vs test
    val_test_ratio = val_ratio / (val_ratio + test_ratio)
    stratify_temp = df.iloc[temp_idx][label_col] if label_col in df.columns else None

    val_idx_local, test_idx_local = train_test_split(
        np.arange(len(temp_idx)),
        train_size=val_test_ratio,
        stratify=stratify_temp,
        random_state=seed,
    )

    val_idx = temp_idx[val_idx_local]
    test_idx = temp_idx[test_idx_local]

    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()
    test_df = df.iloc[test_idx].copy()

    # Analyze account overlap
    train_accounts = _get_accounts(train_df, account_cols)
    val_accounts = _get_accounts(val_df, account_cols)
    test_accounts = _get_accounts(test_df, account_cols)

    shared_train_val = len(train_accounts & val_accounts)
    shared_train_test = len(train_accounts & test_accounts)

    split_info = SplitInfo(
        split_type="stratified",
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        train_edge_idx=sorted(train_idx.tolist()),
        val_edge_idx=sorted(val_idx.tolist()),
        test_edge_idx=sorted(test_idx.tolist()),
        t1=None,  # No temporal boundaries for stratified splits
        t2=None,
        timestamp_unit="seconds",
        train_size=len(train_df),
        val_size=len(val_df),
        test_size=len(test_df),
        train_positive_rate=train_df[label_col].mean() if label_col in train_df else 0,
        val_positive_rate=val_df[label_col].mean() if label_col in val_df else 0,
        test_positive_rate=test_df[label_col].mean() if label_col in test_df else 0,
        leakage_prevention="none",
        shared_accounts_train_val=shared_train_val,
        shared_accounts_train_test=shared_train_test,
        created_at=datetime.now().isoformat(),
        seed=seed,
    )

    logger.info(f"Stratified split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    logger.warning(f"Account overlap (potential leakage): train-val={shared_train_val}, train-test={shared_train_test}")

    return train_df, val_df, test_df, split_info


def _create_grouped_split(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    label_col: str,
    account_cols: List[str],
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitInfo]:
    """Grouped split to prevent account leakage.

    Groups transactions by the first account column (typically sender)
    and ensures all transactions for an account are in the same split.

    Limitation: Receiver accounts may still span splits.
    """
    # Reset index for clean 0..n-1 indexing
    df = df.reset_index(drop=True)

    # Use first account column for grouping (typically sender)
    group_col = account_cols[0] if account_cols else None

    if group_col is None or group_col not in df.columns:
        logger.warning("No valid group column, falling back to simple stratified split")
        return _create_simple_stratified_split(
            df, train_ratio, val_ratio, test_ratio, label_col, account_cols, seed
        )

    # Create group labels
    groups = df[group_col].values

    # Use GroupShuffleSplit
    gss1 = GroupShuffleSplit(n_splits=1, train_size=train_ratio, random_state=seed)
    train_idx, temp_idx = next(gss1.split(df, groups=groups))

    temp_df = df.iloc[temp_idx]
    temp_groups = groups[temp_idx]

    val_test_ratio = val_ratio / (val_ratio + test_ratio)
    gss2 = GroupShuffleSplit(n_splits=1, train_size=val_test_ratio, random_state=seed)
    val_idx_local, test_idx_local = next(gss2.split(temp_df, groups=temp_groups))

    val_idx = temp_idx[val_idx_local]
    test_idx = temp_idx[test_idx_local]

    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()
    test_df = df.iloc[test_idx].copy()

    # Analyze account overlap (should be minimal for grouped column)
    train_accounts = _get_accounts(train_df, account_cols)
    val_accounts = _get_accounts(val_df, account_cols)
    test_accounts = _get_accounts(test_df, account_cols)

    shared_train_val = len(train_accounts & val_accounts)
    shared_train_test = len(train_accounts & test_accounts)

    split_info = SplitInfo(
        split_type="stratified",
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        train_edge_idx=sorted(train_idx.tolist()),
        val_edge_idx=sorted(val_idx.tolist()),
        test_edge_idx=sorted(test_idx.tolist()),
        t1=None,
        t2=None,
        timestamp_unit="seconds",
        train_size=len(train_df),
        val_size=len(val_df),
        test_size=len(test_df),
        train_positive_rate=train_df[label_col].mean() if label_col in train_df else 0,
        val_positive_rate=val_df[label_col].mean() if label_col in val_df else 0,
        test_positive_rate=test_df[label_col].mean() if label_col in test_df else 0,
        leakage_prevention=f"grouped_by_{group_col}",
        shared_accounts_train_val=shared_train_val,
        shared_accounts_train_test=shared_train_test,
        created_at=datetime.now().isoformat(),
        seed=seed,
    )

    logger.info(f"Grouped split (by {group_col}): train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    logger.info(f"Account overlap after grouping: train-val={shared_train_val}, train-test={shared_train_test}")

    return train_df, val_df, test_df, split_info


def _get_accounts(df: pd.DataFrame, account_cols: List[str]) -> Set[str]:
    """Extract all unique accounts from DataFrame."""
    accounts = set()
    for col in account_cols:
        if col in df.columns:
            accounts.update(df[col].dropna().astype(str).unique())
    return accounts


# =============================================================================
# Graph Snapshot Utilities
# =============================================================================

@dataclass
class GraphSnapshot:
    """A temporal snapshot of the transaction graph."""

    # Edge information
    edge_index: np.ndarray  # [2, num_edges] source and target indices
    edge_times: np.ndarray  # [num_edges] timestamps
    edge_labels: np.ndarray  # [num_edges] labels
    edge_features: Optional[np.ndarray] = None  # [num_edges, num_features]

    # Node mapping
    node_ids: List[str] = None  # Original node IDs
    node_to_idx: Dict[str, int] = None  # Mapping from ID to index

    # Temporal boundaries
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None

    # Evaluation mask (which edges to evaluate on)
    eval_mask: Optional[np.ndarray] = None  # [num_edges] boolean


@dataclass
class GraphSnapshotSplit:
    """Temporal graph snapshots for train/val/test."""

    train_snapshot: GraphSnapshot
    val_snapshot: GraphSnapshot
    test_snapshot: GraphSnapshot

    # Temporal boundaries
    t1: datetime  # Train end
    t2: datetime  # Val end
    t3: datetime  # Test end (last timestamp)

    def to_dict(self) -> Dict:
        """Convert to serializable dictionary."""
        return {
            "t1": str(self.t1),
            "t2": str(self.t2),
            "t3": str(self.t3),
            "train_edges": len(self.train_snapshot.edge_index[0]) if self.train_snapshot.edge_index is not None else 0,
            "val_edges": int(self.val_snapshot.eval_mask.sum()) if self.val_snapshot.eval_mask is not None else 0,
            "test_edges": int(self.test_snapshot.eval_mask.sum()) if self.test_snapshot.eval_mask is not None else 0,
        }


def create_graph_snapshots(
    df: pd.DataFrame,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    timestamp_col: str = "ts",
    src_col: str = "src_id",
    dst_col: str = "dst_id",
    label_col: str = "label",
    feature_cols: Optional[List[str]] = None,
) -> GraphSnapshotSplit:
    """Create temporal graph snapshots for GNN training.

    Snapshot strategy:
    - Train snapshot: Contains edges up to t1 (train only)
    - Val snapshot: Contains edges up to t2, but only evaluate edges in [t1, t2)
    - Test snapshot: Contains edges up to t3, but only evaluate edges in [t2, t3]

    This allows GNN to see historical context while evaluating only on
    new edges. Prevents temporal leakage.

    Args:
        df: Transaction DataFrame with unified schema.
        train_ratio: Proportion of time for training.
        val_ratio: Proportion of time for validation.
        test_ratio: Proportion of time for test.
        timestamp_col: Column with timestamps.
        src_col: Source account column.
        dst_col: Destination account column.
        label_col: Label column.
        feature_cols: Optional edge feature columns.

    Returns:
        GraphSnapshotSplit with train/val/test snapshots.
    """
    # Sort by timestamp
    df_sorted = df.sort_values(timestamp_col).reset_index(drop=True)
    n = len(df_sorted)

    # Calculate temporal boundaries
    train_end_idx = int(n * train_ratio)
    val_end_idx = int(n * (train_ratio + val_ratio))

    t1 = df_sorted[timestamp_col].iloc[train_end_idx - 1]
    t2 = df_sorted[timestamp_col].iloc[val_end_idx - 1]
    t3 = df_sorted[timestamp_col].iloc[-1]

    logger.info(f"Graph snapshot boundaries: t1={t1}, t2={t2}, t3={t3}")

    # Build node mapping from full graph
    all_nodes = set(df_sorted[src_col].unique()) | set(df_sorted[dst_col].unique())
    node_ids = sorted(all_nodes)
    node_to_idx = {n: i for i, n in enumerate(node_ids)}

    # Create train snapshot (edges up to t1)
    train_mask = df_sorted[timestamp_col] <= t1
    train_snapshot = _create_snapshot(
        df_sorted[train_mask],
        node_to_idx,
        node_ids,
        src_col, dst_col, timestamp_col, label_col, feature_cols,
        eval_mask=None,  # Evaluate all train edges
        start_time=df_sorted[timestamp_col].min(),
        end_time=t1,
    )
    # For training, all edges are used for training
    train_snapshot.eval_mask = np.ones(len(train_snapshot.edge_labels), dtype=bool)

    # Create val snapshot (edges up to t2, evaluate only [t1, t2))
    val_mask = df_sorted[timestamp_col] <= t2
    val_df = df_sorted[val_mask]
    val_eval_mask = (val_df[timestamp_col] > t1) & (val_df[timestamp_col] <= t2)
    val_snapshot = _create_snapshot(
        val_df,
        node_to_idx,
        node_ids,
        src_col, dst_col, timestamp_col, label_col, feature_cols,
        eval_mask=val_eval_mask.values,
        start_time=df_sorted[timestamp_col].min(),
        end_time=t2,
    )

    # Create test snapshot (all edges, evaluate only [t2, t3])
    test_eval_mask = df_sorted[timestamp_col] > t2
    test_snapshot = _create_snapshot(
        df_sorted,
        node_to_idx,
        node_ids,
        src_col, dst_col, timestamp_col, label_col, feature_cols,
        eval_mask=test_eval_mask.values,
        start_time=df_sorted[timestamp_col].min(),
        end_time=t3,
    )

    logger.info(f"Train snapshot: {len(train_snapshot.edge_labels)} edges, {train_snapshot.eval_mask.sum()} for training")
    logger.info(f"Val snapshot: {len(val_snapshot.edge_labels)} edges, {val_snapshot.eval_mask.sum()} for evaluation")
    logger.info(f"Test snapshot: {len(test_snapshot.edge_labels)} edges, {test_snapshot.eval_mask.sum()} for evaluation")

    return GraphSnapshotSplit(
        train_snapshot=train_snapshot,
        val_snapshot=val_snapshot,
        test_snapshot=test_snapshot,
        t1=t1,
        t2=t2,
        t3=t3,
    )


def _create_snapshot(
    df: pd.DataFrame,
    node_to_idx: Dict[str, int],
    node_ids: List[str],
    src_col: str,
    dst_col: str,
    timestamp_col: str,
    label_col: str,
    feature_cols: Optional[List[str]],
    eval_mask: Optional[np.ndarray],
    start_time: datetime,
    end_time: datetime,
) -> GraphSnapshot:
    """Create a single graph snapshot from DataFrame."""
    # Build edge index
    src_indices = df[src_col].map(node_to_idx).values
    dst_indices = df[dst_col].map(node_to_idx).values
    edge_index = np.stack([src_indices, dst_indices], axis=0).astype(np.int64)

    # Edge times
    edge_times = df[timestamp_col].values

    # Edge labels
    edge_labels = df[label_col].values.astype(np.int8)

    # Edge features
    edge_features = None
    if feature_cols:
        available_cols = [c for c in feature_cols if c in df.columns]
        if available_cols:
            edge_features = df[available_cols].values.astype(np.float32)

    return GraphSnapshot(
        edge_index=edge_index,
        edge_times=edge_times,
        edge_labels=edge_labels,
        edge_features=edge_features,
        node_ids=node_ids,
        node_to_idx=node_to_idx,
        eval_mask=eval_mask,
        start_time=start_time,
        end_time=end_time,
    )


# =============================================================================
# Persistence
# =============================================================================

def save_split_info(
    split_info: SplitInfo,
    output_path: Path,
) -> None:
    """Save split information to JSON file.

    Args:
        split_info: Split metadata.
        output_path: Path to save JSON file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(split_info.to_dict(), f, indent=2)

    logger.info(f"Split info saved to {output_path}")


def load_split_info(path: Path) -> SplitInfo:
    """Load split information from JSON file.

    Args:
        path: Path to JSON file.

    Returns:
        SplitInfo object.
    """
    with open(path) as f:
        return SplitInfo.from_dict(json.load(f))


def save_graph_snapshot_info(
    snapshot_split: GraphSnapshotSplit,
    output_path: Path,
) -> None:
    """Save graph snapshot metadata to JSON file.

    Args:
        snapshot_split: Graph snapshot split.
        output_path: Path to save JSON file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(snapshot_split.to_dict(), f, indent=2)

    logger.info(f"Graph snapshot info saved to {output_path}")


def prepare_splits(
    data_root: Path,
    dataset: str,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
    prevent_leakage: bool = True,
    variant: str | None = None,
) -> SplitInfo:
    """Prepare and save splits for a dataset.

    Loads processed transactions and creates splits, saving artifacts to:
        data/datasets/<dataset>/processed/splits.json

    IMPORTANT: The DataFrame is pre-sorted by timestamp (matching graph.pt edge ordering)
    before splitting. The resulting edge indices refer to positions in this sorted order,
    ensuring consistency with graph.pt.

    Args:
        data_root: Root data directory.
        dataset: Dataset name.
        train_ratio: Training ratio.
        val_ratio: Validation ratio.
        test_ratio: Test ratio.
        seed: Random seed.
        prevent_leakage: Whether to prevent account leakage.
        variant: AMLworld variant (e.g., LI-Small). Only used for amlworld dataset.

    Returns:
        SplitInfo with split metadata.
    """
    from ..data import load_processed

    # Load transactions
    transactions, _, _ = load_processed(data_root, dataset, variant=variant)
    logger.info(f"Loaded {len(transactions)} transactions from {dataset}")

    # Pre-sort by timestamp to match graph.pt edge ordering
    # This ensures split indices align with graph edge indices
    timestamp_col = "ts"
    if timestamp_col in transactions.columns:
        ts_col = pd.to_datetime(transactions[timestamp_col], errors="coerce")
        valid_ts = ts_col.notna().sum()
        if valid_ts > 0.9 * len(transactions):
            logger.info("Sorting transactions by timestamp to match graph.pt ordering")
            transactions = transactions.sort_values(timestamp_col).reset_index(drop=True)
        else:
            # No valid timestamps - sort by (src_id, dst_id, tx_id) like graph_builder
            sort_cols = [c for c in ["src_id", "dst_id", "tx_id"] if c in transactions.columns]
            if sort_cols:
                logger.info(f"Sorting transactions by {sort_cols} to match graph.pt ordering")
                transactions = transactions.sort_values(sort_cols).reset_index(drop=True)
    else:
        # No timestamp column - sort by available columns
        sort_cols = [c for c in ["src_id", "dst_id", "tx_id"] if c in transactions.columns]
        if sort_cols:
            logger.info(f"Sorting transactions by {sort_cols} to match graph.pt ordering")
            transactions = transactions.sort_values(sort_cols).reset_index(drop=True)

    # Create splits
    train_df, val_df, test_df, split_info = create_splits(
        transactions,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        timestamp_col="ts",
        label_col="label",
        account_cols=["src_id", "dst_id"],
        seed=seed,
        prevent_leakage=prevent_leakage,
    )

    # Save split info
    if dataset == "amlworld" and variant:
        output_path = data_root / dataset / "processed" / variant / "splits.json"
    else:
        output_path = data_root / dataset / "processed" / "splits.json"
    save_split_info(split_info, output_path)

    return split_info
