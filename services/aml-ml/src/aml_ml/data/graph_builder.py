"""Graph construction for PyTorch Geometric.

Builds heterogeneous transaction graphs from normalized parquet data:
- Nodes: Unique account IDs (from src_id and dst_id)
- Edges: Transactions connecting accounts
- Edge attributes: amount features, time features, type/currency encodings
- Node attributes: aggregated statistics (degree, volume, etc.)

Supports efficient processing of large datasets via pyarrow streaming.

Output PyG Data object contains:
- data.x: Node features [num_nodes, node_feat_dim]
- data.edge_index: Edge connectivity [2, num_edges]
- data.edge_attr: Edge features [num_edges, edge_feat_dim]
- data.edge_y: Edge labels [num_edges] (1=illicit, 0=normal)
- data.edge_ts: Edge timestamps [num_edges] (seconds since epoch; float64)
- data.y: Node labels [num_nodes] (optional, from accounts)
- data.node_id_map: Dict mapping original account_id -> node index
- data.node_ids: Tensor of original account IDs [num_nodes]

Edges are sorted by timestamp (if available), otherwise by (src_id, dst_id, tx_id).
If a dataset lacks timestamps, edge_ts contains monotonic indices to preserve ordering.

Output:
    data/datasets/<dataset>/processed/graph.pt
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

from ..utils import get_logger

logger = get_logger(__name__)

# Try to import PyTorch Geometric
try:
    import torch
    from torch_geometric.data import Data
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    torch = None
    Data = None


class GraphBuilder:
    """Build PyTorch Geometric graphs from transaction data.

    Constructs a heterogeneous graph where:
    - Nodes represent accounts
    - Edges represent transactions (src -> dst)
    - Edge features include amount, time, and categorical encodings
    - Node features include aggregated transaction statistics
    """

    def __init__(self, chunk_size: int = 100_000):
        """Initialize graph builder.

        Args:
            chunk_size: Number of rows to process at a time for large files.
        """
        if not _HAS_TORCH:
            raise ImportError(
                "PyTorch and torch_geometric are required for graph building. "
                "Install with: pip install torch torch_geometric"
            )

        self.chunk_size = chunk_size
        self.type_encoder: Optional[LabelEncoder] = None
        self.currency_encoder: Optional[LabelEncoder] = None
        self._has_timestamps: bool = False  # Track if real timestamps exist

    def build_from_parquet(
        self,
        transactions_path: Path,
        accounts_path: Optional[Path] = None,
        output_path: Optional[Path] = None,
    ) -> Data:
        """Build graph from parquet files with streaming support.

        Args:
            transactions_path: Path to transactions.parquet.
            accounts_path: Optional path to accounts.parquet for node labels.
            output_path: If provided, save graph to this path.

        Returns:
            PyG Data object.
        """
        logger.info(f"Building graph from {transactions_path}")

        # Read parquet metadata to check size
        parquet_file = pq.ParquetFile(transactions_path)
        n_rows = parquet_file.metadata.num_rows
        n_row_groups = parquet_file.metadata.num_row_groups

        logger.info(f"  Total rows: {n_rows:,}, row groups: {n_row_groups}")

        # Decide whether to stream or load fully
        if n_rows > 1_000_000:
            logger.info("  Using streaming mode for large file...")
            graph = self._build_streaming(parquet_file, accounts_path)
        else:
            df = pd.read_parquet(transactions_path)
            accounts_df = None
            if accounts_path and accounts_path.exists():
                accounts_df = pd.read_parquet(accounts_path)
            graph = self.build_from_dataframe(df, accounts_df)

        # Save if requested
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Save metadata to sidecar file BEFORE saving graph
            # (so we can remove _metadata from graph object)
            if hasattr(graph, "_metadata") and graph._metadata:
                from .graph_utils import save_graph_metadata
                save_graph_metadata(graph._metadata, output_path.parent)
                # Remove temporary _metadata attr before saving graph
                del graph._metadata

            torch.save(graph, output_path)
            logger.info(f"  Graph saved to {output_path}")

        return graph

    def build_from_dataframe(
        self,
        transactions_df: pd.DataFrame,
        accounts_df: Optional[pd.DataFrame] = None,
    ) -> Data:
        """Build graph from pandas DataFrames.

        Args:
            transactions_df: Transactions with unified schema.
            accounts_df: Optional accounts for node labels.

        Returns:
            PyG Data object with all required fields.
        """
        logger.info("Building graph from DataFrame...")

        # 0. Sort edges for stable ordering
        df_sorted = self._sort_transactions(transactions_df)
        logger.info(f"  Sorted {len(df_sorted):,} transactions")

        # 1. Build node mapping (account_id -> node_idx)
        node_mapping, n_nodes, node_ids = self._build_node_mapping(df_sorted)
        logger.info(f"  Nodes: {n_nodes:,}")

        # 2. Build edge index
        edge_index = self._build_edge_index(df_sorted, node_mapping)
        logger.info(f"  Edges: {edge_index.shape[1]:,}")

        # 3. Build edge features
        edge_attr = self._build_edge_features(df_sorted)
        logger.info(f"  Edge features: {edge_attr.shape[1]}")

        # 4. Build edge labels
        edge_labels = torch.tensor(
            df_sorted["label"].values, dtype=torch.long
        )

        # 5. Build edge timestamps
        edge_ts = self._build_edge_timestamps(df_sorted)
        logger.info(f"  Edge timestamps: has_real_ts={self._has_timestamps}")

        # 6. Build node features (aggregated statistics)
        node_features = self._build_node_features(
            df_sorted, node_mapping, n_nodes
        )
        logger.info(f"  Node features: {node_features.shape[1]}")

        # 7. Build node labels (from accounts if available)
        node_labels = self._build_node_labels(
            accounts_df, node_mapping, n_nodes
        )

        # 8. Create PyG Data object
        # NOTE: We do NOT store node_id_map or node_ids in the Data object
        # because they are Python dicts/lists that break LinkNeighborLoader.
        # Instead, they are saved to a separate metadata sidecar file.
        graph = Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=node_labels,
            edge_y=edge_labels,
            edge_ts=edge_ts,
            num_nodes=n_nodes,
        )

        # Store metadata separately (will be saved to sidecar file by caller)
        graph._metadata = {
            "node_id_map": node_mapping,
            "node_ids": node_ids,
        }

        logger.info(f"  Graph built: {graph}")
        return graph

    def _build_streaming(
        self,
        parquet_file: pq.ParquetFile,
        accounts_path: Optional[Path] = None,
    ) -> Data:
        """Build graph by streaming through parquet row groups.

        This method is memory-efficient for large files by:
        1. First pass: collect unique accounts and fit encoders, check for timestamps
        2. Second pass: build edge features and node aggregates
        3. Sort all edges by timestamp (or monotonic index)
        """
        logger.info("  Pass 1: Collecting unique accounts and fitting encoders...")

        all_accounts = set()
        all_types = set()
        all_currencies = set()
        has_ts_col = False
        valid_ts_count = 0
        total_rows = 0

        for i in tqdm(range(parquet_file.metadata.num_row_groups), desc="Pass 1"):
            chunk = parquet_file.read_row_group(i).to_pandas()
            total_rows += len(chunk)
            all_accounts.update(chunk["src_id"].unique())
            all_accounts.update(chunk["dst_id"].unique())
            all_types.update(chunk["type"].dropna().unique())
            all_currencies.update(chunk["currency"].dropna().unique())

            # Check for timestamps
            if "ts" in chunk.columns:
                has_ts_col = True
                ts_col = pd.to_datetime(chunk["ts"], errors="coerce")
                valid_ts_count += ts_col.notna().sum()

        # Determine if we have usable timestamps
        self._has_timestamps = has_ts_col and valid_ts_count > 0.9 * total_rows

        # Build node mapping
        all_accounts = sorted(all_accounts)
        node_mapping = {acc: idx for idx, acc in enumerate(all_accounts)}
        n_nodes = len(all_accounts)
        node_ids = all_accounts  # List of original account IDs
        logger.info(f"    Unique accounts: {n_nodes:,}")
        logger.info(f"    Has timestamps: {self._has_timestamps}")

        # Fit encoders
        self.type_encoder = LabelEncoder()
        self.type_encoder.fit(list(all_types) + ["__UNKNOWN__"])

        self.currency_encoder = LabelEncoder()
        self.currency_encoder.fit(list(all_currencies) + ["__UNKNOWN__"])

        logger.info("  Pass 2: Building edges and features...")

        edge_src = []
        edge_dst = []
        edge_features_list = []
        edge_labels_list = []
        edge_ts_list = []

        # Node aggregates
        node_out_count = defaultdict(int)
        node_in_count = defaultdict(int)
        node_out_sum = defaultdict(float)
        node_in_sum = defaultdict(float)

        running_idx = 0  # For monotonic index when no timestamps

        for i in tqdm(range(parquet_file.metadata.num_row_groups), desc="Pass 2"):
            chunk = parquet_file.read_row_group(i).to_pandas()

            # Edge indices
            src_indices = [node_mapping[s] for s in chunk["src_id"]]
            dst_indices = [node_mapping[d] for d in chunk["dst_id"]]
            edge_src.extend(src_indices)
            edge_dst.extend(dst_indices)

            # Edge features
            chunk_features = self._compute_edge_features_chunk(chunk)
            edge_features_list.append(chunk_features)

            # Edge labels
            edge_labels_list.append(chunk["label"].values)

            # Edge timestamps
            if self._has_timestamps:
                ts_col = pd.to_datetime(chunk["ts"], errors="coerce")
                ts_seconds = ts_col.astype("int64") / 1e9
                ts_seconds = ts_seconds.fillna(0).values
                edge_ts_list.append(ts_seconds)
            else:
                # Monotonic index
                edge_ts_list.append(np.arange(running_idx, running_idx + len(chunk), dtype=np.float64))
                running_idx += len(chunk)

            # Update node aggregates
            for src, dst, amt in zip(
                chunk["src_id"], chunk["dst_id"], chunk["amount"]
            ):
                src_idx = node_mapping[src]
                dst_idx = node_mapping[dst]
                node_out_count[src_idx] += 1
                node_in_count[dst_idx] += 1
                node_out_sum[src_idx] += amt
                node_in_sum[dst_idx] += amt

        # Combine all edge data
        edge_src = np.array(edge_src)
        edge_dst = np.array(edge_dst)
        edge_attr_np = np.vstack(edge_features_list)
        edge_labels_np = np.concatenate(edge_labels_list)
        edge_ts_np = np.concatenate(edge_ts_list)

        # Sort by timestamp for stable ordering
        sort_idx = np.argsort(edge_ts_np, kind="stable")
        edge_src = edge_src[sort_idx]
        edge_dst = edge_dst[sort_idx]
        edge_attr_np = edge_attr_np[sort_idx]
        edge_labels_np = edge_labels_np[sort_idx]
        edge_ts_np = edge_ts_np[sort_idx]

        # Convert to tensors
        edge_index = torch.tensor(
            np.stack([edge_src, edge_dst]), dtype=torch.long
        )
        edge_attr = torch.tensor(edge_attr_np, dtype=torch.float32)
        edge_labels = torch.tensor(edge_labels_np, dtype=torch.long)
        edge_ts = torch.tensor(edge_ts_np, dtype=torch.float64)

        # Build node features from aggregates
        node_features = self._build_node_features_from_aggregates(
            n_nodes, node_out_count, node_in_count, node_out_sum, node_in_sum
        )

        # Build node labels
        accounts_df = None
        if accounts_path and accounts_path.exists():
            accounts_df = pd.read_parquet(accounts_path)
        node_labels = self._build_node_labels(accounts_df, node_mapping, n_nodes)

        # Create PyG Data object
        # NOTE: We do NOT store node_id_map or node_ids in the Data object
        # because they are Python dicts/lists that break LinkNeighborLoader.
        # Instead, they are saved to a separate metadata sidecar file.
        graph = Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=node_labels,
            edge_y=edge_labels,
            edge_ts=edge_ts,
            num_nodes=n_nodes,
        )

        # Store metadata separately (will be saved to sidecar file by caller)
        graph._metadata = {
            "node_id_map": node_mapping,
            "node_ids": node_ids,
        }

        logger.info(f"  Graph built: {graph}")
        return graph

    def _sort_transactions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sort transactions for stable edge ordering.

        Priority:
        1. If 'ts' column exists and has valid timestamps, sort by timestamp
        2. Otherwise, sort by (src_id, dst_id, tx_id) for deterministic ordering
        """
        df = df.copy()

        # Check if we have usable timestamps
        if "ts" in df.columns:
            ts_col = pd.to_datetime(df["ts"], errors="coerce")
            valid_ts = ts_col.notna().sum()
            if valid_ts > 0.9 * len(df):  # At least 90% valid
                self._has_timestamps = True
                df["_sort_ts"] = ts_col.fillna(ts_col.min())
                df = df.sort_values("_sort_ts", kind="stable").drop(columns=["_sort_ts"])
                df = df.reset_index(drop=True)
                return df

        # Fall back to (src_id, dst_id, tx_id) sorting
        self._has_timestamps = False
        sort_cols = []
        for col in ["src_id", "dst_id", "tx_id"]:
            if col in df.columns:
                sort_cols.append(col)

        if sort_cols:
            df = df.sort_values(sort_cols, kind="stable")

        df = df.reset_index(drop=True)
        return df

    def _build_edge_timestamps(self, df: pd.DataFrame) -> torch.Tensor:
        """Build edge timestamp tensor.

        Returns timestamps in seconds since epoch (float64).
        If no valid timestamps exist, returns monotonic indices.
        """
        n = len(df)

        if "ts" in df.columns and self._has_timestamps:
            ts_col = pd.to_datetime(df["ts"], errors="coerce")
            # Convert to seconds since epoch
            ts_seconds = ts_col.astype("int64") / 1e9  # nanoseconds to seconds
            # Fill NaN with 0 (shouldn't happen if _has_timestamps is True)
            ts_seconds = ts_seconds.fillna(0).values
            return torch.tensor(ts_seconds, dtype=torch.float64)

        # No timestamps: return monotonic indices to preserve sort order
        return torch.tensor(np.arange(n, dtype=np.float64), dtype=torch.float64)

    def _build_node_mapping(
        self, df: pd.DataFrame
    ) -> Tuple[Dict[str, int], int, torch.Tensor]:
        """Build mapping from account_id to node index.

        Returns:
            node_mapping: Dict mapping account_id -> node index
            n_nodes: Number of unique nodes
            node_ids: Tensor of original account IDs (as strings stored in list)
        """
        all_accounts = set(df["src_id"].unique()) | set(df["dst_id"].unique())
        all_accounts = sorted(all_accounts)
        node_mapping = {acc: idx for idx, acc in enumerate(all_accounts)}

        # Store original IDs - can't put strings in tensor, so store as list
        # This gets saved with the graph as a Python list
        node_ids = all_accounts  # List of original account IDs

        return node_mapping, len(all_accounts), node_ids

    def _build_edge_index(
        self,
        df: pd.DataFrame,
        node_mapping: Dict[str, int],
    ) -> torch.Tensor:
        """Build edge index tensor [2, num_edges]."""
        src_indices = df["src_id"].map(node_mapping).values
        dst_indices = df["dst_id"].map(node_mapping).values

        edge_index = torch.tensor(
            [src_indices, dst_indices], dtype=torch.long
        )
        return edge_index

    def _build_edge_features(self, df: pd.DataFrame) -> torch.Tensor:
        """Build edge feature tensor.

        Features:
        - Amount: log1p, normalized
        - Time: hour (sin/cos), day of week (sin/cos), is_weekend, is_night
        - Type: label encoded
        - Currency: label encoded
        """
        # Fit encoders if not already fitted
        if self.type_encoder is None:
            self.type_encoder = LabelEncoder()
            types = df["type"].fillna("__UNKNOWN__").astype(str)
            self.type_encoder.fit(list(types.unique()) + ["__UNKNOWN__"])

        if self.currency_encoder is None:
            self.currency_encoder = LabelEncoder()
            currencies = df["currency"].fillna("__UNKNOWN__").astype(str)
            self.currency_encoder.fit(list(currencies.unique()) + ["__UNKNOWN__"])

        features = self._compute_edge_features_chunk(df)
        return torch.tensor(features, dtype=torch.float32)

    def _compute_edge_features_chunk(self, df: pd.DataFrame) -> np.ndarray:
        """Compute edge features for a chunk of transactions."""
        n = len(df)
        features = []

        # Amount features
        amount = df["amount"].values
        features.append(np.log1p(np.abs(amount)).reshape(-1, 1))  # log1p

        # Normalized amount (clip to avoid extreme outliers)
        amount_norm = np.clip(amount, 0, np.percentile(amount, 99))
        amount_norm = amount_norm / (amount_norm.max() + 1e-10)
        features.append(amount_norm.reshape(-1, 1))

        # Time features
        if "ts" in df.columns:
            ts = pd.to_datetime(df["ts"], errors="coerce")

            # Hour (cyclical encoding)
            hour = ts.dt.hour.fillna(12).values
            features.append(np.sin(2 * np.pi * hour / 24).reshape(-1, 1))
            features.append(np.cos(2 * np.pi * hour / 24).reshape(-1, 1))

            # Day of week (cyclical encoding)
            dow = ts.dt.dayofweek.fillna(3).values
            features.append(np.sin(2 * np.pi * dow / 7).reshape(-1, 1))
            features.append(np.cos(2 * np.pi * dow / 7).reshape(-1, 1))

            # Binary features
            is_weekend = (dow >= 5).astype(float).reshape(-1, 1)
            is_night = ((hour >= 22) | (hour < 6)).astype(float).reshape(-1, 1)
            features.append(is_weekend)
            features.append(is_night)
        else:
            # Add placeholder time features
            features.extend([np.zeros((n, 1)) for _ in range(6)])

        # Type encoding
        if self.type_encoder is not None:
            types = df["type"].fillna("__UNKNOWN__").astype(str)
            type_encoded = np.zeros(n)
            for i, t in enumerate(types):
                if t in self.type_encoder.classes_:
                    type_encoded[i] = self.type_encoder.transform([t])[0]
                else:
                    type_encoded[i] = self.type_encoder.transform(["__UNKNOWN__"])[0]
            # Normalize by number of classes
            type_encoded = type_encoded / (len(self.type_encoder.classes_) + 1)
            features.append(type_encoded.reshape(-1, 1))
        else:
            features.append(np.zeros((n, 1)))

        # Currency encoding
        if self.currency_encoder is not None:
            currencies = df["currency"].fillna("__UNKNOWN__").astype(str)
            curr_encoded = np.zeros(n)
            for i, c in enumerate(currencies):
                if c in self.currency_encoder.classes_:
                    curr_encoded[i] = self.currency_encoder.transform([c])[0]
                else:
                    curr_encoded[i] = self.currency_encoder.transform(["__UNKNOWN__"])[0]
            curr_encoded = curr_encoded / (len(self.currency_encoder.classes_) + 1)
            features.append(curr_encoded.reshape(-1, 1))
        else:
            features.append(np.zeros((n, 1)))

        return np.hstack(features)

    def _build_node_features(
        self,
        df: pd.DataFrame,
        node_mapping: Dict[str, int],
        n_nodes: int,
    ) -> torch.Tensor:
        """Build node features from transaction aggregates.

        Features per node:
        - Out-degree (count of outgoing transactions)
        - In-degree (count of incoming transactions)
        - Total out-volume (sum of outgoing amounts)
        - Total in-volume (sum of incoming amounts)
        - Avg out-amount
        - Avg in-amount
        - log versions of above
        """
        # Aggregate stats
        out_count = defaultdict(int)
        in_count = defaultdict(int)
        out_sum = defaultdict(float)
        in_sum = defaultdict(float)

        for _, row in tqdm(
            df.iterrows(), total=len(df), desc="Aggregating node stats", disable=len(df) < 50000
        ):
            src_idx = node_mapping[row["src_id"]]
            dst_idx = node_mapping[row["dst_id"]]
            amt = row["amount"]

            out_count[src_idx] += 1
            in_count[dst_idx] += 1
            out_sum[src_idx] += amt
            in_sum[dst_idx] += amt

        return self._build_node_features_from_aggregates(
            n_nodes, out_count, in_count, out_sum, in_sum
        )

    def _build_node_features_from_aggregates(
        self,
        n_nodes: int,
        out_count: Dict[int, int],
        in_count: Dict[int, int],
        out_sum: Dict[int, float],
        in_sum: Dict[int, float],
    ) -> torch.Tensor:
        """Build node features from pre-computed aggregates."""
        features = np.zeros((n_nodes, 10), dtype=np.float32)

        for node_idx in range(n_nodes):
            oc = out_count.get(node_idx, 0)
            ic = in_count.get(node_idx, 0)
            os = out_sum.get(node_idx, 0.0)
            is_ = in_sum.get(node_idx, 0.0)

            features[node_idx, 0] = oc  # out-degree
            features[node_idx, 1] = ic  # in-degree
            features[node_idx, 2] = np.log1p(oc)  # log out-degree
            features[node_idx, 3] = np.log1p(ic)  # log in-degree
            features[node_idx, 4] = os  # out-volume
            features[node_idx, 5] = is_  # in-volume
            features[node_idx, 6] = np.log1p(os)  # log out-volume
            features[node_idx, 7] = np.log1p(is_)  # log in-volume
            features[node_idx, 8] = os / max(oc, 1)  # avg out-amount
            features[node_idx, 9] = is_ / max(ic, 1)  # avg in-amount

        return torch.tensor(features, dtype=torch.float32)

    def _build_node_labels(
        self,
        accounts_df: Optional[pd.DataFrame],
        node_mapping: Dict[str, int],
        n_nodes: int,
    ) -> torch.Tensor:
        """Build node labels from accounts DataFrame."""
        labels = torch.zeros(n_nodes, dtype=torch.long)

        if accounts_df is not None and "label" in accounts_df.columns:
            for _, row in accounts_df.iterrows():
                acc_id = row["account_id"]
                if acc_id in node_mapping:
                    labels[node_mapping[acc_id]] = int(row["label"])

        return labels


def build_graph(
    data_root: Path,
    dataset: str,
    output_path: Optional[Path] = None,
    chunk_size: int = 100_000,
    variant: Optional[str] = None,
) -> Data:
    """Build PyG graph for a dataset.

    Args:
        data_root: Root directory for datasets.
        dataset: Dataset name (amlsim, saml-d, amlworld).
        output_path: If None, defaults to data_root/<dataset>/processed/graph.pt.
        chunk_size: Chunk size for streaming large files.
        variant: AMLworld variant (e.g., LI-Small). Only used for amlworld dataset.

    Returns:
        PyG Data object.
    """
    if not _HAS_TORCH:
        raise ImportError(
            "PyTorch and torch_geometric are required. "
            "Install with: pip install torch torch_geometric"
        )

    if dataset == "amlworld" and variant:
        processed_dir = data_root / dataset / "processed" / variant
    else:
        processed_dir = data_root / dataset / "processed"
    transactions_path = processed_dir / "transactions.parquet"
    accounts_path = processed_dir / "accounts.parquet"

    if not transactions_path.exists():
        raise FileNotFoundError(f"Transactions file not found: {transactions_path}")

    if output_path is None:
        output_path = processed_dir / "graph.pt"

    builder = GraphBuilder(chunk_size=chunk_size)

    return builder.build_from_parquet(
        transactions_path,
        accounts_path if accounts_path.exists() else None,
        output_path,
    )


def load_graph(data_root: Path, dataset: str) -> Data:
    """Load a pre-built graph.

    Args:
        data_root: Root directory for datasets.
        dataset: Dataset name.

    Returns:
        PyG Data object.
    """
    if not _HAS_TORCH:
        raise ImportError(
            "PyTorch and torch_geometric are required. "
            "Install with: pip install torch torch_geometric"
        )

    graph_path = data_root / dataset / "processed" / "graph.pt"

    if not graph_path.exists():
        raise FileNotFoundError(
            f"Graph file not found: {graph_path}. "
            f"Run build_graph() first to create it."
        )

    return torch.load(graph_path)


def graph_info(graph: Data) -> str:
    """Get human-readable info about a graph.

    Prints:
    - num_nodes, num_edges
    - edge_y positive rate
    - whether edge_ts exists + range (min/max in seconds since epoch)
    - shapes of x (node features) and edge_attr (edge features)
    """
    n_edges = graph.edge_index.shape[1]

    info_lines = [
        f"PyG Graph Summary",
        f"  Nodes: {graph.num_nodes:,}",
        f"  Edges: {n_edges:,}",
    ]

    # Node features shape
    if graph.x is not None:
        info_lines.append(f"  Node features (x): shape={list(graph.x.shape)}")
    else:
        info_lines.append(f"  Node features (x): None")

    # Edge features shape
    if graph.edge_attr is not None:
        info_lines.append(f"  Edge features (edge_attr): shape={list(graph.edge_attr.shape)}")
    else:
        info_lines.append(f"  Edge features (edge_attr): None")

    # Node labels
    if graph.y is not None:
        positive_nodes = (graph.y == 1).sum().item()
        info_lines.append(f"  Node labels (y): {positive_nodes:,} positive ({positive_nodes/graph.num_nodes:.2%})")

    # Edge labels
    if hasattr(graph, "edge_y") and graph.edge_y is not None:
        positive_edges = (graph.edge_y == 1).sum().item()
        info_lines.append(f"  Edge labels (edge_y): shape={list(graph.edge_y.shape)}, {positive_edges:,} positive ({positive_edges/n_edges:.2%})")
    else:
        info_lines.append(f"  Edge labels (edge_y): None")

    # Edge timestamps
    if hasattr(graph, "edge_ts") and graph.edge_ts is not None:
        ts_min = graph.edge_ts.min().item()
        ts_max = graph.edge_ts.max().item()
        # Check if these look like real timestamps (> 1e9 = after 2001) or monotonic indices
        is_real_ts = ts_min > 1e9
        if is_real_ts:
            from datetime import datetime
            min_dt = datetime.fromtimestamp(ts_min).isoformat()
            max_dt = datetime.fromtimestamp(ts_max).isoformat()
            info_lines.append(f"  Edge timestamps (edge_ts): shape={list(graph.edge_ts.shape)}, range=[{min_dt}, {max_dt}] (seconds since epoch)")
        else:
            info_lines.append(f"  Edge timestamps (edge_ts): shape={list(graph.edge_ts.shape)}, range=[{ts_min:.0f}, {ts_max:.0f}] (monotonic index, no real timestamps)")
    else:
        info_lines.append(f"  Edge timestamps (edge_ts): None")

    # Node ID mapping
    if hasattr(graph, "node_id_map") and graph.node_id_map is not None:
        info_lines.append(f"  Node ID map (node_id_map): {len(graph.node_id_map):,} entries")
    if hasattr(graph, "node_ids") and graph.node_ids is not None:
        info_lines.append(f"  Node IDs (node_ids): {len(graph.node_ids):,} entries")

    return "\n".join(info_lines)
