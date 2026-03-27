"""PyTorch Geometric GNN models for AML detection."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, global_mean_pool
from torch_geometric.data import Data

from ...utils import get_logger

logger = get_logger(__name__)


class GNNModel(nn.Module):
    """Base GNN model using GCN convolutions."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        out_channels: int = 2,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        # Input layer
        self.convs.append(GCNConv(in_channels, hidden_channels))
        self.bns.append(nn.BatchNorm1d(hidden_channels))

        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        # Output layer
        self.convs.append(GCNConv(hidden_channels, hidden_channels))
        self.bns.append(nn.BatchNorm1d(hidden_channels))

        self.classifier = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Node features [num_nodes, in_channels].
            edge_index: Edge indices [2, num_edges].
            batch: Batch vector for graph-level tasks.

        Returns:
            Logits [num_nodes, out_channels] or [batch_size, out_channels].
        """
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Node-level classification
        if batch is None:
            return self.classifier(x)

        # Graph-level classification
        x = global_mean_pool(x, batch)
        return self.classifier(x)

    def predict_proba(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict probabilities."""
        logits = self.forward(x, edge_index, batch)
        return F.softmax(logits, dim=-1)

    def save(self, path: Path) -> None:
        """Save model state dict."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        logger.info(f"Model saved to {path}")

    def load(self, path: Path) -> "GNNModel":
        """Load model state dict."""
        self.load_state_dict(torch.load(path, map_location="cpu"))
        logger.info(f"Model loaded from {path}")
        return self


class SAGEConvModel(nn.Module):
    """GraphSAGE model for inductive learning on transaction graphs."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        out_channels: int = 2,
        num_layers: int = 2,
        dropout: float = 0.1,
        aggr: str = "mean",
    ):
        super().__init__()

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        # Input layer
        self.convs.append(SAGEConv(in_channels, hidden_channels, aggr=aggr))
        self.bns.append(nn.BatchNorm1d(hidden_channels))

        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels, aggr=aggr))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        # Output layer
        self.convs.append(SAGEConv(hidden_channels, hidden_channels, aggr=aggr))
        self.bns.append(nn.BatchNorm1d(hidden_channels))

        self.classifier = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass."""
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        if batch is None:
            return self.classifier(x)

        x = global_mean_pool(x, batch)
        return self.classifier(x)

    def predict_proba(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict probabilities."""
        logits = self.forward(x, edge_index, batch)
        return F.softmax(logits, dim=-1)

    def save(self, path: Path) -> None:
        """Save model state dict."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        logger.info(f"Model saved to {path}")

    def load(self, path: Path) -> "SAGEConvModel":
        """Load model state dict."""
        self.load_state_dict(torch.load(path, map_location="cpu"))
        logger.info(f"Model loaded from {path}")
        return self


class GATModel(nn.Module):
    """Graph Attention Network for AML detection."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        out_channels: int = 2,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        # Input layer
        self.convs.append(GATConv(in_channels, hidden_channels // heads, heads=heads))
        self.bns.append(nn.BatchNorm1d(hidden_channels))

        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels, hidden_channels // heads, heads=heads))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        # Output layer (single head)
        self.convs.append(GATConv(hidden_channels, hidden_channels, heads=1, concat=False))
        self.bns.append(nn.BatchNorm1d(hidden_channels))

        self.classifier = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass."""
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        if batch is None:
            return self.classifier(x)

        x = global_mean_pool(x, batch)
        return self.classifier(x)

    def predict_proba(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict probabilities."""
        logits = self.forward(x, edge_index, batch)
        return F.softmax(logits, dim=-1)

    def save(self, path: Path) -> None:
        """Save model state dict."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        logger.info(f"Model saved to {path}")

    def load(self, path: Path) -> "GATModel":
        """Load model state dict."""
        self.load_state_dict(torch.load(path, map_location="cpu"))
        logger.info(f"Model loaded from {path}")
        return self


def create_pyg_data(
    node_features: torch.Tensor,
    edge_index: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    train_mask: Optional[torch.Tensor] = None,
    val_mask: Optional[torch.Tensor] = None,
    test_mask: Optional[torch.Tensor] = None,
) -> Data:
    """Create PyTorch Geometric Data object.

    Args:
        node_features: Node feature matrix [num_nodes, num_features].
        edge_index: Edge index [2, num_edges].
        labels: Node labels [num_nodes].
        train_mask: Boolean mask for training nodes.
        val_mask: Boolean mask for validation nodes.
        test_mask: Boolean mask for test nodes.

    Returns:
        PyG Data object.
    """
    data = Data(x=node_features, edge_index=edge_index)

    if labels is not None:
        data.y = labels
    if train_mask is not None:
        data.train_mask = train_mask
    if val_mask is not None:
        data.val_mask = val_mask
    if test_mask is not None:
        data.test_mask = test_mask

    return data
