"""Edge classification GNN models for AML detection.

These models encode node representations using GNN layers, then predict edge labels
by combining source/destination node embeddings with edge features.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GINConv, MessagePassing
from torch_geometric.data import Data

from ...utils import get_logger

logger = get_logger(__name__)


class EdgeMLP(nn.Module):
    """MLP for edge classification from node embeddings and edge features."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        # Input: [h_src || h_dst || edge_attr]
        input_dim = 2 * node_dim + edge_dim

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),  # Binary classification
        )

    def forward(
        self,
        h_src: torch.Tensor,
        h_dst: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            h_src: Source node embeddings [num_edges, node_dim]
            h_dst: Destination node embeddings [num_edges, node_dim]
            edge_attr: Edge features [num_edges, edge_dim]

        Returns:
            Logits [num_edges, 1]
        """
        x = torch.cat([h_src, h_dst, edge_attr], dim=-1)
        return self.mlp(x)


class GraphSAGEEdgeClassifier(nn.Module):
    """GraphSAGE-based edge classifier.

    Uses SAGE convolutions to learn node embeddings, then classifies edges
    using an MLP on [h_src, h_dst, edge_attr].
    """

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        aggr: str = "mean",
    ):
        super().__init__()

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        # Input layer
        self.convs.append(SAGEConv(node_in_dim, hidden_dim, aggr=aggr))
        self.bns.append(nn.BatchNorm1d(hidden_dim))

        # Hidden layers
        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim, aggr=aggr))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

        self.dropout = dropout

        # Edge classifier MLP
        self.edge_mlp = EdgeMLP(
            node_dim=hidden_dim,
            edge_dim=edge_in_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Encode nodes using SAGE convolutions."""
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        edge_label_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Node features [num_nodes, node_in_dim]
            edge_index: Edge connectivity for message passing [2, num_edges]
            edge_attr: Edge features [num_edges, edge_in_dim]
            edge_label_index: Edges to classify [2, num_pred_edges] (defaults to edge_index)

        Returns:
            Logits [num_pred_edges]
        """
        # Get node embeddings
        h = self.encode(x, edge_index)

        # Use edge_label_index if provided, otherwise use edge_index
        if edge_label_index is None:
            edge_label_index = edge_index

        # Get source and destination embeddings for edges to classify
        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]

        # If edge_label_index != edge_index, we need to select corresponding edge_attr
        # For simplicity, assume edge_attr corresponds to edge_label_index
        logits = self.edge_mlp(h_src, h_dst, edge_attr)
        return logits.squeeze(-1)


class GINEdgeClassifier(nn.Module):
    """Graph Isomorphism Network (GIN) based edge classifier.

    GIN is more expressive than SAGE for distinguishing graph structures.
    """

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        # Input layer
        nn_input = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.convs.append(GINConv(nn_input))
        self.bns.append(nn.BatchNorm1d(hidden_dim))

        # Hidden layers
        for _ in range(num_layers - 1):
            nn_hidden = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINConv(nn_hidden))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

        self.dropout = dropout

        # Edge classifier MLP
        self.edge_mlp = EdgeMLP(
            node_dim=hidden_dim,
            edge_dim=edge_in_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Encode nodes using GIN convolutions."""
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        edge_label_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass for edge classification."""
        h = self.encode(x, edge_index)

        if edge_label_index is None:
            edge_label_index = edge_index

        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]

        logits = self.edge_mlp(h_src, h_dst, edge_attr)
        return logits.squeeze(-1)


class PNAEdgeClassifier(nn.Module):
    """Principal Neighbourhood Aggregation (PNA) based edge classifier.

    PNA uses multiple aggregators and scalers for more expressive message passing.
    Falls back to SAGE-like behavior if PNA not available.
    """

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        deg: Optional[torch.Tensor] = None,
    ):
        super().__init__()

        try:
            from torch_geometric.nn import PNAConv

            aggregators = ["mean", "min", "max", "std"]
            scalers = ["identity", "amplification", "attenuation"]

            if deg is None:
                # Default degree histogram - will be updated before training
                deg = torch.ones(10)

            self.convs = nn.ModuleList()
            self.bns = nn.ModuleList()

            # Input layer
            self.convs.append(
                PNAConv(
                    in_channels=node_in_dim,
                    out_channels=hidden_dim,
                    aggregators=aggregators,
                    scalers=scalers,
                    deg=deg,
                )
            )
            self.bns.append(nn.BatchNorm1d(hidden_dim))

            # Hidden layers
            for _ in range(num_layers - 1):
                self.convs.append(
                    PNAConv(
                        in_channels=hidden_dim,
                        out_channels=hidden_dim,
                        aggregators=aggregators,
                        scalers=scalers,
                        deg=deg,
                    )
                )
                self.bns.append(nn.BatchNorm1d(hidden_dim))

            self.use_pna = True
        except ImportError:
            logger.warning("PNAConv not available, falling back to SAGE-like layers")
            self.convs = nn.ModuleList()
            self.bns = nn.ModuleList()

            self.convs.append(SAGEConv(node_in_dim, hidden_dim))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

            for _ in range(num_layers - 1):
                self.convs.append(SAGEConv(hidden_dim, hidden_dim))
                self.bns.append(nn.BatchNorm1d(hidden_dim))

            self.use_pna = False

        self.dropout = dropout

        # Edge classifier MLP
        self.edge_mlp = EdgeMLP(
            node_dim=hidden_dim,
            edge_dim=edge_in_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Encode nodes using PNA convolutions."""
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        edge_label_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass for edge classification."""
        h = self.encode(x, edge_index)

        if edge_label_index is None:
            edge_label_index = edge_index

        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]

        logits = self.edge_mlp(h_src, h_dst, edge_attr)
        return logits.squeeze(-1)


def create_edge_classifier(
    model_type: str,
    node_in_dim: int,
    edge_in_dim: int,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.3,
    deg: Optional[torch.Tensor] = None,
) -> nn.Module:
    """Factory function to create edge classification models.

    Args:
        model_type: One of 'graphsage', 'gin', 'pna'
        node_in_dim: Input node feature dimension
        edge_in_dim: Input edge feature dimension
        hidden_dim: Hidden layer dimension
        num_layers: Number of GNN layers
        dropout: Dropout rate
        deg: Degree histogram for PNA (optional)

    Returns:
        Edge classification model
    """
    model_type = model_type.lower()

    if model_type == "graphsage":
        return GraphSAGEEdgeClassifier(
            node_in_dim=node_in_dim,
            edge_in_dim=edge_in_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
    elif model_type == "gin":
        return GINEdgeClassifier(
            node_in_dim=node_in_dim,
            edge_in_dim=edge_in_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
    elif model_type == "pna":
        return PNAEdgeClassifier(
            node_in_dim=node_in_dim,
            edge_in_dim=edge_in_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            deg=deg,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}. Choose from: graphsage, gin, pna")
