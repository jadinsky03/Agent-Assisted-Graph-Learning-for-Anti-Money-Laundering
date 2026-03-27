"""Graph feature extraction for AML detection."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import networkx as nx


def build_transaction_graph(
    df: pd.DataFrame,
    sender_col: str = "sender_id",
    receiver_col: str = "receiver_id",
    amount_col: str = "amount",
    directed: bool = True,
) -> nx.DiGraph:
    """Build a transaction graph from DataFrame.

    Args:
        df: Transaction DataFrame.
        sender_col: Column for sender IDs.
        receiver_col: Column for receiver IDs.
        amount_col: Column for transaction amounts.
        directed: Whether to create directed graph.

    Returns:
        NetworkX graph with transactions as edges.
    """
    G = nx.DiGraph() if directed else nx.Graph()

    for _, row in df.iterrows():
        sender = row[sender_col]
        receiver = row[receiver_col]
        amount = row.get(amount_col, 1.0)

        if G.has_edge(sender, receiver):
            # Aggregate multiple transactions
            G[sender][receiver]["weight"] += amount
            G[sender][receiver]["count"] += 1
        else:
            G.add_edge(sender, receiver, weight=amount, count=1)

    return G


def compute_graph_features(G: nx.DiGraph) -> pd.DataFrame:
    """Compute node-level graph features.

    Args:
        G: NetworkX graph.

    Returns:
        DataFrame with graph features per node.
    """
    nodes = list(G.nodes())

    features = {
        "node_id": nodes,
        "in_degree": [G.in_degree(n) for n in nodes],
        "out_degree": [G.out_degree(n) for n in nodes],
        "total_degree": [G.degree(n) for n in nodes],
    }

    # Weighted degree (sum of edge weights)
    features["in_weight"] = [
        sum(G[u][n].get("weight", 1) for u in G.predecessors(n))
        for n in nodes
    ]
    features["out_weight"] = [
        sum(G[n][v].get("weight", 1) for v in G.successors(n))
        for n in nodes
    ]

    # Clustering coefficient (convert to undirected)
    G_undirected = G.to_undirected()
    clustering = nx.clustering(G_undirected)
    features["clustering_coef"] = [clustering.get(n, 0) for n in nodes]

    # PageRank
    try:
        pagerank = nx.pagerank(G, max_iter=100)
        features["pagerank"] = [pagerank.get(n, 0) for n in nodes]
    except nx.PowerIterationFailedConvergence:
        features["pagerank"] = [0] * len(nodes)

    # Betweenness centrality (can be slow for large graphs)
    if len(nodes) < 10000:
        betweenness = nx.betweenness_centrality(G)
        features["betweenness"] = [betweenness.get(n, 0) for n in nodes]
    else:
        # Use approximate betweenness for large graphs
        betweenness = nx.betweenness_centrality(G, k=min(100, len(nodes)))
        features["betweenness"] = [betweenness.get(n, 0) for n in nodes]

    return pd.DataFrame(features)


class GraphFeatureExtractor:
    """Extract graph-based features for nodes in transaction network."""

    def __init__(self, directed: bool = True):
        self.directed = directed
        self.graph: Optional[nx.DiGraph] = None
        self.node_features: Optional[pd.DataFrame] = None

    def fit(self, df: pd.DataFrame) -> "GraphFeatureExtractor":
        """Build graph and compute features from transaction data.

        Args:
            df: Transaction DataFrame.

        Returns:
            Self for chaining.
        """
        self.graph = build_transaction_graph(df, directed=self.directed)
        self.node_features = compute_graph_features(self.graph)
        return self

    def get_node_features(self, node_ids: List[str]) -> np.ndarray:
        """Get feature vectors for specified nodes.

        Args:
            node_ids: List of node IDs.

        Returns:
            Feature matrix with one row per node.
        """
        if self.node_features is None:
            raise RuntimeError("Must call fit() first")

        feature_cols = [c for c in self.node_features.columns if c != "node_id"]
        features_dict = self.node_features.set_index("node_id")[feature_cols].to_dict("index")

        result = []
        default = {c: 0 for c in feature_cols}
        for nid in node_ids:
            result.append(list(features_dict.get(nid, default).values()))

        return np.array(result)

    def get_edge_index(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get edge index in COO format for PyTorch Geometric.

        Returns:
            Tuple of (source_indices, target_indices).
        """
        if self.graph is None:
            raise RuntimeError("Must call fit() first")

        nodes = list(self.graph.nodes())
        node_to_idx = {n: i for i, n in enumerate(nodes)}

        sources = []
        targets = []
        for u, v in self.graph.edges():
            sources.append(node_to_idx[u])
            targets.append(node_to_idx[v])

        return np.array(sources), np.array(targets)
