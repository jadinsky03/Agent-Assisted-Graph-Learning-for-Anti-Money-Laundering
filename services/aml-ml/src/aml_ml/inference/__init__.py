"""Inference module for AML-ML service."""

from .registry import (
    ModelRegistry,
    ModelInfo,
    GraphData,
    get_registry,
    GNN_MODEL_TYPES,
    TABULAR_MODEL_TYPES,
)
from .scorer import (
    score_split_with_policy,
    score_edges_gnn,
    streaming_top_k_scored_edges,
    scored_edge_to_risk_signal,
    ScoredEdge,
    EDGE_FEATURE_NAMES,
)

__all__ = [
    "ModelRegistry",
    "ModelInfo",
    "GraphData",
    "get_registry",
    "GNN_MODEL_TYPES",
    "TABULAR_MODEL_TYPES",
    "score_split_with_policy",
    "score_edges_gnn",
    "streaming_top_k_scored_edges",
    "scored_edge_to_risk_signal",
    "ScoredEdge",
    "EDGE_FEATURE_NAMES",
]
