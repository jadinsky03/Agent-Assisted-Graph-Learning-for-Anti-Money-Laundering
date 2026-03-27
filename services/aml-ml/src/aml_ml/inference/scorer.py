"""Edge scoring and RiskSignal generation.

Scores edges from processed graph artifacts and generates RiskSignal objects
with optional alerting policy application.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Generator, Iterator, List, Literal, Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import Data

from ..schemas.risk_signal import (
    RiskSignal,
    RiskSignalEvidence,
    FeatureContribution,
    GraphSummary,
    AlertPolicy,
    AlertPolicyTopK,
    AlertPolicyTopQuantile,
    AlertPolicyThreshold,
    TopKPolicyParams,
    TopQuantilePolicyParams,
    ThresholdPolicyParams,
)
from ..utils import get_logger
from .registry import ModelRegistry, GraphData, ModelInfo, get_registry

logger = get_logger(__name__)

# Default batch size for scoring
DEFAULT_SCORE_BATCH_SIZE = 8192

# Edge feature names (from graph_builder.py)
EDGE_FEATURE_NAMES = [
    "amount_log1p",
    "amount_normalized",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "is_night",
    "type_encoded",
    "currency_encoded",
]


@dataclass
class ScoredEdge:
    """Internal representation of a scored edge.

    Stores both logit (unbounded) and probability (0-1) representations.
    Ranking/selection uses logit for better score spread at extremes.
    """

    edge_idx: int
    logit: float  # Raw model output (unbounded), used for ranking
    prob: float   # Sigmoid of logit (0-1), used for display
    src_node_idx: int
    dst_node_idx: int
    timestamp: float
    edge_features: List[float]

    @property
    def score(self) -> float:
        """Alias for logit (backward compatibility for ranking)."""
        return self.logit


def score_edges_gnn(
    model: torch.nn.Module,
    graph_data: GraphData,
    edge_indices: torch.Tensor,
    device: str,
    batch_size: int = DEFAULT_SCORE_BATCH_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Score a subset of edges using a GNN model.

    Uses full-batch node encoding (entire graph on GPU), then batched edge classification.

    Args:
        model: GNN edge classifier model
        graph_data: Loaded graph data
        edge_indices: Tensor of edge indices to score
        device: Device to use
        batch_size: Batch size for edge classification

    Returns:
        Tuple of (logits, probs) numpy arrays.
        - logits: unbounded raw model output, used for ranking
        - probs: sigmoid of logits (0-1), used for display
    """
    model.eval()
    data = graph_data.data

    # Move graph to device
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    edge_attr = data.edge_attr.to(device)

    # Full-batch node encoding
    with torch.no_grad():
        h = model.encode(x, edge_index)

    # Batch edge classification
    all_logits = []
    all_probs = []

    for i in range(0, len(edge_indices), batch_size):
        batch_idx = edge_indices[i:i + batch_size]

        with torch.no_grad():
            batch_attr = edge_attr[batch_idx]
            src_nodes = edge_index[0, batch_idx]
            dst_nodes = edge_index[1, batch_idx]
            h_src = h[src_nodes]
            h_dst = h[dst_nodes]

            logits = model.edge_mlp(h_src, h_dst, batch_attr).squeeze(-1)
            probs = torch.sigmoid(logits)

            all_logits.append(logits.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    return np.concatenate(all_logits), np.concatenate(all_probs)


def streaming_top_k_scored_edges(
    model: torch.nn.Module,
    graph_data: GraphData,
    edge_indices: torch.Tensor,
    k: int,
    device: str,
    batch_size: int = DEFAULT_SCORE_BATCH_SIZE,
) -> List[ScoredEdge]:
    """Stream through edges and keep top-K by score using min-heap.

    Memory efficient: only keeps K items in memory at a time.

    Args:
        model: GNN edge classifier model
        graph_data: Loaded graph data
        edge_indices: Tensor of edge indices to score
        k: Number of top items to keep
        device: Device to use
        batch_size: Batch size for scoring

    Returns:
        List of top-K ScoredEdge objects (not sorted)
    """
    model.eval()
    data = graph_data.data

    # Move graph to device
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    edge_attr = data.edge_attr.to(device)
    edge_ts = data.edge_ts.cpu().numpy() if hasattr(data, 'edge_ts') and data.edge_ts is not None else None

    # Full-batch node encoding
    with torch.no_grad():
        h = model.encode(x, edge_index)

    # Min-heap to track top-K
    heap: List[Tuple[float, int, ScoredEdge]] = []
    counter = 0

    for i in range(0, len(edge_indices), batch_size):
        batch_idx = edge_indices[i:i + batch_size]
        batch_idx_np = batch_idx.cpu().numpy()

        with torch.no_grad():
            batch_attr = edge_attr[batch_idx]
            src_nodes = edge_index[0, batch_idx].cpu().numpy()
            dst_nodes = edge_index[1, batch_idx].cpu().numpy()

            h_src = h[edge_index[0, batch_idx]]
            h_dst = h[edge_index[1, batch_idx]]

            logits_tensor = model.edge_mlp(h_src, h_dst, batch_attr).squeeze(-1)
            probs_tensor = torch.sigmoid(logits_tensor)
            logits_np = logits_tensor.cpu().numpy()
            probs_np = probs_tensor.cpu().numpy()

        batch_edge_attr = batch_attr.cpu().numpy()

        # Use logits for ranking (better score spread at extremes)
        for j, (idx, logit, prob, src, dst) in enumerate(
            zip(batch_idx_np, logits_np, probs_np, src_nodes, dst_nodes)
        ):
            ts = edge_ts[idx] if edge_ts is not None else float(idx)
            edge_feat = batch_edge_attr[j].tolist()

            scored = ScoredEdge(
                edge_idx=int(idx),
                logit=float(logit),
                prob=float(prob),
                src_node_idx=int(src),
                dst_node_idx=int(dst),
                timestamp=float(ts),
                edge_features=edge_feat,
            )

            # Use logit for heap comparison (ranking by unbounded score)
            if len(heap) < k:
                heapq.heappush(heap, (logit, counter, scored))
            elif logit > heap[0][0]:
                heapq.heapreplace(heap, (logit, counter, scored))

            counter += 1

    return [item[2] for item in heap]


def scored_edge_to_risk_signal(
    scored_edge: ScoredEdge,
    graph_data: GraphData,
    model_info: ModelInfo,
    decision: Optional[Literal["alert", "no_alert"]] = None,
    alert_policy: Optional[AlertPolicy] = None,
    rank: Optional[int] = None,
    population: Optional[int] = None,
) -> RiskSignal:
    """Convert a ScoredEdge to a RiskSignal.

    Args:
        scored_edge: The scored edge
        graph_data: Graph data with node mappings
        model_info: Model metadata
        decision: Optional decision (only if policy applied)
        alert_policy: Optional policy that produced the decision
        rank: Optional rank of this item
        population: Optional total population size

    Returns:
        RiskSignal object
    """
    data = graph_data.data

    # Build subject_id
    subject_id = f"edge:{scored_edge.edge_idx}"

    # Convert timestamp to ISO string
    if scored_edge.timestamp > 1e9:  # Looks like unix timestamp
        ts_str = datetime.fromtimestamp(scored_edge.timestamp).isoformat()
    else:
        # Monotonic index - use current time
        ts_str = datetime.now().isoformat()

    # Build graph summary
    src_id = None
    dst_id = None
    if graph_data.node_ids:
        if scored_edge.src_node_idx < len(graph_data.node_ids):
            src_id = graph_data.node_ids[scored_edge.src_node_idx]
        if scored_edge.dst_node_idx < len(graph_data.node_ids):
            dst_id = graph_data.node_ids[scored_edge.dst_node_idx]

    # Compute degrees (cheap lookup)
    edge_index_cpu = data.edge_index.cpu()
    src_degree = int((edge_index_cpu[0] == scored_edge.src_node_idx).sum())
    dst_degree = int((edge_index_cpu[1] == scored_edge.dst_node_idx).sum())

    graph_summary = GraphSummary(
        src_id=src_id,
        dst_id=dst_id,
        src_degree=src_degree,
        dst_degree=dst_degree,
    )

    # Build top features from edge attributes
    top_features = []
    for i, val in enumerate(scored_edge.edge_features):
        name = EDGE_FEATURE_NAMES[i] if i < len(EDGE_FEATURE_NAMES) else f"edge_feat_{i}"
        top_features.append(FeatureContribution(name=name, value=float(val)))

    evidence = RiskSignalEvidence(
        top_features=top_features,
        graph_summary=graph_summary,
    )

    # Build model version
    model_version = f"{graph_data.dataset}"
    if graph_data.variant:
        model_version += f"-{graph_data.variant.lower()}"
    model_version += f"-{model_info.model_type}"
    if model_info.metrics.get("timestamp"):
        model_version += f"-{model_info.metrics['timestamp'][:10].replace('-', '')}"

    # Update alert_policy with rank/population if provided
    if alert_policy is not None and (rank is not None or population is not None):
        # Clone the policy and add rank/population
        if isinstance(alert_policy, AlertPolicyTopK):
            alert_policy = AlertPolicyTopK(
                type="top_k",
                params=alert_policy.params,
                selected_rank=rank,
                population=population,
            )
        elif isinstance(alert_policy, AlertPolicyTopQuantile):
            alert_policy = AlertPolicyTopQuantile(
                type="top_quantile",
                params=alert_policy.params,
                selected_rank=rank,
                population=population,
            )
        elif isinstance(alert_policy, AlertPolicyThreshold):
            alert_policy = AlertPolicyThreshold(
                type="threshold",
                params=alert_policy.params,
                selected_rank=rank,
                population=population,
            )

    return RiskSignal(
        dataset=graph_data.dataset,
        variant=graph_data.variant,
        task="edge_classification",
        subject_type="edge",
        subject_id=subject_id,
        timestamp=ts_str,
        model_name=model_info.model_type,
        model_version=model_version,
        score_raw=scored_edge.logit,  # Logit for ranking (unbounded)
        score_prob=scored_edge.prob,   # Probability for display (0-1)
        decision=decision,
        alert_policy=alert_policy,
        evidence=evidence,
    )


def score_split_with_policy(
    dataset: str,
    split: Literal["test", "val", "train"],
    model_type: Optional[str] = None,
    variant: Optional[str] = None,
    run_id: Optional[str] = None,
    policy_type: Optional[Literal["top_k", "top_quantile", "threshold"]] = None,
    k: Optional[int] = None,
    q: Optional[float] = None,
    threshold: Optional[float] = None,
    limit: int = 100,
    registry: Optional[ModelRegistry] = None,
) -> List[RiskSignal]:
    """Score a dataset split and apply alerting policy.

    Args:
        dataset: Dataset name (amlsim, amlworld, etc.)
        split: Which split to score (test, val, train)
        model_type: Model to use (default: best available)
        variant: AMLWorld variant (e.g., LI-Small)
        run_id: Specific run ID to load checkpoint from (optional)
        policy_type: Alerting policy type
        k: For top_k policy
        q: For top_quantile policy (e.g., 0.001 for top 0.1%)
        threshold: For threshold policy
        limit: Maximum signals to return
        registry: Model registry instance

    Returns:
        List of RiskSignal objects
    """
    if registry is None:
        registry = get_registry()

    # Resolve model
    if model_type is None:
        model_type, _ = registry.get_default_model(dataset, variant)
        logger.info(f"Using default model: {model_type}")

    # Load model and graph (with optional run_id)
    model, model_info = registry.load_gnn_model(dataset, model_type, variant, run_id=run_id)
    graph_data = registry.load_graph(dataset, variant)

    # Get split indices
    split_key = f"{split}_edge_idx"
    if split_key not in graph_data.splits:
        raise ValueError(f"Split '{split}' not found in splits.json")

    edge_indices = torch.tensor(graph_data.splits[split_key], dtype=torch.long)
    population = len(edge_indices)

    logger.info(f"Scoring {population} edges from {split} split")

    # Determine effective k for streaming
    effective_k = limit
    if policy_type == "top_k" and k is not None:
        effective_k = min(k, limit)
    elif policy_type == "top_quantile" and q is not None:
        effective_k = min(max(1, int(np.ceil(population * q))), limit)
    elif policy_type == "threshold":
        # For threshold, we need to score all and filter
        effective_k = population  # Will filter later

    # Score edges
    if policy_type == "threshold" or effective_k >= population:
        # Score all edges, then filter/rank
        logits, probs = score_edges_gnn(model, graph_data, edge_indices, registry.device)
        edge_indices_np = edge_indices.cpu().numpy()

        # Build scored edges
        data = graph_data.data
        edge_ts = data.edge_ts.cpu().numpy() if hasattr(data, 'edge_ts') and data.edge_ts is not None else None
        edge_attr_np = data.edge_attr.cpu().numpy()
        edge_index_np = data.edge_index.cpu().numpy()

        scored_edges = []
        for i, (idx, logit, prob) in enumerate(zip(edge_indices_np, logits, probs)):
            scored_edges.append(ScoredEdge(
                edge_idx=int(idx),
                logit=float(logit),
                prob=float(prob),
                src_node_idx=int(edge_index_np[0, idx]),
                dst_node_idx=int(edge_index_np[1, idx]),
                timestamp=float(edge_ts[idx]) if edge_ts is not None else float(idx),
                edge_features=edge_attr_np[idx].tolist(),
            ))

        # Sort by logit descending (better ranking spread)
        scored_edges.sort(key=lambda x: x.logit, reverse=True)

        # Apply policy (threshold now compares against logit)
        if policy_type == "threshold" and threshold is not None:
            scored_edges = [e for e in scored_edges if e.logit >= threshold]
            scored_edges = scored_edges[:limit]
        else:
            scored_edges = scored_edges[:limit]

    else:
        # Use streaming top-K for efficiency (already uses logits for ranking)
        scored_edges = streaming_top_k_scored_edges(
            model, graph_data, edge_indices, effective_k, registry.device
        )
        # Sort by logit descending
        scored_edges.sort(key=lambda x: x.logit, reverse=True)

    logger.info(f"Selected {len(scored_edges)} edges after policy application")

    # Build alert policy object
    alert_policy: Optional[AlertPolicy] = None
    if policy_type == "top_k" and k is not None:
        alert_policy = AlertPolicyTopK(
            type="top_k",
            params=TopKPolicyParams(k=k),
        )
    elif policy_type == "top_quantile" and q is not None:
        alert_policy = AlertPolicyTopQuantile(
            type="top_quantile",
            params=TopQuantilePolicyParams(q=q),
        )
    elif policy_type == "threshold" and threshold is not None:
        alert_policy = AlertPolicyThreshold(
            type="threshold",
            params=ThresholdPolicyParams(threshold=threshold),
        )

    # Convert to RiskSignals
    signals = []
    for rank, scored_edge in enumerate(scored_edges, start=1):
        decision: Optional[Literal["alert", "no_alert"]] = None
        if policy_type is not None:
            decision = "alert"  # All returned items passed the policy

        signal = scored_edge_to_risk_signal(
            scored_edge=scored_edge,
            graph_data=graph_data,
            model_info=model_info,
            decision=decision,
            alert_policy=alert_policy,
            rank=rank,
            population=population,
        )
        signals.append(signal)

    return signals
