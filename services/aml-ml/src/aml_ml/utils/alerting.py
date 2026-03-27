"""Alerting policy utilities for RiskSignal processing.

This module provides functions to apply alerting policies (top_k, top_quantile,
threshold) to scored items and add optional decision + alert_policy metadata.

The key insight is that evaluation can still compute PR-AUC from score_raw alone,
while alerting is performed by an explicit policy function at inference time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Literal, Optional, Sequence, TypeVar

import numpy as np

from ..schemas.risk_signal import (
    AlertPolicy,
    AlertPolicyThreshold,
    AlertPolicyTopK,
    AlertPolicyTopQuantile,
    RiskSignal,
    ThresholdPolicyParams,
    TopKPolicyParams,
    TopQuantilePolicyParams,
)

T = TypeVar("T")


@dataclass
class AlertResult:
    """Result of applying an alerting policy to a single item."""

    decision: Literal["alert", "no_alert"]
    alert_policy: AlertPolicy
    rank: Optional[int] = None  # 1-indexed rank among scored items


def apply_threshold_policy(
    signals: Sequence[RiskSignal],
    threshold: float,
    *,
    mutate: bool = False,
) -> List[RiskSignal]:
    """Apply fixed threshold alerting policy.

    Args:
        signals: Sequence of RiskSignal objects with score_raw populated.
        threshold: Score threshold. Items with score_raw >= threshold get "alert".
        mutate: If True, modify signals in place. If False, create new objects.

    Returns:
        List of RiskSignal objects with decision and alert_policy populated.
    """
    population = len(signals)
    # Sort by score descending to assign ranks
    sorted_indices = np.argsort([-s.score_raw for s in signals])
    rank_map = {idx: rank + 1 for rank, idx in enumerate(sorted_indices)}

    results = []
    for i, signal in enumerate(signals):
        decision: Literal["alert", "no_alert"] = "alert" if signal.score_raw >= threshold else "no_alert"
        policy = AlertPolicyThreshold(
            type="threshold",
            params=ThresholdPolicyParams(threshold=threshold),
            selected_rank=rank_map[i],
            population=population,
        )

        if mutate:
            signal.decision = decision
            signal.alert_policy = policy
            results.append(signal)
        else:
            results.append(
                signal.model_copy(
                    update={"decision": decision, "alert_policy": policy}
                )
            )

    return results


def apply_top_k_policy(
    signals: Sequence[RiskSignal],
    k: int,
    *,
    window: Optional[Literal["day", "week", "all"]] = None,
    mutate: bool = False,
) -> List[RiskSignal]:
    """Apply top-K alerting policy.

    Args:
        signals: Sequence of RiskSignal objects with score_raw populated.
        k: Number of top-scoring items to flag as "alert".
        window: Optional time window context (for documentation purposes).
        mutate: If True, modify signals in place. If False, create new objects.

    Returns:
        List of RiskSignal objects with decision and alert_policy populated.
    """
    population = len(signals)
    # Sort by score descending
    sorted_indices = np.argsort([-s.score_raw for s in signals])
    rank_map = {idx: rank + 1 for rank, idx in enumerate(sorted_indices)}

    # Top K indices
    top_k_set = set(sorted_indices[:k])

    results = []
    for i, signal in enumerate(signals):
        decision: Literal["alert", "no_alert"] = "alert" if i in top_k_set else "no_alert"
        policy = AlertPolicyTopK(
            type="top_k",
            params=TopKPolicyParams(k=k, window=window),
            selected_rank=rank_map[i],
            population=population,
        )

        if mutate:
            signal.decision = decision
            signal.alert_policy = policy
            results.append(signal)
        else:
            results.append(
                signal.model_copy(
                    update={"decision": decision, "alert_policy": policy}
                )
            )

    return results


def apply_top_quantile_policy(
    signals: Sequence[RiskSignal],
    q: float,
    *,
    window: Optional[Literal["day", "week", "all"]] = None,
    mutate: bool = False,
) -> List[RiskSignal]:
    """Apply top-quantile alerting policy.

    Args:
        signals: Sequence of RiskSignal objects with score_raw populated.
        q: Quantile threshold (e.g., 0.001 for top 0.1%). Items in top q fraction
           are flagged as "alert".
        window: Optional time window context (for documentation purposes).
        mutate: If True, modify signals in place. If False, create new objects.

    Returns:
        List of RiskSignal objects with decision and alert_policy populated.
    """
    population = len(signals)
    if population == 0:
        return []

    # Compute the number of items to alert (top q fraction)
    k = max(1, int(np.ceil(population * q)))

    # Sort by score descending
    sorted_indices = np.argsort([-s.score_raw for s in signals])
    rank_map = {idx: rank + 1 for rank, idx in enumerate(sorted_indices)}

    # Top K indices
    top_k_set = set(sorted_indices[:k])

    results = []
    for i, signal in enumerate(signals):
        decision: Literal["alert", "no_alert"] = "alert" if i in top_k_set else "no_alert"
        policy = AlertPolicyTopQuantile(
            type="top_quantile",
            params=TopQuantilePolicyParams(q=q, window=window),
            selected_rank=rank_map[i],
            population=population,
        )

        if mutate:
            signal.decision = decision
            signal.alert_policy = policy
            results.append(signal)
        else:
            results.append(
                signal.model_copy(
                    update={"decision": decision, "alert_policy": policy}
                )
            )

    return results


def apply_alerting_policy(
    signals: Sequence[RiskSignal],
    policy_type: Literal["top_k", "top_quantile", "threshold"],
    *,
    k: Optional[int] = None,
    q: Optional[float] = None,
    threshold: Optional[float] = None,
    window: Optional[Literal["day", "week", "all"]] = None,
    mutate: bool = False,
) -> List[RiskSignal]:
    """Apply an alerting policy to a sequence of RiskSignals.

    This is the main entry point for applying alerting policies.

    Args:
        signals: Sequence of RiskSignal objects with score_raw populated.
        policy_type: Type of alerting policy to apply.
        k: For top_k policy, number of items to alert.
        q: For top_quantile policy, quantile threshold (e.g., 0.001 for top 0.1%).
        threshold: For threshold policy, score threshold.
        window: Time window context (for top_k and top_quantile).
        mutate: If True, modify signals in place. If False, create new objects.

    Returns:
        List of RiskSignal objects with decision and alert_policy populated.

    Raises:
        ValueError: If required parameters for the policy type are missing.

    Example:
        >>> signals = [...]  # List of RiskSignal with score_raw
        >>> # Flag top 100 items
        >>> flagged = apply_alerting_policy(signals, "top_k", k=100)
        >>> # Flag top 0.1%
        >>> flagged = apply_alerting_policy(signals, "top_quantile", q=0.001)
        >>> # Flag items with score >= 0.8
        >>> flagged = apply_alerting_policy(signals, "threshold", threshold=0.8)
    """
    if policy_type == "top_k":
        if k is None:
            raise ValueError("k is required for top_k policy")
        return apply_top_k_policy(signals, k, window=window, mutate=mutate)

    elif policy_type == "top_quantile":
        if q is None:
            raise ValueError("q is required for top_quantile policy")
        return apply_top_quantile_policy(signals, q, window=window, mutate=mutate)

    elif policy_type == "threshold":
        if threshold is None:
            raise ValueError("threshold is required for threshold policy")
        return apply_threshold_policy(signals, threshold, mutate=mutate)

    else:
        raise ValueError(f"Unknown policy type: {policy_type}")


def compute_batch_stats(signals: Sequence[RiskSignal]) -> dict:
    """Compute summary statistics for a batch of scored signals.

    Args:
        signals: Sequence of RiskSignal objects.

    Returns:
        Dict with keys: total_scored, total_alerts, score_min, score_max, score_mean
    """
    if not signals:
        return {
            "total_scored": 0,
            "total_alerts": 0,
            "score_min": None,
            "score_max": None,
            "score_mean": None,
        }

    scores = [s.score_raw for s in signals]
    total_alerts = sum(1 for s in signals if s.decision == "alert")

    return {
        "total_scored": len(signals),
        "total_alerts": total_alerts if any(s.decision for s in signals) else None,
        "score_min": float(np.min(scores)),
        "score_max": float(np.max(scores)),
        "score_mean": float(np.mean(scores)),
    }


def streaming_top_k(
    items: Iterable[T],
    k: int,
    key: Callable[[T], float],
) -> List[T]:
    """Memory-efficient top-K selection using a min-heap.

    Useful for large datasets where you can't load all items into memory.

    Args:
        items: Iterable of items to select from.
        k: Number of top items to return.
        key: Function to extract the score from each item.

    Returns:
        List of top-K items (not necessarily sorted).
    """
    import heapq

    heap: List[tuple[float, int, T]] = []  # (score, counter, item)
    counter = 0

    for item in items:
        score = key(item)
        if len(heap) < k:
            heapq.heappush(heap, (score, counter, item))
        elif score > heap[0][0]:
            heapq.heapreplace(heap, (score, counter, item))
        counter += 1

    return [item for _, _, item in heap]
