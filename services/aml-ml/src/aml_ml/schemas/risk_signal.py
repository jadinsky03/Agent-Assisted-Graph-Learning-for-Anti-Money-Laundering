"""RiskSignal schema: Unified model output contract for ML predictions.

Design principles:
1. `score_raw` is ALWAYS present - continuous ranking score from the model
2. `decision` and `alert_policy` are OPTIONAL - only present when an explicit
   alerting policy is applied downstream
3. Evidence is optional but recommended for explainability

This separation allows:
- Agents to consume rankings without assuming a fixed threshold
- Different alerting policies (top_k, top_quantile, threshold) at inference time
- Full traceability of why a decision was made
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field

# =============================================================================
# Type aliases
# =============================================================================

FeatureValue = Union[float, int, str, bool, None]


# =============================================================================
# Alert Policy Models
# =============================================================================


class TopKPolicyParams(BaseModel):
    """Top-K alerting: flag the K highest-scoring items in a window."""

    k: int = Field(gt=0)
    window: Optional[Literal["day", "week", "all"]] = None


class TopQuantilePolicyParams(BaseModel):
    """Top-quantile alerting: flag items above quantile threshold (e.g., q=0.001 for top 0.1%)."""

    q: float = Field(gt=0.0, lt=1.0)
    window: Optional[Literal["day", "week", "all"]] = None


class ThresholdPolicyParams(BaseModel):
    """Fixed threshold alerting: flag items with score_raw >= threshold."""

    threshold: float


class AlertPolicyTopK(BaseModel):
    """Alert policy using top-K selection."""

    type: Literal["top_k"] = "top_k"
    params: TopKPolicyParams
    selected_rank: Optional[int] = Field(default=None, gt=0)
    population: Optional[int] = Field(default=None, ge=0)


class AlertPolicyTopQuantile(BaseModel):
    """Alert policy using top-quantile selection."""

    type: Literal["top_quantile"] = "top_quantile"
    params: TopQuantilePolicyParams
    selected_rank: Optional[int] = Field(default=None, gt=0)
    population: Optional[int] = Field(default=None, ge=0)


class AlertPolicyThreshold(BaseModel):
    """Alert policy using fixed threshold."""

    type: Literal["threshold"] = "threshold"
    params: ThresholdPolicyParams
    selected_rank: Optional[int] = Field(default=None, gt=0)
    population: Optional[int] = Field(default=None, ge=0)


# Discriminated union for alert policies
AlertPolicy = Union[AlertPolicyTopK, AlertPolicyTopQuantile, AlertPolicyThreshold]


# =============================================================================
# Evidence Models
# =============================================================================


class FeatureContribution(BaseModel):
    """A feature with optional value and contribution score."""

    name: str
    value: Optional[FeatureValue] = None
    contribution: Optional[float] = None


class GraphSummary(BaseModel):
    """Graph-level summary for an edge/transaction."""

    src_id: Optional[str] = None
    dst_id: Optional[str] = None
    src_degree: Optional[int] = Field(default=None, ge=0)
    dst_degree: Optional[int] = Field(default=None, ge=0)
    src_out_volume: Optional[float] = None
    dst_in_volume: Optional[float] = None


class RiskSignalEvidence(BaseModel):
    """Evidence for explainability."""

    top_features: Optional[List[FeatureContribution]] = None
    tabular_features: Optional[Dict[str, FeatureValue]] = None
    graph_summary: Optional[GraphSummary] = None


# =============================================================================
# RiskSignal Model
# =============================================================================


class RiskSignal(BaseModel):
    """Unified model output contract for ML predictions.

    This schema separates continuous scoring from binary alerting decisions:
    - `score_raw` is ALWAYS present (continuous ranking score)
    - `decision` + `alert_policy` are OPTIONAL (only when policy is applied)
    """

    # -------------------------------------------------------------------------
    # Required: Identification
    # -------------------------------------------------------------------------
    dataset: str = Field(min_length=1, description="Dataset the model was trained on")
    variant: Optional[str] = Field(default=None, description="Dataset variant if applicable")
    task: str = Field(min_length=1, description="ML task type (e.g., edge_classification)")
    subject_type: str = Field(min_length=1, description="Type of subject (e.g., edge, transaction)")
    subject_id: str = Field(min_length=1, description="Unique identifier for the scored subject")
    timestamp: Union[str, float] = Field(description="Timestamp (ISO string or Unix seconds)")

    # -------------------------------------------------------------------------
    # Required: Model metadata
    # -------------------------------------------------------------------------
    model_name: str = Field(min_length=1, description="Model architecture name")
    model_version: str = Field(min_length=1, description="Model version identifier")

    # -------------------------------------------------------------------------
    # Required: Continuous score (ALWAYS present)
    # -------------------------------------------------------------------------
    score_raw: float = Field(
        description=(
            "Raw model logit (unbounded). Higher = more risk. "
            "Used for ranking and case prioritization. "
            "Logits provide better score spread than probabilities at extremes."
        )
    )

    # -------------------------------------------------------------------------
    # Optional: Probability score (for display)
    # -------------------------------------------------------------------------
    score_prob: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Probability (sigmoid of score_raw). 0-1 range for human readability.",
    )

    # -------------------------------------------------------------------------
    # Optional: Calibrated score
    # -------------------------------------------------------------------------
    calibrated_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    # -------------------------------------------------------------------------
    # Optional: Decision fields (only when alerting policy is applied)
    # -------------------------------------------------------------------------
    decision: Optional[Literal["alert", "no_alert"]] = None
    alert_policy: Optional[AlertPolicy] = None

    # -------------------------------------------------------------------------
    # Optional: Evidence
    # -------------------------------------------------------------------------
    evidence: Optional[RiskSignalEvidence] = None


# =============================================================================
# Batch Response Model
# =============================================================================


class BatchStats(BaseModel):
    """Summary statistics for a batch of scored items."""

    total_scored: int = Field(ge=0)
    total_alerts: Optional[int] = Field(default=None, ge=0)
    score_min: Optional[float] = None
    score_max: Optional[float] = None
    score_mean: Optional[float] = None


class RiskSignalBatch(BaseModel):
    """Batch response containing multiple RiskSignals."""

    request_id: str
    model_version: str
    signals: List[RiskSignal]
    batch_stats: Optional[BatchStats] = None
