"""FastAPI service for AML ML scoring."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Union

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

FeatureValue = Union[float, int, str, bool, None]
FeatureMap = Dict[str, FeatureValue]


# =============================================================================
# Legacy Entity-based Scoring Schemas (for backward compatibility)
# =============================================================================


class AMLMLTransaction(BaseModel):
    """Transaction input schema."""

    transaction_id: str
    timestamp: str
    amount: float
    currency: str
    direction: Literal["IN", "OUT"]
    channel: str
    counterpart_id: Optional[str] = None
    features: Optional[FeatureMap] = None


class AMLMLEntityInput(BaseModel):
    """Entity input schema."""

    entity_id: str
    entity_type: Literal["ACCOUNT", "CUSTOMER", "CASE"]
    profile_features: FeatureMap
    behavioural_features: FeatureMap
    transactions: List[AMLMLTransaction]


class AMLMLTypologyScoresRequest(BaseModel):
    """Scoring request schema."""

    request_id: str
    model_version: Optional[str] = None
    entities: List[AMLMLEntityInput]


class AMLMLTypologyScore(BaseModel):
    """Typology score output."""

    typology_id: str
    probability: float = Field(ge=0.0, le=1.0)
    calibrated_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class AMLMLExplanationTopFeature(BaseModel):
    """Feature contribution for explanations."""

    name: str
    contribution: float


class AMLMLExplanation(BaseModel):
    """Model explanation."""

    typology_id: Optional[str] = None
    top_features: List[AMLMLExplanationTopFeature]
    notes: Optional[str] = None


class AMLMLEntityScores(BaseModel):
    """Scores for a single entity."""

    entity_id: str
    suspicion_score: float = Field(ge=0.0, le=1.0)
    typologies: List[AMLMLTypologyScore]
    explanations: Optional[List[AMLMLExplanation]] = None


class AMLMLTypologyScoresResponse(BaseModel):
    """Scoring response schema."""

    request_id: str
    model_version: str
    entities: List[AMLMLEntityScores]


# =============================================================================
# New RiskSignal-based Scoring Schemas
# =============================================================================


class AlertPolicyParams(BaseModel):
    """Parameters for alerting policy."""

    k: Optional[int] = Field(default=None, gt=0, description="For top_k: number of items to alert")
    q: Optional[float] = Field(default=None, gt=0, lt=1, description="For top_quantile: fraction (e.g., 0.001 for top 0.1%)")
    threshold: Optional[float] = Field(default=None, description="For threshold: score threshold")
    window: Optional[Literal["day", "week", "all"]] = Field(default=None, description="Time window (not implemented for day/week)")


class RiskSignalsRequest(BaseModel):
    """Request to score edges from a dataset split.

    This endpoint scores edges from processed graph artifacts and returns
    RiskSignal objects with optional alerting policy application.

    Example:
        {
            "dataset": "amlsim",
            "split": "test",
            "model_type": "graphsage",
            "policy_type": "top_k",
            "policy_params": {"k": 100},
            "limit": 50
        }
    """

    dataset: str = Field(..., description="Dataset name (amlsim, amlworld, saml-d)")
    variant: Optional[str] = Field(default=None, description="AMLWorld variant (e.g., LI-Small)")
    split: Literal["test", "val", "train"] = Field(default="test", description="Which split to score")
    model_type: Optional[str] = Field(default=None, description="Model type (graphsage, gin, pna). If not specified, uses best available.")
    policy_type: Optional[Literal["top_k", "top_quantile", "threshold"]] = Field(default=None, description="Alerting policy type")
    policy_params: Optional[AlertPolicyParams] = Field(default=None, description="Policy parameters")
    limit: int = Field(default=100, ge=1, le=10000, description="Maximum number of signals to return")


class RiskSignalsBatchStats(BaseModel):
    """Summary statistics for a batch of scored items."""

    total_scored: int = Field(ge=0)
    total_alerts: int = Field(ge=0)
    score_min: Optional[float] = None
    score_max: Optional[float] = None
    score_mean: Optional[float] = None


class RiskSignalsResponse(BaseModel):
    """Response containing RiskSignal objects."""

    request_id: str
    model_version: str
    dataset: str
    variant: Optional[str] = None
    split: str
    signals: List[dict]  # List of RiskSignal dicts
    batch_stats: Optional[RiskSignalsBatchStats] = None


# =============================================================================
# FastAPI App
# =============================================================================


app = FastAPI(
    title="AML-ML Scoring Service",
    description="Machine Learning models for Anti-Money Laundering detection",
    version="0.2.0",
)


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok", "service": "aml-ml"}


@app.get("/v1/models")
async def list_models(
    dataset: str,
    variant: Optional[str] = None,
):
    """List available models for a dataset.

    Args:
        dataset: Dataset name (amlsim, amlworld, saml-d)
        variant: AMLWorld variant (e.g., LI-Small)

    Returns:
        Dict with available GNN and tabular models
    """
    from .inference import get_registry

    try:
        registry = get_registry()
        available = registry.list_available_models(dataset, variant)
        default_model, default_category = registry.get_default_model(dataset, variant)
        return {
            "dataset": dataset,
            "variant": variant,
            "available": available,
            "default": {"model_type": default_model, "category": default_category},
        }
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/v1/typology-scores", response_model=AMLMLTypologyScoresResponse)
async def typology_scores(
    req: AMLMLTypologyScoresRequest,
) -> AMLMLTypologyScoresResponse:
    """Score entities for AML typologies.

    This endpoint accepts entity data and returns suspicion scores
    and typology predictions.
    """
    entities: List[AMLMLEntityScores] = []

    # TODO: Replace stub scoring logic with real ML models
    # Load trained model from data/models/exported/
    for entity in req.entities:
        typologies = [
            AMLMLTypologyScore(
                typology_id="STRUCTURING",
                probability=0.8,
                calibrated_score=0.8,
            ),
            AMLMLTypologyScore(
                typology_id="SMURFING",
                probability=0.3,
                calibrated_score=0.3,
            ),
        ]
        explanations = [
            AMLMLExplanation(
                typology_id="STRUCTURING",
                top_features=[
                    AMLMLExplanationTopFeature(name="avg_tx_amount", contribution=0.4),
                    AMLMLExplanationTopFeature(name="num_cash_deposits_7d", contribution=0.3),
                ],
                notes="Placeholder explanation – real model feature importances to be inserted here.",
            )
        ]
        entities.append(
            AMLMLEntityScores(
                entity_id=entity.entity_id,
                suspicion_score=0.5,
                typologies=typologies,
                explanations=explanations,
            )
        )

    return AMLMLTypologyScoresResponse(
        request_id=req.request_id,
        model_version=req.model_version or "saml-d-baseline-stub-v0",
        entities=entities,
    )


@app.post("/v1/risk-signals", response_model=RiskSignalsResponse)
async def risk_signals(req: RiskSignalsRequest) -> RiskSignalsResponse:
    """Score edges from a dataset split and return RiskSignal objects.

    This endpoint scores edges from processed graph artifacts using trained
    GNN models. It supports optional alerting policies (top_k, top_quantile,
    threshold) to flag high-risk items.

    **Scoring Modes:**
    - No policy: Returns top `limit` items by score (ranking only, no decision)
    - top_k: Returns items in top-K by score, with decision="alert"
    - top_quantile: Returns items in top q fraction (e.g., q=0.001 for top 0.1%)
    - threshold: Returns items with score >= threshold

    **Example Requests:**

    Score test split with default model (ranking only):
    ```json
    {"dataset": "amlsim", "split": "test", "limit": 50}
    ```

    Score with top-K alerting policy:
    ```json
    {
        "dataset": "amlsim",
        "split": "test",
        "model_type": "graphsage",
        "policy_type": "top_k",
        "policy_params": {"k": 100},
        "limit": 50
    }
    ```

    Score with top-quantile alerting (top 0.1%):
    ```json
    {
        "dataset": "amlworld",
        "variant": "LI-Small",
        "split": "test",
        "model_type": "gin",
        "policy_type": "top_quantile",
        "policy_params": {"q": 0.001},
        "limit": 100
    }
    ```
    """
    import uuid
    from .inference import get_registry, score_split_with_policy

    # Validate window parameter
    if req.policy_params and req.policy_params.window in ("day", "week"):
        raise HTTPException(
            status_code=400,
            detail="Time window 'day' and 'week' are not implemented yet. Use 'all' or omit."
        )

    # Extract policy parameters
    k = None
    q = None
    threshold = None
    if req.policy_params:
        k = req.policy_params.k
        q = req.policy_params.q
        threshold = req.policy_params.threshold

    # Validate policy parameters
    if req.policy_type == "top_k" and k is None:
        raise HTTPException(status_code=400, detail="policy_params.k is required for top_k policy")
    if req.policy_type == "top_quantile" and q is None:
        raise HTTPException(status_code=400, detail="policy_params.q is required for top_quantile policy")
    if req.policy_type == "threshold" and threshold is None:
        raise HTTPException(status_code=400, detail="policy_params.threshold is required for threshold policy")

    try:
        registry = get_registry()

        # Score the split
        signals = score_split_with_policy(
            dataset=req.dataset,
            split=req.split,
            model_type=req.model_type,
            variant=req.variant,
            policy_type=req.policy_type,
            k=k,
            q=q,
            threshold=threshold,
            limit=req.limit,
            registry=registry,
        )

        # Get model version
        model_type = req.model_type
        if model_type is None:
            model_type, _ = registry.get_default_model(req.dataset, req.variant)
        model_version = registry.get_model_version(req.dataset, model_type, req.variant)

        # Compute batch stats
        scores = [s.score_raw for s in signals]
        batch_stats = None
        if signals:
            batch_stats = RiskSignalsBatchStats(
                total_scored=len(signals),
                total_alerts=sum(1 for s in signals if s.decision == "alert"),
                score_min=min(scores),
                score_max=max(scores),
                score_mean=sum(scores) / len(scores),
            )

        # Convert signals to dicts
        signal_dicts = [s.model_dump(exclude_none=True) for s in signals]

        return RiskSignalsResponse(
            request_id=str(uuid.uuid4()),
            model_version=model_version,
            dataset=req.dataset,
            variant=req.variant,
            split=req.split,
            signals=signal_dicts,
            batch_stats=batch_stats,
        )

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Scoring failed: {str(e)}")
