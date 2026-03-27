"""Training utilities for tabular models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..data import load_dataset, create_train_val_test_split
from ..features import TabularFeatureExtractor
from ..models.tabular import create_tabular_model, BaseTabularModel
from ..utils import (
    Config,
    get_logger,
    set_seed,
    compute_classification_metrics,
    ClassificationMetrics,
)

logger = get_logger(__name__)


def train_tabular_model(
    config: Config,
) -> Tuple[BaseTabularModel, Dict[str, Any]]:
    """Train a tabular model end-to-end.

    Args:
        config: Training configuration.

    Returns:
        Tuple of (trained_model, results_dict).
    """
    set_seed(config.seed)
    logger.info(f"Starting training: {config.experiment_name}")
    logger.info(f"Model type: {config.model.model_type}")

    # Load data
    logger.info(f"Loading dataset: {config.data.dataset}")
    df = load_dataset(
        config.data.dataset,
        config.data.data_root,
        use_processed=True,
    )
    logger.info(f"Loaded {len(df)} transactions")

    # Split data
    train_df, val_df, test_df = create_train_val_test_split(
        df,
        train_ratio=config.data.train_ratio,
        val_ratio=config.data.val_ratio,
        test_ratio=config.data.test_ratio,
        seed=config.seed,
    )
    logger.info(f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    # Extract features
    logger.info("Extracting features...")
    feature_extractor = TabularFeatureExtractor()
    X_train = feature_extractor.fit_transform(train_df)
    X_val = feature_extractor.transform(val_df)
    X_test = feature_extractor.transform(test_df)

    y_train = train_df["is_laundering"].values
    y_val = val_df["is_laundering"].values
    y_test = test_df["is_laundering"].values

    logger.info(f"Feature shape: {X_train.shape}")
    logger.info(f"Class balance (train): {y_train.mean():.4f} positive")

    # Create and train model
    model = create_tabular_model(
        model_type=config.model.model_type,
        n_estimators=config.model.n_estimators,
        max_depth=config.model.max_depth,
        random_state=config.seed,
    )

    logger.info("Training model...")
    model.fit(X_train, y_train)

    # Evaluate
    logger.info("Evaluating model...")
    train_metrics = evaluate_model(model, X_train, y_train)
    val_metrics = evaluate_model(model, X_val, y_val)
    test_metrics = evaluate_model(model, X_test, y_test)

    logger.info(f"Train: {train_metrics.to_dict()}")
    logger.info(f"Val:   {val_metrics.to_dict()}")
    logger.info(f"Test:  {test_metrics.to_dict()}")

    # Save model
    model_path = config.train.checkpoint_dir / config.experiment_name / "model.pkl"
    model.save(model_path)

    # Save results
    results = {
        "experiment_name": config.experiment_name,
        "config": config.to_dict(),
        "metrics": {
            "train": train_metrics.to_dict(),
            "val": val_metrics.to_dict(),
            "test": test_metrics.to_dict(),
        },
        "data_stats": {
            "n_train": len(train_df),
            "n_val": len(val_df),
            "n_test": len(test_df),
            "n_features": X_train.shape[1],
            "positive_rate": float(y_train.mean()),
        },
    }

    results_path = config.train.checkpoint_dir / config.experiment_name / "results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Results saved to {results_path}")

    return model, results


def evaluate_model(
    model: BaseTabularModel,
    X: np.ndarray,
    y: np.ndarray,
    threshold: float = 0.5,
) -> ClassificationMetrics:
    """Evaluate a trained model.

    Args:
        model: Trained model with predict and predict_proba methods.
        X: Feature matrix.
        y: True labels.
        threshold: Classification threshold.

    Returns:
        ClassificationMetrics object.
    """
    y_prob = model.predict_proba(X)
    y_pred = (y_prob >= threshold).astype(int)

    return compute_classification_metrics(y, y_pred, y_prob)


def save_predictions(
    model: BaseTabularModel,
    X: np.ndarray,
    df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save model predictions to file.

    Args:
        model: Trained model.
        X: Feature matrix.
        df: Original DataFrame with identifiers.
        output_path: Path to save predictions.
    """
    y_prob = model.predict_proba(X)
    y_pred = (y_prob >= 0.5).astype(int)

    results_df = df[["transaction_id"]].copy() if "transaction_id" in df.columns else df.iloc[:, :1].copy()
    results_df["probability"] = y_prob
    results_df["prediction"] = y_pred

    if "is_laundering" in df.columns:
        results_df["label"] = df["is_laundering"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)
    logger.info(f"Predictions saved to {output_path}")
