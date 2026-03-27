"""Sklearn baseline training pipeline for AML detection.

Trains and evaluates multiple sklearn classifiers:
- Logistic Regression (balanced)
- Random Forest
- Decision Tree
- MLPClassifier
- Gradient Boosting (LightGBM if available, else HistGradientBoostingClassifier)
- SVC (optional, on sampled subset due to O(n^2) complexity)

Outputs:
- data/experiments/<dataset>/tabular/<model>/metrics.json
- data/experiments/<dataset>/tabular/<model>/pr_curve.png
- data/experiments/summary.csv
"""

from __future__ import annotations

import json
import pickle
import warnings
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
)
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving
import matplotlib.pyplot as plt

from ..utils import get_logger

logger = get_logger(__name__)

# Try to import LightGBM
try:
    import lightgbm as lgb
    _HAS_LIGHTGBM = True
except ImportError:
    _HAS_LIGHTGBM = False
    lgb = None

# Suppress convergence warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)


@dataclass
class ModelMetrics:
    """Metrics for a trained model."""

    model_name: str
    dataset: str

    # Classification metrics
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: Optional[float]
    pr_auc: Optional[float]  # Average Precision

    # Additional info
    train_size: int
    test_size: int
    n_features: int
    positive_rate: float
    train_time_seconds: float

    # Confusion matrix
    tn: int
    fp: int
    fn: int
    tp: int

    # Metadata
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "ModelMetrics":
        return cls(**d)


def get_baseline_models(seed: int = 42) -> Dict[str, Any]:
    """Get dictionary of baseline sklearn models.

    Args:
        seed: Random seed for reproducibility.

    Returns:
        Dictionary mapping model names to model instances.
    """
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
            n_jobs=-1,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=20,
            class_weight="balanced",
            random_state=seed,
        ),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=seed,
        ),
    }


def get_gradient_boosting_model(
    y_train: np.ndarray,
    seed: int = 42,
) -> Tuple[Any, str]:
    """Get gradient boosting model with class imbalance handling.

    Uses LightGBM if available, otherwise falls back to sklearn's
    HistGradientBoostingClassifier.

    Args:
        y_train: Training labels (used to compute class weights).
        seed: Random seed.

    Returns:
        Tuple of (model, model_name).
    """
    # Compute scale_pos_weight for imbalanced classes
    n_neg = np.sum(y_train == 0)
    n_pos = np.sum(y_train == 1)
    scale_pos_weight = n_neg / max(n_pos, 1)

    if _HAS_LIGHTGBM:
        logger.info(f"Using LightGBM (scale_pos_weight={scale_pos_weight:.2f})")
        model = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=8,
            num_leaves=31,
            scale_pos_weight=scale_pos_weight,
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )
        return model, "lightgbm"
    else:
        logger.info("LightGBM not available, using HistGradientBoostingClassifier")
        # HistGradientBoostingClassifier uses sample weights instead of scale_pos_weight
        # We'll compute sample weights in the training step
        model = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_depth=8,
            random_state=seed,
        )
        return model, "hist_gradient_boosting"


def train_and_evaluate(
    model: Any,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    dataset: str,
) -> Tuple[Any, ModelMetrics, np.ndarray]:
    """Train a model and compute evaluation metrics.

    Args:
        model: Sklearn model instance.
        model_name: Name of the model.
        X_train: Training features.
        y_train: Training labels.
        X_test: Test features.
        y_test: Test labels.
        dataset: Dataset name.

    Returns:
        Tuple of (trained_model, metrics, y_prob).
    """
    import time

    logger.info(f"Training {model_name}...")
    start_time = time.time()

    # Train
    model.fit(X_train, y_train)
    train_time = time.time() - start_time

    logger.info(f"  Training completed in {train_time:.2f}s")

    # Predict
    y_pred = model.predict(X_test)

    # Get probabilities if available
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        # SVC with probability=False
        y_prob = model.decision_function(X_test)
        # Normalize to [0, 1] range
        y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-10)
    else:
        y_prob = y_pred.astype(float)

    # Compute metrics
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    # Handle edge cases for ROC-AUC and PR-AUC
    try:
        roc_auc = roc_auc_score(y_test, y_prob)
    except ValueError:
        roc_auc = None

    try:
        pr_auc = average_precision_score(y_test, y_prob)
    except ValueError:
        pr_auc = None

    metrics = ModelMetrics(
        model_name=model_name,
        dataset=dataset,
        accuracy=accuracy_score(y_test, y_pred),
        precision=precision_score(y_test, y_pred, zero_division=0),
        recall=recall_score(y_test, y_pred, zero_division=0),
        f1=f1_score(y_test, y_pred, zero_division=0),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        train_size=len(X_train),
        test_size=len(X_test),
        n_features=X_train.shape[1],
        positive_rate=y_test.mean(),
        train_time_seconds=train_time,
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        timestamp=datetime.now().isoformat(),
    )

    logger.info(f"  Accuracy: {metrics.accuracy:.4f}")
    logger.info(f"  Precision: {metrics.precision:.4f}")
    logger.info(f"  Recall: {metrics.recall:.4f}")
    logger.info(f"  F1: {metrics.f1:.4f}")
    logger.info(f"  ROC-AUC: {metrics.roc_auc:.4f}" if metrics.roc_auc else "  ROC-AUC: N/A")
    logger.info(f"  PR-AUC: {metrics.pr_auc:.4f}" if metrics.pr_auc else "  PR-AUC: N/A")

    return model, metrics, y_prob


def train_svc_sampled(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    dataset: str,
    max_samples: int = 10000,
    seed: int = 42,
) -> Tuple[Any, ModelMetrics, np.ndarray]:
    """Train SVC on a sampled subset due to O(n^2) complexity.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_test: Test features.
        y_test: Test labels.
        dataset: Dataset name.
        max_samples: Maximum training samples.
        seed: Random seed.

    Returns:
        Tuple of (trained_model, metrics, y_prob).
    """
    logger.info(f"Training SVC (sampled to {max_samples} samples)...")

    # Sample if needed
    if len(X_train) > max_samples:
        np.random.seed(seed)
        # Stratified sampling
        pos_idx = np.where(y_train == 1)[0]
        neg_idx = np.where(y_train == 0)[0]

        pos_rate = len(pos_idx) / len(y_train)
        n_pos = min(len(pos_idx), int(max_samples * pos_rate))
        n_neg = max_samples - n_pos

        sampled_pos = np.random.choice(pos_idx, min(n_pos, len(pos_idx)), replace=False)
        sampled_neg = np.random.choice(neg_idx, min(n_neg, len(neg_idx)), replace=False)
        sampled_idx = np.concatenate([sampled_pos, sampled_neg])
        np.random.shuffle(sampled_idx)

        X_train_sampled = X_train[sampled_idx]
        y_train_sampled = y_train[sampled_idx]
        logger.info(f"  Sampled {len(X_train_sampled)} from {len(X_train)} training samples")
    else:
        X_train_sampled = X_train
        y_train_sampled = y_train

    model = SVC(
        kernel="rbf",
        class_weight="balanced",
        probability=True,
        random_state=seed,
    )

    return train_and_evaluate(
        model, "svc_sampled", X_train_sampled, y_train_sampled, X_test, y_test, dataset
    )


def train_gradient_boosting(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    dataset: str,
    seed: int = 42,
) -> Tuple[Any, ModelMetrics, np.ndarray]:
    """Train gradient boosting model with class imbalance handling.

    Uses LightGBM if available, otherwise HistGradientBoostingClassifier
    with computed sample weights.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_test: Test features.
        y_test: Test labels.
        dataset: Dataset name.
        seed: Random seed.

    Returns:
        Tuple of (trained_model, metrics, y_prob).
    """
    import time

    model, model_name = get_gradient_boosting_model(y_train, seed)

    logger.info(f"Training {model_name}...")
    start_time = time.time()

    # For HistGradientBoostingClassifier, compute sample weights
    if model_name == "hist_gradient_boosting":
        # Compute balanced sample weights
        n_neg = np.sum(y_train == 0)
        n_pos = np.sum(y_train == 1)
        weight_neg = 1.0
        weight_pos = n_neg / max(n_pos, 1)
        sample_weight = np.where(y_train == 1, weight_pos, weight_neg)
        model.fit(X_train, y_train, sample_weight=sample_weight)
    else:
        # LightGBM handles scale_pos_weight internally
        model.fit(X_train, y_train)

    train_time = time.time() - start_time
    logger.info(f"  Training completed in {train_time:.2f}s")

    # Predict
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Compute metrics
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    try:
        roc_auc = roc_auc_score(y_test, y_prob)
    except ValueError:
        roc_auc = None

    try:
        pr_auc = average_precision_score(y_test, y_prob)
    except ValueError:
        pr_auc = None

    metrics = ModelMetrics(
        model_name=model_name,
        dataset=dataset,
        accuracy=accuracy_score(y_test, y_pred),
        precision=precision_score(y_test, y_pred, zero_division=0),
        recall=recall_score(y_test, y_pred, zero_division=0),
        f1=f1_score(y_test, y_pred, zero_division=0),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        train_size=len(X_train),
        test_size=len(X_test),
        n_features=X_train.shape[1],
        positive_rate=y_test.mean(),
        train_time_seconds=train_time,
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        timestamp=datetime.now().isoformat(),
    )

    logger.info(f"  Accuracy: {metrics.accuracy:.4f}")
    logger.info(f"  Precision: {metrics.precision:.4f}")
    logger.info(f"  Recall: {metrics.recall:.4f}")
    logger.info(f"  F1: {metrics.f1:.4f}")
    logger.info(f"  ROC-AUC: {metrics.roc_auc:.4f}" if metrics.roc_auc else "  ROC-AUC: N/A")
    logger.info(f"  PR-AUC: {metrics.pr_auc:.4f}" if metrics.pr_auc else "  PR-AUC: N/A")

    return model, metrics, y_prob


def plot_pr_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    output_path: Path,
) -> None:
    """Plot and save Precision-Recall curve.

    Args:
        y_true: True labels.
        y_prob: Predicted probabilities.
        model_name: Model name for title.
        output_path: Path to save the plot.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, 'b-', linewidth=2, label=f'PR curve (AUC = {pr_auc:.4f})')
    plt.fill_between(recall, precision, alpha=0.2)

    # Add baseline (random classifier)
    baseline = y_true.mean()
    plt.axhline(y=baseline, color='r', linestyle='--', label=f'Baseline (P={baseline:.4f})')

    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(f'Precision-Recall Curve - {model_name}', fontsize=14)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"PR curve saved to {output_path}")


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    output_path: Path,
) -> None:
    """Plot and save ROC curve.

    Args:
        y_true: True labels.
        y_prob: Predicted probabilities.
        model_name: Model name for title.
        output_path: Path to save the plot.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], 'r--', label='Random classifier')
    plt.fill_between(fpr, tpr, alpha=0.2)

    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'ROC Curve - {model_name}', fontsize=14)
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"ROC curve saved to {output_path}")


def save_metrics(
    metrics: ModelMetrics,
    output_path: Path,
) -> None:
    """Save metrics to JSON file.

    Args:
        metrics: Model metrics.
        output_path: Path to save JSON.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(metrics.to_dict(), f, indent=2)

    logger.info(f"Metrics saved to {output_path}")


def save_model(
    model: Any,
    output_path: Path,
) -> None:
    """Save trained model to pickle file.

    Args:
        model: Trained model.
        output_path: Path to save pickle.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "wb") as f:
        pickle.dump(model, f)

    logger.info(f"Model saved to {output_path}")


def create_summary_csv(
    all_metrics: List[ModelMetrics],
    output_path: Path,
) -> pd.DataFrame:
    """Create consolidated summary CSV from all metrics.

    Args:
        all_metrics: List of metrics from all models.
        output_path: Path to save CSV.

    Returns:
        Summary DataFrame.
    """
    rows = []
    for m in all_metrics:
        rows.append({
            "dataset": m.dataset,
            "model": m.model_name,
            "accuracy": m.accuracy,
            "precision": m.precision,
            "recall": m.recall,
            "f1": m.f1,
            "roc_auc": m.roc_auc,
            "pr_auc": m.pr_auc,
            "train_size": m.train_size,
            "test_size": m.test_size,
            "n_features": m.n_features,
            "positive_rate": m.positive_rate,
            "train_time_s": m.train_time_seconds,
            "tp": m.tp,
            "fp": m.fp,
            "tn": m.tn,
            "fn": m.fn,
            "timestamp": m.timestamp,
        })

    df = pd.DataFrame(rows)

    # Sort by dataset and F1 score
    df = df.sort_values(["dataset", "f1"], ascending=[True, False])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    logger.info(f"Summary CSV saved to {output_path}")
    return df


def run_tabular_baselines(
    dataset: str,
    data_root: Path,
    output_root: Path,
    seed: int = 42,
    include_svc: bool = False,
    svc_max_samples: int = 10000,
    variant: str | None = None,
) -> List[ModelMetrics]:
    """Run all tabular baseline models on a dataset.

    Args:
        dataset: Dataset name (e.g., "saml-d").
        data_root: Root directory for datasets.
        output_root: Root directory for outputs.
        seed: Random seed.
        include_svc: Whether to include SVC (slow).
        svc_max_samples: Max samples for SVC training.
        variant: AMLworld variant (e.g., LI-Small). Only used for amlworld dataset.

    Returns:
        List of metrics for all models.
    """
    from ..data import load_processed
    from ..train.splits import create_splits
    from ..features.tabular import TabularFeatureExtractor

    dataset_label = f"{dataset}/{variant}" if dataset == "amlworld" and variant else dataset
    logger.info("=" * 60)
    logger.info(f"Running tabular baselines on {dataset_label}")
    logger.info("=" * 60)

    # Load data
    logger.info("Loading data...")
    transactions, _, _ = load_processed(data_root, dataset, variant=variant)
    logger.info(f"Loaded {len(transactions)} transactions")

    # Create splits
    logger.info("Creating splits...")
    train_df, val_df, test_df, split_info = create_splits(
        transactions,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        seed=seed,
    )

    # Combine val and test for final evaluation
    # (we're doing simple train/test here, not hyperparameter tuning)
    test_df = pd.concat([val_df, test_df], ignore_index=True)
    logger.info(f"Train: {len(train_df)}, Test: {len(test_df)}")

    # Extract features
    logger.info("Extracting features...")
    extractor = TabularFeatureExtractor()
    X_train, feature_names = extractor.fit_transform(train_df)
    X_test, _ = extractor.transform(test_df)

    y_train = train_df["label"].values
    y_test = test_df["label"].values

    logger.info(f"Features: {len(feature_names)}")
    logger.info(f"Train positive rate: {y_train.mean():.4f}")
    logger.info(f"Test positive rate: {y_test.mean():.4f}")

    # Output directory
    if dataset == "amlworld" and variant:
        output_dir = output_root / dataset / variant / "tabular"
    else:
        output_dir = output_root / dataset / "tabular"

    # Train all models
    all_metrics = []
    models = get_baseline_models(seed)

    for model_name, model in models.items():
        model_output_dir = output_dir / model_name

        trained_model, metrics, y_prob = train_and_evaluate(
            model, model_name, X_train, y_train, X_test, y_test, dataset_label
        )

        # Save outputs
        save_metrics(metrics, model_output_dir / "metrics.json")
        save_model(trained_model, model_output_dir / "model.pkl")

        if metrics.pr_auc is not None:
            plot_pr_curve(y_test, y_prob, model_name, model_output_dir / "pr_curve.png")
        if metrics.roc_auc is not None:
            plot_roc_curve(y_test, y_prob, model_name, model_output_dir / "roc_curve.png")

        all_metrics.append(metrics)

    # Train gradient boosting (LightGBM or HistGradientBoostingClassifier)
    trained_model, metrics, y_prob = train_gradient_boosting(
        X_train, y_train, X_test, y_test, dataset_label, seed
    )
    model_output_dir = output_dir / metrics.model_name

    save_metrics(metrics, model_output_dir / "metrics.json")
    save_model(trained_model, model_output_dir / "model.pkl")

    if metrics.pr_auc is not None:
        plot_pr_curve(y_test, y_prob, metrics.model_name, model_output_dir / "pr_curve.png")
    if metrics.roc_auc is not None:
        plot_roc_curve(y_test, y_prob, metrics.model_name, model_output_dir / "roc_curve.png")

    all_metrics.append(metrics)

    # Optionally train SVC
    if include_svc:
        model_output_dir = output_dir / "svc_sampled"

        trained_model, metrics, y_prob = train_svc_sampled(
            X_train, y_train, X_test, y_test, dataset, svc_max_samples, seed
        )

        save_metrics(metrics, model_output_dir / "metrics.json")
        save_model(trained_model, model_output_dir / "model.pkl")

        if metrics.pr_auc is not None:
            plot_pr_curve(y_test, y_prob, "svc_sampled", model_output_dir / "pr_curve.png")
        if metrics.roc_auc is not None:
            plot_roc_curve(y_test, y_prob, "svc_sampled", model_output_dir / "roc_curve.png")

        all_metrics.append(metrics)

    # Save feature extractor
    extractor.save(output_dir / "feature_extractor.pkl")

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    for m in sorted(all_metrics, key=lambda x: x.f1, reverse=True):
        pr_auc_val = m.pr_auc if m.pr_auc else 0.0
        logger.info(f"{m.model_name:25s} F1={m.f1:.4f} PR-AUC={pr_auc_val:.4f}")

    return all_metrics


def run_all_datasets(
    datasets: List[str],
    data_root: Path,
    output_root: Path,
    seed: int = 42,
    include_svc: bool = False,
) -> pd.DataFrame:
    """Run baselines on multiple datasets and create summary.

    Args:
        datasets: List of dataset names.
        data_root: Root directory for datasets.
        output_root: Root directory for outputs.
        seed: Random seed.
        include_svc: Whether to include SVC.

    Returns:
        Summary DataFrame.
    """
    all_metrics = []

    for dataset in datasets:
        try:
            metrics = run_tabular_baselines(
                dataset=dataset,
                data_root=data_root,
                output_root=output_root,
                seed=seed,
                include_svc=include_svc,
            )
            all_metrics.extend(metrics)
        except Exception as e:
            logger.error(f"Failed to run baselines on {dataset}: {e}")

    # Create consolidated summary
    if all_metrics:
        summary_df = create_summary_csv(
            all_metrics,
            output_root / "summary.csv",
        )
        return summary_df

    return pd.DataFrame()
