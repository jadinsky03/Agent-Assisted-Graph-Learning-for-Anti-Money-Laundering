"""Evaluation metrics for AML detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class ClassificationMetrics:
    """Container for classification metrics."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        d = {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }
        if self.roc_auc is not None:
            d["roc_auc"] = self.roc_auc
        if self.pr_auc is not None:
            d["pr_auc"] = self.pr_auc
        return d


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> ClassificationMetrics:
    """Compute classification metrics.

    Args:
        y_true: Ground truth binary labels.
        y_pred: Predicted binary labels.
        y_prob: Predicted probabilities for positive class (optional).

    Returns:
        ClassificationMetrics containing all computed metrics.
    """
    metrics = ClassificationMetrics(
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
    )

    if y_prob is not None:
        try:
            metrics.roc_auc = roc_auc_score(y_true, y_prob)
        except ValueError:
            pass  # Only one class present
        try:
            metrics.pr_auc = average_precision_score(y_true, y_prob)
        except ValueError:
            pass

    return metrics


def compute_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute ROC-AUC score."""
    return roc_auc_score(y_true, y_prob)


def compute_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Precision-Recall AUC (Average Precision)."""
    return average_precision_score(y_true, y_prob)
