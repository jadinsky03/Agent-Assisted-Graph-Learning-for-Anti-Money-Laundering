"""Sklearn-based models for tabular AML detection."""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from ...utils import get_logger

logger = get_logger(__name__)


class BaseTabularModel(ABC):
    """Abstract base class for tabular models."""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseTabularModel":
        """Fit the model."""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        pass

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        pass

    def save(self, path: Path) -> None:
        """Save model to file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: Path) -> "BaseTabularModel":
        """Load model from file."""
        with open(path, "rb") as f:
            model = pickle.load(f)
        logger.info(f"Model loaded from {path}")
        return model


class RandomForestModel(BaseTabularModel):
    """Random Forest classifier for AML detection."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        class_weight: str = "balanced",
        random_state: int = 42,
        **kwargs,
    ):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=-1,
            **kwargs,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestModel":
        """Fit the Random Forest model."""
        logger.info(f"Training RandomForest with {X.shape[0]} samples, {X.shape[1]} features")
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities for positive class."""
        return self.model.predict_proba(X)[:, 1]

    def get_feature_importance(self) -> np.ndarray:
        """Get feature importances."""
        return self.model.feature_importances_


class LogisticRegressionModel(BaseTabularModel):
    """Logistic Regression classifier for AML detection."""

    def __init__(
        self,
        class_weight: str = "balanced",
        random_state: int = 42,
        max_iter: int = 1000,
        **kwargs,
    ):
        self.model = LogisticRegression(
            class_weight=class_weight,
            random_state=random_state,
            max_iter=max_iter,
            **kwargs,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionModel":
        """Fit the Logistic Regression model."""
        logger.info(f"Training LogisticRegression with {X.shape[0]} samples")
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities for positive class."""
        return self.model.predict_proba(X)[:, 1]


def _get_xgboost_model(**kwargs):
    """Get XGBoost model with guarded import."""
    try:
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=kwargs.get("n_estimators", 100),
            max_depth=kwargs.get("max_depth", 6),
            learning_rate=kwargs.get("learning_rate", 0.1),
            scale_pos_weight=kwargs.get("scale_pos_weight", 1),
            random_state=kwargs.get("random_state", 42),
            n_jobs=-1,
            use_label_encoder=False,
            eval_metric="logloss",
        )
    except ImportError:
        raise ImportError("XGBoost not installed. Install with: pip install xgboost")


def _get_lightgbm_model(**kwargs):
    """Get LightGBM model with guarded import."""
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=kwargs.get("n_estimators", 100),
            max_depth=kwargs.get("max_depth", -1),
            learning_rate=kwargs.get("learning_rate", 0.1),
            class_weight=kwargs.get("class_weight", "balanced"),
            random_state=kwargs.get("random_state", 42),
            n_jobs=-1,
            verbose=-1,
        )
    except ImportError:
        raise ImportError("LightGBM not installed. Install with: pip install lightgbm")


class XGBoostModel(BaseTabularModel):
    """XGBoost classifier for AML detection (optional dependency)."""

    def __init__(self, **kwargs):
        self.model = _get_xgboost_model(**kwargs)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "XGBoostModel":
        logger.info(f"Training XGBoost with {X.shape[0]} samples")
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


class LightGBMModel(BaseTabularModel):
    """LightGBM classifier for AML detection (optional dependency)."""

    def __init__(self, **kwargs):
        self.model = _get_lightgbm_model(**kwargs)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LightGBMModel":
        logger.info(f"Training LightGBM with {X.shape[0]} samples")
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


def create_tabular_model(
    model_type: str,
    **kwargs,
) -> BaseTabularModel:
    """Factory function to create tabular models.

    Args:
        model_type: One of 'random_forest', 'logistic_regression', 'xgboost', 'lightgbm'.
        **kwargs: Model-specific parameters.

    Returns:
        Instantiated model.
    """
    models = {
        "random_forest": RandomForestModel,
        "logistic_regression": LogisticRegressionModel,
        "xgboost": XGBoostModel,
        "lightgbm": LightGBMModel,
    }

    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}. Available: {list(models.keys())}")

    return models[model_type](**kwargs)
