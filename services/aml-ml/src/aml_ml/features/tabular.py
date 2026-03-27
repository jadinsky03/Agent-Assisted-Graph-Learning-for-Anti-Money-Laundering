"""Tabular feature extraction for AML detection.

Features are computed causally (history-only) to prevent data leakage.
For each transaction at time t, we only use information from times < t.

Feature Categories:
1. Amount features: log1p, z-score (computed on training set)
2. Time features: hour, day_of_month, day_of_week, is_weekend, is_night
3. Category encodings: type, currency (label encoding with unknown handling)
4. Causal aggregates: rolling stats for src/dst computed up to time t
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm

from ..utils import get_logger

logger = get_logger(__name__)


@dataclass
class FeatureConfig:
    """Configuration for feature extraction."""

    # Amount features
    use_log_amount: bool = True
    use_zscore_amount: bool = True

    # Time features
    use_time_features: bool = True

    # Category features
    use_type_encoding: bool = True
    use_currency_encoding: bool = True

    # Causal aggregates
    use_causal_aggregates: bool = True
    rolling_windows: List[int] = field(default_factory=lambda: [10, 50, 100])

    # Columns
    amount_col: str = "amount"
    timestamp_col: str = "ts"
    src_col: str = "src_id"
    dst_col: str = "dst_id"
    type_col: str = "type"
    currency_col: str = "currency"
    label_col: str = "label"


class TabularFeatureExtractor:
    """Extract and transform tabular features for ML models.

    Features are computed causally - for each transaction, only
    information from prior transactions is used.
    """

    def __init__(self, config: Optional[FeatureConfig] = None):
        self.config = config or FeatureConfig()
        self.amount_scaler: Optional[StandardScaler] = None
        self.type_encoder: Optional[LabelEncoder] = None
        self.currency_encoder: Optional[LabelEncoder] = None
        self.feature_names: List[str] = []
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "TabularFeatureExtractor":
        """Fit feature transformers on training data.

        Args:
            df: Training DataFrame with unified schema.

        Returns:
            Self for chaining.
        """
        logger.info("Fitting feature extractors...")

        # Fit amount scaler
        if self.config.use_zscore_amount and self.config.amount_col in df.columns:
            self.amount_scaler = StandardScaler()
            amounts = df[self.config.amount_col].values.reshape(-1, 1)
            # Handle inf/nan
            amounts = np.nan_to_num(amounts, nan=0, posinf=0, neginf=0)
            self.amount_scaler.fit(amounts)

        # Fit type encoder
        if self.config.use_type_encoding and self.config.type_col in df.columns:
            self.type_encoder = LabelEncoder()
            types = df[self.config.type_col].fillna("__UNKNOWN__").astype(str)
            self.type_encoder.fit(list(types.unique()) + ["__UNKNOWN__"])

        # Fit currency encoder
        if self.config.use_currency_encoding and self.config.currency_col in df.columns:
            self.currency_encoder = LabelEncoder()
            currencies = df[self.config.currency_col].fillna("__UNKNOWN__").astype(str)
            self.currency_encoder.fit(list(currencies.unique()) + ["__UNKNOWN__"])

        self._fitted = True
        logger.info("Feature extractors fitted")
        return self

    def transform(
        self,
        df: pd.DataFrame,
        compute_causal: bool = True,
    ) -> Tuple[np.ndarray, List[str]]:
        """Transform DataFrame to feature matrix.

        Args:
            df: DataFrame to transform.
            compute_causal: Whether to compute causal aggregates (slow).

        Returns:
            Tuple of (feature_matrix, feature_names).
        """
        if not self._fitted:
            raise RuntimeError("Must call fit() before transform()")

        features = []
        feature_names = []

        # Amount features
        if self.config.amount_col in df.columns:
            amount = df[self.config.amount_col].values

            if self.config.use_log_amount:
                log_amount = np.log1p(np.abs(amount))
                features.append(log_amount.reshape(-1, 1))
                feature_names.append("log1p_amount")

            if self.config.use_zscore_amount and self.amount_scaler is not None:
                zscore_amount = self.amount_scaler.transform(amount.reshape(-1, 1))
                features.append(zscore_amount)
                feature_names.append("zscore_amount")

            # Raw amount
            features.append(amount.reshape(-1, 1))
            feature_names.append("amount")

        # Time features
        if self.config.use_time_features and self.config.timestamp_col in df.columns:
            time_feats, time_names = self._extract_time_features(df)
            if time_feats is not None:
                features.append(time_feats)
                feature_names.extend(time_names)

        # Category encodings
        if self.config.use_type_encoding and self.type_encoder is not None:
            type_feat = self._encode_category(
                df, self.config.type_col, self.type_encoder
            )
            features.append(type_feat.reshape(-1, 1))
            feature_names.append("type_encoded")

        if self.config.use_currency_encoding and self.currency_encoder is not None:
            currency_feat = self._encode_category(
                df, self.config.currency_col, self.currency_encoder
            )
            features.append(currency_feat.reshape(-1, 1))
            feature_names.append("currency_encoded")

        # Causal aggregates
        if self.config.use_causal_aggregates and compute_causal:
            causal_feats, causal_names = self._compute_causal_aggregates(df)
            features.append(causal_feats)
            feature_names.extend(causal_names)

        # Combine all features
        if features:
            X = np.hstack(features)
        else:
            X = np.zeros((len(df), 0))

        # Handle any remaining NaN/inf
        X = np.nan_to_num(X, nan=0, posinf=0, neginf=0)

        self.feature_names = feature_names
        return X, feature_names

    def fit_transform(
        self,
        df: pd.DataFrame,
        compute_causal: bool = True,
    ) -> Tuple[np.ndarray, List[str]]:
        """Fit and transform in one step."""
        return self.fit(df).transform(df, compute_causal)

    def _extract_time_features(
        self, df: pd.DataFrame
    ) -> Tuple[Optional[np.ndarray], List[str]]:
        """Extract time-based features."""
        ts_col = self.config.timestamp_col
        if ts_col not in df.columns:
            return None, []

        ts = pd.to_datetime(df[ts_col], errors="coerce")

        # Skip if too many invalid timestamps
        if ts.isna().sum() > len(ts) * 0.5:
            logger.warning("Too many invalid timestamps, skipping time features")
            return None, []

        features = []
        names = []

        # Hour of day (0-23)
        hour = ts.dt.hour.fillna(12).values
        features.append(hour)
        names.append("hour")

        # Also add cyclical encoding for hour
        features.append(np.sin(2 * np.pi * hour / 24))
        names.append("hour_sin")
        features.append(np.cos(2 * np.pi * hour / 24))
        names.append("hour_cos")

        # Day of month (1-31)
        day = ts.dt.day.fillna(15).values
        features.append(day)
        names.append("day_of_month")

        # Day of week (0=Monday, 6=Sunday)
        dow = ts.dt.dayofweek.fillna(3).values
        features.append(dow)
        names.append("day_of_week")

        # Cyclical day of week
        features.append(np.sin(2 * np.pi * dow / 7))
        names.append("dow_sin")
        features.append(np.cos(2 * np.pi * dow / 7))
        names.append("dow_cos")

        # Is weekend
        is_weekend = (dow >= 5).astype(float)
        features.append(is_weekend)
        names.append("is_weekend")

        # Is night (22:00 - 06:00)
        is_night = ((hour >= 22) | (hour < 6)).astype(float)
        features.append(is_night)
        names.append("is_night")

        # Is business hours (09:00 - 17:00 on weekdays)
        is_business = ((hour >= 9) & (hour < 17) & (dow < 5)).astype(float)
        features.append(is_business)
        names.append("is_business_hours")

        return np.column_stack(features), names

    def _encode_category(
        self,
        df: pd.DataFrame,
        col: str,
        encoder: LabelEncoder,
    ) -> np.ndarray:
        """Safely encode categorical column."""
        if col not in df.columns:
            return np.zeros(len(df))

        values = df[col].fillna("__UNKNOWN__").astype(str).values
        encoded = np.zeros(len(values))

        for i, v in enumerate(values):
            if v in encoder.classes_:
                encoded[i] = encoder.transform([v])[0]
            else:
                # Unknown category
                encoded[i] = encoder.transform(["__UNKNOWN__"])[0]

        return encoded

    def _compute_causal_aggregates(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, List[str]]:
        """Compute causal (history-only) aggregate features.

        For each transaction at time t, compute statistics using
        only transactions with time < t.
        """
        logger.info("Computing causal aggregates (this may take a while)...")

        src_col = self.config.src_col
        dst_col = self.config.dst_col
        amount_col = self.config.amount_col
        ts_col = self.config.timestamp_col

        n = len(df)
        features = []
        names = []

        # Initialize tracking dictionaries
        # These track cumulative stats for each account
        src_out_count = defaultdict(int)  # Number of outgoing transactions
        src_out_sum = defaultdict(float)  # Sum of outgoing amounts
        dst_in_count = defaultdict(int)   # Number of incoming transactions
        dst_in_sum = defaultdict(float)   # Sum of incoming amounts

        # Arrays to store features
        src_out_degree = np.zeros(n)
        src_out_total = np.zeros(n)
        src_out_avg = np.zeros(n)
        dst_in_degree = np.zeros(n)
        dst_in_total = np.zeros(n)
        dst_in_avg = np.zeros(n)

        # Sort by timestamp for causal processing
        if ts_col in df.columns:
            sort_idx = df[ts_col].argsort()
            df_sorted = df.iloc[sort_idx].reset_index(drop=True)
        else:
            # If no timestamp, assume rows are in order
            sort_idx = np.arange(n)
            df_sorted = df.reset_index(drop=True)

        # Process in temporal order
        for i in tqdm(range(n), desc="Computing causal features", disable=n < 10000):
            row = df_sorted.iloc[i]
            src = row[src_col]
            dst = row[dst_col]
            amount = row[amount_col] if amount_col in df_sorted.columns else 0

            # Record current stats (BEFORE updating - this is causal!)
            src_out_degree[i] = src_out_count[src]
            src_out_total[i] = src_out_sum[src]
            src_out_avg[i] = src_out_sum[src] / max(1, src_out_count[src])

            dst_in_degree[i] = dst_in_count[dst]
            dst_in_total[i] = dst_in_sum[dst]
            dst_in_avg[i] = dst_in_sum[dst] / max(1, dst_in_count[dst])

            # Update stats AFTER recording
            src_out_count[src] += 1
            src_out_sum[src] += amount
            dst_in_count[dst] += 1
            dst_in_sum[dst] += amount

        # Reverse the sorting to match original order
        reverse_idx = np.argsort(sort_idx)
        src_out_degree = src_out_degree[reverse_idx]
        src_out_total = src_out_total[reverse_idx]
        src_out_avg = src_out_avg[reverse_idx]
        dst_in_degree = dst_in_degree[reverse_idx]
        dst_in_total = dst_in_total[reverse_idx]
        dst_in_avg = dst_in_avg[reverse_idx]

        # Add features
        features.extend([
            src_out_degree.reshape(-1, 1),
            np.log1p(src_out_degree).reshape(-1, 1),
            src_out_total.reshape(-1, 1),
            np.log1p(src_out_total).reshape(-1, 1),
            src_out_avg.reshape(-1, 1),
            dst_in_degree.reshape(-1, 1),
            np.log1p(dst_in_degree).reshape(-1, 1),
            dst_in_total.reshape(-1, 1),
            np.log1p(dst_in_total).reshape(-1, 1),
            dst_in_avg.reshape(-1, 1),
        ])

        names.extend([
            "src_out_degree",
            "src_out_degree_log",
            "src_out_total",
            "src_out_total_log",
            "src_out_avg",
            "dst_in_degree",
            "dst_in_degree_log",
            "dst_in_total",
            "dst_in_total_log",
            "dst_in_avg",
        ])

        # Ratio features
        degree_ratio = (src_out_degree + 1) / (dst_in_degree + 1)
        features.append(degree_ratio.reshape(-1, 1))
        names.append("degree_ratio")

        # Is first transaction for source/dest
        is_first_src = (src_out_degree == 0).astype(float)
        is_first_dst = (dst_in_degree == 0).astype(float)
        features.extend([
            is_first_src.reshape(-1, 1),
            is_first_dst.reshape(-1, 1),
        ])
        names.extend(["is_first_src_tx", "is_first_dst_tx"])

        logger.info(f"Computed {len(names)} causal aggregate features")
        return np.hstack(features), names

    def save(self, path: Path) -> None:
        """Save feature extractor state."""
        import pickle

        path.parent.mkdir(parents=True, exist_ok=True)

        state = {
            "config": self.config,
            "amount_scaler": self.amount_scaler,
            "type_encoder": self.type_encoder,
            "currency_encoder": self.currency_encoder,
            "feature_names": self.feature_names,
            "fitted": self._fitted,
        }

        with open(path, "wb") as f:
            pickle.dump(state, f)

        logger.info(f"Feature extractor saved to {path}")

    @classmethod
    def load(cls, path: Path) -> "TabularFeatureExtractor":
        """Load feature extractor state."""
        import pickle

        with open(path, "rb") as f:
            state = pickle.load(f)

        extractor = cls(config=state["config"])
        extractor.amount_scaler = state["amount_scaler"]
        extractor.type_encoder = state["type_encoder"]
        extractor.currency_encoder = state["currency_encoder"]
        extractor.feature_names = state["feature_names"]
        extractor._fitted = state["fitted"]

        logger.info(f"Feature extractor loaded from {path}")
        return extractor


def extract_features_for_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: Optional[FeatureConfig] = None,
    compute_causal: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], TabularFeatureExtractor]:
    """Extract features for train/val/test splits.

    Args:
        train_df: Training DataFrame.
        val_df: Validation DataFrame.
        test_df: Test DataFrame.
        config: Feature configuration.
        compute_causal: Whether to compute causal aggregates.

    Returns:
        Tuple of (X_train, X_val, X_test, feature_names, extractor).
    """
    extractor = TabularFeatureExtractor(config)

    # Fit on training data only
    extractor.fit(train_df)

    # Transform all splits
    X_train, feature_names = extractor.transform(train_df, compute_causal)
    X_val, _ = extractor.transform(val_df, compute_causal)
    X_test, _ = extractor.transform(test_df, compute_causal)

    logger.info(f"Extracted {len(feature_names)} features")
    logger.info(f"  Train: {X_train.shape}")
    logger.info(f"  Val:   {X_val.shape}")
    logger.info(f"  Test:  {X_test.shape}")

    return X_train, X_val, X_test, feature_names, extractor
