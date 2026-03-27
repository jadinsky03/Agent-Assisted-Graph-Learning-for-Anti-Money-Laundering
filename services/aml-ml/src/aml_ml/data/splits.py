"""Train/validation/test split utilities."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def create_train_val_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    stratify_col: str = "is_laundering",
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into train, validation, and test sets.

    Args:
        df: Input DataFrame.
        train_ratio: Proportion for training set.
        val_ratio: Proportion for validation set.
        test_ratio: Proportion for test set.
        stratify_col: Column to stratify by (for balanced splits).
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1"

    stratify = df[stratify_col] if stratify_col in df.columns else None

    # First split: train vs (val + test)
    train_df, temp_df = train_test_split(
        df,
        train_size=train_ratio,
        stratify=stratify,
        random_state=seed,
    )

    # Second split: val vs test
    val_test_ratio = val_ratio / (val_ratio + test_ratio)
    stratify_temp = temp_df[stratify_col] if stratify_col in temp_df.columns else None

    val_df, test_df = train_test_split(
        temp_df,
        train_size=val_test_ratio,
        stratify=stratify_temp,
        random_state=seed,
    )

    return train_df, val_df, test_df


def create_temporal_split(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame temporally (useful for time-series data).

    Args:
        df: Input DataFrame with timestamp column.
        timestamp_col: Name of timestamp column.
        train_ratio: Proportion for training set.
        val_ratio: Proportion for validation set.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    df_sorted = df.sort_values(timestamp_col).reset_index(drop=True)
    n = len(df_sorted)

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df_sorted.iloc[:train_end]
    val_df = df_sorted.iloc[train_end:val_end]
    test_df = df_sorted.iloc[val_end:]

    return train_df, val_df, test_df
