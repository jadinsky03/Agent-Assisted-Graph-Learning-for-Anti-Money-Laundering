"""Data preparation script (CLI wrapper).

This module provides backward-compatible CLI access to data preparation.
For direct CLI usage, prefer:
    python -m aml_ml.data.prepare --dataset <name>

This wrapper is called by:
    python main.py prepare --dataset <name>
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from ..data.prepare import (
    prepare_amlsim,
    prepare_saml_d,
    prepare_amlworld,
    prepare_all,
    list_amlworld_variants,
)
from ..utils import get_logger, setup_logging

logger = get_logger(__name__)


def run_prepare(
    dataset: str,
    data_root: Path,
    variant: str = "HI-Small",
) -> int:
    """Run data preparation.

    Args:
        dataset: Dataset name ('amlsim', 'saml-d', 'amlworld', 'all').
        data_root: Root directory for datasets.
        variant: AMLworld variant to use.

    Returns:
        Exit code (0 for success).
    """
    setup_logging()

    if not data_root.exists():
        logger.error(f"Data root directory not found: {data_root}")
        logger.info("Expected structure:")
        logger.info("  data/datasets/amlsim/raw/{accounts.csv, alerts.csv, transactions.csv}")
        logger.info("  data/datasets/saml-d/raw/SAML-D.csv")
        logger.info("  data/datasets/amlworld/raw/{variant}_Trans.csv, {variant}_accounts.csv")
        return 1

    if dataset == "amlsim":
        return prepare_amlsim(data_root)
    elif dataset == "saml-d":
        return prepare_saml_d(data_root)
    elif dataset == "amlworld":
        return prepare_amlworld(data_root, variant)
    elif dataset == "all":
        return prepare_all(data_root, variant)
    else:
        logger.error(f"Unknown dataset: {dataset}")
        return 1
