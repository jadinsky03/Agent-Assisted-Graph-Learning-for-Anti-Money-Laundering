#!/usr/bin/env python3
"""Data preparation CLI.

Usage:
    python -m aml_ml.data.prepare --dataset amlsim
    python -m aml_ml.data.prepare --dataset saml-d
    python -m aml_ml.data.prepare --dataset amlworld --variant HI-Small
    python -m aml_ml.data.prepare --dataset all

This reads raw files and outputs normalized parquet files:
    - data/datasets/<dataset>/processed/transactions.parquet
    - data/datasets/<dataset>/processed/accounts.parquet
    - data/datasets/<dataset>/processed/labels.parquet (if available)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .loaders import (
    load_amlsim,
    load_saml_d,
    load_amlworld,
    list_amlworld_variants,
)
from .schema import compute_dataset_info, validate_transactions_comprehensive
from ..utils import get_logger, setup_logging

logger = get_logger(__name__)


def _validate_and_report(transactions, dataset_name: str) -> bool:
    """Validate transactions and print actionable errors.

    Args:
        transactions: Transactions DataFrame.
        dataset_name: Name of the dataset for error messages.

    Returns:
        True if validation passed, False if errors found.
    """
    result = validate_transactions_comprehensive(transactions)

    if result.valid and not result.warnings:
        logger.info(f"Schema validation passed for {dataset_name}")
        return True

    # Print errors with actionable fixes
    for err in result.errors:
        logger.error(f"{err}")
        _print_fix_suggestion(err.field, err.message, dataset_name)

    for warn in result.warnings:
        logger.warning(f"{warn}")

    if result.valid:
        logger.info(f"Validation passed with {len(result.warnings)} warnings")
        return True
    else:
        logger.error(f"Validation failed: {len(result.errors)} errors")
        return False


def _print_fix_suggestion(field: str, message: str, dataset: str) -> None:
    """Print actionable fix suggestions for common errors."""
    fixes = {
        "tx_id": (
            "  FIX: Ensure each transaction has a unique tx_id.\n"
            "       If tx_id column is missing, generate it: df['tx_id'] = [f'TX_{i}' for i in range(len(df))]"
        ),
        "src_id": (
            "  FIX: The src_id (sender account) column cannot have null values.\n"
            "       Check your source data for the sender account column.\n"
            "       For AMLSim: use 'SENDER_ACCOUNT_ID'\n"
            "       For SAML-D: use 'From Bank' + 'Account' combination"
        ),
        "dst_id": (
            "  FIX: The dst_id (receiver account) column cannot have null values.\n"
            "       Check your source data for the receiver account column."
        ),
        "label": (
            "  FIX: The label column must contain only 0 (normal) or 1 (suspicious) values.\n"
            "       Check that labels are properly mapped from the source data.\n"
            "       For AMLSim: labels come from alerts.csv\n"
            "       For SAML-D: use 'Is Laundering' column (0/1)"
        ),
        "amount": (
            "  FIX: The amount column must be numeric.\n"
            "       Remove currency symbols and convert to float: df['amount'] = pd.to_numeric(df['amount'], errors='coerce')"
        ),
        "ts": (
            "  FIX: Timestamps must be parseable as datetime.\n"
            "       Use pd.to_datetime() with appropriate format.\n"
            "       For Unix timestamps: pd.to_datetime(df['ts'], unit='s')\n"
            "       For ISO strings: pd.to_datetime(df['ts'])"
        ),
    }

    if field in fixes:
        logger.info(fixes[field])


def prepare_amlsim(data_root: Path) -> int:
    """Prepare AMLSim dataset."""
    logger.info("=" * 60)
    logger.info("Preparing AMLSim dataset")
    logger.info("=" * 60)

    output_dir = data_root / "amlsim" / "processed"

    try:
        transactions, accounts, labels = load_amlsim(data_root, output_dir)

        # Validate schema contract
        logger.info("Validating schema contract...")
        if not _validate_and_report(transactions, "amlsim"):
            logger.error("Schema validation failed. Output files may be invalid.")
            return 1

        info = compute_dataset_info("amlsim", transactions, accounts, labels)
        logger.info(f"\n{info}")
        logger.info(f"\nOutput files:")
        logger.info(f"  {output_dir / 'transactions.parquet'}")
        logger.info(f"  {output_dir / 'accounts.parquet'}")
        return 0
    except FileNotFoundError as e:
        logger.error(f"Failed: {e}")
        return 1


def prepare_saml_d(data_root: Path) -> int:
    """Prepare SAML-D dataset."""
    logger.info("=" * 60)
    logger.info("Preparing SAML-D dataset")
    logger.info("=" * 60)

    output_dir = data_root / "saml-d" / "processed"

    try:
        transactions, accounts, labels = load_saml_d(data_root, output_dir)

        # Validate schema contract
        logger.info("Validating schema contract...")
        if not _validate_and_report(transactions, "saml-d"):
            logger.error("Schema validation failed. Output files may be invalid.")
            return 1

        info = compute_dataset_info("saml-d", transactions, accounts, labels)
        logger.info(f"\n{info}")
        logger.info(f"\nOutput files:")
        logger.info(f"  {output_dir / 'transactions.parquet'}")
        logger.info(f"  {output_dir / 'accounts.parquet'}")
        return 0
    except FileNotFoundError as e:
        logger.error(f"Failed: {e}")
        return 1


def prepare_amlworld(data_root: Path, variant: str = "HI-Small") -> int:
    """Prepare AMLworld dataset."""
    logger.info("=" * 60)
    logger.info(f"Preparing AMLworld dataset (variant: {variant})")
    logger.info("=" * 60)

    # Each variant gets its own processed directory
    output_dir = data_root / "amlworld" / "processed" / variant

    try:
        transactions, accounts, labels = load_amlworld(data_root, output_dir, variant)

        # Validate schema contract
        logger.info("Validating schema contract...")
        if not _validate_and_report(transactions, f"amlworld/{variant}"):
            logger.error("Schema validation failed. Output files may be invalid.")
            return 1

        info = compute_dataset_info(f"amlworld/{variant}", transactions, accounts, labels)
        logger.info(f"\n{info}")
        logger.info(f"\nOutput files:")
        logger.info(f"  {output_dir / 'transactions.parquet'}")
        logger.info(f"  {output_dir / 'accounts.parquet'}")
        return 0
    except FileNotFoundError as e:
        logger.error(f"Failed: {e}")
        return 1


def prepare_all(data_root: Path, amlworld_variant: str = "HI-Small") -> int:
    """Prepare all datasets."""
    results = []

    # AMLSim
    results.append(("amlsim", prepare_amlsim(data_root)))

    # SAML-D
    results.append(("saml-d", prepare_saml_d(data_root)))

    # AMLworld - check available variants
    variants = list_amlworld_variants(data_root)
    if variants:
        logger.info(f"Found AMLworld variants: {variants}")
        # Use specified variant if available, otherwise first available
        if amlworld_variant in variants:
            results.append((f"amlworld/{amlworld_variant}", prepare_amlworld(data_root, amlworld_variant)))
        else:
            logger.info(f"Variant {amlworld_variant} not found, using {variants[0]}")
            results.append((f"amlworld/{variants[0]}", prepare_amlworld(data_root, variants[0])))
    else:
        logger.warning("No AMLworld variants found in raw directory")

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("PREPARATION SUMMARY")
    logger.info("=" * 60)
    for name, code in results:
        status = "SUCCESS" if code == 0 else "FAILED"
        logger.info(f"  {name}: {status}")

    return 0 if all(code == 0 for _, code in results) else 1


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        prog="python -m aml_ml.data.prepare",
        description="Prepare AML datasets for training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python -m aml_ml.data.prepare --dataset amlsim
    python -m aml_ml.data.prepare --dataset saml-d
    python -m aml_ml.data.prepare --dataset amlworld --variant HI-Small
    python -m aml_ml.data.prepare --dataset all

Output files:
    data/datasets/<dataset>/processed/transactions.parquet
    data/datasets/<dataset>/processed/accounts.parquet
    data/datasets/<dataset>/processed/labels.parquet (if available)

Unified transaction schema:
    tx_id     - unique transaction identifier
    src_id    - source account ID
    dst_id    - destination account ID
    ts        - timestamp (datetime)
    amount    - transaction amount
    currency  - currency code
    type      - transaction type
    label     - 0 (legitimate) or 1 (laundering)
""",
    )

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["amlsim", "saml-d", "amlworld", "all"],
        help="Dataset to prepare",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/datasets"),
        help="Root directory for datasets (default: data/datasets)",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="HI-Small",
        help="AMLworld variant (default: HI-Small). Options: HI-Small, HI-Medium, HI-Large, LI-Small, LI-Medium, LI-Large",
    )
    parser.add_argument(
        "--list-variants",
        action="store_true",
        help="List available AMLworld variants and exit",
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging()

    # Handle --list-variants
    if args.list_variants:
        variants = list_amlworld_variants(args.data_root)
        if variants:
            print("Available AMLworld variants:")
            for v in variants:
                print(f"  - {v}")
        else:
            print("No AMLworld variants found in", args.data_root / "amlworld" / "raw")
        return 0

    # Validate data root
    if not args.data_root.exists():
        logger.error(f"Data root directory not found: {args.data_root}")
        logger.info("Expected structure:")
        logger.info("  data/datasets/amlsim/raw/{accounts.csv, alerts.csv, transactions.csv}")
        logger.info("  data/datasets/saml-d/raw/SAML-D.csv")
        logger.info("  data/datasets/amlworld/raw/{variant}_Trans.csv, {variant}_accounts.csv")
        return 1

    # Run preparation
    if args.dataset == "amlsim":
        return prepare_amlsim(args.data_root)
    elif args.dataset == "saml-d":
        return prepare_saml_d(args.data_root)
    elif args.dataset == "amlworld":
        return prepare_amlworld(args.data_root, args.variant)
    elif args.dataset == "all":
        return prepare_all(args.data_root, args.variant)
    else:
        logger.error(f"Unknown dataset: {args.dataset}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
