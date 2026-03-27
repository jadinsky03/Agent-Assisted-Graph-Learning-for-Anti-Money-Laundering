"""Dataset loaders for AML datasets.

Each loader reads raw files and outputs normalized parquet files:
- transactions.parquet (unified transaction schema)
- accounts.parquet (unified account schema)
- labels.parquet (optional, pattern-level labels)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple
import re
from datetime import datetime

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from ..utils import get_logger
from .schema import (
    TRANSACTION_SCHEMA,
    ACCOUNT_SCHEMA,
    LABEL_SCHEMA,
    DatasetInfo,
    compute_dataset_info,
    validate_transaction_df,
    validate_account_df,
)

logger = get_logger(__name__)


# =============================================================================
# AMLSim Loader
# =============================================================================

def load_amlsim(
    data_root: Path,
    output_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """Load AMLSim dataset from raw files.

    Expected files:
        data_root/amlsim/raw/transactions.csv
        data_root/amlsim/raw/accounts.csv
        data_root/amlsim/raw/alerts.csv

    Schema mapping:
        - tx_id: TX_ID
        - src_id: SENDER_ACCOUNT_ID
        - dst_id: RECEIVER_ACCOUNT_ID
        - ts: TIMESTAMP (converted to datetime, base date 2020-01-01)
        - amount: TX_AMOUNT
        - currency: "USD" (default, not in source)
        - type: TX_TYPE
        - label: IS_FRAUD (converted to 0/1)

    Args:
        data_root: Root directory containing datasets.
        output_dir: If provided, save processed files here.

    Returns:
        Tuple of (transactions_df, accounts_df, labels_df).
    """
    raw_dir = data_root / "amlsim" / "raw"

    # Load transactions
    logger.info("Loading AMLSim transactions...")
    tx_path = raw_dir / "transactions.csv"
    if not tx_path.exists():
        raise FileNotFoundError(f"Transactions file not found: {tx_path}")

    tx_raw = pd.read_csv(tx_path)
    logger.info(f"  Loaded {len(tx_raw):,} raw transactions")

    # Convert to unified schema
    # AMLSim TIMESTAMP is an integer (step number), convert to datetime
    base_date = datetime(2020, 1, 1)
    transactions = pd.DataFrame({
        "tx_id": tx_raw["TX_ID"].astype(str),
        "src_id": tx_raw["SENDER_ACCOUNT_ID"].astype(str),
        "dst_id": tx_raw["RECEIVER_ACCOUNT_ID"].astype(str),
        "ts": pd.to_datetime(base_date) + pd.to_timedelta(tx_raw["TIMESTAMP"], unit="h"),
        "amount": tx_raw["TX_AMOUNT"].astype(float),
        "currency": "USD",  # Default, not in source
        "type": tx_raw["TX_TYPE"].astype(str),
        "label": tx_raw["IS_FRAUD"].map({"True": 1, "False": 0, True: 1, False: 0}).fillna(0).astype("int8"),
    })

    # Load accounts
    logger.info("Loading AMLSim accounts...")
    acc_path = raw_dir / "accounts.csv"
    if acc_path.exists():
        acc_raw = pd.read_csv(acc_path)
        accounts = pd.DataFrame({
            "account_id": acc_raw["ACCOUNT_ID"].astype(str),
            "bank_id": None,  # Not in source
            "entity_id": acc_raw["CUSTOMER_ID"].astype(str),
            "country": acc_raw["COUNTRY"].astype(str),
            "account_type": acc_raw["ACCOUNT_TYPE"].astype(str),
            "label": acc_raw["IS_FRAUD"].map({"true": 1, "false": 0, True: 1, False: 0}).fillna(0).astype("int8"),
        })
        logger.info(f"  Loaded {len(accounts):,} accounts")
    else:
        logger.warning(f"  Accounts file not found: {acc_path}")
        accounts = pd.DataFrame(columns=["account_id", "bank_id", "entity_id", "country", "account_type", "label"])

    # Load alerts (pattern-level labels)
    logger.info("Loading AMLSim alerts...")
    alerts_path = raw_dir / "alerts.csv"
    labels = None
    if alerts_path.exists():
        alerts_raw = pd.read_csv(alerts_path)
        # Group alerts by ALERT_ID to get pattern-level info
        pattern_groups = alerts_raw.groupby("ALERT_ID").agg({
            "ALERT_TYPE": "first",
            "TX_ID": lambda x: list(x.astype(str)),
            "SENDER_ACCOUNT_ID": lambda x: list(set(x.astype(str))),
            "RECEIVER_ACCOUNT_ID": lambda x: list(set(x.astype(str))),
        }).reset_index()

        labels = pd.DataFrame({
            "pattern_id": pattern_groups["ALERT_ID"].astype(str),
            "pattern_type": pattern_groups["ALERT_TYPE"].astype(str),
            "tx_ids": pattern_groups["TX_ID"],
            "account_ids": pattern_groups.apply(
                lambda r: list(set(r["SENDER_ACCOUNT_ID"]) | set(r["RECEIVER_ACCOUNT_ID"])),
                axis=1
            ),
        })
        logger.info(f"  Loaded {len(labels):,} alert patterns")
    else:
        logger.warning(f"  Alerts file not found: {alerts_path}")

    # Validate
    validate_transaction_df(transactions)
    validate_account_df(accounts)

    # Save if output_dir provided
    if output_dir is not None:
        _save_processed(output_dir, transactions, accounts, labels)

    return transactions, accounts, labels


# =============================================================================
# SAML-D Loader
# =============================================================================

def load_saml_d(
    data_root: Path,
    output_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """Load SAML-D dataset from raw files.

    Expected files:
        data_root/saml-d/raw/SAML-D.csv

    Schema mapping:
        - tx_id: generated from index
        - src_id: Sender_account
        - dst_id: Receiver_account
        - ts: Date + Time combined
        - amount: Amount
        - currency: Payment_currency
        - type: Payment_type
        - label: Is_laundering

    Args:
        data_root: Root directory containing datasets.
        output_dir: If provided, save processed files here.

    Returns:
        Tuple of (transactions_df, accounts_df, labels_df).
    """
    raw_dir = data_root / "saml-d" / "raw"

    # Load transactions
    logger.info("Loading SAML-D transactions...")
    tx_path = raw_dir / "SAML-D.csv"
    if not tx_path.exists():
        raise FileNotFoundError(f"SAML-D file not found: {tx_path}")

    # Read in chunks for large files
    chunks = []
    chunk_size = 500_000
    for chunk in tqdm(pd.read_csv(tx_path, chunksize=chunk_size), desc="Reading SAML-D"):
        chunks.append(chunk)
    tx_raw = pd.concat(chunks, ignore_index=True)
    logger.info(f"  Loaded {len(tx_raw):,} raw transactions")

    # Parse timestamp from Date and Time columns
    # Format: Time=10:35:19, Date=2022-10-07
    logger.info("  Parsing timestamps...")
    timestamps = pd.to_datetime(
        tx_raw["Date"].astype(str) + " " + tx_raw["Time"].astype(str),
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce"
    )

    # Convert to unified schema
    transactions = pd.DataFrame({
        "tx_id": [f"saml_{i}" for i in range(len(tx_raw))],
        "src_id": tx_raw["Sender_account"].astype(str),
        "dst_id": tx_raw["Receiver_account"].astype(str),
        "ts": timestamps,
        "amount": tx_raw["Amount"].astype(float),
        "currency": tx_raw["Payment_currency"].astype(str),
        "type": tx_raw["Payment_type"].astype(str),
        "label": tx_raw["Is_laundering"].astype("int8"),
    })

    # Extract unique accounts from transactions
    logger.info("  Extracting accounts from transactions...")
    src_accounts = tx_raw[["Sender_account", "Sender_bank_location"]].drop_duplicates()
    dst_accounts = tx_raw[["Receiver_account", "Receiver_bank_location"]].drop_duplicates()

    all_accounts = pd.concat([
        src_accounts.rename(columns={"Sender_account": "account_id", "Sender_bank_location": "country"}),
        dst_accounts.rename(columns={"Receiver_account": "account_id", "Receiver_bank_location": "country"}),
    ]).drop_duplicates(subset=["account_id"])

    # Check if any account is involved in laundering
    launder_accounts = set(
        tx_raw[tx_raw["Is_laundering"] == 1]["Sender_account"].astype(str)
    ) | set(
        tx_raw[tx_raw["Is_laundering"] == 1]["Receiver_account"].astype(str)
    )

    accounts = pd.DataFrame({
        "account_id": all_accounts["account_id"].astype(str),
        "bank_id": None,  # Not directly in source
        "entity_id": None,  # Not in source
        "country": all_accounts["country"].astype(str),
        "account_type": None,  # Not in source
        "label": all_accounts["account_id"].astype(str).isin(launder_accounts).astype("int8"),
    })
    logger.info(f"  Extracted {len(accounts):,} unique accounts")

    # No pattern-level labels in SAML-D (labels are at transaction level)
    # But we can group by Laundering_type
    if "Laundering_type" in tx_raw.columns:
        launder_tx = tx_raw[tx_raw["Is_laundering"] == 1]
        if len(launder_tx) > 0:
            pattern_groups = launder_tx.groupby("Laundering_type").agg({
                "Sender_account": lambda x: list(set(x.astype(str))),
            }).reset_index()
            # Create synthetic pattern IDs
            labels = pd.DataFrame({
                "pattern_id": [f"saml_pattern_{i}" for i in range(len(pattern_groups))],
                "pattern_type": pattern_groups["Laundering_type"].astype(str),
                "tx_ids": [[] for _ in range(len(pattern_groups))],  # Empty; tx-level labels are in transactions.parquet
                "account_ids": pattern_groups["Sender_account"],
            })
        else:
            labels = None
    else:
        labels = None

    # Validate
    validate_transaction_df(transactions)
    validate_account_df(accounts)

    # Save if output_dir provided
    if output_dir is not None:
        _save_processed(output_dir, transactions, accounts, labels)

    return transactions, accounts, labels


# =============================================================================
# AMLworld Loader
# =============================================================================

def load_amlworld(
    data_root: Path,
    output_dir: Optional[Path] = None,
    variant: str = "HI-Small",
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """Load AMLworld dataset from raw files.

    Expected files:
        data_root/amlworld/raw/{variant}_Trans.csv
        data_root/amlworld/raw/{variant}_accounts.csv
        data_root/amlworld/raw/{variant}_Patterns.txt

    Available variants: HI-Small, HI-Medium, HI-Large, LI-Small, LI-Medium, LI-Large

    Schema mapping:
        - tx_id: generated from index
        - src_id: "From Bank" + "Account" (first)
        - dst_id: "To Bank" + "Account" (second)
        - ts: Timestamp
        - amount: "Amount Received"
        - currency: "Receiving Currency"
        - type: "Payment Format"
        - label: "Is Laundering"

    Args:
        data_root: Root directory containing datasets.
        output_dir: If provided, save processed files here.
        variant: Dataset variant to load.

    Returns:
        Tuple of (transactions_df, accounts_df, labels_df).
    """
    raw_dir = data_root / "amlworld" / "raw"

    # Load transactions
    logger.info(f"Loading AMLworld {variant} transactions...")
    tx_path = raw_dir / f"{variant}_Trans.csv"
    if not tx_path.exists():
        raise FileNotFoundError(f"Transactions file not found: {tx_path}")

    # Read in chunks for large files
    chunks = []
    chunk_size = 500_000
    for chunk in tqdm(pd.read_csv(tx_path, chunksize=chunk_size), desc=f"Reading {variant}_Trans.csv"):
        chunks.append(chunk)
    tx_raw = pd.concat(chunks, ignore_index=True)
    logger.info(f"  Loaded {len(tx_raw):,} raw transactions")

    # AMLworld has duplicate column names: "Account" appears twice
    # Columns: Timestamp, From Bank, Account, To Bank, Account, Amount Received, ...
    # Pandas auto-renames duplicates to "Account" and "Account.1"
    cols = tx_raw.columns.tolist()
    # Handle both cases: original duplicates or pandas auto-renamed
    if "Account" in cols and "Account.1" in cols:
        # Pandas auto-renamed the duplicates
        cols[cols.index("Account")] = "From Account"
        cols[cols.index("Account.1")] = "To Account"
        tx_raw.columns = cols
    else:
        # Find duplicate "Account" columns (if pandas didn't rename)
        account_indices = [i for i, c in enumerate(cols) if c == "Account"]
        if len(account_indices) >= 2:
            cols[account_indices[0]] = "From Account"
            cols[account_indices[1]] = "To Account"
            tx_raw.columns = cols

    # Parse timestamp
    logger.info("  Parsing timestamps...")
    timestamps = pd.to_datetime(tx_raw["Timestamp"], format="%Y/%m/%d %H:%M", errors="coerce")

    # Create composite account IDs: bank_id + account_number
    src_ids = tx_raw["From Bank"].astype(str) + "_" + tx_raw["From Account"].astype(str)
    dst_ids = tx_raw["To Bank"].astype(str) + "_" + tx_raw["To Account"].astype(str)

    # Convert to unified schema
    transactions = pd.DataFrame({
        "tx_id": [f"amlworld_{i}" for i in range(len(tx_raw))],
        "src_id": src_ids,
        "dst_id": dst_ids,
        "ts": timestamps,
        "amount": tx_raw["Amount Received"].astype(float),
        "currency": tx_raw["Receiving Currency"].astype(str),
        "type": tx_raw["Payment Format"].astype(str),
        "label": tx_raw["Is Laundering"].astype("int8"),
    })

    # Load accounts
    logger.info(f"Loading AMLworld {variant} accounts...")
    acc_path = raw_dir / f"{variant}_accounts.csv"
    if acc_path.exists():
        acc_raw = pd.read_csv(acc_path)
        # Create composite account ID: bank_id + account_number
        accounts = pd.DataFrame({
            "account_id": acc_raw["Bank ID"].astype(str) + "_" + acc_raw["Account Number"].astype(str),
            "bank_id": acc_raw["Bank ID"].astype(str),
            "entity_id": acc_raw["Entity ID"].astype(str),
            "country": None,  # Not in source (could parse from Bank Name)
            "account_type": None,  # Not in source
            "label": 0,  # Will update from patterns
        })
        logger.info(f"  Loaded {len(accounts):,} accounts")
    else:
        logger.warning(f"  Accounts file not found: {acc_path}")
        # Extract unique accounts from transactions
        all_accounts = set(transactions["src_id"]) | set(transactions["dst_id"])
        accounts = pd.DataFrame({
            "account_id": list(all_accounts),
            "bank_id": [a.split("_")[0] if "_" in a else None for a in all_accounts],
            "entity_id": None,
            "country": None,
            "account_type": None,
            "label": 0,
        })

    # Load patterns
    logger.info(f"Loading AMLworld {variant} patterns...")
    patterns_path = raw_dir / f"{variant}_Patterns.txt"
    labels = None
    if patterns_path.exists():
        labels = _parse_amlworld_patterns(patterns_path)
        if labels is not None:
            logger.info(f"  Loaded {len(labels):,} laundering patterns")

            # Update account labels based on patterns
            launder_accounts = set()
            for acc_list in labels["account_ids"]:
                launder_accounts.update(acc_list)
            accounts["label"] = accounts["account_id"].isin(launder_accounts).astype("int8")
    else:
        logger.warning(f"  Patterns file not found: {patterns_path}")

    # Validate
    validate_transaction_df(transactions)
    validate_account_df(accounts)

    # Save if output_dir provided
    if output_dir is not None:
        _save_processed(output_dir, transactions, accounts, labels)

    return transactions, accounts, labels


def _parse_amlworld_patterns(patterns_path: Path) -> Optional[pd.DataFrame]:
    """Parse AMLworld Patterns.txt file.

    Format:
        BEGIN LAUNDERING ATTEMPT - <PATTERN_TYPE>: <description>
        <transaction lines in same format as Trans.csv>
        (blank line or next pattern)
    """
    patterns = []
    current_pattern = None
    current_type = None
    current_accounts = set()

    with open(patterns_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                # End of pattern
                if current_pattern is not None:
                    patterns.append({
                        "pattern_id": f"amlworld_pattern_{len(patterns)}",
                        "pattern_type": current_type,
                        "tx_ids": [],  # Not tracking individual tx IDs from patterns file
                        "account_ids": list(current_accounts),
                    })
                    current_pattern = None
                    current_type = None
                    current_accounts = set()
                continue

            if line.startswith("BEGIN LAUNDERING ATTEMPT"):
                # Start new pattern
                match = re.match(r"BEGIN LAUNDERING ATTEMPT - ([^:]+):", line)
                if match:
                    current_type = match.group(1).strip()
                    current_pattern = True
                continue

            # Transaction line within a pattern
            if current_pattern and "," in line:
                parts = line.split(",")
                if len(parts) >= 5:
                    # Extract account IDs: From Bank + Account, To Bank + Account
                    try:
                        from_bank = parts[1].strip()
                        from_account = parts[2].strip()
                        to_bank = parts[3].strip()
                        to_account = parts[4].strip()
                        current_accounts.add(f"{from_bank}_{from_account}")
                        current_accounts.add(f"{to_bank}_{to_account}")
                    except (IndexError, ValueError):
                        pass

    # Don't forget the last pattern
    if current_pattern is not None:
        patterns.append({
            "pattern_id": f"amlworld_pattern_{len(patterns)}",
            "pattern_type": current_type,
            "tx_ids": [],
            "account_ids": list(current_accounts),
        })

    if not patterns:
        return None

    return pd.DataFrame(patterns)


# =============================================================================
# Utility Functions
# =============================================================================

def _save_processed(
    output_dir: Path,
    transactions: pd.DataFrame,
    accounts: pd.DataFrame,
    labels: Optional[pd.DataFrame] = None,
) -> None:
    """Save processed DataFrames to parquet files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save transactions
    tx_path = output_dir / "transactions.parquet"
    logger.info(f"Saving transactions to {tx_path}")
    transactions.to_parquet(tx_path, index=False)

    # Save accounts
    acc_path = output_dir / "accounts.parquet"
    logger.info(f"Saving accounts to {acc_path}")
    accounts.to_parquet(acc_path, index=False)

    # Save labels if available
    if labels is not None and len(labels) > 0:
        labels_path = output_dir / "labels.parquet"
        logger.info(f"Saving labels to {labels_path}")
        labels.to_parquet(labels_path, index=False)


def load_processed(
    data_root: Path,
    dataset: str,
    variant: Optional[str] = None,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Load processed parquet files.

    Args:
        data_root: Root directory containing datasets.
        dataset: Dataset name (amlsim, saml-d, amlworld).
        variant: AMLworld variant (e.g., LI-Small). Only used for amlworld dataset.

    Returns:
        Tuple of (transactions_df, accounts_df, labels_df).
    """
    if dataset == "amlworld" and variant:
        processed_dir = data_root / dataset / "processed" / variant
    else:
        processed_dir = data_root / dataset / "processed"

    if not processed_dir.exists():
        raise FileNotFoundError(f"Processed directory not found: {processed_dir}")

    transactions = pd.read_parquet(processed_dir / "transactions.parquet")

    accounts = None
    acc_path = processed_dir / "accounts.parquet"
    if acc_path.exists():
        accounts = pd.read_parquet(acc_path)

    labels = None
    labels_path = processed_dir / "labels.parquet"
    if labels_path.exists():
        labels = pd.read_parquet(labels_path)

    return transactions, accounts, labels


def list_amlworld_variants(data_root: Path) -> list:
    """List available AMLworld variants in the raw directory."""
    raw_dir = data_root / "amlworld" / "raw"
    if not raw_dir.exists():
        return []

    variants = set()
    for f in raw_dir.glob("*_Trans.csv"):
        variant = f.name.replace("_Trans.csv", "")
        variants.add(variant)

    return sorted(variants)


def load_dataset(
    dataset: str,
    data_root: Path,
    use_processed: bool = True,
) -> pd.DataFrame:
    """Load a dataset and return the transactions DataFrame.

    This is a convenience function for training pipelines that need
    a single DataFrame with transaction data. It loads processed
    parquet files and adds compatibility columns for legacy code.

    Args:
        dataset: Dataset name (amlsim, saml-d, amlworld).
        data_root: Root directory containing datasets.
        use_processed: If True, load from processed parquet files.
            If False, load from raw files (will process on the fly).

    Returns:
        DataFrame with transaction data including columns:
        - tx_id, src_id, dst_id, ts, amount, currency, type, label
          (unified schema)
        - sender_id, receiver_id, is_laundering
          (compatibility aliases)
    """
    data_root = Path(data_root)

    if use_processed:
        transactions, accounts, labels = load_processed(data_root, dataset)
    else:
        # Load from raw and process on the fly
        if dataset == "amlsim":
            transactions, accounts, labels = load_amlsim(data_root)
        elif dataset == "saml-d":
            transactions, accounts, labels = load_saml_d(data_root)
        elif dataset == "amlworld":
            transactions, accounts, labels = load_amlworld(data_root)
        else:
            raise ValueError(f"Unknown dataset: {dataset}")

    # Add compatibility columns for legacy training code
    # These are aliases to the unified schema columns
    transactions["sender_id"] = transactions["src_id"]
    transactions["receiver_id"] = transactions["dst_id"]
    transactions["is_laundering"] = transactions["label"]

    return transactions
