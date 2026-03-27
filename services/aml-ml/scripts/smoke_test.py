#!/usr/bin/env python
"""Fast end-to-end smoke test for the AML-ML pipeline.

Runs a minimal pipeline on AMLSim dataset:
1. Prepare dataset (normalize raw CSV to parquet)
2. Create train/val/test splits
3. Build PyG graph
4. Train 1 tabular baseline (logistic regression) for quick validation
5. Print paths where outputs were written

This script is designed to complete quickly and fail loudly with clear errors.
It validates that all pipeline components work together correctly.

Usage:
    python scripts/smoke_test.py
    python scripts/smoke_test.py --dataset amlsim
    python scripts/smoke_test.py --skip-prepare  # If data is already prepared
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def print_header(msg: str) -> None:
    """Print a formatted header."""
    print(f"\n{'='*60}")
    print(f" {msg}")
    print(f"{'='*60}")


def print_step(step: int, total: int, msg: str) -> None:
    """Print a step indicator."""
    print(f"\n[{step}/{total}] {msg}")
    print("-" * 50)


def print_error(msg: str) -> None:
    """Print an error message."""
    print(f"\n!!! ERROR: {msg}")


def print_success(msg: str) -> None:
    """Print a success message."""
    print(f">>> {msg}")


def smoke_test(
    dataset: str = "amlsim",
    data_root: Path = None,
    skip_prepare: bool = False,
) -> int:
    """Run smoke test pipeline.

    Args:
        dataset: Dataset name to test.
        data_root: Root directory for datasets.
        skip_prepare: Skip data preparation (assume already done).

    Returns:
        Exit code (0 for success, 1 for failure).
    """
    start_time = time.time()

    # Resolve paths
    script_dir = Path(__file__).parent
    service_root = script_dir.parent
    repo_root = service_root.parent.parent

    if data_root is None:
        data_root = repo_root / "data" / "datasets"

    output_root = repo_root / "data" / "experiments"

    print_header(f"AML-ML Smoke Test: {dataset}")
    print(f"Data root: {data_root}")
    print(f"Output root: {output_root}")

    # Add src to path for imports
    src_path = service_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    outputs: dict[str, Path] = {}
    total_steps = 5 if not skip_prepare else 4
    current_step = 0

    # =========================================================================
    # Step 1: Prepare Dataset
    # =========================================================================
    if not skip_prepare:
        current_step += 1
        print_step(current_step, total_steps, "Preparing dataset")

        try:
            from aml_ml.data.prepare import prepare_amlsim, prepare_saml_d

            raw_dir = data_root / dataset / "raw"
            if not raw_dir.exists():
                print_error(f"Raw data directory not found: {raw_dir}")
                print(f"Expected files in: {raw_dir}")
                if dataset == "amlsim":
                    print("  - accounts.csv")
                    print("  - alerts.csv")
                    print("  - transactions.csv")
                elif dataset == "saml-d":
                    print("  - SAML-D.csv")
                return 1

            if dataset == "amlsim":
                result = prepare_amlsim(data_root)
            elif dataset == "saml-d":
                result = prepare_saml_d(data_root)
            else:
                print_error(f"Unknown dataset: {dataset}")
                return 1

            if result != 0:
                print_error(f"Dataset preparation failed with code {result}")
                return 1

            processed_dir = data_root / dataset / "processed"
            outputs["transactions"] = processed_dir / "transactions.parquet"
            outputs["accounts"] = processed_dir / "accounts.parquet"

            print_success(f"Prepared dataset -> {processed_dir}")

        except Exception as e:
            print_error(f"Dataset preparation failed: {e}")
            import traceback
            traceback.print_exc()
            return 1

    # =========================================================================
    # Step 2: Create Splits
    # =========================================================================
    current_step += 1
    print_step(current_step, total_steps, "Creating train/val/test splits")

    try:
        from aml_ml.data import load_processed
        from aml_ml.train.splits import create_splits, save_split_info

        # Load processed data
        transactions, accounts, labels = load_processed(data_root, dataset)
        print(f"Loaded {len(transactions):,} transactions")

        if len(transactions) == 0:
            print_error("No transactions found in processed data")
            return 1

        # Create splits with 60/20/20 ratio
        train_df, val_df, test_df, split_info = create_splits(
            transactions,
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            seed=42,
        )

        # Save splits
        splits_path = data_root / dataset / "processed" / "splits.json"
        save_split_info(split_info, splits_path)
        outputs["splits"] = splits_path

        print(f"Train: {len(train_df):,} ({split_info.train_positive_rate:.2%} positive)")
        print(f"Val:   {len(val_df):,} ({split_info.val_positive_rate:.2%} positive)")
        print(f"Test:  {len(test_df):,} ({split_info.test_positive_rate:.2%} positive)")
        print_success(f"Splits saved -> {splits_path}")

    except Exception as e:
        print_error(f"Split creation failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # =========================================================================
    # Step 3: Build Graph
    # =========================================================================
    current_step += 1
    print_step(current_step, total_steps, "Building PyG graph")

    try:
        from aml_ml.data.graph_builder import build_graph, graph_info

        graph = build_graph(
            data_root=data_root,
            dataset=dataset,
            chunk_size=50_000,  # Smaller chunks for speed
        )

        graph_path = data_root / dataset / "processed" / "graph.pt"
        outputs["graph"] = graph_path

        print(graph_info(graph))
        print_success(f"Graph saved -> {graph_path}")

        # Verify alignment
        n_edges = graph.edge_index.size(1)
        if graph.edge_attr.size(0) != n_edges:
            print_error(f"edge_attr misaligned: {graph.edge_attr.size(0)} != {n_edges}")
            return 1
        if graph.edge_y.size(0) != n_edges:
            print_error(f"edge_y misaligned: {graph.edge_y.size(0)} != {n_edges}")
            return 1
        if graph.edge_ts.size(0) != n_edges:
            print_error(f"edge_ts misaligned: {graph.edge_ts.size(0)} != {n_edges}")
            return 1

        print_success("Graph alignment verified")

    except Exception as e:
        print_error(f"Graph building failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # =========================================================================
    # Step 4: Train Logistic Regression Baseline
    # =========================================================================
    current_step += 1
    print_step(current_step, total_steps, "Training logistic regression baseline")

    try:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score

        from aml_ml.features.tabular import TabularFeatureExtractor, FeatureConfig

        # Use minimal feature config for speed
        config = FeatureConfig(
            use_log_amount=True,
            use_zscore_amount=True,
            use_time_features=True,
            use_type_encoding=True,
            use_currency_encoding=True,
            use_causal_aggregates=False,  # Skip for speed
        )

        extractor = TabularFeatureExtractor(config=config)

        # Extract features
        print("Extracting features...")
        X_train, feature_names = extractor.fit_transform(train_df, compute_causal=False)
        X_test, _ = extractor.transform(test_df, compute_causal=False)

        y_train = train_df["label"].values
        y_test = test_df["label"].values

        print(f"Features: {len(feature_names)}")
        print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

        # Check for valid labels
        if y_train.sum() == 0:
            print_error("No positive labels in training data")
            return 1

        # Train logistic regression
        print("Training logistic regression...")
        train_start = time.time()

        model = LogisticRegression(
            class_weight="balanced",
            max_iter=100,  # Minimal iterations for speed
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        train_time = time.time() - train_start
        print(f"Training completed in {train_time:.2f}s")

        # Evaluate
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        accuracy = (y_pred == y_test).mean()
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        try:
            roc_auc = roc_auc_score(y_test, y_prob)
        except ValueError:
            roc_auc = None

        print(f"\nMetrics:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1:        {f1:.4f}")
        if roc_auc is not None:
            print(f"  ROC-AUC:   {roc_auc:.4f}")

        # Save model
        import pickle
        model_dir = output_root / dataset / "tabular" / "smoke_test"
        model_dir.mkdir(parents=True, exist_ok=True)

        model_path = model_dir / "model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        outputs["model"] = model_path

        extractor_path = model_dir / "feature_extractor.pkl"
        extractor.save(extractor_path)
        outputs["feature_extractor"] = extractor_path

        # Save metrics
        import json
        metrics = {
            "model": "logistic_regression",
            "dataset": dataset,
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "roc_auc": float(roc_auc) if roc_auc else None,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "n_features": len(feature_names),
            "train_time_seconds": train_time,
        }
        metrics_path = model_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        outputs["metrics"] = metrics_path

        print_success(f"Model saved -> {model_path}")

    except Exception as e:
        print_error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # =========================================================================
    # Step 5: Summary
    # =========================================================================
    current_step += 1
    print_step(current_step, total_steps, "Summary")

    elapsed = time.time() - start_time

    print("\nOutput files:")
    for name, path in outputs.items():
        exists = "OK" if path.exists() else "MISSING"
        print(f"  [{exists}] {name}: {path}")

    print(f"\nTotal time: {elapsed:.1f}s")
    print_success("Smoke test PASSED")

    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Fast end-to-end smoke test for AML-ML pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/smoke_test.py
    python scripts/smoke_test.py --dataset amlsim
    python scripts/smoke_test.py --skip-prepare
        """,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="amlsim",
        choices=["amlsim", "saml-d"],
        help="Dataset to test (default: amlsim)",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        help="Root directory for datasets",
    )
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Skip data preparation step (assume already done)",
    )

    args = parser.parse_args()

    result = smoke_test(
        dataset=args.dataset,
        data_root=args.data_root,
        skip_prepare=args.skip_prepare,
    )

    sys.exit(result)


if __name__ == "__main__":
    main()
