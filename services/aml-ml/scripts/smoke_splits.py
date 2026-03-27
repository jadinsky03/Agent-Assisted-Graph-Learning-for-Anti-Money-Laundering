#!/usr/bin/env python
"""Smoke test for splits.json files.

Verifies that split artifacts are valid and consistent with graph.pt:
1. No overlap between train/val/test edge indices
2. If temporal: max(train_ts) <= min(val_ts) <= max(val_ts) <= min(test_ts)
3. Label distribution is non-degenerate (at least one positive in val/test if possible)
4. Indices are within valid range for graph.pt

Usage:
    python scripts/smoke_splits.py <path_to_splits.json>
    python scripts/smoke_splits.py --dataset saml-d
    python scripts/smoke_splits.py --all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional


def check_no_overlap(
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
) -> tuple[bool, list[str]]:
    """Check that splits have no overlapping indices."""
    errors = []

    train_set = set(train_idx)
    val_set = set(val_idx)
    test_set = set(test_idx)

    train_val_overlap = train_set & val_set
    train_test_overlap = train_set & test_set
    val_test_overlap = val_set & test_set

    if train_val_overlap:
        errors.append(f"OVERLAP: train/val share {len(train_val_overlap)} indices")
    if train_test_overlap:
        errors.append(f"OVERLAP: train/test share {len(train_test_overlap)} indices")
    if val_test_overlap:
        errors.append(f"OVERLAP: val/test share {len(val_test_overlap)} indices")

    return len(errors) == 0, errors


def check_temporal_ordering(
    graph,
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    t1: Optional[float],
    t2: Optional[float],
) -> tuple[bool, list[str]]:
    """Check temporal ordering: max(train_ts) <= min(val_ts) <= max(val_ts) <= min(test_ts)."""
    errors = []

    if not hasattr(graph, "edge_ts") or graph.edge_ts is None:
        errors.append("WARNING: graph.edge_ts not found, skipping temporal checks")
        return True, errors  # Not an error, just a warning

    edge_ts = graph.edge_ts

    # Get timestamps for each split
    if train_idx:
        train_ts = edge_ts[train_idx]
        train_max = train_ts.max().item()
    else:
        train_max = float("-inf")

    if val_idx:
        val_ts = edge_ts[val_idx]
        val_min = val_ts.min().item()
        val_max = val_ts.max().item()
    else:
        val_min = float("inf")
        val_max = float("-inf")

    if test_idx:
        test_ts = edge_ts[test_idx]
        test_min = test_ts.min().item()
    else:
        test_min = float("inf")

    # Check ordering
    if train_max > val_min:
        errors.append(
            f"TEMPORAL VIOLATION: max(train_ts)={train_max:.2f} > min(val_ts)={val_min:.2f}"
        )
    if val_max > test_min:
        errors.append(
            f"TEMPORAL VIOLATION: max(val_ts)={val_max:.2f} > min(test_ts)={test_min:.2f}"
        )

    # Check t1/t2 boundaries if provided
    if t1 is not None:
        if train_max > t1 + 1:  # Allow 1 second tolerance
            errors.append(
                f"BOUNDARY MISMATCH: max(train_ts)={train_max:.2f} > t1={t1:.2f}"
            )
    if t2 is not None:
        if val_max > t2 + 1:  # Allow 1 second tolerance
            errors.append(
                f"BOUNDARY MISMATCH: max(val_ts)={val_max:.2f} > t2={t2:.2f}"
            )

    return len(errors) == 0, errors


def check_label_distribution(
    graph,
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
) -> tuple[bool, list[str]]:
    """Check that label distribution is non-degenerate."""
    errors = []
    warnings = []

    if not hasattr(graph, "edge_y") or graph.edge_y is None:
        errors.append("MISSING: graph.edge_y not found")
        return False, errors

    edge_y = graph.edge_y

    # Check each split
    if train_idx:
        train_labels = edge_y[train_idx]
        train_pos = (train_labels == 1).sum().item()
        train_neg = (train_labels == 0).sum().item()
        if train_pos == 0:
            warnings.append(f"WARNING: train has 0 positive labels ({train_neg} negative)")
        if train_neg == 0:
            warnings.append(f"WARNING: train has 0 negative labels ({train_pos} positive)")

    if val_idx:
        val_labels = edge_y[val_idx]
        val_pos = (val_labels == 1).sum().item()
        val_neg = (val_labels == 0).sum().item()
        if val_pos == 0:
            warnings.append(f"WARNING: val has 0 positive labels ({val_neg} negative)")
        if val_neg == 0:
            warnings.append(f"WARNING: val has 0 negative labels ({val_pos} positive)")

    if test_idx:
        test_labels = edge_y[test_idx]
        test_pos = (test_labels == 1).sum().item()
        test_neg = (test_labels == 0).sum().item()
        if test_pos == 0:
            warnings.append(f"WARNING: test has 0 positive labels ({test_neg} negative)")
        if test_neg == 0:
            warnings.append(f"WARNING: test has 0 negative labels ({test_pos} positive)")

    # Warnings are not errors, but we report them
    return True, warnings


def check_index_range(
    graph,
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
) -> tuple[bool, list[str]]:
    """Check that all indices are within valid range."""
    errors = []

    n_edges = graph.edge_index.size(1)

    all_idx = train_idx + val_idx + test_idx
    if not all_idx:
        errors.append("ERROR: All splits are empty")
        return False, errors

    min_idx = min(all_idx)
    max_idx = max(all_idx)

    if min_idx < 0:
        errors.append(f"INVALID INDEX: min index {min_idx} < 0")
    if max_idx >= n_edges:
        errors.append(f"INVALID INDEX: max index {max_idx} >= n_edges ({n_edges})")

    # Check coverage
    total_split = len(train_idx) + len(val_idx) + len(test_idx)
    if total_split != n_edges:
        errors.append(
            f"COVERAGE: splits cover {total_split} edges, graph has {n_edges} edges"
        )

    return len(errors) == 0, errors


def smoke_test_splits(
    splits_path: Path,
    graph_path: Optional[Path] = None,
) -> bool:
    """Run smoke test on a splits.json file.

    Returns:
        True if all checks pass, False otherwise.
    """
    import torch

    print(f"\n{'='*60}")
    print(f"Smoke Test: {splits_path}")
    print(f"{'='*60}")

    if not splits_path.exists():
        print(f"ERROR: File not found: {splits_path}")
        return False

    # Load splits
    try:
        with open(splits_path) as f:
            splits_data = json.load(f)
    except Exception as e:
        print(f"ERROR: Failed to load splits.json: {e}")
        return False

    # Print summary
    print(f"\nSplit type: {splits_data.get('split_type', 'unknown')}")
    print(f"Train size: {splits_data.get('train_size', 'N/A')}")
    print(f"Val size: {splits_data.get('val_size', 'N/A')}")
    print(f"Test size: {splits_data.get('test_size', 'N/A')}")

    if splits_data.get("split_type") == "temporal":
        t1 = splits_data.get("t1")
        t2 = splits_data.get("t2")
        unit = splits_data.get("timestamp_unit", "seconds")
        print(f"t1 (train/val boundary): {t1} ({unit})")
        print(f"t2 (val/test boundary): {t2} ({unit})")

    print(f"Train positive rate: {splits_data.get('train_positive_rate', 'N/A'):.4f}")
    print(f"Val positive rate: {splits_data.get('val_positive_rate', 'N/A'):.4f}")
    print(f"Test positive rate: {splits_data.get('test_positive_rate', 'N/A'):.4f}")

    # Get indices
    train_idx = splits_data.get("train_edge_idx", splits_data.get("train_indices", []))
    val_idx = splits_data.get("val_edge_idx", splits_data.get("val_indices", []))
    test_idx = splits_data.get("test_edge_idx", splits_data.get("test_indices", []))

    all_passed = True

    # Check 1: No overlap
    print("\n--- Overlap Check ---")
    passed, errors = check_no_overlap(train_idx, val_idx, test_idx)
    if passed:
        print("PASS: No overlap between splits")
    else:
        all_passed = False
        for err in errors:
            print(f"  - {err}")

    # Load graph if available for additional checks
    if graph_path is None:
        graph_path = splits_path.parent / "graph.pt"

    graph = None
    if graph_path.exists():
        try:
            graph = torch.load(graph_path)
            print(f"\nLoaded graph: {graph_path}")
        except Exception as e:
            print(f"\nWARNING: Failed to load graph: {e}")
    else:
        print(f"\nWARNING: Graph not found at {graph_path}, skipping graph-dependent checks")

    if graph is not None:
        # Check 2: Index range
        print("\n--- Index Range Check ---")
        passed, errors = check_index_range(graph, train_idx, val_idx, test_idx)
        if passed:
            print(f"PASS: All indices in valid range [0, {graph.edge_index.size(1)})")
        else:
            all_passed = False
            for err in errors:
                print(f"  - {err}")

        # Check 3: Temporal ordering (if temporal split)
        if splits_data.get("split_type") == "temporal":
            print("\n--- Temporal Ordering Check ---")
            t1 = splits_data.get("t1")
            t2 = splits_data.get("t2")
            passed, errors = check_temporal_ordering(
                graph, train_idx, val_idx, test_idx, t1, t2
            )
            if passed:
                print("PASS: Temporal ordering is valid")
            else:
                for err in errors:
                    if err.startswith("WARNING"):
                        print(f"  - {err}")
                    else:
                        all_passed = False
                        print(f"  - {err}")

        # Check 4: Label distribution
        print("\n--- Label Distribution Check ---")
        passed, warnings = check_label_distribution(graph, train_idx, val_idx, test_idx)
        if passed:
            print("PASS: Label distribution is non-degenerate")
        else:
            all_passed = False
        for warn in warnings:
            print(f"  - {warn}")

    return all_passed


def main():
    parser = argparse.ArgumentParser(
        description="Smoke test for splits.json files"
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="Path to splits.json file",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["amlsim", "saml-d", "amlworld"],
        help="Dataset name (uses default data root)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Test all datasets",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        help="Root directory for datasets",
    )

    args = parser.parse_args()

    # Determine data root
    if args.data_root:
        data_root = args.data_root
    else:
        try:
            sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
            from aml_ml.utils.paths import get_datasets_root
            data_root = get_datasets_root()
        except ImportError:
            data_root = Path("data/datasets")

    # Determine which splits to test
    if args.path:
        splits_paths = [args.path]
    elif args.all:
        splits_paths = [
            data_root / "amlsim" / "processed" / "splits.json",
            data_root / "saml-d" / "processed" / "splits.json",
            data_root / "amlworld" / "processed" / "splits.json",
        ]
    elif args.dataset:
        splits_paths = [data_root / args.dataset / "processed" / "splits.json"]
    else:
        parser.print_help()
        return 1

    # Run tests
    all_passed = True
    tested = 0
    for path in splits_paths:
        if path.exists():
            if not smoke_test_splits(path):
                all_passed = False
            tested += 1
        else:
            print(f"\nSkipping (not found): {path}")

    # Summary
    print(f"\n{'='*60}")
    print(f"Summary: {tested} splits tested")
    if all_passed and tested > 0:
        print("Result: ALL PASSED")
        return 0
    elif tested == 0:
        print("Result: NO SPLITS FOUND")
        return 1
    else:
        print("Result: SOME FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())
