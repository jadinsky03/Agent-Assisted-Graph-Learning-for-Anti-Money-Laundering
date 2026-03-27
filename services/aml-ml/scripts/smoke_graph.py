#!/usr/bin/env python
"""Smoke test for graph.pt files.

Loads a graph.pt and verifies that all edge-level tensors are aligned:
- edge_index.size(1) == edge_attr.size(0) == edge_y.size(0) == edge_ts.size(0)

Also checks for required attributes and prints graph_info().

Usage:
    python scripts/smoke_graph.py <path_to_graph.pt>
    python scripts/smoke_graph.py --dataset saml-d
    python scripts/smoke_graph.py --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def check_graph_alignment(graph) -> tuple[bool, list[str]]:
    """Check that all edge-level tensors are properly aligned.

    Returns:
        (passed, errors): Tuple of pass/fail and list of error messages.
    """
    errors = []

    # Check edge_index exists
    if not hasattr(graph, "edge_index") or graph.edge_index is None:
        errors.append("MISSING: edge_index is None or missing")
        return False, errors

    n_edges = graph.edge_index.size(1)

    # Check edge_attr alignment
    if hasattr(graph, "edge_attr") and graph.edge_attr is not None:
        if graph.edge_attr.size(0) != n_edges:
            errors.append(
                f"MISALIGNED: edge_attr.size(0)={graph.edge_attr.size(0)} != "
                f"edge_index.size(1)={n_edges}"
            )
    else:
        errors.append("MISSING: edge_attr is None or missing")

    # Check edge_y alignment
    if hasattr(graph, "edge_y") and graph.edge_y is not None:
        if graph.edge_y.size(0) != n_edges:
            errors.append(
                f"MISALIGNED: edge_y.size(0)={graph.edge_y.size(0)} != "
                f"edge_index.size(1)={n_edges}"
            )
    else:
        errors.append("MISSING: edge_y is None or missing")

    # Check edge_ts alignment
    if hasattr(graph, "edge_ts") and graph.edge_ts is not None:
        if graph.edge_ts.size(0) != n_edges:
            errors.append(
                f"MISALIGNED: edge_ts.size(0)={graph.edge_ts.size(0)} != "
                f"edge_index.size(1)={n_edges}"
            )
    else:
        errors.append("MISSING: edge_ts is None or missing")

    # Check node features
    if hasattr(graph, "x") and graph.x is not None:
        if graph.x.size(0) != graph.num_nodes:
            errors.append(
                f"MISALIGNED: x.size(0)={graph.x.size(0)} != "
                f"num_nodes={graph.num_nodes}"
            )
    else:
        errors.append("MISSING: x (node features) is None or missing")

    # Check node_id_map
    if not hasattr(graph, "node_id_map") or graph.node_id_map is None:
        errors.append("MISSING: node_id_map is None or missing")
    elif len(graph.node_id_map) != graph.num_nodes:
        errors.append(
            f"MISALIGNED: len(node_id_map)={len(graph.node_id_map)} != "
            f"num_nodes={graph.num_nodes}"
        )

    # Check node_ids
    if not hasattr(graph, "node_ids") or graph.node_ids is None:
        errors.append("MISSING: node_ids is None or missing")
    elif len(graph.node_ids) != graph.num_nodes:
        errors.append(
            f"MISALIGNED: len(node_ids)={len(graph.node_ids)} != "
            f"num_nodes={graph.num_nodes}"
        )

    passed = len(errors) == 0
    return passed, errors


def smoke_test_graph(graph_path: Path) -> bool:
    """Run smoke test on a single graph file.

    Returns:
        True if all checks pass, False otherwise.
    """
    import torch

    print(f"\n{'='*60}")
    print(f"Smoke Test: {graph_path}")
    print(f"{'='*60}")

    if not graph_path.exists():
        print(f"ERROR: File not found: {graph_path}")
        return False

    try:
        graph = torch.load(graph_path)
    except Exception as e:
        print(f"ERROR: Failed to load graph: {e}")
        return False

    # Print graph info
    try:
        # Import locally to avoid issues if run standalone
        sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
        from aml_ml.data.graph_builder import graph_info
        print("\n" + graph_info(graph))
    except ImportError:
        print(f"\nGraph: {graph}")

    # Run alignment checks
    print("\n--- Alignment Checks ---")
    passed, errors = check_graph_alignment(graph)

    if passed:
        print("PASS: All edge-level tensors are properly aligned")
        n_edges = graph.edge_index.size(1)
        print(f"  edge_index.size(1) = {n_edges}")
        print(f"  edge_attr.size(0)  = {graph.edge_attr.size(0)}")
        print(f"  edge_y.size(0)     = {graph.edge_y.size(0)}")
        print(f"  edge_ts.size(0)    = {graph.edge_ts.size(0)}")
    else:
        print("FAIL: Alignment issues detected:")
        for err in errors:
            print(f"  - {err}")

    return passed


def main():
    parser = argparse.ArgumentParser(
        description="Smoke test for graph.pt files"
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="Path to graph.pt file",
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

    # Determine which graphs to test
    if args.path:
        graph_paths = [args.path]
    elif args.all:
        graph_paths = [
            data_root / "amlsim" / "processed" / "graph.pt",
            data_root / "saml-d" / "processed" / "graph.pt",
            data_root / "amlworld" / "processed" / "graph.pt",
        ]
    elif args.dataset:
        graph_paths = [data_root / args.dataset / "processed" / "graph.pt"]
    else:
        parser.print_help()
        return 1

    # Run tests
    all_passed = True
    tested = 0
    for path in graph_paths:
        if path.exists():
            if not smoke_test_graph(path):
                all_passed = False
            tested += 1
        else:
            print(f"\nSkipping (not found): {path}")

    # Summary
    print(f"\n{'='*60}")
    print(f"Summary: {tested} graphs tested")
    if all_passed and tested > 0:
        print("Result: ALL PASSED")
        return 0
    elif tested == 0:
        print("Result: NO GRAPHS FOUND")
        return 1
    else:
        print("Result: SOME FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())
