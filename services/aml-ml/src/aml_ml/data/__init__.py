"""Data loading and schema normalization.

This module provides:
- Dataset loaders for AMLSim, SAML-D, and AMLworld
- Unified transaction/account schemas
- Data preparation CLI
- Graph building for PyTorch Geometric

Usage:
    # Prepare datasets from CLI
    python -m aml_ml.data.prepare --dataset amlsim
    python -m aml_ml.data.prepare --dataset saml-d
    python -m aml_ml.data.prepare --dataset amlworld --variant HI-Small

    # Load prepared data in Python
    from aml_ml.data import load_processed
    transactions, accounts, labels = load_processed(data_root, "amlsim")

    # Build and load graphs for GNN training
    from aml_ml.data import build_graph, load_graph
    graph = build_graph(data_root, "amlsim")  # Builds and caches to graph.pt
    graph = load_graph(data_root, "amlsim")   # Load cached graph
"""

from .loaders import (
    # Individual dataset loaders
    load_amlsim,
    load_saml_d,
    load_amlworld,
    # Utility functions
    load_processed,
    load_dataset,
    list_amlworld_variants,
)
from .schema import (
    # Schema definitions
    TRANSACTION_SCHEMA,
    ACCOUNT_SCHEMA,
    LABEL_SCHEMA,
    # Validation and info
    DatasetInfo,
    compute_dataset_info,
    validate_transaction_df,
    validate_account_df,
)
from .splits import (
    create_train_val_test_split,
    create_temporal_split,
)

# Graph building requires PyTorch
try:
    from .graph_builder import (
        GraphBuilder,
        build_graph,
        load_graph,
        graph_info,
    )
    _HAS_GRAPH = True
except ImportError:
    _HAS_GRAPH = False

__all__ = [
    # Loaders
    "load_amlsim",
    "load_saml_d",
    "load_amlworld",
    "load_processed",
    "load_dataset",
    "list_amlworld_variants",
    # Schemas
    "TRANSACTION_SCHEMA",
    "ACCOUNT_SCHEMA",
    "LABEL_SCHEMA",
    "DatasetInfo",
    "compute_dataset_info",
    "validate_transaction_df",
    "validate_account_df",
    # Splits
    "create_train_val_test_split",
    "create_temporal_split",
]

# Add graph exports if PyTorch is available
if _HAS_GRAPH:
    __all__.extend([
        "GraphBuilder",
        "build_graph",
        "load_graph",
        "graph_info",
    ])
