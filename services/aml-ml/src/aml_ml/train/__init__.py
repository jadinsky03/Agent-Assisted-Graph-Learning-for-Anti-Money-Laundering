"""Training loops, splits, and evaluation utilities."""

from .trainer import (
    train_tabular_model,
    evaluate_model,
)
from .splits import (
    # Split creation
    create_splits,
    create_temporal_split,
    create_stratified_split,
    # Graph snapshots
    create_graph_snapshots,
    GraphSnapshot,
    GraphSnapshotSplit,
    # Persistence
    SplitInfo,
    save_split_info,
    load_split_info,
    save_graph_snapshot_info,
    prepare_splits,
)
from .baselines import (
    # Baseline models
    get_baseline_models,
    get_gradient_boosting_model,
    train_and_evaluate,
    train_svc_sampled,
    train_gradient_boosting,
    # Metrics and output
    ModelMetrics,
    save_metrics,
    save_model,
    plot_pr_curve,
    plot_roc_curve,
    create_summary_csv,
    # Main runners
    run_tabular_baselines,
    run_all_datasets,
)

# GNN trainer requires torch
try:
    from .gnn_trainer import train_gnn_model, evaluate_gnn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

__all__ = [
    # Tabular training
    "train_tabular_model",
    "evaluate_model",
    # Splits
    "create_splits",
    "create_temporal_split",
    "create_stratified_split",
    "SplitInfo",
    "save_split_info",
    "load_split_info",
    "prepare_splits",
    # Graph snapshots
    "create_graph_snapshots",
    "GraphSnapshot",
    "GraphSnapshotSplit",
    "save_graph_snapshot_info",
    # Baselines
    "get_baseline_models",
    "get_gradient_boosting_model",
    "train_and_evaluate",
    "train_svc_sampled",
    "train_gradient_boosting",
    "ModelMetrics",
    "save_metrics",
    "save_model",
    "plot_pr_curve",
    "plot_roc_curve",
    "create_summary_csv",
    "run_tabular_baselines",
    "run_all_datasets",
]

if _HAS_TORCH:
    __all__.extend(["train_gnn_model", "evaluate_gnn"])
