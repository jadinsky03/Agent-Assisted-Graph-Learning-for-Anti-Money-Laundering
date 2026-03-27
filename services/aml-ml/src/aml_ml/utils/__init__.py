"""Utility functions: config, logging, seeding, metrics, paths, alerting."""

from .config import Config, DataConfig, ModelConfig, TrainConfig, load_config
from .logging import get_logger, setup_logging
from .seed import set_seed
from .metrics import (
    ClassificationMetrics,
    compute_classification_metrics,
    compute_roc_auc,
    compute_pr_auc,
)
from .paths import (
    RepoRootNotFoundError,
    get_repo_root,
    get_repo_root_or_none,
    get_data_root,
    get_datasets_root,
    get_experiments_root,
    get_models_root,
    get_checkpoints_root,
    get_exported_models_root,
    ensure_data_dirs,
    print_paths,
)
from .alerting import (
    apply_alerting_policy,
    apply_threshold_policy,
    apply_top_k_policy,
    apply_top_quantile_policy,
    compute_batch_stats,
    streaming_top_k,
)

__all__ = [
    # Config
    "Config",
    "DataConfig",
    "ModelConfig",
    "TrainConfig",
    "load_config",
    # Logging
    "get_logger",
    "setup_logging",
    # Seed
    "set_seed",
    # Metrics
    "ClassificationMetrics",
    "compute_classification_metrics",
    "compute_roc_auc",
    "compute_pr_auc",
    # Paths
    "RepoRootNotFoundError",
    "get_repo_root",
    "get_repo_root_or_none",
    "get_data_root",
    "get_datasets_root",
    "get_experiments_root",
    "get_models_root",
    "get_checkpoints_root",
    "get_exported_models_root",
    "ensure_data_dirs",
    "print_paths",
    # Alerting
    "apply_alerting_policy",
    "apply_threshold_policy",
    "apply_top_k_policy",
    "apply_top_quantile_policy",
    "compute_batch_stats",
    "streaming_top_k",
]
