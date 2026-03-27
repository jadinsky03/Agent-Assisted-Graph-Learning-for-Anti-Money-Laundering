"""Script to train GNN edge classifiers.

Supports two training modes:

FULL-BATCH GPU TRAINING (default for small graphs):
- Entire graph loaded to GPU (MPS/CUDA)
- Full message passing on GPU (no CPU neighbor sampling)
- Only edge classification is batched
- Good for graphs < ~5M edges

MINI-BATCH NEIGHBOR SAMPLING (--neighbor-sampling, or auto for large graphs):
- Uses PyG LinkNeighborLoader
- Subgraphs sampled per batch — bounded GPU memory
- Required for large graphs (SAML-D 9.5M edges, AMLWorld HI-Large, etc.)

Speed + Safety Features:
- Timing profiler (--profile-timing)
- Budgeted training (--steps-per-epoch, --val-steps, --max-train-minutes)
- Validation subsampling (--val-subsample-edges, --full-val-every)
- OOM prevention (--oom-guard, --log-mem-every, --empty-cache-every)
- Automatic OOM retry (--auto-retry-oom)
- Intra-epoch checkpointing (--save-every)
- Preset configurations (--preset fast_safe_mps_samld)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional

import torch

from ..data.graph_builder import load_graph
from ..train.edge_trainer import run_edge_classification, EdgeMetrics, DEFAULT_EDGE_BATCH_SIZE
from ..train.minibatch_trainer import TrainingConfig
from ..train.memory_utils import (
    TrainingPreset,
    is_oom_error,
    compute_downshifted_settings,
    build_retry_command,
    OOMRetryConfig,
)
from ..utils import get_logger, setup_logging, get_datasets_root, get_experiments_root, get_checkpoints_root

logger = get_logger(__name__)

# Graphs with more edges than this threshold default to neighbor sampling
# on MPS (Apple Silicon), which has limited VRAM.
MPS_EDGE_THRESHOLD = 5_000_000


def load_splits(splits_path: Path) -> dict:
    """Load splits.json file."""
    with open(splits_path) as f:
        return json.load(f)


def create_edge_masks(
    num_edges: int,
    splits: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create train/val/test masks from splits.json.

    Args:
        num_edges: Total number of edges in graph
        splits: Loaded splits.json dict

    Returns:
        Tuple of (train_mask, val_mask, test_mask) boolean tensors
    """
    train_idx = torch.tensor(splits["train_edge_idx"], dtype=torch.long)
    val_idx = torch.tensor(splits["val_edge_idx"], dtype=torch.long)
    test_idx = torch.tensor(splits["test_edge_idx"], dtype=torch.long)

    train_mask = torch.zeros(num_edges, dtype=torch.bool)
    val_mask = torch.zeros(num_edges, dtype=torch.bool)
    test_mask = torch.zeros(num_edges, dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    return train_mask, val_mask, test_mask


def _parse_num_neighbors(s: str) -> List[int]:
    """Parse '15,10' into [15, 10]."""
    return [int(x.strip()) for x in s.split(",")]


def _build_training_config(
    preset: Optional[TrainingPreset] = None,
    profile_timing: bool = False,
    steps_per_epoch: Optional[int] = None,
    val_steps: Optional[int] = None,
    max_train_minutes: Optional[float] = None,
    val_subsample_edges: Optional[int] = None,
    val_subsample_frac: Optional[float] = None,
    full_val_every: int = 1,
    log_mem_every: Optional[int] = None,
    oom_guard: bool = False,
    oom_guard_mps_threshold_mb: float = 12000.0,
    oom_guard_rss_threshold_mb: float = 24000.0,
    empty_cache_every: Optional[int] = None,
    save_every: Optional[int] = None,
) -> TrainingConfig:
    """Build TrainingConfig, applying preset defaults then CLI overrides."""
    # Start with preset defaults if provided
    if preset:
        config = TrainingConfig(
            profile_timing=profile_timing or False,
            steps_per_epoch=preset.steps_per_epoch,
            val_steps=preset.val_steps,
            max_train_minutes=preset.max_train_minutes,
            val_subsample_edges=preset.val_subsample_edges,
            val_subsample_frac=None,
            full_val_every=preset.full_val_every,
            log_mem_every=log_mem_every,
            oom_guard=preset.oom_guard_enabled,
            oom_guard_mps_threshold_mb=preset.oom_guard_mps_threshold_mb,
            oom_guard_rss_threshold_mb=oom_guard_rss_threshold_mb,
            empty_cache_every=preset.empty_cache_every,
            save_every=preset.save_every,
        )
    else:
        config = TrainingConfig()

    # Apply CLI overrides (explicit values take precedence)
    if profile_timing:
        config.profile_timing = profile_timing
    if steps_per_epoch is not None:
        config.steps_per_epoch = steps_per_epoch
    if val_steps is not None:
        config.val_steps = val_steps
    if max_train_minutes is not None:
        config.max_train_minutes = max_train_minutes
    if val_subsample_edges is not None:
        config.val_subsample_edges = val_subsample_edges
    if val_subsample_frac is not None:
        config.val_subsample_frac = val_subsample_frac
    if full_val_every != 1:
        config.full_val_every = full_val_every
    if log_mem_every is not None:
        config.log_mem_every = log_mem_every
    if oom_guard:
        config.oom_guard = oom_guard
    if oom_guard_mps_threshold_mb != 12000.0:
        config.oom_guard_mps_threshold_mb = oom_guard_mps_threshold_mb
    if oom_guard_rss_threshold_mb != 24000.0:
        config.oom_guard_rss_threshold_mb = oom_guard_rss_threshold_mb
    if empty_cache_every is not None:
        config.empty_cache_every = empty_cache_every
    if save_every is not None:
        config.save_every = save_every

    return config


def run_gnn_training(
    dataset: str,
    model_types: List[str] = ["graphsage", "gin", "pna"],
    data_root: Optional[Path] = None,
    output_root: Optional[Path] = None,
    checkpoint_root: Optional[Path] = None,
    variant: Optional[str] = None,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.3,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 100,
    patience: int = 15,
    edge_batch_size: int = DEFAULT_EDGE_BATCH_SIZE,
    seed: int = 42,
    device: Optional[str] = None,
    neighbor_sampling: Optional[bool] = None,
    num_neighbors: Optional[List[int]] = None,
    accum_steps: int = 1,
    resume: bool = True,
    force_resume: bool = False,
    run_id: Optional[str] = None,
    # New features
    profile_timing: bool = False,
    steps_per_epoch: Optional[int] = None,
    val_steps: Optional[int] = None,
    max_train_minutes: Optional[float] = None,
    val_subsample_edges: Optional[int] = None,
    val_subsample_frac: Optional[float] = None,
    full_val_every: int = 1,
    log_mem_every: Optional[int] = None,
    oom_guard: bool = False,
    oom_guard_mps_threshold_mb: float = 12000.0,
    oom_guard_rss_threshold_mb: float = 24000.0,
    empty_cache_every: Optional[int] = None,
    auto_retry_oom: bool = False,
    save_every: Optional[int] = None,
    preset: Optional[TrainingPreset] = None,
) -> List[EdgeMetrics]:
    """Train multiple GNN models on a dataset.

    Args:
        dataset: Dataset name ('amlsim', 'amlworld', etc.)
        model_types: List of model types to train
        data_root: Root directory for datasets
        output_root: Root directory for experiment outputs
        checkpoint_root: Root directory for model checkpoints
        variant: AMLWorld variant (e.g., 'LI-Small')
        hidden_dim: Hidden dimension
        num_layers: Number of GNN layers
        dropout: Dropout rate
        learning_rate: Learning rate
        weight_decay: L2 regularization
        epochs: Max epochs
        patience: Early stopping patience
        edge_batch_size: Batch size for edge classification
        seed: Random seed
        device: Device to train on
        neighbor_sampling: Use mini-batch neighbor sampling (auto if None)
        num_neighbors: Neighbors per layer, e.g. [15, 10]
        accum_steps: Gradient accumulation steps
        resume: Resume from checkpoint if available
        force_resume: Bypass compatibility checks on resume
        run_id: Override deterministic run ID (advanced)
        profile_timing: Enable timing profiler
        steps_per_epoch: Cap training batches per epoch
        val_steps: Cap validation batches per epoch
        max_train_minutes: Hard stop after N minutes
        val_subsample_edges: Subsample this many val edges
        val_subsample_frac: Subsample this fraction of val edges
        full_val_every: Full validation every N epochs
        log_mem_every: Log memory every N batches
        oom_guard: Enable OOM guard
        oom_guard_mps_threshold_mb: MPS memory threshold
        oom_guard_rss_threshold_mb: RSS memory threshold
        empty_cache_every: Clear MPS cache every N batches
        auto_retry_oom: Retry with safer settings on OOM
        save_every: Save checkpoint every N batches
        preset: Training preset to use

    Returns:
        List of EdgeMetrics for each model
    """
    setup_logging()

    if data_root is None:
        data_root = get_datasets_root()
    if output_root is None:
        output_root = get_experiments_root()
    if checkpoint_root is None:
        checkpoint_root = get_checkpoints_root()

    # Apply preset values if provided
    if preset:
        # Preset can override defaults (but CLI takes precedence)
        if neighbor_sampling is None and preset.neighbor_sampling:
            neighbor_sampling = preset.neighbor_sampling
        if num_neighbors is None and preset.num_neighbors:
            num_neighbors = preset.num_neighbors
        if edge_batch_size == DEFAULT_EDGE_BATCH_SIZE and preset.batch_size:
            edge_batch_size = preset.batch_size
        if accum_steps == 1 and preset.accum_steps:
            accum_steps = preset.accum_steps
        if not resume and preset.resume:
            resume = preset.resume

    # Build training config
    config = _build_training_config(
        preset=preset,
        profile_timing=profile_timing,
        steps_per_epoch=steps_per_epoch,
        val_steps=val_steps,
        max_train_minutes=max_train_minutes,
        val_subsample_edges=val_subsample_edges,
        val_subsample_frac=val_subsample_frac,
        full_val_every=full_val_every,
        log_mem_every=log_mem_every,
        oom_guard=oom_guard,
        oom_guard_mps_threshold_mb=oom_guard_mps_threshold_mb,
        oom_guard_rss_threshold_mb=oom_guard_rss_threshold_mb,
        empty_cache_every=empty_cache_every,
        save_every=save_every,
    )

    # Determine paths
    if dataset == "amlworld" and variant:
        processed_dir = data_root / dataset / "processed" / variant
        dataset_label = f"{dataset}/{variant}"
        exp_output_dir = output_root / dataset / variant / "gnn"
        ckpt_dir = checkpoint_root / dataset / variant
    else:
        processed_dir = data_root / dataset / "processed"
        dataset_label = dataset
        exp_output_dir = output_root / dataset / "gnn"
        ckpt_dir = checkpoint_root / dataset

    graph_path = processed_dir / "graph.pt"
    splits_path = processed_dir / "splits.json"

    # Load graph
    logger.info(f"Loading graph from {graph_path}")
    data = torch.load(graph_path, weights_only=False)

    # Convert to float32 for MPS compatibility (MPS doesn't support float64)
    if data.x.dtype == torch.float64:
        data.x = data.x.float()
    if data.edge_attr.dtype == torch.float64:
        data.edge_attr = data.edge_attr.float()
    if hasattr(data, 'edge_ts') and data.edge_ts is not None and data.edge_ts.dtype == torch.float64:
        data.edge_ts = data.edge_ts.float()

    num_edges = data.edge_index.size(1)
    logger.info(f"  Nodes: {data.num_nodes}, Edges: {num_edges}")
    logger.info(f"  Node features: {data.x.size(1)}, Edge features: {data.edge_attr.size(1)}")

    # Auto-detect neighbor sampling for large graphs on MPS
    resolved_device = device
    if resolved_device is None:
        if torch.cuda.is_available():
            resolved_device = "cuda"
        elif torch.backends.mps.is_available():
            resolved_device = "mps"
        else:
            resolved_device = "cpu"

    if neighbor_sampling is None:
        if resolved_device == "mps" and num_edges > MPS_EDGE_THRESHOLD:
            neighbor_sampling = True
            logger.info(
                f"  Auto-enabled neighbor sampling: "
                f"{num_edges:,} edges > {MPS_EDGE_THRESHOLD:,} threshold on MPS"
            )
        else:
            neighbor_sampling = False

    if neighbor_sampling and num_neighbors is None:
        num_neighbors = [15, 10]

    mode_str = "MINI-BATCH (neighbor sampling)" if neighbor_sampling else "FULL-BATCH"
    logger.info("=" * 60)
    logger.info(f"GNN Edge Classification on {dataset_label}")
    logger.info(f"{mode_str} training on {resolved_device}")
    if preset:
        logger.info(f"Preset: {preset.name}")
    logger.info("=" * 60)

    if not neighbor_sampling and resolved_device == "mps" and num_edges > MPS_EDGE_THRESHOLD:
        logger.warning(
            f"  Full-batch on MPS with {num_edges:,} edges may OOM. "
            f"Consider --neighbor-sampling for memory safety."
        )

    # Load splits
    logger.info(f"Loading splits from {splits_path}")
    splits = load_splits(splits_path)

    # Create masks
    train_mask, val_mask, test_mask = create_edge_masks(num_edges, splits)
    logger.info(f"  Train: {train_mask.sum()}, Val: {val_mask.sum()}, Test: {test_mask.sum()}")

    # Train each model type
    all_metrics = []
    for model_type in model_types:
        logger.info(f"\n{'='*60}")
        logger.info(f"Training {model_type.upper()}")
        logger.info(f"{'='*60}")

        model_output_dir = exp_output_dir / model_type
        model_ckpt_dir = ckpt_dir

        try:
            metrics = run_edge_classification(
                data=data,
                model_type=model_type,
                train_mask=train_mask,
                val_mask=val_mask,
                test_mask=test_mask,
                dataset_name=dataset_label,
                output_dir=model_output_dir,
                checkpoint_dir=model_ckpt_dir,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                epochs=epochs,
                patience=patience,
                edge_batch_size=edge_batch_size,
                seed=seed,
                device=device,
                neighbor_sampling=neighbor_sampling,
                num_neighbors=num_neighbors,
                accum_steps=accum_steps,
                resume=resume,
                force_resume=force_resume,
                run_id=run_id,
                config=config,
            )
            all_metrics.append(metrics)

        except RuntimeError as e:
            if is_oom_error(e):
                logger.error(
                    f"\nOOM during {model_type} training!\n"
                    f"The full-batch GNN encode() materializes messages for all "
                    f"{num_edges:,} edges, which exceeded GPU memory.\n"
                )

                # Attempt crash checkpoint save
                _try_crash_checkpoint(model_ckpt_dir, model_type)

                # Auto-retry with downshifted settings
                if auto_retry_oom:
                    logger.info("  --auto-retry-oom enabled. Attempting retry with safer settings...")
                    retry_config = OOMRetryConfig(enabled=True, max_retries=1)
                    new_settings = compute_downshifted_settings(
                        current_batch_size=edge_batch_size,
                        current_num_neighbors=num_neighbors or [15, 10],
                        current_accum_steps=accum_steps,
                        config=retry_config,
                    )

                    logger.info(f"  New settings: batch_size={new_settings['batch_size']}, "
                               f"num_neighbors={new_settings['num_neighbors']}, "
                               f"accum_steps={new_settings['accum_steps']}")

                    try:
                        # Retry with safer settings
                        metrics = run_edge_classification(
                            data=data,
                            model_type=model_type,
                            train_mask=train_mask,
                            val_mask=val_mask,
                            test_mask=test_mask,
                            dataset_name=dataset_label,
                            output_dir=model_output_dir,
                            checkpoint_dir=model_ckpt_dir,
                            hidden_dim=hidden_dim,
                            num_layers=num_layers,
                            dropout=dropout,
                            learning_rate=learning_rate,
                            weight_decay=weight_decay,
                            epochs=epochs,
                            patience=patience,
                            edge_batch_size=new_settings["batch_size"],
                            seed=seed,
                            device=device,
                            neighbor_sampling=True,  # Force neighbor sampling
                            num_neighbors=new_settings["num_neighbors"],
                            accum_steps=new_settings["accum_steps"],
                            resume=True,  # Resume from checkpoint
                            force_resume=force_resume,
                            run_id=run_id,
                            config=config,
                        )
                        all_metrics.append(metrics)
                        logger.info("  Retry succeeded!")
                    except RuntimeError as retry_e:
                        if is_oom_error(retry_e):
                            logger.error("  Retry also OOMed. Manual intervention needed.")
                        else:
                            raise
                else:
                    # Print recommended retry command
                    retry_config = OOMRetryConfig(enabled=True)
                    new_settings = compute_downshifted_settings(
                        current_batch_size=edge_batch_size,
                        current_num_neighbors=num_neighbors or [15, 10],
                        current_accum_steps=accum_steps,
                        config=retry_config,
                    )
                    original_args = {
                        "hidden_dim": hidden_dim,
                        "num_layers": num_layers,
                        "dropout": dropout,
                        "lr": learning_rate,
                        "epochs": epochs,
                        "patience": patience,
                        "seed": seed,
                    }
                    retry_cmd = build_retry_command(original_args, new_settings, dataset, variant)
                    logger.info(f"\nRecommended retry command:\n{retry_cmd}\n")

            else:
                logger.error(f"Failed to train {model_type}: {e}")
                import traceback
                traceback.print_exc()

        except Exception as e:
            logger.error(f"Failed to train {model_type}: {e}")
            import traceback
            traceback.print_exc()

    # Print summary
    if all_metrics:
        logger.info(f"\n{'='*60}")
        logger.info("SUMMARY")
        logger.info(f"{'='*60}")
        for m in sorted(all_metrics, key=lambda x: x.pr_auc, reverse=True):
            logger.info(
                f"{m.model_name:15s} PR-AUC={m.pr_auc:.4f} "
                f"F1={m.f1:.4f} Prec={m.precision:.4f} Rec={m.recall:.4f}"
            )

    return all_metrics


def _try_crash_checkpoint(ckpt_dir: Path, model_type: str):
    """After OOM, note that last.pt (if saved) is still usable for resume."""
    last_pt = ckpt_dir / f"{model_type}_last.pt"
    if last_pt.exists():
        logger.info(
            f"  Crash checkpoint available at {last_pt}\n"
            f"  Resume with --resume to continue from last saved epoch."
        )
    else:
        logger.info("  No checkpoint was saved before the crash.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Train GNN edge classifiers"
    )
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name")
    parser.add_argument("--variant", type=str, default=None, help="AMLWorld variant")
    parser.add_argument("--models", type=str, nargs="+", default=["graphsage", "gin"])
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--edge-batch-size", type=int, default=DEFAULT_EDGE_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--neighbor-sampling", action="store_true")
    parser.add_argument("--num-neighbors", type=str, default=None,
                        help="Comma-separated neighbors per layer, e.g. '15,10'")
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force-resume", action="store_true")
    parser.add_argument("--run-id", type=str, default=None)

    # Speed + Safety features
    parser.add_argument("--profile-timing", action="store_true")
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--val-steps", type=int, default=None)
    parser.add_argument("--max-train-minutes", type=float, default=None)
    parser.add_argument("--val-subsample-edges", type=int, default=None)
    parser.add_argument("--full-val-every", type=int, default=1)
    parser.add_argument("--log-mem-every", type=int, default=None)
    parser.add_argument("--oom-guard", action="store_true")
    parser.add_argument("--empty-cache-every", type=int, default=None)
    parser.add_argument("--auto-retry-oom", action="store_true")
    parser.add_argument("--save-every", type=int, default=None)

    args = parser.parse_args()

    num_neighbors = None
    if args.num_neighbors:
        num_neighbors = _parse_num_neighbors(args.num_neighbors)

    run_gnn_training(
        dataset=args.dataset,
        model_types=args.models,
        variant=args.variant,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        learning_rate=args.lr,
        epochs=args.epochs,
        patience=args.patience,
        edge_batch_size=args.edge_batch_size,
        seed=args.seed,
        device=args.device,
        neighbor_sampling=args.neighbor_sampling or None,
        num_neighbors=num_neighbors,
        accum_steps=args.accum_steps,
        resume=args.resume,
        force_resume=args.force_resume,
        run_id=args.run_id,
        profile_timing=args.profile_timing,
        steps_per_epoch=args.steps_per_epoch,
        val_steps=args.val_steps,
        max_train_minutes=args.max_train_minutes,
        val_subsample_edges=args.val_subsample_edges,
        full_val_every=args.full_val_every,
        log_mem_every=args.log_mem_every,
        oom_guard=args.oom_guard,
        empty_cache_every=args.empty_cache_every,
        auto_retry_oom=args.auto_retry_oom,
        save_every=args.save_every,
    )
