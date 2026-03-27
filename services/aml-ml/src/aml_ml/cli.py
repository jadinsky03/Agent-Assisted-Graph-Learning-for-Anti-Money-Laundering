"""Command-line interface for aml-ml."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .utils.paths import (
    get_datasets_root,
    get_experiments_root,
    get_checkpoints_root,
    get_repo_root_or_none,
    print_paths,
)


def _get_default_data_root() -> Path:
    """Get default data root, with fallback for running outside repo."""
    try:
        return get_datasets_root()
    except Exception:
        return Path("data/datasets")


def _get_default_experiments_root() -> Path:
    """Get default experiments root, with fallback for running outside repo."""
    try:
        return get_experiments_root()
    except Exception:
        return Path("data/experiments")


def _get_default_checkpoints_root() -> Path:
    """Get default checkpoints root, with fallback for running outside repo."""
    try:
        return get_checkpoints_root()
    except Exception:
        return Path("data/models/checkpoints")


def main() -> int:
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        prog="aml-ml",
        description="AML Machine Learning training and inference pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Where command - print resolved paths
    subparsers.add_parser(
        "where",
        help="Print resolved paths (repo_root, datasets_root, experiments_root, models_root)",
    )

    # Prepare command
    prepare_parser = subparsers.add_parser(
        "prepare",
        help="Prepare and preprocess datasets",
    )
    prepare_parser.add_argument(
        "--dataset",
        type=str,
        choices=["amlworld", "amlsim", "saml-d", "all"],
        default="all",
        help="Dataset to prepare",
    )
    prepare_parser.add_argument(
        "--data-root",
        type=Path,
        default=None,  # Will use _get_default_data_root() if not specified
        help="Root directory for datasets (default: <repo_root>/data/datasets)",
    )
    prepare_parser.add_argument(
        "--variant",
        type=str,
        default="HI-Small",
        help="AMLworld variant (HI-Small, HI-Medium, HI-Large, LI-Small, LI-Medium, LI-Large)",
    )

    # Split command
    split_parser = subparsers.add_parser(
        "split",
        help="Create train/val/test splits for a dataset",
    )
    split_parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["amlsim", "saml-d", "amlworld"],
        help="Dataset to split",
    )
    split_parser.add_argument(
        "--data-root",
        type=Path,
        default=None,  # Will use _get_default_data_root() if not specified
        help="Root directory for datasets (default: <repo_root>/data/datasets)",
    )
    split_parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.6,
        help="Training set ratio (default: 0.6)",
    )
    split_parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation set ratio (default: 0.2)",
    )
    split_parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Test set ratio (default: 0.2)",
    )
    split_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    split_parser.add_argument(
        "--no-leakage-prevention",
        action="store_true",
        help="Disable account leakage prevention for stratified splits",
    )
    split_parser.add_argument(
        "--variant",
        type=str,
        default="HI-Small",
        help="AMLworld variant (HI-Small, HI-Medium, HI-Large, LI-Small, LI-Medium, LI-Large)",
    )

    # Build-graph command
    graph_parser = subparsers.add_parser(
        "build-graph",
        help="Build PyTorch Geometric graph from processed data",
    )
    graph_parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["amlsim", "saml-d", "amlworld", "all"],
        help="Dataset to build graph for (or 'all' for all datasets)",
    )
    graph_parser.add_argument(
        "--data-root",
        type=Path,
        default=None,  # Will use _get_default_data_root() if not specified
        help="Root directory for datasets (default: <repo_root>/data/datasets)",
    )
    graph_parser.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
        help="Chunk size for streaming large files",
    )
    graph_parser.add_argument(
        "--variant",
        type=str,
        default="HI-Small",
        help="AMLworld variant (HI-Small, HI-Medium, HI-Large, LI-Small, LI-Medium, LI-Large)",
    )

    # Train command
    train_parser = subparsers.add_parser(
        "train",
        help="Train a model",
    )
    train_parser.add_argument(
        "--config",
        type=Path,
        help="Path to config JSON file",
    )
    train_parser.add_argument(
        "--dataset",
        type=str,
        default="saml-d",
        help="Dataset to train on",
    )
    train_parser.add_argument(
        "--model",
        type=str,
        choices=["random_forest", "logistic_regression", "xgboost", "lightgbm", "gnn"],
        default="random_forest",
        help="Model type to train",
    )
    train_parser.add_argument(
        "--experiment",
        type=str,
        default="default",
        help="Experiment name",
    )
    train_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )

    # Summarize command
    summarize_parser = subparsers.add_parser(
        "summarize",
        help="Summarize experiment results",
    )
    summarize_parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=None,  # Will use _get_default_checkpoints_root() if not specified
        help="Directory containing experiment results (default: <repo_root>/data/models/checkpoints)",
    )
    summarize_parser.add_argument(
        "--output",
        type=Path,
        help="Output file for summary (default: stdout)",
    )

    # Baselines command
    baselines_parser = subparsers.add_parser(
        "baselines",
        help="Train sklearn baseline models on tabular features",
    )
    baselines_parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["amlsim", "saml-d", "amlworld", "all"],
        help="Dataset to train on (or 'all' for all datasets)",
    )
    baselines_parser.add_argument(
        "--data-root",
        type=Path,
        default=None,  # Will use _get_default_data_root() if not specified
        help="Root directory for datasets (default: <repo_root>/data/datasets)",
    )
    baselines_parser.add_argument(
        "--output-root",
        type=Path,
        default=None,  # Will use _get_default_experiments_root() if not specified
        help="Root directory for experiment outputs (default: <repo_root>/data/experiments)",
    )
    baselines_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    baselines_parser.add_argument(
        "--include-svc",
        action="store_true",
        help="Include SVC model (slow, trained on sampled subset)",
    )
    baselines_parser.add_argument(
        "--svc-max-samples",
        type=int,
        default=10000,
        help="Maximum samples for SVC training",
    )
    baselines_parser.add_argument(
        "--variant",
        type=str,
        default="HI-Small",
        help="AMLworld variant (HI-Small, HI-Medium, HI-Large, LI-Small, LI-Medium, LI-Large)",
    )

    # Train-GNN command
    gnn_parser = subparsers.add_parser(
        "train-gnn",
        help="Train GNN edge classification models",
    )
    gnn_parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["amlsim", "saml-d", "amlworld"],
        help="Dataset to train on",
    )
    gnn_parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="AMLworld variant (e.g., LI-Small)",
    )
    gnn_parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["graphsage", "gin", "pna"],
        help="Model types to train",
    )
    gnn_parser.add_argument(
        "--hidden-dim",
        type=int,
        default=128,
        help="Hidden dimension",
    )
    gnn_parser.add_argument(
        "--num-layers",
        type=int,
        default=2,
        help="Number of GNN layers",
    )
    gnn_parser.add_argument(
        "--dropout",
        type=float,
        default=0.3,
        help="Dropout rate",
    )
    gnn_parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate",
    )
    gnn_parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Max epochs",
    )
    gnn_parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Early stopping patience",
    )
    gnn_parser.add_argument(
        "--batch-size",
        type=int,
        default=4096,
        help="Batch size for mini-batch training",
    )
    gnn_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    gnn_parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to train on (cuda, mps, cpu)",
    )
    gnn_parser.add_argument(
        "--neighbor-sampling",
        action="store_true",
        help="Use mini-batch neighbor sampling (auto-enabled on MPS for large graphs)",
    )
    gnn_parser.add_argument(
        "--num-neighbors",
        type=str,
        default=None,
        help="Neighbors per GNN layer, comma-separated (e.g. '15,10'). Default: 15,10",
    )
    gnn_parser.add_argument(
        "--accum-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps (default: 1)",
    )
    gnn_parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from last checkpoint if available",
    )
    gnn_parser.add_argument(
        "--force-resume",
        action="store_true",
        help="Bypass config compatibility checks on resume (use with caution)",
    )
    gnn_parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Override deterministic run ID (advanced)",
    )

    # === Speed + Safety Features ===

    # Timing profiler
    gnn_parser.add_argument(
        "--profile-timing",
        action="store_true",
        help="Enable per-epoch timing profiler (CPU sampling, forward/backward, etc.)",
    )

    # Budgeted training
    gnn_parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=None,
        help="Cap training batches per epoch (e.g., 300 for ~5-8 min/epoch)",
    )
    gnn_parser.add_argument(
        "--val-steps",
        type=int,
        default=None,
        help="Cap validation batches per epoch",
    )
    gnn_parser.add_argument(
        "--max-train-minutes",
        type=float,
        default=None,
        help="Hard stop after N minutes, saving best checkpoint",
    )

    # Validation cost reduction
    gnn_parser.add_argument(
        "--val-subsample-edges",
        type=int,
        default=None,
        help="Subsample this many validation edges for fast validation (e.g., 200000)",
    )
    gnn_parser.add_argument(
        "--val-subsample-frac",
        type=float,
        default=None,
        help="Subsample this fraction of validation edges (e.g., 0.1)",
    )
    gnn_parser.add_argument(
        "--full-val-every",
        type=int,
        default=1,
        help="Run full validation every N epochs (default: 1 = every epoch)",
    )

    # Memory monitoring
    gnn_parser.add_argument(
        "--log-mem-every",
        type=int,
        default=None,
        help="Log memory usage every N batches",
    )

    # OOM prevention
    gnn_parser.add_argument(
        "--oom-guard",
        action="store_true",
        help="Enable OOM guard: checkpoint and stop if memory exceeds threshold",
    )
    gnn_parser.add_argument(
        "--oom-guard-mps-threshold-mb",
        type=float,
        default=12000.0,
        help="MPS memory threshold in MB for OOM guard (default: 12000)",
    )
    gnn_parser.add_argument(
        "--oom-guard-rss-threshold-mb",
        type=float,
        default=24000.0,
        help="Process RSS threshold in MB for OOM guard (default: 24000)",
    )
    gnn_parser.add_argument(
        "--empty-cache-every",
        type=int,
        default=None,
        help="Call torch.mps.empty_cache() every N batches",
    )

    # Auto retry on OOM
    gnn_parser.add_argument(
        "--auto-retry-oom",
        action="store_true",
        help="Automatically retry once with safer settings if OOM occurs",
    )

    # Intra-epoch checkpointing
    gnn_parser.add_argument(
        "--save-every",
        type=int,
        default=None,
        help="Save checkpoint every N batches (for crash recovery)",
    )

    # Preset configurations
    gnn_parser.add_argument(
        "--preset",
        type=str,
        default=None,
        choices=["fast_safe_mps_samld"],
        help="Use preset configuration (fast_safe_mps_samld for SAML-D on M1)",
    )

    # Serve command
    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the FastAPI scoring service",
    )
    serve_parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind to",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=4004,
        help="Port to bind to",
    )
    serve_parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development",
    )

    # Infer command - offline inference to JSONL
    infer_parser = subparsers.add_parser(
        "infer",
        help="Run offline inference and output RiskSignal JSONL",
    )
    infer_parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["amlsim", "saml-d", "amlworld"],
        help="Dataset to run inference on",
    )
    infer_parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="AMLworld variant (e.g., LI-Small, HI-Large)",
    )
    infer_parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model type to use (default: best available)",
    )
    infer_parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Specific run ID to load checkpoint from (e.g., '4058765e')",
    )
    infer_parser.add_argument(
        "--split",
        type=str,
        choices=["test", "val", "train"],
        default="test",
        help="Data split to score (default: test)",
    )
    infer_parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for JSONL file (default: auto-generated)",
    )
    infer_parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Maximum number of signals to output (default: 1000)",
    )
    infer_parser.add_argument(
        "--policy-type",
        type=str,
        choices=["top_k", "top_quantile", "threshold"],
        default=None,
        help="Alerting policy to apply (optional)",
    )
    infer_parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="For top_k policy: number of top signals to alert",
    )
    infer_parser.add_argument(
        "--q",
        type=float,
        default=None,
        help="For top_quantile policy: quantile threshold (e.g., 0.001 for top 0.1%%)",
    )
    infer_parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="For threshold policy: score threshold for alerting",
    )
    infer_parser.add_argument(
        "--batch-size",
        type=int,
        default=8192,
        help="Batch size for scoring (default: 8192)",
    )
    infer_parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda, mps, cpu)",
    )
    infer_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )

    # Validate-jsonl command
    validate_parser = subparsers.add_parser(
        "validate-jsonl",
        help="Validate a RiskSignal JSONL file",
    )
    validate_parser.add_argument(
        "file",
        type=Path,
        help="Path to JSONL file to validate",
    )
    validate_parser.add_argument(
        "--max-errors",
        type=int,
        default=10,
        help="Stop after this many errors (default: 10)",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 0

    # Handle 'where' command first (no path resolution needed)
    if args.command == "where":
        print_paths()
        return 0

    # Apply default paths for commands that use them
    if hasattr(args, "data_root") and args.data_root is None:
        args.data_root = _get_default_data_root()
    if hasattr(args, "output_root") and args.output_root is None:
        args.output_root = _get_default_experiments_root()
    if hasattr(args, "experiments_dir") and args.experiments_dir is None:
        args.experiments_dir = _get_default_checkpoints_root()

    if args.command == "prepare":
        from .scripts.prepare import run_prepare
        return run_prepare(args.dataset, args.data_root, args.variant)

    elif args.command == "split":
        from .train.splits import prepare_splits
        from .utils import setup_logging
        setup_logging()
        try:
            variant = getattr(args, "variant", None)
            split_info = prepare_splits(
                data_root=args.data_root,
                dataset=args.dataset,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                seed=args.seed,
                prevent_leakage=not args.no_leakage_prevention,
                variant=variant if args.dataset == "amlworld" else None,
            )
            print(f"\nSplit created successfully!")
            print(f"  Type: {split_info.split_type}")
            print(f"  Train: {split_info.train_size:,} ({split_info.train_positive_rate:.2%} positive)")
            print(f"  Val:   {split_info.val_size:,} ({split_info.val_positive_rate:.2%} positive)")
            print(f"  Test:  {split_info.test_size:,} ({split_info.test_positive_rate:.2%} positive)")
            if args.dataset == "amlworld" and variant:
                print(f"  Saved to: {args.data_root}/{args.dataset}/processed/{variant}/splits.json")
            else:
                print(f"  Saved to: {args.data_root}/{args.dataset}/processed/splits.json")
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1

    elif args.command == "build-graph":
        from .data.graph_builder import build_graph, graph_info
        from .utils import setup_logging
        setup_logging()

        try:
            if args.dataset == "all":
                datasets = ["amlsim", "saml-d", "amlworld"]
            else:
                datasets = [args.dataset]

            variant = getattr(args, "variant", None)
            for dataset in datasets:
                ds_variant = variant if dataset == "amlworld" else None
                label = f"{dataset}/{variant}" if ds_variant else dataset
                print(f"\nBuilding graph for {label}...")
                try:
                    graph = build_graph(
                        data_root=args.data_root,
                        dataset=dataset,
                        chunk_size=args.chunk_size,
                        variant=ds_variant,
                    )
                    print(graph_info(graph))
                    if ds_variant:
                        print(f"  Saved to: {args.data_root}/{dataset}/processed/{ds_variant}/graph.pt")
                    else:
                        print(f"  Saved to: {args.data_root}/{dataset}/processed/graph.pt")
                except FileNotFoundError as e:
                    print(f"  Skipped: {e}")
                except Exception as e:
                    print(f"  Error: {e}")

            return 0
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            return 1

    elif args.command == "train":
        from .scripts.train import run_train
        return run_train(
            config_path=args.config,
            dataset=args.dataset,
            model_type=args.model,
            experiment_name=args.experiment,
            seed=args.seed,
        )

    elif args.command == "summarize":
        from .scripts.summarize import run_summarize
        return run_summarize(args.experiments_dir, args.output)

    elif args.command == "baselines":
        from .train.baselines import run_tabular_baselines, run_all_datasets, create_summary_csv
        from .utils import setup_logging
        setup_logging()

        try:
            variant = getattr(args, "variant", None)
            if args.dataset == "all":
                datasets = ["amlsim", "saml-d", "amlworld"]
                summary_df = run_all_datasets(
                    datasets=datasets,
                    data_root=args.data_root,
                    output_root=args.output_root,
                    seed=args.seed,
                    include_svc=args.include_svc,
                )
                print(f"\nBaseline training completed for {len(datasets)} datasets!")
                print(f"Summary saved to: {args.output_root}/summary.csv")
            else:
                ds_variant = variant if args.dataset == "amlworld" else None
                metrics = run_tabular_baselines(
                    dataset=args.dataset,
                    data_root=args.data_root,
                    output_root=args.output_root,
                    seed=args.seed,
                    include_svc=args.include_svc,
                    svc_max_samples=args.svc_max_samples,
                    variant=ds_variant,
                )
                # Create summary for single dataset
                create_summary_csv(metrics, args.output_root / "summary.csv")
                dataset_label = f"{args.dataset}/{ds_variant}" if ds_variant else args.dataset
                print(f"\nBaseline training completed for {dataset_label}!")
                if ds_variant:
                    print(f"Results saved to: {args.output_root}/{args.dataset}/{ds_variant}/tabular/")
                else:
                    print(f"Results saved to: {args.output_root}/{args.dataset}/tabular/")
            return 0
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            return 1

    elif args.command == "train-gnn":
        from .scripts.train_gnn import run_gnn_training, _parse_num_neighbors
        from .train.memory_utils import get_preset
        from .utils import setup_logging
        setup_logging()

        # Apply preset if specified
        preset = None
        if args.preset:
            preset = get_preset(args.preset)
            if preset:
                print(f"Using preset: {args.preset} ({preset.description})")

        num_neighbors = None
        if args.num_neighbors:
            num_neighbors = _parse_num_neighbors(args.num_neighbors)

        try:
            metrics = run_gnn_training(
                dataset=args.dataset,
                model_types=args.models,
                variant=args.variant,
                hidden_dim=args.hidden_dim,
                num_layers=args.num_layers,
                dropout=args.dropout,
                learning_rate=args.lr,
                epochs=args.epochs,
                patience=args.patience,
                edge_batch_size=args.batch_size,
                seed=args.seed,
                device=args.device,
                neighbor_sampling=args.neighbor_sampling or None,
                num_neighbors=num_neighbors,
                accum_steps=args.accum_steps,
                resume=args.resume,
                force_resume=args.force_resume,
                run_id=args.run_id,
                # New features
                profile_timing=args.profile_timing,
                steps_per_epoch=args.steps_per_epoch,
                val_steps=args.val_steps,
                max_train_minutes=args.max_train_minutes,
                val_subsample_edges=args.val_subsample_edges,
                val_subsample_frac=args.val_subsample_frac,
                full_val_every=args.full_val_every,
                log_mem_every=args.log_mem_every,
                oom_guard=args.oom_guard,
                oom_guard_mps_threshold_mb=args.oom_guard_mps_threshold_mb,
                oom_guard_rss_threshold_mb=args.oom_guard_rss_threshold_mb,
                empty_cache_every=args.empty_cache_every,
                auto_retry_oom=args.auto_retry_oom,
                save_every=args.save_every,
                preset=preset,
            )
            dataset_label = f"{args.dataset}/{args.variant}" if args.variant else args.dataset
            print(f"\nGNN training completed for {dataset_label}!")
            print(f"Models trained: {[m.model_name for m in metrics]}")
            return 0
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            return 1

    elif args.command == "serve":
        import uvicorn
        uvicorn.run(
            "aml_ml.api:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0

    elif args.command == "infer":
        from .scripts.infer import run_infer
        return run_infer(
            dataset=args.dataset,
            variant=args.variant,
            model_type=args.model,
            run_id=args.run_id,
            split=args.split,
            output=args.out,
            limit=args.limit,
            policy_type=args.policy_type,
            k=args.k,
            q=args.q,
            threshold=args.threshold,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
        )

    elif args.command == "validate-jsonl":
        from .scripts.infer import validate_jsonl
        return validate_jsonl(args.file, args.max_errors)

    return 0


if __name__ == "__main__":
    sys.exit(main())
