"""Experiment summarization script."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from ..utils import get_logger, setup_logging

logger = get_logger(__name__)


def run_summarize(experiments_dir: Path, output_path: Optional[Path] = None) -> int:
    """Summarize experiment results.

    Args:
        experiments_dir: Directory containing experiment folders.
        output_path: Path to save summary (None for stdout).

    Returns:
        Exit code (0 for success).
    """
    setup_logging()

    if not experiments_dir.exists():
        logger.error(f"Experiments directory not found: {experiments_dir}")
        return 1

    # Find all results files
    results_files = list(experiments_dir.glob("*/results.json"))
    metrics_files = list(experiments_dir.glob("*/metrics.json"))

    all_files = results_files + metrics_files
    if not all_files:
        logger.warning(f"No results files found in {experiments_dir}")
        return 0

    logger.info(f"Found {len(all_files)} experiment(s)")

    # Load all results
    experiments: List[Dict] = []
    for results_path in all_files:
        exp_name = results_path.parent.name
        try:
            with open(results_path) as f:
                data = json.load(f)

            # Extract key metrics
            if "metrics" in data:
                # tabular model results
                test_metrics = data.get("metrics", {}).get("test", {})
                experiments.append({
                    "experiment": data.get("experiment_name", exp_name),
                    "model": data.get("config", {}).get("model", {}).get("model_type", "unknown"),
                    "dataset": data.get("config", {}).get("data", {}).get("dataset", "unknown"),
                    "test_accuracy": test_metrics.get("accuracy"),
                    "test_precision": test_metrics.get("precision"),
                    "test_recall": test_metrics.get("recall"),
                    "test_f1": test_metrics.get("f1"),
                    "test_roc_auc": test_metrics.get("roc_auc"),
                    "test_pr_auc": test_metrics.get("pr_auc"),
                })
            else:
                # GNN metrics file
                test_metrics = data.get("test", {})
                experiments.append({
                    "experiment": exp_name,
                    "model": "gnn",
                    "dataset": "unknown",
                    "test_accuracy": test_metrics.get("accuracy"),
                    "test_precision": test_metrics.get("precision"),
                    "test_recall": test_metrics.get("recall"),
                    "test_f1": test_metrics.get("f1"),
                    "test_roc_auc": test_metrics.get("roc_auc"),
                    "test_pr_auc": test_metrics.get("pr_auc"),
                })
        except Exception as e:
            logger.warning(f"Error loading {results_path}: {e}")

    if not experiments:
        logger.warning("No valid experiments found")
        return 0

    # Create summary DataFrame
    df = pd.DataFrame(experiments)

    # Sort by test F1 score
    if "test_f1" in df.columns:
        df = df.sort_values("test_f1", ascending=False)

    # Format output
    summary = format_summary(df)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix == ".csv":
            df.to_csv(output_path, index=False)
        else:
            with open(output_path, "w") as f:
                f.write(summary)
        logger.info(f"Summary saved to {output_path}")
    else:
        print(summary)

    return 0


def format_summary(df: pd.DataFrame) -> str:
    """Format summary as a readable string."""
    lines = [
        "=" * 80,
        "EXPERIMENT SUMMARY",
        "=" * 80,
        "",
    ]

    # Overview
    lines.append(f"Total experiments: {len(df)}")
    lines.append(f"Models: {df['model'].unique().tolist()}")
    lines.append(f"Datasets: {df['dataset'].unique().tolist()}")
    lines.append("")

    # Best results
    if "test_f1" in df.columns and df["test_f1"].notna().any():
        best_idx = df["test_f1"].idxmax()
        best = df.loc[best_idx]
        lines.append("Best model (by F1):")
        lines.append(f"  Experiment: {best['experiment']}")
        lines.append(f"  Model: {best['model']}")
        lines.append(f"  F1: {best['test_f1']:.4f}")
        lines.append(f"  ROC-AUC: {best.get('test_roc_auc', 'N/A')}")
        lines.append("")

    # Results table
    lines.append("-" * 80)
    lines.append("All Results:")
    lines.append("-" * 80)

    # Format as table
    cols = ["experiment", "model", "test_f1", "test_roc_auc", "test_precision", "test_recall"]
    cols = [c for c in cols if c in df.columns]

    df_display = df[cols].copy()
    for col in df_display.columns:
        if df_display[col].dtype == float:
            df_display[col] = df_display[col].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")

    lines.append(df_display.to_string(index=False))
    lines.append("")
    lines.append("=" * 80)

    return "\n".join(lines)
