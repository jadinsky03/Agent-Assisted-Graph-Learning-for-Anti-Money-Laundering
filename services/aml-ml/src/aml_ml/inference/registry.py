"""Model registry for loading and caching trained models.

Resolves model artifacts from:
- GNN checkpoints: data/models/checkpoints/<dataset>/<model_type>_best.pt (legacy)
                   data/models/checkpoints/<dataset>/<model_type>/<run_id>/best.pt (new)
- Tabular models: data/experiments/<dataset>/tabular/<model_type>/model.pkl
- Feature extractors: data/experiments/<dataset>/tabular/feature_extractor.pkl

Checkpoint resolution order:
1. If run_id specified: use checkpoints/<dataset>/<model>/<run_id>/{best.pt, model_last.pt}
2. Else if <model>_best.pt exists at root: use legacy flat path
3. Else enumerate run directories: pick newest, prefer best.pt over model_last.pt
"""

from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import torch
from torch_geometric.data import Data

from ..utils import get_logger, get_checkpoints_root, get_datasets_root, get_experiments_root

logger = get_logger(__name__)

# Supported models
GNN_MODEL_TYPES = ["graphsage", "gin", "pna"]
TABULAR_MODEL_TYPES = ["logistic_regression", "random_forest", "decision_tree", "mlp", "hist_gradient_boosting"]

# Checkpoint file names in order of preference
CHECKPOINT_FILENAMES = ["best.pt", "model_best.pt", "checkpoint_best.pt", "model_last.pt", "last.pt"]


@dataclass
class CheckpointResolution:
    """Result of checkpoint resolution."""
    path: Path
    run_id: Optional[str]
    resolution_method: str  # "legacy_alias", "run_id_explicit", "run_id_latest", "run_id_fallback"
    checkpoint_type: str  # "best", "last"


@dataclass
class ModelInfo:
    """Information about a loaded model."""

    model_type: str
    dataset: str
    variant: Optional[str]
    checkpoint_path: Path
    metrics: Dict[str, Any]
    node_in_dim: int
    edge_in_dim: int
    hidden_dim: int
    num_layers: int
    run_id: Optional[str] = None


@dataclass
class GraphData:
    """Loaded graph data with splits."""

    data: Data
    splits: Dict[str, Any]
    dataset: str
    variant: Optional[str]
    node_id_map: Dict[str, int]
    node_ids: List[str]


def resolve_checkpoint(
    checkpoints_root: Path,
    dataset: str,
    model_type: str,
    variant: Optional[str] = None,
    run_id: Optional[str] = None,
) -> CheckpointResolution:
    """Resolve the best checkpoint file to use.

    Resolution order:
    1. If run_id specified: use that run's directory
    2. If <model>_best.pt exists (legacy flat path): use it
    3. Enumerate run directories, pick newest, prefer best.pt

    Args:
        checkpoints_root: Root of checkpoints directory
        dataset: Dataset name
        model_type: Model type (graphsage, gin, etc.)
        variant: AMLWorld variant (optional)
        run_id: Specific run ID to use (optional)

    Returns:
        CheckpointResolution with path and metadata

    Raises:
        FileNotFoundError: If no checkpoint found
    """
    # Build base path
    if dataset == "amlworld" and variant:
        base_dir = checkpoints_root / dataset / variant
    else:
        base_dir = checkpoints_root / dataset

    # Path for legacy flat alias
    legacy_path = base_dir / f"{model_type}_best.pt"

    # Path for run directories
    runs_dir = base_dir / model_type

    # 1. If run_id specified, use that run's directory
    if run_id:
        run_dir = runs_dir / run_id
        if not run_dir.exists():
            raise FileNotFoundError(
                f"Run directory not found: {run_dir}\n"
                f"Available runs: {_list_run_dirs(runs_dir)}"
            )

        checkpoint_path = _find_checkpoint_in_dir(run_dir)
        if checkpoint_path is None:
            raise FileNotFoundError(
                f"No checkpoint found in run directory: {run_dir}\n"
                f"Files present: {list(run_dir.iterdir())}"
            )

        checkpoint_type = "best" if "best" in checkpoint_path.name else "last"
        return CheckpointResolution(
            path=checkpoint_path,
            run_id=run_id,
            resolution_method="run_id_explicit",
            checkpoint_type=checkpoint_type,
        )

    # 2. Check for legacy flat alias
    if legacy_path.exists():
        return CheckpointResolution(
            path=legacy_path,
            run_id=None,
            resolution_method="legacy_alias",
            checkpoint_type="best",
        )

    # 3. Enumerate run directories
    if runs_dir.exists() and runs_dir.is_dir():
        run_dirs = _get_run_dirs_by_mtime(runs_dir)

        if run_dirs:
            # Try each run directory from newest to oldest
            for run_dir, mtime in run_dirs:
                checkpoint_path = _find_checkpoint_in_dir(run_dir)
                if checkpoint_path:
                    detected_run_id = run_dir.name
                    checkpoint_type = "best" if "best" in checkpoint_path.name else "last"
                    method = "run_id_latest" if checkpoint_type == "best" else "run_id_fallback"

                    if checkpoint_type == "last":
                        logger.warning(
                            f"Using model_last.pt instead of best.pt for {model_type}. "
                            f"Training may have been interrupted. Re-run training to completion."
                        )

                    return CheckpointResolution(
                        path=checkpoint_path,
                        run_id=detected_run_id,
                        resolution_method=method,
                        checkpoint_type=checkpoint_type,
                    )

    # No checkpoint found - build helpful error message
    checked_paths = [str(legacy_path)]
    if runs_dir.exists():
        run_list = _list_run_dirs(runs_dir)
        if run_list:
            checked_paths.append(f"Run directories in {runs_dir}: {run_list}")

    raise FileNotFoundError(
        f"GNN checkpoint not found for {dataset}/{model_type}.\n"
        f"Checked:\n  - {legacy_path}\n  - {runs_dir}/*/{{best.pt, model_last.pt}}\n"
        f"Available run directories: {_list_run_dirs(runs_dir) if runs_dir.exists() else 'none'}\n\n"
        f"To fix, either:\n"
        f"  1. Run training: python main.py train-gnn --dataset {dataset} --models {model_type}\n"
        f"  2. Specify a run ID: --run-id <run_id>"
    )


def _find_checkpoint_in_dir(run_dir: Path) -> Optional[Path]:
    """Find the best checkpoint file in a run directory.

    Prefers best.pt over model_last.pt.
    """
    for filename in CHECKPOINT_FILENAMES:
        path = run_dir / filename
        if path.exists():
            return path
    return None


def _get_run_dirs_by_mtime(runs_dir: Path) -> List[Tuple[Path, float]]:
    """Get run directories sorted by modification time (newest first).

    Returns list of (path, mtime) tuples.
    """
    run_dirs = []
    for item in runs_dir.iterdir():
        if item.is_dir() and not item.name.startswith("_"):
            # Use mtime of newest file in directory
            try:
                files = list(item.glob("*.pt"))
                if files:
                    newest_mtime = max(f.stat().st_mtime for f in files)
                else:
                    newest_mtime = item.stat().st_mtime
                run_dirs.append((item, newest_mtime))
            except OSError:
                continue

    # Sort by mtime descending (newest first)
    run_dirs.sort(key=lambda x: x[1], reverse=True)
    return run_dirs


def _list_run_dirs(runs_dir: Path) -> List[str]:
    """List run directory names if they exist."""
    if not runs_dir.exists():
        return []
    return [d.name for d in runs_dir.iterdir() if d.is_dir() and not d.name.startswith("_")]


class ModelRegistry:
    """Registry for loading and caching trained models."""

    def __init__(
        self,
        checkpoints_root: Optional[Path] = None,
        datasets_root: Optional[Path] = None,
        experiments_root: Optional[Path] = None,
        device: Optional[str] = None,
    ):
        self.checkpoints_root = checkpoints_root or get_checkpoints_root()
        self.datasets_root = datasets_root or get_datasets_root()
        self.experiments_root = experiments_root or get_experiments_root()

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        # Caches
        self._gnn_models: Dict[str, Tuple[torch.nn.Module, ModelInfo]] = {}
        self._tabular_models: Dict[str, Tuple[Any, Dict[str, Any]]] = {}
        self._graphs: Dict[str, GraphData] = {}

        logger.info(f"ModelRegistry initialized with device={device}")

    def _get_checkpoint_path(
        self,
        dataset: str,
        model_type: str,
        variant: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> CheckpointResolution:
        """Get path to model checkpoint with robust fallback.

        Args:
            dataset: Dataset name
            model_type: Model type
            variant: AMLWorld variant
            run_id: Specific run ID to use

        Returns:
            CheckpointResolution with path and metadata
        """
        return resolve_checkpoint(
            self.checkpoints_root,
            dataset,
            model_type,
            variant,
            run_id,
        )

    def _get_graph_path(
        self,
        dataset: str,
        variant: Optional[str] = None,
    ) -> Path:
        """Get path to processed graph."""
        if dataset == "amlworld" and variant:
            return self.datasets_root / dataset / "processed" / variant / "graph.pt"
        return self.datasets_root / dataset / "processed" / "graph.pt"

    def _get_splits_path(
        self,
        dataset: str,
        variant: Optional[str] = None,
    ) -> Path:
        """Get path to splits.json."""
        if dataset == "amlworld" and variant:
            return self.datasets_root / dataset / "processed" / variant / "splits.json"
        return self.datasets_root / dataset / "processed" / "splits.json"

    def _get_tabular_model_path(
        self,
        dataset: str,
        model_type: str,
        variant: Optional[str] = None,
    ) -> Path:
        """Get path to tabular model pickle."""
        if dataset == "amlworld" and variant:
            return self.experiments_root / dataset / variant / "tabular" / model_type / "model.pkl"
        return self.experiments_root / dataset / "tabular" / model_type / "model.pkl"

    def list_available_models(
        self,
        dataset: str,
        variant: Optional[str] = None,
    ) -> Dict[str, List[str]]:
        """List available models for a dataset."""
        available = {"gnn": [], "tabular": []}

        # Check GNN models (using new resolution logic)
        for model_type in GNN_MODEL_TYPES:
            try:
                self._get_checkpoint_path(dataset, model_type, variant)
                available["gnn"].append(model_type)
            except FileNotFoundError:
                pass

        # Check tabular models
        for model_type in TABULAR_MODEL_TYPES:
            path = self._get_tabular_model_path(dataset, model_type, variant)
            if path.exists():
                available["tabular"].append(model_type)

        return available

    def get_default_model(
        self,
        dataset: str,
        variant: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Get default model type and category for a dataset.

        Returns:
            Tuple of (model_type, category) where category is "gnn" or "tabular"
        """
        available = self.list_available_models(dataset, variant)

        # Prefer GNN models: gin > graphsage > pna
        preferred_gnn = ["gin", "graphsage", "pna"]
        for model_type in preferred_gnn:
            if model_type in available["gnn"]:
                return model_type, "gnn"

        # Fall back to tabular: random_forest > hist_gradient_boosting > others
        preferred_tabular = ["random_forest", "hist_gradient_boosting", "logistic_regression"]
        for model_type in preferred_tabular:
            if model_type in available["tabular"]:
                return model_type, "tabular"

        # Return first available
        if available["gnn"]:
            return available["gnn"][0], "gnn"
        if available["tabular"]:
            return available["tabular"][0], "tabular"

        raise ValueError(f"No models found for {dataset}/{variant or ''}")

    def load_gnn_model(
        self,
        dataset: str,
        model_type: str,
        variant: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> Tuple[torch.nn.Module, ModelInfo]:
        """Load a GNN model from checkpoint.

        Models are cached after first load.

        Args:
            dataset: Dataset name
            model_type: Model type (graphsage, gin, pna)
            variant: AMLWorld variant
            run_id: Specific run ID to use (optional)

        Returns:
            Tuple of (model, ModelInfo)
        """
        cache_key = f"{dataset}/{variant or 'default'}/{model_type}/{run_id or 'auto'}"

        if cache_key in self._gnn_models:
            logger.debug(f"Using cached GNN model: {cache_key}")
            return self._gnn_models[cache_key]

        # Resolve checkpoint path with fallback
        resolution = self._get_checkpoint_path(dataset, model_type, variant, run_id)

        # Compute repo-relative path for user-friendly logging
        try:
            from ..utils import get_repo_root
            repo_root = get_repo_root()
            rel_path = resolution.path.relative_to(repo_root)
        except (ValueError, Exception):
            rel_path = resolution.path

        logger.info(f"Loading GNN model from checkpoint:")
        logger.info(f"  Absolute: {resolution.path}")
        logger.info(f"  Relative: {rel_path}")
        logger.info(f"  Resolution: {resolution.resolution_method}")
        if resolution.run_id:
            logger.info(f"  Run ID: {resolution.run_id}")
        if resolution.checkpoint_type == "last":
            logger.warning(f"  Using checkpoint type: {resolution.checkpoint_type} (not best)")

        checkpoint = torch.load(resolution.path, map_location=self.device, weights_only=False)

        # Extract model config
        model_cfg = {
            "model_type": checkpoint.get("model_type", model_type),
            "hidden_dim": checkpoint.get("hidden_dim", 128),
            "num_layers": checkpoint.get("num_layers", 2),
            "node_in_dim": checkpoint.get("node_in_dim"),
            "edge_in_dim": checkpoint.get("edge_in_dim"),
        }

        # For checkpoints that have run_config instead of flat keys
        run_config = checkpoint.get("run_config", {})
        if model_cfg["node_in_dim"] is None:
            model_cfg["node_in_dim"] = run_config.get("node_in_dim")
        if model_cfg["edge_in_dim"] is None:
            model_cfg["edge_in_dim"] = run_config.get("edge_in_dim")
        if model_cfg["hidden_dim"] == 128:
            model_cfg["hidden_dim"] = run_config.get("hidden_dim", 128)
        if model_cfg["num_layers"] == 2:
            model_cfg["num_layers"] = run_config.get("num_layers", 2)

        # Validate required fields
        if model_cfg["node_in_dim"] is None or model_cfg["edge_in_dim"] is None:
            raise ValueError(
                f"Checkpoint missing required fields (node_in_dim, edge_in_dim).\n"
                f"Checkpoint keys: {list(checkpoint.keys())}\n"
                f"run_config: {run_config}"
            )

        # Create model
        from ..models.gnn.edge_models import create_edge_classifier

        model = create_edge_classifier(
            model_type=model_cfg["model_type"],
            node_in_dim=model_cfg["node_in_dim"],
            edge_in_dim=model_cfg["edge_in_dim"],
            hidden_dim=model_cfg["hidden_dim"],
            num_layers=model_cfg["num_layers"],
            dropout=0.0,  # No dropout at inference
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()

        info = ModelInfo(
            model_type=model_cfg["model_type"],
            dataset=dataset,
            variant=variant,
            checkpoint_path=resolution.path,
            metrics=checkpoint.get("metrics", {}),
            node_in_dim=model_cfg["node_in_dim"],
            edge_in_dim=model_cfg["edge_in_dim"],
            hidden_dim=model_cfg["hidden_dim"],
            num_layers=model_cfg["num_layers"],
            run_id=resolution.run_id,
        )

        self._gnn_models[cache_key] = (model, info)
        pr_auc = info.metrics.get("pr_auc", "N/A")
        if pr_auc == "N/A":
            pr_auc = checkpoint.get("best_val_pr_auc", "N/A")
        logger.info(f"Loaded GNN model: {model_type} (PR-AUC={pr_auc})")

        return model, info

    def load_graph(
        self,
        dataset: str,
        variant: Optional[str] = None,
    ) -> GraphData:
        """Load processed graph and splits.

        Graphs are cached after first load.
        """
        cache_key = f"{dataset}/{variant or 'default'}"

        if cache_key in self._graphs:
            logger.debug(f"Using cached graph: {cache_key}")
            return self._graphs[cache_key]

        graph_path = self._get_graph_path(dataset, variant)
        splits_path = self._get_splits_path(dataset, variant)

        if not graph_path.exists():
            raise FileNotFoundError(f"Graph not found: {graph_path}")
        if not splits_path.exists():
            raise FileNotFoundError(f"Splits not found: {splits_path}")

        logger.info(f"Loading graph from {graph_path}")
        data = torch.load(graph_path, weights_only=False)

        # Convert to float32 for MPS compatibility
        if data.x.dtype == torch.float64:
            data.x = data.x.float()
        if data.edge_attr.dtype == torch.float64:
            data.edge_attr = data.edge_attr.float()
        if hasattr(data, 'edge_ts') and data.edge_ts is not None and data.edge_ts.dtype == torch.float64:
            data.edge_ts = data.edge_ts.float()

        with open(splits_path) as f:
            splits = json.load(f)

        # Extract node mappings from Data object or sidecar file
        node_id_map = getattr(data, 'node_id_map', None)
        node_ids = getattr(data, 'node_ids', None)

        # Try sidecar file if not found in Data object (new graph format)
        if node_id_map is None or node_ids is None:
            from ..data.graph_utils import load_graph_metadata
            metadata = load_graph_metadata(graph_path.parent)
            if metadata is not None:
                if node_id_map is None:
                    node_id_map = metadata.get("node_id_map", {})
                if node_ids is None:
                    node_ids = metadata.get("node_ids", [])
                logger.debug(f"Loaded node metadata from sidecar file")

        # Fallback: reconstruct from node_ids if available
        if not node_id_map and node_ids:
            node_ids = list(node_ids)
            node_id_map = {nid: idx for idx, nid in enumerate(node_ids)}

        # Final defaults
        node_id_map = node_id_map or {}
        node_ids = node_ids or []

        graph_data = GraphData(
            data=data,
            splits=splits,
            dataset=dataset,
            variant=variant,
            node_id_map=node_id_map,
            node_ids=node_ids,
        )

        self._graphs[cache_key] = graph_data
        logger.info(f"Loaded graph: {data.num_nodes} nodes, {data.edge_index.size(1)} edges")

        return graph_data

    def get_model_version(
        self,
        dataset: str,
        model_type: str,
        variant: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> str:
        """Generate a model version string."""
        timestamp = ""
        try:
            resolution = self._get_checkpoint_path(dataset, model_type, variant, run_id)
            if resolution.path.exists():
                mtime = os.path.getmtime(resolution.path)
                from datetime import datetime
                timestamp = datetime.fromtimestamp(mtime).strftime("%Y%m%d")
        except FileNotFoundError:
            pass

        parts = [dataset]
        if variant:
            parts.append(variant.lower().replace("-", ""))
        parts.append(model_type)
        if timestamp:
            parts.append(f"v{timestamp}")

        return "-".join(parts)

    def clear_cache(self):
        """Clear all cached models and graphs."""
        self._gnn_models.clear()
        self._tabular_models.clear()
        self._graphs.clear()
        logger.info("Model registry cache cleared")


# Global singleton instance
_registry: Optional[ModelRegistry] = None


def get_registry() -> ModelRegistry:
    """Get the global model registry instance."""
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry
