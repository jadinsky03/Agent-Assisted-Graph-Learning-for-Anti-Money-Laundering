"""Mini-batch edge classification trainer using LinkNeighborLoader.

Memory-safe alternative to full-batch training for large graphs (>5M edges).
Uses PyG's LinkNeighborLoader to sample k-hop neighborhoods per batch,
so GPU memory is bounded regardless of full graph size.

Why full-batch OOMs on large graphs:
  model.encode(x, edge_index) runs message passing across ALL edges.
  For SAML-D (9.5M edges, hidden_dim=128): 9.5M * 128 * 4 bytes ≈ 4.8 GB
  of intermediate messages — exceeds MPS (and many CUDA) limits.

With neighbor sampling:
  Each batch samples a small subgraph (~num_neighbors^num_layers nodes).
  Typical batch memory: 10-100 MB regardless of full graph size.

Features:
  - Timing profiler (--profile-timing)
  - Budgeted training (--steps-per-epoch, --val-steps, --max-train-minutes)
  - Validation subsampling (--val-subsample-edges, --full-val-every)
  - OOM prevention (--oom-guard, --log-mem-every, --empty-cache-every)
  - Intra-epoch checkpointing (--save-every)
  - Memory leak prevention (detach scalars, no tensor accumulation)
"""

from __future__ import annotations

import hashlib
import json as _json
import os
import random
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import LinkNeighborLoader
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
from tqdm import tqdm

from ..utils import get_logger
from .memory_utils import (
    TimingProfiler,
    OOMGuard,
    OOMGuardConfig,
    MemorySnapshot,
    cleanup_memory,
    detach_and_cpu,
    is_oom_error,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Run config + compatibility helpers
# ---------------------------------------------------------------------------

# Fields that affect model parameter shapes — if any of these change, a
# checkpoint from a previous run CANNOT be loaded (state_dict size mismatch).
SHAPE_RELEVANT_FIELDS = (
    "model_type",
    "hidden_dim",
    "num_layers",
    "node_in_dim",
    "edge_in_dim",
)

# Fields included in the deterministic run_id hash.  These cover everything
# that makes a "training run" unique (shape params + training hyperparams).
RUN_ID_FIELDS = (
    "hidden_dim",
    "num_layers",
    "dropout",
    "neighbor_sampling",
    "num_neighbors",
    "learning_rate",
    "seed",
    "edge_batch_size",
    "accum_steps",
)


def build_run_config(
    *,
    model_type: str,
    node_in_dim: int,
    edge_in_dim: int,
    hidden_dim: int,
    num_layers: int,
    dropout: float,
    neighbor_sampling: bool,
    num_neighbors: Optional[List[int]],
    learning_rate: float,
    seed: int,
    edge_batch_size: int,
    accum_steps: int,
) -> Dict[str, Any]:
    """Build a run_config dict that fully describes the training run."""
    return {
        "model_type": model_type,
        "node_in_dim": node_in_dim,
        "edge_in_dim": edge_in_dim,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "neighbor_sampling": neighbor_sampling,
        "num_neighbors": num_neighbors,
        "learning_rate": learning_rate,
        "seed": seed,
        "edge_batch_size": edge_batch_size,
        "accum_steps": accum_steps,
    }


def compute_run_id(config: Dict[str, Any]) -> str:
    """Compute a deterministic 8-char hex run ID from training hyperparams.

    Only RUN_ID_FIELDS are hashed, so two runs that differ only in
    non-shape, non-training settings (e.g. dataset path) get the same ID.
    """
    id_dict = {k: config[k] for k in RUN_ID_FIELDS if k in config}
    encoded = _json.dumps(id_dict, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()[:8]


def check_checkpoint_compatible(
    checkpoint: Dict[str, Any],
    current_config: Dict[str, Any],
) -> Tuple[bool, str]:
    """Check if a checkpoint's run_config is compatible with the current run.

    Returns:
        (is_compatible, reason_string)
    """
    ckpt_config = checkpoint.get("run_config") or checkpoint.get("config")
    if ckpt_config is None:
        return False, "checkpoint has no run_config (legacy checkpoint)"

    mismatches = []
    for field in SHAPE_RELEVANT_FIELDS:
        ckpt_val = ckpt_config.get(field)
        cur_val = current_config.get(field)
        if ckpt_val is not None and cur_val is not None and ckpt_val != cur_val:
            mismatches.append(f"{field}: checkpoint={ckpt_val}, current={cur_val}")

    if mismatches:
        return False, "; ".join(mismatches)
    return True, "compatible"


def move_checkpoint_aside(path: Path) -> Path:
    """Move a checkpoint file into an _old_checkpoints/ sibling directory.

    Returns the new path.
    """
    old_dir = path.parent / "_old_checkpoints"
    old_dir.mkdir(parents=True, exist_ok=True)
    dest = old_dir / path.name
    # Avoid overwriting an existing file in _old_checkpoints
    if dest.exists():
        stem = path.stem
        suffix = path.suffix
        i = 1
        while dest.exists():
            dest = old_dir / f"{stem}_{i}{suffix}"
            i += 1
    shutil.move(str(path), str(dest))
    return dest


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def atomic_save(obj: Any, path: Path) -> None:
    """Save torch checkpoint atomically (write tmp, then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        os.close(fd)
        torch.save(obj, tmp_path)
        os.replace(tmp_path, str(path))
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def capture_rng_states() -> Dict[str, Any]:
    """Capture Python/NumPy/PyTorch RNG states for reproducibility."""
    states: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda"] = torch.cuda.get_rng_state_all()
    return states


def restore_rng_states(states: Dict[str, Any]) -> None:
    """Restore RNG states from a checkpoint."""
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch_cpu" in states:
        torch.random.set_rng_state(states["torch_cpu"])
    if "torch_cuda" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["torch_cuda"])


# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    """Configuration for all training features."""
    # Timing
    profile_timing: bool = False

    # Budgeting
    steps_per_epoch: Optional[int] = None
    val_steps: Optional[int] = None
    max_train_minutes: Optional[float] = None

    # Validation subsampling
    val_subsample_edges: Optional[int] = None
    val_subsample_frac: Optional[float] = None
    full_val_every: int = 1  # Full validation every N epochs

    # Memory / OOM
    log_mem_every: Optional[int] = None
    oom_guard: bool = False
    oom_guard_mps_threshold_mb: float = 12000.0
    oom_guard_rss_threshold_mb: float = 24000.0
    empty_cache_every: Optional[int] = None

    # Checkpointing
    save_every: Optional[int] = None  # Save checkpoint every N batches


# ---------------------------------------------------------------------------
# MiniBatchEdgeTrainer
# ---------------------------------------------------------------------------

class MiniBatchEdgeTrainer:
    """Mini-batch edge trainer using LinkNeighborLoader.

    Each training step:
      1. LinkNeighborLoader samples a subgraph around a batch of target edges
      2. GNN encode() runs on the SUBGRAPH (bounded memory)
      3. Edge MLP classifies the target edges
      4. Gradient accumulation aggregates over multiple sub-batches

    Args:
        model: GNN edge classifier with encode() and edge_mlp() methods
        device: Target device (cuda, mps, cpu)
        learning_rate: Adam learning rate
        weight_decay: L2 regularization
        pos_weight: Class imbalance weight for BCEWithLogitsLoss
        num_neighbors: Neighbors per GNN layer, e.g. [15, 10]
    """

    def __init__(
        self,
        model: nn.Module,
        device: Optional[str] = None,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        pos_weight: Optional[float] = None,
        num_neighbors: Optional[List[int]] = None,
    ):
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = device
        self.model = model.to(device)
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay,
        )
        self.pos_weight = pos_weight
        self.num_neighbors = num_neighbors or [15, 10]

        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_pr_auc": [],
            "val_f1": [],
        }

    # -- data loader --------------------------------------------------------

    def _make_loader(
        self,
        data: Data,
        edge_mask: torch.Tensor,
        batch_size: int,
        shuffle: bool = True,
        subsample_edges: Optional[int] = None,
    ) -> Tuple[LinkNeighborLoader, torch.Tensor]:
        """Create a LinkNeighborLoader for edges selected by mask.

        Args:
            data: Full graph data
            edge_mask: Boolean mask selecting edges
            batch_size: Edges per batch
            shuffle: Whether to shuffle
            subsample_edges: If set, randomly sample this many edges

        Returns:
            loader: PyG LinkNeighborLoader
            edge_indices: Global edge indices for the selected edges
                          (used to look up edge_attr per batch via input_id).
        """
        edge_indices = torch.where(edge_mask)[0]

        # Subsample edges if requested (for fast validation)
        if subsample_edges is not None and subsample_edges < len(edge_indices):
            perm = torch.randperm(len(edge_indices))[:subsample_edges]
            edge_indices = edge_indices[perm]

        edge_label_index = data.edge_index[:, edge_indices]
        edge_label = data.edge_y[edge_indices].float()

        loader = LinkNeighborLoader(
            data,
            num_neighbors=self.num_neighbors,
            edge_label_index=edge_label_index,
            edge_label=edge_label,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,  # MPS-safe; avoids fork issues
        )
        return loader, edge_indices

    def _batch_edge_attr(
        self,
        batch: Data,
        full_data: Data,
        loader_edge_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Look up edge features for the supervision edges in this batch.

        batch.input_id maps each supervision edge back to its position
        in the loader's edge_label_index; loader_edge_indices maps that
        position to the original Data.edge_attr row.
        """
        input_id = batch.input_id
        if input_id.device.type != "cpu":
            input_id = input_id.cpu()
        original_idx = loader_edge_indices[input_id]
        return full_data.edge_attr[original_idx].to(self.device)

    # -- training -----------------------------------------------------------

    def train_epoch(
        self,
        data: Data,
        train_mask: torch.Tensor,
        batch_size: int,
        accum_steps: int = 1,
        steps_per_epoch: Optional[int] = None,
        profiler: Optional[TimingProfiler] = None,
        oom_guard: Optional[OOMGuard] = None,
        log_mem_every: Optional[int] = None,
        empty_cache_every: Optional[int] = None,
        save_every: Optional[int] = None,
        checkpoint_dir: Optional[Path] = None,
        model_name: str = "model",
        epoch: int = 0,
        best_epoch: int = 0,
        best_val_pr_auc: float = -float("inf"),
        patience_counter: int = 0,
        run_config: Optional[dict] = None,
    ) -> Tuple[float, bool, str]:
        """Train one epoch with mini-batch neighbor sampling.

        Returns:
            (avg_loss, should_stop, stop_reason)
        """
        self.model.train()

        if profiler:
            profiler.start_epoch()

        # Create loader with timing
        if profiler:
            with profiler.time("cpu_sampling"):
                loader, train_edge_idx = self._make_loader(
                    data, train_mask, batch_size, shuffle=True,
                )
        else:
            loader, train_edge_idx = self._make_loader(
                data, train_mask, batch_size, shuffle=True,
            )

        total_loss = 0.0
        num_steps = 0
        self.optimizer.zero_grad()

        for step, batch in enumerate(loader):
            # Check steps-per-epoch budget
            if steps_per_epoch is not None and step >= steps_per_epoch:
                break

            # Memory monitoring
            if log_mem_every and step > 0 and step % log_mem_every == 0:
                snap = MemorySnapshot.capture()
                snap.log(prefix=f"  [Step {step}] ")

            # OOM guard check
            if oom_guard and oom_guard.should_check(step):
                should_stop, reason = oom_guard.check()
                if should_stop:
                    logger.warning(f"  OOM guard triggered: {reason}")
                    logger.info("  Saving checkpoint and stopping epoch early...")
                    if checkpoint_dir is not None:
                        self.save_checkpoint(
                            checkpoint_dir / f"{model_name}_last.pt",
                            epoch, best_epoch, best_val_pr_auc,
                            patience_counter, run_config,
                        )
                    return total_loss / max(num_steps, 1), True, reason

            # Host to device transfer
            if profiler:
                with profiler.time("host_to_device"):
                    batch = batch.to(self.device)
            else:
                batch = batch.to(self.device)

            # Forward + backward
            if profiler:
                with profiler.time("forward_backward"):
                    loss = self._forward_backward_step(
                        batch, data, train_edge_idx, accum_steps,
                    )
            else:
                loss = self._forward_backward_step(
                    batch, data, train_edge_idx, accum_steps,
                )

            # Optimizer step
            if (step + 1) % accum_steps == 0:
                if profiler:
                    with profiler.time("optimizer_step"):
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                else:
                    self.optimizer.step()
                    self.optimizer.zero_grad()

            # Memory leak prevention: detach loss before accumulating
            total_loss += detach_and_cpu(loss) if isinstance(loss, torch.Tensor) else loss
            num_steps += 1

            if profiler:
                profiler.count_train_batch()

            # Empty cache periodically
            if empty_cache_every and step > 0 and step % empty_cache_every == 0:
                cleanup_memory(self.device, empty_cache=True)

            # Intra-epoch checkpoint
            if save_every and step > 0 and step % save_every == 0:
                if checkpoint_dir is not None:
                    self.save_checkpoint(
                        checkpoint_dir / f"{model_name}_last.pt",
                        epoch, best_epoch, best_val_pr_auc,
                        patience_counter, run_config,
                        intra_epoch_step=step,
                    )

            # Explicit cleanup of batch tensors
            del batch

        # Flush remaining accumulated gradients
        if num_steps > 0 and num_steps % accum_steps != 0:
            self.optimizer.step()
            self.optimizer.zero_grad()

        # End of epoch cache cleanup
        cleanup_memory(self.device, empty_cache=True)

        return total_loss / max(num_steps, 1), False, ""

    def _forward_backward_step(
        self,
        batch: Data,
        data: Data,
        train_edge_idx: torch.Tensor,
        accum_steps: int,
    ) -> torch.Tensor:
        """Single forward-backward step with memory-safe implementation."""
        # Encode sampled subgraph (bounded memory)
        h = self.model.encode(batch.x, batch.edge_index)

        # Target edges
        src = batch.edge_label_index[0]
        dst = batch.edge_label_index[1]
        batch_attr = self._batch_edge_attr(batch, data, train_edge_idx)

        logits = self.model.edge_mlp(h[src], h[dst], batch_attr).squeeze(-1)
        labels = batch.edge_label

        if self.pos_weight is not None:
            weight = torch.where(labels == 1, self.pos_weight, 1.0)
            loss = F.binary_cross_entropy_with_logits(
                logits, labels, weight=weight,
            )
        else:
            loss = F.binary_cross_entropy_with_logits(logits, labels)

        (loss / accum_steps).backward()

        # Explicit cleanup to prevent memory growth
        loss_val = loss.detach()
        del h, logits, labels, batch_attr, src, dst

        return loss_val

    # -- evaluation ---------------------------------------------------------

    @torch.no_grad()
    def evaluate(
        self,
        data: Data,
        eval_mask: torch.Tensor,
        batch_size: int,
        max_steps: Optional[int] = None,
        subsample_edges: Optional[int] = None,
        profiler: Optional[TimingProfiler] = None,
    ) -> Tuple[float, float, float, float, np.ndarray, np.ndarray]:
        """Evaluate with mini-batch inference (memory-safe).

        Args:
            data: Full graph data
            eval_mask: Boolean mask for evaluation edges
            batch_size: Edges per batch
            max_steps: Optional maximum number of batches
            subsample_edges: Optional edge subsampling for fast validation
            profiler: Optional timing profiler

        Returns:
            (loss, pr_auc, f1, roc_auc, y_true, y_prob)
        """
        self.model.eval()

        if profiler:
            with profiler.time("cpu_sampling"):
                loader, eval_edge_idx = self._make_loader(
                    data, eval_mask, batch_size, shuffle=False,
                    subsample_edges=subsample_edges,
                )
        else:
            loader, eval_edge_idx = self._make_loader(
                data, eval_mask, batch_size, shuffle=False,
                subsample_edges=subsample_edges,
            )

        # Use CPU numpy arrays to avoid GPU memory accumulation
        all_logits_list: List[np.ndarray] = []
        all_labels_list: List[np.ndarray] = []

        for step, batch in enumerate(loader):
            if max_steps is not None and step >= max_steps:
                break

            if profiler:
                with profiler.time("host_to_device"):
                    batch = batch.to(self.device)
            else:
                batch = batch.to(self.device)

            if profiler:
                with profiler.time("forward_backward"):
                    h = self.model.encode(batch.x, batch.edge_index)
                    src = batch.edge_label_index[0]
                    dst = batch.edge_label_index[1]
                    batch_attr = self._batch_edge_attr(batch, data, eval_edge_idx)
                    logits = self.model.edge_mlp(h[src], h[dst], batch_attr).squeeze(-1)
            else:
                h = self.model.encode(batch.x, batch.edge_index)
                src = batch.edge_label_index[0]
                dst = batch.edge_label_index[1]
                batch_attr = self._batch_edge_attr(batch, data, eval_edge_idx)
                logits = self.model.edge_mlp(h[src], h[dst], batch_attr).squeeze(-1)

            # Move to CPU numpy immediately to avoid GPU memory accumulation
            all_logits_list.append(logits.cpu().numpy())
            all_labels_list.append(batch.edge_label.cpu().numpy())

            if profiler:
                profiler.count_val_batch()

            # Explicit cleanup
            del h, logits, batch, src, dst, batch_attr

        # Concatenate on CPU
        eval_logits = np.concatenate(all_logits_list)
        eval_labels = np.concatenate(all_labels_list)

        # Compute loss
        loss = float(F.binary_cross_entropy_with_logits(
            torch.from_numpy(eval_logits),
            torch.from_numpy(eval_labels).float(),
        ).item())

        # Compute metrics
        y_prob = 1 / (1 + np.exp(-eval_logits))  # sigmoid
        y_true = eval_labels

        if y_true.sum() == 0 or y_true.sum() == len(y_true):
            pr_auc, roc_auc = 0.0, 0.0
        else:
            pr_auc = average_precision_score(y_true, y_prob)
            roc_auc = roc_auc_score(y_true, y_prob)

        f1 = f1_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0)

        return loss, pr_auc, f1, roc_auc, y_true, y_prob

    # -- checkpointing ------------------------------------------------------

    def save_checkpoint(
        self,
        path: Path,
        epoch: int,
        best_epoch: int,
        best_val_pr_auc: float,
        patience_counter: int,
        run_config: Optional[dict] = None,
        intra_epoch_step: Optional[int] = None,
    ) -> None:
        """Save checkpoint atomically with full state."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": self.history,
            "best_epoch": best_epoch,
            "best_val_pr_auc": best_val_pr_auc,
            "patience_counter": patience_counter,
            "rng_states": capture_rng_states(),
            "training_mode": "minibatch",
            "num_neighbors": self.num_neighbors,
        }
        if run_config:
            checkpoint["run_config"] = run_config
        if intra_epoch_step is not None:
            checkpoint["intra_epoch_step"] = intra_epoch_step
        atomic_save(checkpoint, path)

    def load_checkpoint(self, path: Path) -> Dict[str, Any]:
        """Load checkpoint and restore full state."""
        checkpoint = torch.load(
            path, map_location=self.device, weights_only=False,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.history = checkpoint.get("history", self.history)
        if "rng_states" in checkpoint:
            restore_rng_states(checkpoint["rng_states"])
        return checkpoint

    def _save_best_checkpoint(
        self,
        checkpoint_dir: Path,
        model_name: str,
        epoch: int,
        best_val_pr_auc: float,
        run_config: Optional[dict] = None,
    ) -> None:
        """Save best.pt checkpoint and update legacy alias.

        Called whenever the validation metric improves during training.
        Saves both:
        - <checkpoint_dir>/best.pt (run-specific)
        - <checkpoint_dir>/../<model_type>_best.pt (legacy alias)
        - <checkpoint_dir>/../<model_type>_best.json (metadata)
        """
        from datetime import datetime

        # Build checkpoint payload
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_epoch": epoch,
            "best_val_pr_auc": best_val_pr_auc,
            "training_mode": "minibatch",
            "num_neighbors": self.num_neighbors,
        }
        if run_config:
            checkpoint["run_config"] = run_config
            # Add convenience fields from run_config
            for key in ["model_type", "hidden_dim", "num_layers", "node_in_dim", "edge_in_dim"]:
                if key in run_config:
                    checkpoint[key] = run_config[key]

        # Save best.pt to run-specific directory
        best_path = checkpoint_dir / "best.pt"
        atomic_save(checkpoint, best_path)
        logger.info(f"  Saved best checkpoint: {best_path}")

        # Save legacy alias to parent directory (<dataset>/<model_type>_best.pt)
        # checkpoint_dir is <checkpoints_root>/<dataset>/<model_type>/<run_id>
        # We want <checkpoints_root>/<dataset>/<model_type>_best.pt
        model_type = run_config.get("model_type", model_name) if run_config else model_name
        legacy_dir = checkpoint_dir.parent.parent  # Go up from <run_id> to <dataset>
        legacy_path = legacy_dir / f"{model_type}_best.pt"
        atomic_save(checkpoint, legacy_path)

        # Save metadata JSON for easy inspection
        run_id = checkpoint_dir.name  # The run_id is the directory name
        metadata = {
            "run_id": run_id,
            "checkpoint_path": str(best_path),
            "legacy_alias": str(legacy_path),
            "metric_name": "val_pr_auc",
            "metric_value": best_val_pr_auc,
            "epoch": epoch,
            "timestamp": datetime.now().isoformat(),
            "model_type": model_type,
        }
        metadata_path = legacy_dir / f"{model_type}_best.json"
        with open(metadata_path, "w") as f:
            _json.dump(metadata, f, indent=2)
        logger.info(f"  Updated legacy alias: {legacy_path}")

    # -- main training loop -------------------------------------------------

    def train(
        self,
        data: Data,
        train_mask: torch.Tensor,
        val_mask: torch.Tensor,
        epochs: int = 100,
        patience: int = 15,
        min_delta: float = 1e-4,
        edge_batch_size: int = 4096,
        accum_steps: int = 1,
        checkpoint_dir: Optional[Path] = None,
        model_name: str = "model",
        resume: bool = True,
        force_resume: bool = False,
        run_config: Optional[dict] = None,
        verbose: bool = True,
        # New features
        config: Optional[TrainingConfig] = None,
    ) -> Dict[str, Any]:
        """Train with mini-batch neighbor sampling.

        Data stays on CPU; each mini-batch is moved to GPU by the loader.

        Args:
            data: Full graph data (stays on CPU)
            train_mask: Boolean mask for training edges
            val_mask: Boolean mask for validation edges
            epochs: Maximum epochs
            patience: Early stopping patience
            min_delta: Minimum improvement for best model
            edge_batch_size: Edges per batch
            accum_steps: Gradient accumulation steps
            checkpoint_dir: Directory for checkpoints
            model_name: Prefix for checkpoint files
            resume: Whether to resume from checkpoint
            force_resume: Bypass compatibility checks
            run_config: Configuration dict to save in checkpoint
            verbose: Whether to show progress bar
            config: TrainingConfig with all feature settings

        Returns:
            Dict with history, best_epoch, best_val_pr_auc
        """
        # Default config
        if config is None:
            config = TrainingConfig()

        logger.info(f"  Mini-batch training with LinkNeighborLoader")
        logger.info(f"  Neighbors per layer: {self.num_neighbors}")
        logger.info(f"  Edge batch size: {edge_batch_size}")
        logger.info(f"  Gradient accumulation steps: {accum_steps}")
        logger.info(f"  Device: {self.device}")

        # Log new features
        if config.steps_per_epoch:
            logger.info(f"  Steps per epoch: {config.steps_per_epoch}")
        if config.val_subsample_edges:
            logger.info(f"  Val subsample edges: {config.val_subsample_edges}")
        if config.full_val_every > 1:
            logger.info(f"  Full validation every: {config.full_val_every} epochs")
        if config.save_every:
            logger.info(f"  Intra-epoch save every: {config.save_every} batches")
        if config.oom_guard:
            logger.info(f"  OOM guard enabled (MPS threshold: {config.oom_guard_mps_threshold_mb}MB)")
        if config.profile_timing:
            logger.info(f"  Timing profiler enabled")

        # Set up timing profiler
        profiler = TimingProfiler(enabled=config.profile_timing)

        # Set up OOM guard
        oom_guard = None
        if config.oom_guard:
            oom_guard = OOMGuard(OOMGuardConfig(
                enabled=True,
                mps_threshold_mb=config.oom_guard_mps_threshold_mb,
                rss_threshold_mb=config.oom_guard_rss_threshold_mb,
            ))

        # Sanitize data for LinkNeighborLoader (removes non-tensor attrs like dicts/lists)
        from ..data.graph_utils import (
            log_non_tensor_attributes,
            sanitize_for_neighbor_sampling,
            validate_data_for_neighbor_sampling,
        )

        non_tensors = log_non_tensor_attributes(data, context="MiniBatchEdgeTrainer")
        if non_tensors:
            logger.info(f"  Sanitizing Data object for neighbor sampling...")
            data, removed = sanitize_for_neighbor_sampling(data, log_removed=True)

        # Final validation: fail early if any non-tensor attrs remain
        validate_data_for_neighbor_sampling(data)

        best_val_pr_auc = -float("inf")
        best_model_state = None
        best_epoch = 0
        patience_counter = 0
        start_epoch = 0
        training_start_time = time.time()

        # Track whether last best val was full or subsampled
        best_was_full_val = True

        # Resume from checkpoint
        if resume and checkpoint_dir is not None:
            last_pt = checkpoint_dir / f"{model_name}_last.pt"
            ckpt_pt = checkpoint_dir / f"{model_name}_checkpoint.pt"
            resume_path = None
            if last_pt.exists():
                resume_path = last_pt
            elif ckpt_pt.exists():
                resume_path = ckpt_pt
                logger.warning(
                    f"  last.pt not found; resuming from {ckpt_pt.name} "
                    f"(optimizer state may be stale)"
                )

            if resume_path:
                # Load checkpoint metadata first (without loading model weights)
                raw_ckpt = torch.load(
                    resume_path, map_location="cpu", weights_only=False,
                )

                # Check compatibility
                if run_config is not None and not force_resume:
                    compatible, reason = check_checkpoint_compatible(
                        raw_ckpt, run_config,
                    )
                    if not compatible:
                        logger.warning(
                            f"  Checkpoint at {resume_path.name} is INCOMPATIBLE "
                            f"with current run config: {reason}"
                        )
                        logger.warning(
                            f"  Starting fresh from epoch 0 "
                            f"(use --force-resume to override)"
                        )
                        resume_path = None

                if resume_path is not None:
                    # Now actually load into model/optimizer
                    self.model.load_state_dict(raw_ckpt["model_state_dict"])
                    self.optimizer.load_state_dict(raw_ckpt["optimizer_state_dict"])
                    self.history = raw_ckpt.get("history", self.history)
                    if "rng_states" in raw_ckpt:
                        restore_rng_states(raw_ckpt["rng_states"])

                    start_epoch = raw_ckpt["epoch"] + 1
                    best_epoch = raw_ckpt["best_epoch"]
                    best_val_pr_auc = raw_ckpt["best_val_pr_auc"]
                    patience_counter = raw_ckpt["patience_counter"]
                    best_model_state = {
                        k: v.cpu().clone()
                        for k, v in self.model.state_dict().items()
                    }
                    logger.info(
                        f"  Resumed from {resume_path.name}, "
                        f"starting at epoch {start_epoch}"
                    )

        if start_epoch >= epochs:
            logger.info(f"  Already trained to epoch {start_epoch}, nothing to do.")
            if best_model_state:
                self.model.load_state_dict(best_model_state)
            return {
                "history": self.history,
                "best_epoch": best_epoch,
                "best_val_pr_auc": best_val_pr_auc,
            }

        # Training loop
        iterator = (
            tqdm(
                range(start_epoch, epochs),
                desc="Training",
                initial=start_epoch,
                total=epochs,
            )
            if verbose
            else range(start_epoch, epochs)
        )

        for epoch in iterator:
            epoch_start = time.time()

            # Check max training time budget
            if config.max_train_minutes is not None:
                elapsed_minutes = (time.time() - training_start_time) / 60
                if elapsed_minutes >= config.max_train_minutes:
                    logger.info(
                        f"  Max training time ({config.max_train_minutes} min) reached. "
                        f"Stopping with best checkpoint."
                    )
                    break

            # Train epoch
            train_loss, should_stop, stop_reason = self.train_epoch(
                data, train_mask, edge_batch_size, accum_steps,
                steps_per_epoch=config.steps_per_epoch,
                profiler=profiler if config.profile_timing else None,
                oom_guard=oom_guard,
                log_mem_every=config.log_mem_every,
                empty_cache_every=config.empty_cache_every,
                save_every=config.save_every,
                checkpoint_dir=checkpoint_dir,
                model_name=model_name,
                epoch=epoch,
                best_epoch=best_epoch,
                best_val_pr_auc=best_val_pr_auc,
                patience_counter=patience_counter,
                run_config=run_config,
            )

            if should_stop:
                logger.warning(f"  Training stopped early: {stop_reason}")
                break

            # Determine if this is a full validation epoch
            is_full_val_epoch = (config.full_val_every == 1 or
                                 (epoch + 1) % config.full_val_every == 0)

            # Validation
            val_subsample = None
            if not is_full_val_epoch and config.val_subsample_edges:
                val_subsample = config.val_subsample_edges

            if config.profile_timing:
                with profiler.time("validation"):
                    val_loss, val_pr_auc, val_f1, val_roc_auc, _, _ = self.evaluate(
                        data, val_mask, edge_batch_size,
                        max_steps=config.val_steps,
                        subsample_edges=val_subsample,
                        profiler=profiler,
                    )
            else:
                val_loss, val_pr_auc, val_f1, val_roc_auc, _, _ = self.evaluate(
                    data, val_mask, edge_batch_size,
                    max_steps=config.val_steps,
                    subsample_edges=val_subsample,
                )

            epoch_time = time.time() - epoch_start

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_pr_auc"].append(val_pr_auc)
            self.history["val_f1"].append(val_f1)

            # Log timing if enabled
            if config.profile_timing:
                timings = profiler.finalize_epoch(epoch)
                timings.log(epoch)

            if verbose:
                val_type = "full" if is_full_val_epoch else "sub"
                iterator.set_postfix({
                    "loss": f"{train_loss:.4f}",
                    "val_pr": f"{val_pr_auc:.4f}",
                    "val": val_type,
                    "t": f"{epoch_time:.0f}s",
                })

            # Best model tracking
            # Prefer full-val metrics over subsampled when possible
            should_update_best = False
            if is_full_val_epoch:
                # Always consider full-val results
                if val_pr_auc > best_val_pr_auc + min_delta:
                    should_update_best = True
                elif not best_was_full_val and val_pr_auc >= best_val_pr_auc:
                    # Upgrade from subsampled to full val with same or better score
                    should_update_best = True
            else:
                # Subsampled val: only update if we don't have full val result yet
                if best_was_full_val is False or best_val_pr_auc == -float("inf"):
                    if val_pr_auc > best_val_pr_auc + min_delta:
                        should_update_best = True

            if should_update_best:
                best_val_pr_auc = val_pr_auc
                best_model_state = {
                    k: v.cpu().clone()
                    for k, v in self.model.state_dict().items()
                }
                best_epoch = epoch
                patience_counter = 0
                best_was_full_val = is_full_val_epoch

                # Save best.pt immediately when validation improves
                if checkpoint_dir is not None:
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    self._save_best_checkpoint(
                        checkpoint_dir=checkpoint_dir,
                        model_name=model_name,
                        epoch=epoch,
                        best_val_pr_auc=best_val_pr_auc,
                        run_config=run_config,
                    )
            else:
                patience_counter += 1

            # Save last.pt every epoch (atomic)
            if checkpoint_dir is not None:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                self.save_checkpoint(
                    checkpoint_dir / f"{model_name}_last.pt",
                    epoch, best_epoch, best_val_pr_auc,
                    patience_counter, run_config,
                )

            if patience_counter >= patience:
                logger.info(
                    f"  Early stopping at epoch {epoch}, "
                    f"best epoch: {best_epoch}"
                )
                break

        # Log OOM guard peak usage
        if oom_guard:
            oom_guard.log_peak_usage()

        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        return {
            "history": self.history,
            "best_epoch": best_epoch,
            "best_val_pr_auc": best_val_pr_auc,
        }
