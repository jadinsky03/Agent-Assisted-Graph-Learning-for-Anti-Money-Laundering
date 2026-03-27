"""Edge classification training pipeline for GNN models.

FULL-BATCH GPU TRAINING:
- Entire graph loaded to GPU (MPS/CUDA)
- Full message passing on GPU (no CPU neighbor sampling)
- Only edge classification is batched (for memory efficiency)
- Checkpoint saving/resuming
- BCEWithLogitsLoss with pos_weight for imbalance handling
- Early stopping on validation PR-AUC

Features:
  - Timing profiler (--profile-timing)
  - Budgeted training (--steps-per-epoch, --val-steps, --max-train-minutes)
  - Validation subsampling (--val-subsample-edges, --full-val-every)
  - OOM prevention (--oom-guard, --log-mem-every, --empty-cache-every)
  - Intra-epoch checkpointing (--save-every)
  - Memory leak prevention
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
import matplotlib.pyplot as plt
from tqdm import tqdm

from ..utils import get_logger, set_seed
from .memory_utils import (
    TimingProfiler,
    OOMGuard,
    OOMGuardConfig,
    MemorySnapshot,
    cleanup_memory,
    detach_and_cpu,
)
from .minibatch_trainer import TrainingConfig

logger = get_logger(__name__)

# Batch size for edge classification (not neighbor sampling - that's gone!)
DEFAULT_EDGE_BATCH_SIZE = 65536


@dataclass
class EdgeMetrics:
    """Metrics for edge classification."""

    model_name: str
    dataset: str
    pr_auc: float
    roc_auc: float
    f1: float
    precision: float
    recall: float
    accuracy: float
    train_size: int
    val_size: int
    test_size: int
    positive_rate: float
    train_time_seconds: float
    best_epoch: int
    tn: int
    fp: int
    fn: int
    tp: int
    timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_degree_histogram(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Compute degree histogram for PNA."""
    from torch_geometric.utils import degree

    row, col = edge_index
    deg = degree(row, num_nodes=num_nodes, dtype=torch.long)
    max_degree = deg.max().item()
    deg_hist = torch.zeros(max_degree + 1, dtype=torch.long)
    for d in deg:
        deg_hist[d] += 1
    return deg_hist


class FullBatchEdgeTrainer:
    """Full-batch GPU trainer for edge classification.

    Key insight: The bottleneck was CPU neighbor sampling.
    Solution: Do FULL message passing on GPU, batch only edge classification.

    Memory estimate for AMLWorld LI-Small (700K nodes, 6.9M edges):
    - Node features (28 dim): ~78MB
    - Edge index: ~110MB
    - Edge attr (5 dim): ~138MB
    - Hidden states (128 dim): ~358MB
    Total: ~700MB - fits easily in M1 Pro unified memory
    """

    def __init__(
        self,
        model: nn.Module,
        device: Optional[str] = None,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        pos_weight: Optional[float] = None,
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
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        # Store pos_weight for manual loss computation
        self.pos_weight = pos_weight

        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_pr_auc": [],
            "val_f1": [],
        }

    def save_checkpoint(
        self,
        path: Path,
        epoch: int,
        best_epoch: int,
        best_val_pr_auc: float,
        patience_counter: int,
        run_config: Optional[dict] = None,
        intra_epoch_step: Optional[int] = None,
    ):
        """Save training checkpoint atomically with RNG state."""
        from .minibatch_trainer import atomic_save, capture_rng_states

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": self.history,
            "best_epoch": best_epoch,
            "best_val_pr_auc": best_val_pr_auc,
            "patience_counter": patience_counter,
            "rng_states": capture_rng_states(),
            "training_mode": "fullbatch",
        }
        if run_config:
            checkpoint["run_config"] = run_config
        if intra_epoch_step is not None:
            checkpoint["intra_epoch_step"] = intra_epoch_step
        atomic_save(checkpoint, Path(path))
        logger.info(f"  Checkpoint saved: epoch {epoch}, val_pr_auc={best_val_pr_auc:.4f}")

    def load_checkpoint(self, path: Path) -> Dict[str, Any]:
        """Load training checkpoint and restore RNG state."""
        from .minibatch_trainer import restore_rng_states

        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.history = checkpoint.get("history", self.history)
        if "rng_states" in checkpoint:
            restore_rng_states(checkpoint["rng_states"])
        logger.info(f"  Resumed from epoch {checkpoint['epoch']}")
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
        from .minibatch_trainer import atomic_save, capture_rng_states
        import json as _json

        # Build checkpoint payload
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_epoch": epoch,
            "best_val_pr_auc": best_val_pr_auc,
            "rng_states": capture_rng_states(),
            "training_mode": "fullbatch",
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

    def train_epoch(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        train_edge_idx: torch.Tensor,
        train_edge_attr: torch.Tensor,
        train_edge_y: torch.Tensor,
        edge_batch_size: int,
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
        """Train one epoch with full-batch node encoding, batched edge classification.

        Returns:
            (avg_loss, should_stop, stop_reason)
        """
        self.model.train()

        if profiler:
            profiler.start_epoch()

        # Shuffle training edges
        perm = torch.randperm(train_edge_idx.size(0), device=self.device)
        train_edge_idx = train_edge_idx[perm]
        train_edge_attr = train_edge_attr[perm]
        train_edge_y = train_edge_y[perm]

        # FULL-BATCH: Encode ALL nodes on GPU (no neighbor sampling!)
        if profiler:
            with profiler.time("forward_backward"):
                h = self.model.encode(x, edge_index)
        else:
            h = self.model.encode(x, edge_index)

        # Mini-batch only the edge classification
        total_loss = 0.0
        num_batches = 0
        total_steps = (train_edge_idx.size(0) + edge_batch_size - 1) // edge_batch_size

        for step, i in enumerate(range(0, train_edge_idx.size(0), edge_batch_size)):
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
                    return total_loss / max(num_batches, 1), True, reason

            batch_idx = train_edge_idx[i:i + edge_batch_size]
            batch_attr = train_edge_attr[i:i + edge_batch_size]
            batch_y = train_edge_y[i:i + edge_batch_size]

            self.optimizer.zero_grad()

            # Get source/target node embeddings for this batch of edges
            src_nodes = edge_index[0, batch_idx]
            dst_nodes = edge_index[1, batch_idx]
            h_src = h[src_nodes]
            h_dst = h[dst_nodes]

            # Classify edges
            if profiler:
                with profiler.time("forward_backward"):
                    logits = self.model.edge_mlp(h_src, h_dst, batch_attr).squeeze(-1)
            else:
                logits = self.model.edge_mlp(h_src, h_dst, batch_attr).squeeze(-1)

            # Compute loss with pos_weight
            if self.pos_weight is not None:
                weight = torch.where(batch_y == 1, self.pos_weight, 1.0)
                loss = F.binary_cross_entropy_with_logits(logits, batch_y.float(), weight=weight)
            else:
                loss = F.binary_cross_entropy_with_logits(logits, batch_y.float())

            loss.backward()

            if profiler:
                with profiler.time("optimizer_step"):
                    self.optimizer.step()
            else:
                self.optimizer.step()

            # Re-encode after parameter update (detach to avoid memory buildup)
            with torch.no_grad():
                h = self.model.encode(x, edge_index)

            # Memory leak prevention
            loss_val = detach_and_cpu(loss)
            total_loss += loss_val
            num_batches += 1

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

            # Explicit cleanup
            del logits, h_src, h_dst, batch_idx, batch_attr, batch_y, loss

        return total_loss / max(num_batches, 1), False, ""

    @torch.no_grad()
    def evaluate(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        eval_edge_idx: torch.Tensor,
        eval_edge_attr: torch.Tensor,
        eval_edge_y: torch.Tensor,
        edge_batch_size: int,
        max_steps: Optional[int] = None,
        subsample_edges: Optional[int] = None,
        profiler: Optional[TimingProfiler] = None,
    ) -> Tuple[float, float, float, float, np.ndarray, np.ndarray]:
        """Evaluate model with full-batch encoding.

        Args:
            x: Node features
            edge_index: Full edge index
            eval_edge_idx: Indices of edges to evaluate
            eval_edge_attr: Edge attributes for evaluation edges
            eval_edge_y: Edge labels for evaluation edges
            edge_batch_size: Edges per batch
            max_steps: Maximum batches to process
            subsample_edges: Subsample this many edges for fast validation
            profiler: Optional timing profiler

        Returns:
            (loss, pr_auc, f1, roc_auc, y_true, y_prob)
        """
        self.model.eval()

        # Subsample edges if requested
        if subsample_edges is not None and subsample_edges < len(eval_edge_idx):
            perm = torch.randperm(len(eval_edge_idx), device=eval_edge_idx.device)[:subsample_edges]
            eval_edge_idx = eval_edge_idx[perm]
            eval_edge_attr = eval_edge_attr[perm]
            eval_edge_y = eval_edge_y[perm]

        # FULL-BATCH: Encode ALL nodes on GPU
        if profiler:
            with profiler.time("forward_backward"):
                h = self.model.encode(x, edge_index)
        else:
            h = self.model.encode(x, edge_index)

        # Use CPU numpy arrays to avoid GPU memory accumulation
        all_logits_list: List[np.ndarray] = []
        all_labels_list: List[np.ndarray] = []

        # Mini-batch edge classification for memory efficiency
        num_batches = 0
        for i in range(0, eval_edge_idx.size(0), edge_batch_size):
            if max_steps is not None and num_batches >= max_steps:
                break

            batch_idx = eval_edge_idx[i:i + edge_batch_size]
            batch_attr = eval_edge_attr[i:i + edge_batch_size]
            batch_y = eval_edge_y[i:i + edge_batch_size]

            src_nodes = edge_index[0, batch_idx]
            dst_nodes = edge_index[1, batch_idx]
            h_src = h[src_nodes]
            h_dst = h[dst_nodes]

            if profiler:
                with profiler.time("forward_backward"):
                    logits = self.model.edge_mlp(h_src, h_dst, batch_attr).squeeze(-1)
            else:
                logits = self.model.edge_mlp(h_src, h_dst, batch_attr).squeeze(-1)

            # Move to CPU numpy immediately
            all_logits_list.append(logits.cpu().numpy())
            all_labels_list.append(batch_y.cpu().numpy())

            if profiler:
                profiler.count_val_batch()

            num_batches += 1

            # Cleanup
            del logits, h_src, h_dst, batch_idx, batch_attr, batch_y

        # Concatenate on CPU
        eval_logits = np.concatenate(all_logits_list)
        eval_labels = np.concatenate(all_labels_list).astype(np.float32)

        # Compute loss
        loss = float(F.binary_cross_entropy_with_logits(
            torch.from_numpy(eval_logits),
            torch.from_numpy(eval_labels),
        ).item())

        # Convert to numpy for sklearn metrics
        y_prob = 1 / (1 + np.exp(-eval_logits))  # sigmoid
        y_true = eval_labels
        y_pred = (y_prob >= 0.5).astype(int)

        # Handle edge cases
        if y_true.sum() == 0 or y_true.sum() == len(y_true):
            pr_auc = 0.0
            roc_auc = 0.0
        else:
            pr_auc = average_precision_score(y_true, y_prob)
            roc_auc = roc_auc_score(y_true, y_prob)

        f1 = f1_score(y_true, y_pred, zero_division=0)

        return loss, pr_auc, f1, roc_auc, y_true, y_prob

    def train(
        self,
        data: Data,
        train_mask: torch.Tensor,
        val_mask: torch.Tensor,
        epochs: int = 100,
        patience: int = 15,
        min_delta: float = 1e-4,
        edge_batch_size: int = DEFAULT_EDGE_BATCH_SIZE,
        checkpoint_dir: Optional[Path] = None,
        model_name: str = "model",
        resume: bool = True,
        force_resume: bool = False,
        run_config: Optional[dict] = None,
        verbose: bool = True,
        config: Optional[TrainingConfig] = None,
    ) -> Dict[str, Any]:
        """Train with full-batch GPU encoding.

        The entire graph is on GPU. Only edge classification is batched.

        Args:
            data: Graph data
            train_mask: Boolean mask for training edges
            val_mask: Boolean mask for validation edges
            epochs: Maximum epochs
            patience: Early stopping patience
            min_delta: Minimum improvement
            edge_batch_size: Edges per batch
            checkpoint_dir: Directory for checkpoints
            model_name: Prefix for checkpoint files
            resume: Whether to resume from checkpoint
            force_resume: Bypass compatibility checks
            run_config: Configuration dict
            verbose: Show progress bar
            config: TrainingConfig with all feature settings

        Returns:
            Dict with history, best_epoch, best_val_pr_auc
        """
        from .minibatch_trainer import check_checkpoint_compatible, restore_rng_states

        # Default config
        if config is None:
            config = TrainingConfig()

        # Move entire graph to GPU ONCE
        logger.info(f"  Moving graph to {self.device}")
        x = data.x.to(self.device)
        edge_index = data.edge_index.to(self.device)
        edge_attr = data.edge_attr.to(self.device)
        edge_y = data.edge_y.to(self.device)

        # Get edge indices for train/val splits
        train_edge_idx = torch.where(train_mask)[0].to(self.device)
        val_edge_idx = torch.where(val_mask)[0].to(self.device)

        train_edge_attr = edge_attr[train_edge_idx]
        train_edge_y = edge_y[train_edge_idx]
        val_edge_attr = edge_attr[val_edge_idx]
        val_edge_y = edge_y[val_edge_idx]

        logger.info(f"  Graph on GPU: x={x.shape}, edges={edge_index.shape[1]}")
        logger.info(f"  Train edges: {train_edge_idx.size(0)}, Val edges: {val_edge_idx.size(0)}")
        logger.info(f"  Edge batch size: {edge_batch_size}")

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
            logger.info(f"  OOM guard enabled")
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

        # Initialize training state
        best_val_pr_auc = -float("inf")
        best_model_state = None
        best_epoch = 0
        patience_counter = 0
        start_epoch = 0
        training_start_time = time.time()
        best_was_full_val = True

        # Check for existing checkpoint (prefer last.pt, fall back to legacy)
        if resume and checkpoint_dir is not None:
            last_path = checkpoint_dir / f"{model_name}_last.pt"
            legacy_path = checkpoint_dir / f"{model_name}_checkpoint.pt"
            resume_path = None
            if last_path.exists():
                resume_path = last_path
            elif legacy_path.exists():
                resume_path = legacy_path

            if resume_path is not None:
                # Load checkpoint metadata first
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
                    self.model.load_state_dict(raw_ckpt["model_state_dict"])
                    self.optimizer.load_state_dict(raw_ckpt["optimizer_state_dict"])
                    self.history = raw_ckpt.get("history", self.history)
                    if "rng_states" in raw_ckpt:
                        restore_rng_states(raw_ckpt["rng_states"])

                    start_epoch = raw_ckpt["epoch"] + 1
                    best_epoch = raw_ckpt["best_epoch"]
                    best_val_pr_auc = raw_ckpt["best_val_pr_auc"]
                    patience_counter = raw_ckpt["patience_counter"]
                    best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                    logger.info(f"  Resumed from {resume_path.name}, starting at epoch {start_epoch}")

        # Training loop
        iterator = tqdm(range(start_epoch, epochs), desc="Training", initial=start_epoch, total=epochs) if verbose else range(start_epoch, epochs)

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

            # Training
            train_loss, should_stop, stop_reason = self.train_epoch(
                x, edge_index, train_edge_idx, train_edge_attr, train_edge_y, edge_batch_size,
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
                        x, edge_index, val_edge_idx, val_edge_attr, val_edge_y, edge_batch_size,
                        max_steps=config.val_steps,
                        subsample_edges=val_subsample,
                        profiler=profiler,
                    )
            else:
                val_loss, val_pr_auc, val_f1, val_roc_auc, _, _ = self.evaluate(
                    x, edge_index, val_edge_idx, val_edge_attr, val_edge_y, edge_batch_size,
                    max_steps=config.val_steps,
                    subsample_edges=val_subsample,
                )

            epoch_time = time.time() - epoch_start

            # Record history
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
                    "val_pr_auc": f"{val_pr_auc:.4f}",
                    "val": val_type,
                    "time": f"{epoch_time:.1f}s",
                })

            # Best model tracking
            should_update_best = False
            if is_full_val_epoch:
                if val_pr_auc > best_val_pr_auc + min_delta:
                    should_update_best = True
                elif not best_was_full_val and val_pr_auc >= best_val_pr_auc:
                    should_update_best = True
            else:
                if best_was_full_val is False or best_val_pr_auc == -float("inf"):
                    if val_pr_auc > best_val_pr_auc + min_delta:
                        should_update_best = True

            if should_update_best:
                best_val_pr_auc = val_pr_auc
                best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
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

            # Save last.pt every epoch (resumable)
            if checkpoint_dir is not None:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                self.save_checkpoint(
                    checkpoint_dir / f"{model_name}_last.pt",
                    epoch=epoch,
                    best_epoch=best_epoch,
                    best_val_pr_auc=best_val_pr_auc,
                    patience_counter=patience_counter,
                    run_config=run_config,
                )

            # Check early stopping
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}, best epoch: {best_epoch}")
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


def run_edge_classification(
    data: Data,
    model_type: str,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    dataset_name: str,
    output_dir: Path,
    checkpoint_dir: Path,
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
    neighbor_sampling: bool = False,
    num_neighbors: Optional[List[int]] = None,
    accum_steps: int = 1,
    resume: bool = True,
    force_resume: bool = False,
    run_id: Optional[str] = None,
    config: Optional[TrainingConfig] = None,
) -> EdgeMetrics:
    """Run edge classification training and evaluation.

    Supports two modes:
      - Full-batch: Entire graph on GPU, batched edge classification only.
        Memory-efficient for graphs < ~5M edges.
      - Neighbor-sampling (neighbor_sampling=True): Uses LinkNeighborLoader
        to sample k-hop subgraphs per batch. Memory-safe for any graph size.

    Checkpoints are stored in a run-specific directory keyed by a
    deterministic run_id derived from hyperparameters, so different
    configurations never collide.
    """
    from ..models.gnn.edge_models import create_edge_classifier
    from .minibatch_trainer import build_run_config, compute_run_id
    from datetime import datetime

    set_seed(seed)

    # Default config
    if config is None:
        config = TrainingConfig()

    # Get dimensions from data
    node_in_dim = data.x.size(1)
    edge_in_dim = data.edge_attr.size(1)
    num_edges = data.edge_index.size(1)

    logger.info(f"Training {model_type} on {dataset_name}")
    logger.info(f"  Nodes: {data.num_nodes}, Edges: {num_edges}")
    logger.info(f"  Node features: {node_in_dim}, Edge features: {edge_in_dim}")
    logger.info(f"  Train: {train_mask.sum()}, Val: {val_mask.sum()}, Test: {test_mask.sum()}")

    # Compute class imbalance
    train_labels = data.edge_y[train_mask]
    num_pos = (train_labels == 1).sum().item()
    num_neg = (train_labels == 0).sum().item()
    pos_weight = num_neg / max(num_pos, 1)
    logger.info(f"  Train positive rate: {num_pos / len(train_labels):.4%}")
    logger.info(f"  Using pos_weight: {pos_weight:.2f}")

    # Build run_config (shape-relevant + training hyperparams)
    run_config_dict = build_run_config(
        model_type=model_type,
        node_in_dim=node_in_dim,
        edge_in_dim=edge_in_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        neighbor_sampling=neighbor_sampling,
        num_neighbors=num_neighbors,
        learning_rate=learning_rate,
        seed=seed,
        edge_batch_size=edge_batch_size,
        accum_steps=accum_steps,
    )

    # Compute deterministic run_id (or use override)
    resolved_run_id = run_id or compute_run_id(run_config_dict)

    # Run-specific directories so different hyperparams never collide
    run_ckpt_dir = checkpoint_dir / model_type / resolved_run_id
    run_output_dir = output_dir / resolved_run_id

    # Startup logging
    logger.info(f"  Run ID: {resolved_run_id}")
    logger.info(f"  Checkpoint dir: {run_ckpt_dir}")
    logger.info(f"  Output dir: {run_output_dir}")
    logger.info(f"  Resume: {resume}, Force resume: {force_resume}")

    # Save run_config.json for easy inspection
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    import json as _json
    with open(run_ckpt_dir / "run_config.json", "w") as f:
        _json.dump(run_config_dict, f, indent=2)

    # Compute degree histogram for PNA
    deg = None
    if model_type.lower() == "pna":
        deg = compute_degree_histogram(data.edge_index, data.num_nodes)

    # Create model
    model = create_edge_classifier(
        model_type=model_type,
        node_in_dim=node_in_dim,
        edge_in_dim=edge_in_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        deg=deg,
    )

    start_time = time.time()

    if neighbor_sampling:
        from .minibatch_trainer import MiniBatchEdgeTrainer

        if num_neighbors is None:
            num_neighbors = [15, 10]

        logger.info(f"  MINI-BATCH training (LinkNeighborLoader)")
        logger.info(f"  Neighbors per layer: {num_neighbors}")
        logger.info(f"  Edge batch size: {edge_batch_size}, accum_steps: {accum_steps}")

        trainer = MiniBatchEdgeTrainer(
            model=model,
            device=device,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            pos_weight=pos_weight,
            num_neighbors=num_neighbors,
        )

        result = trainer.train(
            data=data,
            train_mask=train_mask,
            val_mask=val_mask,
            epochs=epochs,
            patience=patience,
            edge_batch_size=edge_batch_size,
            accum_steps=accum_steps,
            checkpoint_dir=run_ckpt_dir,
            model_name="model",
            resume=resume,
            force_resume=force_resume,
            run_config=run_config_dict,
            config=config,
        )

        # Test evaluation (also mini-batch)
        test_loss, test_pr_auc, test_f1, test_roc_auc, y_true, y_prob = (
            trainer.evaluate(data, test_mask, edge_batch_size)
        )

    else:
        logger.info(f"  FULL-BATCH GPU training (no neighbor sampling)")
        logger.info(f"  Edge batch size: {edge_batch_size}")

        trainer = FullBatchEdgeTrainer(
            model=model,
            device=device,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            pos_weight=pos_weight,
        )

        result = trainer.train(
            data=data,
            train_mask=train_mask,
            val_mask=val_mask,
            epochs=epochs,
            patience=patience,
            edge_batch_size=edge_batch_size,
            checkpoint_dir=run_ckpt_dir,
            model_name="model",
            resume=resume,
            force_resume=force_resume,
            run_config=run_config_dict,
            config=config,
        )

        # Move data to GPU for test evaluation
        x = data.x.to(trainer.device)
        edge_index = data.edge_index.to(trainer.device)
        edge_attr = data.edge_attr.to(trainer.device)
        edge_y = data.edge_y.to(trainer.device)

        test_edge_idx = torch.where(test_mask)[0].to(trainer.device)
        test_edge_attr = edge_attr[test_edge_idx]
        test_edge_y = edge_y[test_edge_idx]

        test_loss, test_pr_auc, test_f1, test_roc_auc, y_true, y_prob = (
            trainer.evaluate(
                x, edge_index, test_edge_idx, test_edge_attr,
                test_edge_y, edge_batch_size,
            )
        )

    train_time = time.time() - start_time

    y_pred = (y_prob >= 0.5).astype(int)
    test_precision = precision_score(y_true, y_pred, zero_division=0)
    test_recall = recall_score(y_true, y_pred, zero_division=0)
    test_accuracy = (y_pred == y_true).mean()

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    logger.info(f"  Test PR-AUC: {test_pr_auc:.4f}")
    logger.info(f"  Test F1: {test_f1:.4f}")
    logger.info(f"  Test Precision: {test_precision:.4f}")
    logger.info(f"  Test Recall: {test_recall:.4f}")

    # Create metrics
    metrics = EdgeMetrics(
        model_name=model_type,
        dataset=dataset_name,
        pr_auc=test_pr_auc,
        roc_auc=test_roc_auc,
        f1=test_f1,
        precision=test_precision,
        recall=test_recall,
        accuracy=test_accuracy,
        train_size=int(train_mask.sum()),
        val_size=int(val_mask.sum()),
        test_size=int(test_mask.sum()),
        positive_rate=float(y_true.mean()),
        train_time_seconds=train_time,
        best_epoch=result["best_epoch"],
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        timestamp=datetime.now().isoformat(),
    )

    # Save outputs to run-specific directory
    run_output_dir.mkdir(parents=True, exist_ok=True)
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save metrics
    metrics_path = run_output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics.to_dict(), f, indent=2)

    # Save PR curve
    precision_arr, recall_arr, _ = precision_recall_curve(y_true, y_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(recall_arr, precision_arr, label=f"{model_type} (PR-AUC={test_pr_auc:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve - {dataset_name}")
    plt.legend()
    plt.grid(True)
    plt.savefig(run_output_dir / "pr_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Save best model checkpoint in run-specific dir
    best_ckpt_payload = {
        "model_state_dict": trainer.model.state_dict(),
        "model_type": model_type,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "node_in_dim": node_in_dim,
        "edge_in_dim": edge_in_dim,
        "run_config": run_config_dict,
        "run_id": resolved_run_id,
        "metrics": metrics.to_dict(),
    }
    torch.save(best_ckpt_payload, run_ckpt_dir / "best.pt")

    # Also save to legacy flat location for the inference registry
    # (registry looks for <checkpoint_root>/<dataset>/<model_type>_best.pt)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_ckpt_payload, checkpoint_dir / f"{model_type}_best.pt")
    logger.info(f"  Best model saved to {run_ckpt_dir / 'best.pt'}")
    logger.info(f"  Legacy copy: {checkpoint_dir / f'{model_type}_best.pt'}")

    # Clean up training checkpoints in the run dir
    for name in ["model_last.pt", "model_checkpoint.pt"]:
        ckpt = run_ckpt_dir / name
        if ckpt.exists():
            ckpt.unlink()

    # Update summary CSV
    summary_path = output_dir.parent.parent / "summary.csv"
    _update_summary_csv(summary_path, metrics, "GNN")

    return metrics


def _update_summary_csv(summary_path: Path, metrics: EdgeMetrics, model_type_label: str):
    """Append metrics to summary CSV."""
    import csv

    file_exists = summary_path.exists()

    fieldnames = [
        "model_name", "dataset", "accuracy", "precision", "recall", "f1",
        "roc_auc", "pr_auc", "train_size", "test_size", "n_features",
        "positive_rate", "train_time_seconds", "tn", "fp", "fn", "tp",
        "timestamp", "model_type", "model", "val_size", "best_epoch"
    ]

    row = {
        "model_name": metrics.model_name,
        "dataset": metrics.dataset,
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "roc_auc": metrics.roc_auc,
        "pr_auc": metrics.pr_auc,
        "train_size": metrics.train_size,
        "test_size": metrics.test_size,
        "n_features": "",
        "positive_rate": metrics.positive_rate,
        "train_time_seconds": metrics.train_time_seconds,
        "tn": metrics.tn,
        "fp": metrics.fp,
        "fn": metrics.fn,
        "tp": metrics.tp,
        "timestamp": metrics.timestamp,
        "model_type": model_type_label,
        "model": "",
        "val_size": metrics.val_size,
        "best_epoch": metrics.best_epoch,
    }

    with open(summary_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
