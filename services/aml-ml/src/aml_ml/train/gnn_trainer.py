"""Training utilities for GNN models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from tqdm import tqdm

from ..utils import get_logger, set_seed, compute_classification_metrics

logger = get_logger(__name__)


def train_gnn_model(
    model: torch.nn.Module,
    data: Data,
    epochs: int = 100,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    early_stopping_patience: int = 10,
    device: Optional[str] = None,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Train a GNN model.

    Args:
        model: PyTorch GNN model.
        data: PyG Data object with train/val/test masks.
        epochs: Number of training epochs.
        learning_rate: Learning rate.
        weight_decay: L2 regularization.
        early_stopping_patience: Epochs to wait before early stopping.
        device: Device to train on ('cuda', 'mps', 'cpu', or None for auto).

    Returns:
        Tuple of (trained_model, training_history).
    """
    # Determine device
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    logger.info(f"Training on device: {device}")

    model = model.to(device)
    data = data.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    # Class weights for imbalanced data
    if hasattr(data, "y"):
        num_pos = (data.y == 1).sum().item()
        num_neg = (data.y == 0).sum().item()
        if num_pos > 0 and num_neg > 0:
            pos_weight = num_neg / num_pos
            class_weights = torch.tensor([1.0, pos_weight], device=device)
        else:
            class_weights = None
    else:
        class_weights = None

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_model_state = None
    patience_counter = 0

    pbar = tqdm(range(epochs), desc="Training GNN")
    for epoch in pbar:
        # Training
        model.train()
        optimizer.zero_grad()

        out = model(data.x, data.edge_index)

        if hasattr(data, "train_mask") and data.train_mask is not None:
            train_out = out[data.train_mask]
            train_y = data.y[data.train_mask]
        else:
            train_out = out
            train_y = data.y

        if class_weights is not None:
            loss = F.cross_entropy(train_out, train_y, weight=class_weights)
        else:
            loss = F.cross_entropy(train_out, train_y)

        loss.backward()
        optimizer.step()

        # Compute metrics
        train_loss = loss.item()
        train_acc = compute_accuracy(train_out, train_y)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)

        # Validation
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)

            if hasattr(data, "val_mask") and data.val_mask is not None:
                val_out = out[data.val_mask]
                val_y = data.y[data.val_mask]
            else:
                val_out = out
                val_y = data.y

            val_loss = F.cross_entropy(val_out, val_y).item()
            val_acc = compute_accuracy(val_out, val_y)

        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        pbar.set_postfix({
            "train_loss": f"{train_loss:.4f}",
            "val_loss": f"{val_loss:.4f}",
            "val_acc": f"{val_acc:.4f}",
        })

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model, history


def compute_accuracy(out: torch.Tensor, y: torch.Tensor) -> float:
    """Compute classification accuracy."""
    pred = out.argmax(dim=1)
    correct = (pred == y).sum().item()
    return correct / len(y)


@torch.no_grad()
def evaluate_gnn(
    model: torch.nn.Module,
    data: Data,
    mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Evaluate GNN model.

    Args:
        model: Trained GNN model.
        data: PyG Data object.
        mask: Boolean mask for nodes to evaluate.

    Returns:
        Dictionary of evaluation metrics.
    """
    model.eval()
    device = next(model.parameters()).device
    data = data.to(device)

    out = model(data.x, data.edge_index)
    probs = F.softmax(out, dim=1)[:, 1]

    if mask is not None:
        probs = probs[mask]
        y = data.y[mask]
    else:
        y = data.y

    y_np = y.cpu().numpy()
    probs_np = probs.cpu().numpy()
    preds_np = (probs_np >= 0.5).astype(int)

    metrics = compute_classification_metrics(y_np, preds_np, probs_np)
    return metrics.to_dict()


def save_gnn_results(
    history: Dict[str, list],
    metrics: Dict[str, Dict[str, float]],
    output_dir: Path,
) -> None:
    """Save GNN training results.

    Args:
        history: Training history.
        metrics: Evaluation metrics.
        output_dir: Output directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save history
    history_path = output_dir / "history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    # Save metrics
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Results saved to {output_dir}")
