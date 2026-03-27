"""Standalone test-set evaluation for SAML-D GraphSAGE checkpoint (run 4058765e).

Loads model_last.pt (epoch 29, best_val_pr_auc=0.9633 at epoch 19),
runs full test-set evaluation via MiniBatchEdgeTrainer, and saves:
  - data/experiments/saml-d/gnn/graphsage/4058765e/metrics.json
  - data/experiments/saml-d/gnn/graphsage/4058765e/pr_curve.png
  - data/models/checkpoints/saml-d/graphsage/4058765e/best.pt

Usage (from services/aml-ml/):
    python3.11 scripts/eval_saml_graphsage.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
SERVICE_DIR = SCRIPT_DIR.parent                          # services/aml-ml/
REPO_ROOT = SERVICE_DIR.parent.parent                    # repo root

sys.path.insert(0, str(SERVICE_DIR))

from src.aml_ml.models.gnn.edge_models import create_edge_classifier
from src.aml_ml.train.minibatch_trainer import MiniBatchEdgeTrainer
from src.aml_ml.data.graph_utils import (
    log_non_tensor_attributes,
    sanitize_for_neighbor_sampling,
    validate_data_for_neighbor_sampling,
)

# ---------------------------------------------------------------------------
# Config — mirrors run 4058765e
# ---------------------------------------------------------------------------

RUN_ID         = "4058765e"
MODEL_TYPE     = "graphsage"
HIDDEN_DIM     = 128
NUM_LAYERS     = 2
NODE_IN_DIM    = 10
EDGE_IN_DIM    = 10
DROPOUT        = 0.3
NUM_NEIGHBORS  = [10, 5]
BATCH_SIZE     = 4096          # same as training batch size
DATASET        = "saml-d"

CHECKPOINT_PATH = (
    REPO_ROOT
    / "data/models/checkpoints/saml-d/graphsage"
    / RUN_ID
    / "model_last.pt"
)

GRAPH_PATH  = REPO_ROOT / "data/datasets/saml-d/processed/graph.pt"
SPLITS_PATH = REPO_ROOT / "data/datasets/saml-d/processed/splits.json"

OUTPUT_DIR   = REPO_ROOT / "data/experiments/saml-d/gnn/graphsage" / RUN_ID
CKPT_OUT_DIR = REPO_ROOT / "data/models/checkpoints/saml-d/graphsage" / RUN_ID


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_splits(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def create_edge_masks(num_edges: int, splits: dict):
    train_mask = torch.zeros(num_edges, dtype=torch.bool)
    val_mask   = torch.zeros(num_edges, dtype=torch.bool)
    test_mask  = torch.zeros(num_edges, dtype=torch.bool)

    train_mask[torch.tensor(splits["train_edge_idx"], dtype=torch.long)] = True
    val_mask[torch.tensor(splits["val_edge_idx"],   dtype=torch.long)] = True
    test_mask[torch.tensor(splits["test_edge_idx"],  dtype=torch.long)] = True

    return train_mask, val_mask, test_mask


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print("SAML-D GraphSAGE Test Evaluation")
    print(f"Run ID: {RUN_ID}  |  Checkpoint: model_last.pt (epoch 29)")
    print("=" * 65)

    # -- Select device -------------------------------------------------------
    # MPS doesn't support float64; some PyG LinkNeighborLoader internal tensors
    # (e.g. n_id) are int64 which converts fine, but float64 data tensors cause
    # errors. Use CPU for safe, correct evaluation on all dtypes.
    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"Device: {device}")

    # -- Load graph ----------------------------------------------------------
    print(f"\nLoading graph from {GRAPH_PATH} ...")
    data = torch.load(GRAPH_PATH, map_location="cpu", weights_only=False)
    num_edges = data.edge_index.shape[1]
    num_nodes = data.x.shape[0]
    print(f"  Nodes: {num_nodes:,}  |  Edges: {num_edges:,}")
    print(f"  Node features: {data.x.shape[1]}  |  Edge features: {data.edge_attr.shape[1]}")

    # -- Load splits ---------------------------------------------------------
    print(f"\nLoading splits from {SPLITS_PATH} ...")
    splits = load_splits(SPLITS_PATH)
    train_mask, val_mask, test_mask = create_edge_masks(num_edges, splits)

    test_size     = int(test_mask.sum())
    test_pos      = int(data.edge_y[test_mask].sum())
    positive_rate = test_pos / test_size
    print(f"  Test edges:    {test_size:,}")
    print(f"  Test positive: {test_pos:,}  ({positive_rate*100:.4f}%)")

    # -- Sanitize data for LinkNeighborLoader --------------------------------
    non_tensors = log_non_tensor_attributes(data, context="eval_saml_graphsage")
    if non_tensors:
        print(f"  Sanitizing {len(non_tensors)} non-tensor attributes ...")
        data, _ = sanitize_for_neighbor_sampling(data, log_removed=True)
    validate_data_for_neighbor_sampling(data)

    # -- Cast to float32 for MPS compatibility -------------------------------
    # MPS does not support float64; cast node/edge features to float32.
    if data.x is not None and data.x.dtype == torch.float64:
        data.x = data.x.float()
        print("  Cast data.x to float32")
    if data.edge_attr is not None and data.edge_attr.dtype == torch.float64:
        data.edge_attr = data.edge_attr.float()
        print("  Cast data.edge_attr to float32")
    if data.edge_y is not None and data.edge_y.dtype == torch.float64:
        data.edge_y = data.edge_y.float()
        print("  Cast data.edge_y to float32")

    # -- Build model ---------------------------------------------------------
    print(f"\nBuilding {MODEL_TYPE} model ...")
    model = create_edge_classifier(
        model_type=MODEL_TYPE,
        node_in_dim=NODE_IN_DIM,
        edge_in_dim=EDGE_IN_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    )

    # -- Load checkpoint weights --------------------------------------------
    print(f"Loading checkpoint: {CHECKPOINT_PATH} ...")
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    epoch         = ckpt["epoch"]
    best_epoch    = ckpt["best_epoch"]
    best_val_pr   = ckpt["best_val_pr_auc"]
    print(f"  Checkpoint epoch:       {epoch}")
    print(f"  Best val epoch:         {best_epoch}")
    print(f"  Best val PR-AUC:        {best_val_pr:.4f}")

    model.load_state_dict(ckpt["model_state_dict"])
    print("  Weights loaded successfully.")

    # -- Run evaluation ------------------------------------------------------
    trainer = MiniBatchEdgeTrainer(
        model=model,
        device=device,
        learning_rate=0.001,      # not used for eval; required by __init__
        num_neighbors=NUM_NEIGHBORS,
    )

    print(f"\nRunning test-set evaluation (batch_size={BATCH_SIZE}, no subsampling) ...")
    loss, pr_auc, f1, roc_auc, y_true, y_prob = trainer.evaluate(
        data=data,
        eval_mask=test_mask,
        batch_size=BATCH_SIZE,
        subsample_edges=None,   # FULL test set — no subsampling
    )

    # -- Compute additional metrics -----------------------------------------
    y_pred     = (y_prob >= 0.5).astype(int)
    precision  = precision_score(y_true, y_pred, zero_division=0)
    recall     = recall_score(y_true, y_pred, zero_division=0)
    accuracy   = float((y_pred == y_true).mean())

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    print()
    print("Test Results:")
    print(f"  PR-AUC:    {pr_auc:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    print(f"  F1:        {f1:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  TN={int(tn)}  FP={int(fp)}  FN={int(fn)}  TP={int(tp)}")

    # -- Build metrics dict -------------------------------------------------
    metrics = {
        "model_name":          MODEL_TYPE,
        "dataset":             DATASET,
        "run_id":              RUN_ID,
        "checkpoint":          "model_last.pt",
        "checkpoint_epoch":    int(epoch),
        "best_val_epoch":      int(best_epoch),
        "best_val_pr_auc":     float(best_val_pr),
        "pr_auc":              float(pr_auc),
        "roc_auc":             float(roc_auc),
        "f1":                  float(f1),
        "precision":           float(precision),
        "recall":              float(recall),
        "accuracy":            float(accuracy),
        "test_loss":           float(loss),
        "train_size":          int(splits["train_size"]),
        "val_size":            int(splits["val_size"]),
        "test_size":           int(test_size),
        "positive_rate":       float(positive_rate),
        "tn":                  int(tn),
        "fp":                  int(fp),
        "fn":                  int(fn),
        "tp":                  int(tp),
        "timestamp":           datetime.now().isoformat(),
    }

    # -- Save outputs --------------------------------------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # metrics.json
    metrics_path = OUTPUT_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved metrics: {metrics_path}")

    # pr_curve.png
    prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(rec_arr, prec_arr, label=f"GraphSAGE (PR-AUC={pr_auc:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve - saml-d (GraphSAGE, run 4058765e)")
    plt.legend()
    plt.grid(True)
    curve_path = OUTPUT_DIR / "pr_curve.png"
    plt.savefig(curve_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved PR curve: {curve_path}")

    # best.pt (contains the weights used for this evaluation)
    best_payload = {
        "model_state_dict": model.state_dict(),
        "model_type":       MODEL_TYPE,
        "hidden_dim":       HIDDEN_DIM,
        "num_layers":       NUM_LAYERS,
        "node_in_dim":      NODE_IN_DIM,
        "edge_in_dim":      EDGE_IN_DIM,
        "run_id":           RUN_ID,
        "source_checkpoint": "model_last.pt",
        "source_epoch":     int(epoch),
        "best_val_epoch":   int(best_epoch),
        "best_val_pr_auc":  float(best_val_pr),
        "test_pr_auc":      float(pr_auc),
        "run_config": {
            "model_type":        MODEL_TYPE,
            "node_in_dim":       NODE_IN_DIM,
            "edge_in_dim":       EDGE_IN_DIM,
            "hidden_dim":        HIDDEN_DIM,
            "num_layers":        NUM_LAYERS,
            "dropout":           DROPOUT,
            "neighbor_sampling": True,
            "num_neighbors":     NUM_NEIGHBORS,
            "learning_rate":     0.001,
            "seed":              42,
            "edge_batch_size":   BATCH_SIZE,
            "accum_steps":       1,
        },
        "metrics":          metrics,
    }
    best_path = CKPT_OUT_DIR / "best.pt"
    torch.save(best_payload, best_path)
    print(f"Saved best.pt:  {best_path}")

    print()
    print("=" * 65)
    print("Evaluation complete.")
    print(f"  PR-AUC = {pr_auc:.4f}  |  ROC-AUC = {roc_auc:.4f}")
    print("=" * 65)

    return 0


if __name__ == "__main__":
    sys.exit(main())
