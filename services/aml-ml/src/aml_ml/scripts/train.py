"""Training script."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..train import train_tabular_model
from ..utils import Config, DataConfig, ModelConfig, TrainConfig, get_logger, setup_logging, load_config

logger = get_logger(__name__)


def run_train(
    config_path: Optional[Path] = None,
    dataset: str = "saml-d",
    model_type: str = "random_forest",
    experiment_name: str = "default",
    seed: int = 42,
) -> int:
    """Run model training.

    Args:
        config_path: Path to config file (overrides other args if provided).
        dataset: Dataset to train on.
        model_type: Model type to train.
        experiment_name: Name for this experiment.
        seed: Random seed.

    Returns:
        Exit code (0 for success).
    """
    setup_logging()

    # Load or create config
    if config_path is not None:
        logger.info(f"Loading config from {config_path}")
        config = load_config(config_path)
    else:
        config = Config(
            experiment_name=experiment_name,
            seed=seed,
            data=DataConfig(dataset=dataset),
            model=ModelConfig(model_type=model_type),
            train=TrainConfig(),
        )

    logger.info(f"Config: {config.to_dict()}")

    # Handle GNN training separately
    if config.model.model_type == "gnn":
        return run_gnn_training(config)

    # Train tabular model
    try:
        model, results = train_tabular_model(config)
        logger.info("Training complete!")
        logger.info(f"Test metrics: {results['metrics']['test']}")
        return 0
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


def run_gnn_training(config: Config) -> int:
    """Run GNN model training.

    Args:
        config: Training configuration.

    Returns:
        Exit code (0 for success).
    """
    import torch
    import numpy as np

    from ..data import load_dataset, create_train_val_test_split
    from ..features import GraphFeatureExtractor, TabularFeatureExtractor
    from ..models.gnn import SAGEConvModel, create_pyg_data
    from ..train.gnn_trainer import train_gnn_model, evaluate_gnn, save_gnn_results
    from ..utils import set_seed

    set_seed(config.seed)

    logger.info("Loading data for GNN training...")
    df = load_dataset(config.data.dataset, config.data.data_root)

    train_df, val_df, test_df = create_train_val_test_split(
        df,
        train_ratio=config.data.train_ratio,
        val_ratio=config.data.val_ratio,
        test_ratio=config.data.test_ratio,
        seed=config.seed,
    )

    # Build graph and extract features
    logger.info("Building transaction graph...")
    graph_extractor = GraphFeatureExtractor()
    graph_extractor.fit(df)

    # Get node features
    tabular_extractor = TabularFeatureExtractor()
    all_nodes = list(graph_extractor.graph.nodes())

    # Create node feature matrix from graph features
    node_features = graph_extractor.node_features.set_index("node_id")
    feature_cols = [c for c in node_features.columns]
    X = node_features[feature_cols].values.astype(np.float32)

    # Get edge index
    src, dst = graph_extractor.get_edge_index()
    edge_index = torch.tensor(np.stack([src, dst]), dtype=torch.long)

    # Create labels and masks
    # For node classification, we need labels per node
    # Aggregate transaction labels to node level (any suspicious transaction -> suspicious node)
    node_labels = {}
    for _, row in df.iterrows():
        sender = row["sender_id"]
        receiver = row["receiver_id"]
        is_laund = row["is_laundering"]
        node_labels[sender] = max(node_labels.get(sender, 0), is_laund)
        node_labels[receiver] = max(node_labels.get(receiver, 0), is_laund)

    y = torch.tensor([node_labels.get(n, 0) for n in all_nodes], dtype=torch.long)

    # Create masks based on train/val/test transaction splits
    train_nodes = set(train_df["sender_id"]).union(set(train_df["receiver_id"]))
    val_nodes = set(val_df["sender_id"]).union(set(val_df["receiver_id"]))
    test_nodes = set(test_df["sender_id"]).union(set(test_df["receiver_id"]))

    node_to_idx = {n: i for i, n in enumerate(all_nodes)}
    train_mask = torch.tensor([n in train_nodes for n in all_nodes])
    val_mask = torch.tensor([n in val_nodes for n in all_nodes])
    test_mask = torch.tensor([n in test_nodes for n in all_nodes])

    # Create PyG data
    x = torch.tensor(X, dtype=torch.float32)
    data = create_pyg_data(x, edge_index, y, train_mask, val_mask, test_mask)

    logger.info(f"Graph: {data.num_nodes} nodes, {data.num_edges} edges")
    logger.info(f"Features: {data.num_node_features}")

    # Create and train model
    model = SAGEConvModel(
        in_channels=data.num_node_features,
        hidden_channels=config.model.hidden_dim,
        out_channels=2,
        num_layers=config.model.num_layers,
        dropout=config.model.dropout,
    )

    model, history = train_gnn_model(
        model,
        data,
        epochs=config.train.epochs,
        learning_rate=config.train.learning_rate,
        weight_decay=config.train.weight_decay,
        early_stopping_patience=config.train.early_stopping_patience,
    )

    # Evaluate
    train_metrics = evaluate_gnn(model, data, data.train_mask)
    val_metrics = evaluate_gnn(model, data, data.val_mask)
    test_metrics = evaluate_gnn(model, data, data.test_mask)

    logger.info(f"Train: {train_metrics}")
    logger.info(f"Val:   {val_metrics}")
    logger.info(f"Test:  {test_metrics}")

    # Save results
    output_dir = config.train.checkpoint_dir / config.experiment_name
    model.save(output_dir / "model.pt")
    save_gnn_results(
        history,
        {"train": train_metrics, "val": val_metrics, "test": test_metrics},
        output_dir,
    )

    return 0
